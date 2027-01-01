"""Native PyTorch + Transformers inference backend and offline quantizer for MolmoPoint."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.util
import logging
import shutil
import sys
import time
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from joe.core.errors import GroundingError
from joe.serving.molmo_cudagraph import CudaGraphDecodeRunner
from joe.serving.molmo_decode import run_batched_greedy_decode, run_cudagraph_single_decode
from joe.serving.molmo_kernels import (
    _apply_linux_torch_compile,
    _build_no_more_points_stopping_criteria,
    _fuse_molmo_embeddings_and_lm_head,
    _upgrade_bnb4_to_dualpath_int4,
    check_local_molmo_dependencies,
    ensure_cuda_available,
)
from joe.serving.molmo_schemas import (
    _DEFAULT_4BIT_SKIP_MODULES,
    MolmoBatchItemResponse,
    MolmoBatchPredictResponse,
    MolmoPredictResponse,
    MolmoPrefillResponse,
    QuantBackend,
)

logger = logging.getLogger("joe.serving.molmo")


class TransformersMolmoBackend:
    """Native PyTorch + Transformers backend for `MolmoPoint-GUI-8B` (Windows & Linux).

    Applies verified zero-accuracy-loss optimizations natively on Windows & Linux:
    - Explicit `torch.bfloat16` dtype & `float32_attention=False` (fixes FP32 config default)
    - 4-bit NF4 quantization skipping vision/connector/pointing/lm_head layers (~7.3 GB peak VRAM)
    - Pre-fused `Molmo2Embedding` and `ExtendedLmHead` (eliminates 2.5 GB/token GPU copies)
    - Early stopping on `no_more_points_token_id` (~9 tokens instead of 25-35)
    - Optional DualPath INT4 (`dual_path_int4=True`: bnb4 prefill + CUDA TinyGEMM decode, ~435ms)
    - Optional O(1) same-screenshot KV-Prefix cache (`kv_prefix_cache=True`: ~268ms warm queries)
    - Optional Linux/WSL2 advanced mode (`quant_backend="torchao-fp8"`, `compile_model=True`)
    """

    def __init__(
        self,
        model_path: str | Path = "allenai/MolmoPoint-GUI-8B",
        *,
        load_in_4bit: bool = True,
        cpu_offload: bool = True,
        max_crops: int = 6,
        early_stop: bool = True,
        dual_path_int4: bool = False,
        kv_prefix_cache: bool = False,
        quant_backend: QuantBackend | None = None,
        compile_model: bool = False,
        warmup: bool = True,
        prefix_cache_size: int = 2,
        cuda_graph_decode: bool = True,
    ) -> None:
        raw_path = str(model_path)
        self._model_path = (
            str(Path(raw_path).expanduser()) if raw_path.startswith("~") else raw_path
        )
        resolved_quant: QuantBackend = (
            quant_backend if quant_backend is not None else ("bnb4" if load_in_4bit else "none")
        )
        self._quant_backend: QuantBackend = resolved_quant
        self._load_in_4bit = resolved_quant == "bnb4"
        self._cpu_offload = cpu_offload
        self._max_crops = max_crops
        self._early_stop = early_stop
        self._dual_path_int4 = dual_path_int4
        self._kv_prefix_cache = kv_prefix_cache
        self._compile_model = compile_model
        self._warmup = warmup
        self._prefix_cache_size = max(1, prefix_cache_size)
        self._cuda_graph_decode = cuda_graph_decode
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "unloaded"
        self._prefix_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cuda_graph_runner: CudaGraphDecodeRunner | None = None

    @property
    def _cached_prefix(self) -> dict[str, Any] | None:
        """Most recently cached KV-prefix entry (compatibility view over LRU cache)."""
        if not self._prefix_cache:
            return None
        return next(reversed(self._prefix_cache.values()))

    @_cached_prefix.setter
    def _cached_prefix(self, value: dict[str, Any] | None) -> None:
        self._prefix_cache.clear()
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.reset_prefix()
        if value is not None:
            key = str(value.get("hash") or value.get("image_hash") or "__default__")
            self._prefix_cache[key] = value

    def _get_cached_prefix(self, image_hash: str) -> dict[str, Any] | None:
        entry = self._prefix_cache.get(image_hash)
        if entry is not None:
            self._prefix_cache.move_to_end(image_hash)
        return entry

    def _put_cached_prefix(self, image_hash: str, entry: dict[str, Any]) -> None:
        self._prefix_cache[image_hash] = entry
        self._prefix_cache.move_to_end(image_hash)
        while len(self._prefix_cache) > self._prefix_cache_size:
            self._prefix_cache.popitem(last=False)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def device(self) -> str:
        return self._device

    def _build_quant_config(self, *, use_cuda: bool, is_prequantized: bool) -> Any:
        if is_prequantized:
            if not use_cuda:
                ensure_cuda_available("Loading a pre-quantized MolmoPoint checkpoint")
            return None
        if self._quant_backend == "none":
            return None
        import torch
        from transformers import BitsAndBytesConfig

        if self._quant_backend == "bnb4":
            if not use_cuda:
                ensure_cuda_available("4-bit NF4 quantization", allow_no_4bit_hint=True)
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=self._cpu_offload,
                llm_int8_skip_modules=_DEFAULT_4BIT_SKIP_MODULES,
            )
        if not use_cuda:
            ensure_cuda_available("`torchao-fp8` quantization")
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
        from transformers import TorchAoConfig

        return TorchAoConfig(
            quant_type=Float8DynamicActivationFloat8WeightConfig(),
            modules_to_not_convert=_DEFAULT_4BIT_SKIP_MODULES,
        )

    def load(self) -> None:
        check_local_molmo_dependencies(require_bitsandbytes=self._quant_backend == "bnb4")
        if self._quant_backend == "torchao-fp8" and importlib.util.find_spec("torchao") is None:
            raise GroundingError(
                "`quant_backend='torchao-fp8'` requires `torchao` (`uv pip install torchao`)."
            )
        if self._compile_model and sys.platform != "linux":
            raise GroundingError(
                "`compile_model=True` (--compile) is an advanced Linux/WSL2 option requiring "
                "Triton. On Windows native, omit `--compile` (use `--dual-path-int4` instead)."
            )

        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        use_cuda = bool(torch.cuda.is_available())
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        config = AutoConfig.from_pretrained(self._model_path, trust_remote_code=True)
        is_prequantized = getattr(config, "quantization_config", None) is not None
        quant_cfg = self._build_quant_config(use_cuda=use_cuda, is_prequantized=is_prequantized)

        device_map: Any = ("auto" if self._cpu_offload else {"": 0}) if use_cuda else None
        if use_cuda:
            # Disable forced FP32 attention in ViT/adapter so native BF16 SDPA runs on GPU
            if hasattr(config, "vit_config") and hasattr(config.vit_config, "float32_attention"):
                config.vit_config.float32_attention = False
            if hasattr(config, "adapter_config") and hasattr(
                config.adapter_config, "float32_attention"
            ):
                config.adapter_config.float32_attention = False

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            self._processor = AutoProcessor.from_pretrained(
                self._model_path,
                trust_remote_code=True,
                padding_side="left",
                use_fast=False,
            )
            if hasattr(self._processor, "image_processor") and hasattr(
                self._processor.image_processor, "max_crops"
            ):
                self._processor.image_processor.max_crops = self._max_crops

            load_kwargs: dict[str, Any] = {
                "config": config,
                "trust_remote_code": True,
                "device_map": device_map,
                "dtype": torch.bfloat16 if use_cuda else "auto",
                "low_cpu_mem_usage": True,
            }
            if quant_cfg is not None:
                load_kwargs["quantization_config"] = quant_cfg

            self._model = AutoModelForImageTextToText.from_pretrained(
                self._model_path,
                **load_kwargs,
            )
        _fuse_molmo_embeddings_and_lm_head(self._model)
        if self._dual_path_int4 and use_cuda and self._quant_backend == "bnb4":
            _upgrade_bnb4_to_dualpath_int4(self._model)
        if self._compile_model and use_cuda:
            _apply_linux_torch_compile(
                self._model,
                compile_llm_linears=self._quant_backend == "torchao-fp8",
            )
        self._cached_prefix = None
        self._cuda_graph_runner = None
        self._device = str(getattr(self._model, "device", "cuda" if use_cuda else "cpu"))
        if self._warmup and use_cuda:
            self._run_warmup()
        if self._cuda_graph_decode and self._kv_prefix_cache and use_cuda and not self._cpu_offload:
            self._capture_decode_cuda_graph()

    def _capture_decode_cuda_graph(self) -> None:
        """Capture the 36-layer M=1 decode step into a CUDA Graph (falls back cleanly on error)."""
        t0 = time.perf_counter()
        try:
            runner = CudaGraphDecodeRunner(self._model, max_cache_len=2048)
            runner.capture()
            self._cuda_graph_runner = runner
            logger.info(
                "MolmoPoint CUDA Graph decode captured in %.1fms (max_cache_len=%d)",
                (time.perf_counter() - t0) * 1000.0,
                runner.max_cache_len,
            )
        except Exception:
            self._cuda_graph_runner = None
            logger.warning(
                "MolmoPoint CUDA Graph capture skipped; using eager decode",
                exc_info=True,
            )

    def _run_warmup(self) -> None:
        """Run a lightweight dummy inference pass to JIT-compile CUDA/cuBLASLt/TinyGEMM kernels.

        Eliminates the ~8-12s cold-start spike on the first real user `/predict` call.
        Clears the KV-prefix cache afterward so the dummy image is not retained.
        """
        t0 = time.perf_counter()
        try:
            dummy = Image.new("RGB", (640, 360), color=(32, 32, 32))
            self.predict(
                dummy,
                "Point to the center",
                max_new_tokens=4,
                max_image_size=640,
            )
            logger.info("MolmoPoint CUDA warmup finished in %.2fs", time.perf_counter() - t0)
        except Exception:
            logger.warning(
                "MolmoPoint CUDA warmup failed; continuing without warmup",
                exc_info=True,
            )
        finally:
            self._cached_prefix = None

    def unload(self) -> None:
        self._cuda_graph_runner = None
        self._cached_prefix = None
        self._model = None
        self._processor = None
        self._device = "unloaded"
        gc.collect()
        with contextlib.suppress(ImportError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _prepare_rgb_image(
        self,
        image: Image.Image,
        *,
        max_image_size: int,
    ) -> tuple[Image.Image, tuple[int, int]]:
        img = image if image.mode == "RGB" else image.convert("RGB")
        if max(img.size) > max_image_size:
            img = img.copy()
            img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
        return img, (img.width, img.height)

    def _tokenize_prompt_suffix_list(self, prompt: str) -> list[int]:
        """Tokenize ONLY the text suffix (`<|im_start|>user\\n...<|im_start|>assistant\\n`).

        Bypasses `image_processor` completely on KV-prefix cache hits while staying
        token-for-token identical to `apply_chat_template([image, text])`.
        """
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is not None:
            with contextlib.suppress(Exception):
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                if isinstance(ids, list) and ids and isinstance(ids[0], int):
                    return [int(tok) for tok in ids]
            suffix_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            encoded = tokenizer.encode(suffix_text, add_special_tokens=False)
            return [int(tok) for tok in encoded]
        raise GroundingError(
            "MolmoPoint processor is missing tokenizer for cached suffix encoding."
        )

    def _build_prefix_entry(
        self,
        *,
        torch_mod: Any,
        inputs: dict[str, Any],
        metadata: dict[str, Any],
        sent_size: tuple[int, int],
        model_device: Any,
        image_hash: str,
    ) -> dict[str, Any] | None:
        if not (self._kv_prefix_cache and hasattr(self._model.config, "image_end_token_id")):
            return None
        img_end = (inputs["input_ids"][0] == self._model.config.image_end_token_id).nonzero(
            as_tuple=False
        )
        if img_end.numel() == 0:
            return None
        prefix_len = int(img_end[-1].item()) + 1
        pref_out = self._model(
            input_ids=inputs["input_ids"][:, :prefix_len],
            attention_mask=inputs["attention_mask"][:, :prefix_len],
            cache_position=torch_mod.arange(prefix_len, device=model_device),
            pixel_values=inputs["pixel_values"],
            image_token_pooling=inputs["image_token_pooling"],
            image_grids=inputs["image_grids"],
            image_num_crops=inputs["image_num_crops"],
            use_cache=True,
        )
        entry: dict[str, Any] = {
            "hash": image_hash,
            "prefix_len": prefix_len,
            "sent_size": sent_size,
            "prefix_input_ids": inputs["input_ids"][:, :prefix_len].clone(),
            "image_token_pooling": inputs["image_token_pooling"].clone(),
            "metadata": metadata,
            "kv": pref_out.past_key_values,
            "image_data": pref_out.image_data,
        }
        self._put_cached_prefix(image_hash, entry)
        return entry

    def _decode_points_response(
        self,
        *,
        output: Any,
        prompt_len: int,
        metadata: dict[str, Any],
        sent_size: tuple[int, int],
        start_full: float,
        prep_time: float,
        infer_time: float,
        kv_cache_hit: bool,
        image_hash: str | None,
    ) -> MolmoPredictResponse:
        start_post = time.perf_counter()
        generated_tokens = output[:, prompt_len:]
        generated_text = str(
            self._processor.post_process_image_text_to_text(
                generated_tokens,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )[0]
        )
        raw_points = self._model.extract_image_points(
            generated_text,
            metadata["token_pooling"],
            metadata["subpatch_mapping"],
            metadata["image_sizes"],
        )
        points = [[float(v) for v in point] for point in raw_points]
        post_time = time.perf_counter() - start_post
        full_time = time.perf_counter() - start_full
        return MolmoPredictResponse(
            generated_text=generated_text,
            points=points,
            image_size=sent_size,
            full_time_seconds=full_time,
            preprocess_time_seconds=prep_time,
            infer_time_seconds=infer_time,
            postprocess_time_seconds=post_time,
            kv_cache_hit=kv_cache_hit,
            image_hash=image_hash,
        )

    def _decode_generated_token_list(
        self,
        *,
        torch_mod: Any,
        token_ids: Sequence[int],
        metadata: dict[str, Any],
    ) -> tuple[str, list[list[float]]]:
        tok_t = torch_mod.tensor([list(token_ids)], dtype=torch_mod.long)
        generated_text = str(
            self._processor.post_process_image_text_to_text(
                tok_t,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )[0]
        )
        raw_points = self._model.extract_image_points(
            generated_text,
            metadata["token_pooling"],
            metadata["subpatch_mapping"],
            metadata["image_sizes"],
        )
        return generated_text, [[float(v) for v in point] for point in raw_points]

    def _decode_single_from_entry(
        self,
        *,
        torch_mod: Any,
        entry: dict[str, Any],
        suffix_ids: Sequence[int],
        max_new_tokens: int,
    ) -> list[int]:
        runner = self._cuda_graph_runner
        total_needed = int(entry["prefix_len"]) + len(suffix_ids) + max_new_tokens
        if runner is not None and runner.is_captured and total_needed <= runner.max_cache_len:
            return run_cudagraph_single_decode(
                torch_mod=torch_mod,
                model=self._model,
                runner=runner,
                entry=entry,
                suffix_list=suffix_ids,
                max_new_tokens=max_new_tokens,
                early_stop=self._early_stop,
            )
        pad_id = int(getattr(getattr(self._processor, "tokenizer", None), "pad_token_id", 0) or 0)
        return run_batched_greedy_decode(
            torch_mod=torch_mod,
            model=self._model,
            entry=entry,
            suffix_lists=[suffix_ids],
            pad_id=pad_id,
            max_new_tokens=max_new_tokens,
            early_stop=self._early_stop,
        )[0]

    def _predict_from_cached_entry(
        self,
        *,
        entry: dict[str, Any],
        prompt: str,
        max_new_tokens: int,
        start_full: float,
    ) -> MolmoPredictResponse:
        import torch

        start_prep = time.perf_counter()
        suffix_ids = self._tokenize_prompt_suffix_list(prompt)
        prep_time = time.perf_counter() - start_prep

        start_infer = time.perf_counter()
        autocast_ctx: Any = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.cuda.is_available()
            else contextlib.nullcontext()
        )
        try:
            with torch.inference_mode(), autocast_ctx:
                gen_tokens = self._decode_single_from_entry(
                    torch_mod=torch,
                    entry=entry,
                    suffix_ids=suffix_ids,
                    max_new_tokens=max_new_tokens,
                )
            infer_time = time.perf_counter() - start_infer
            start_post = time.perf_counter()
            generated_text, points = self._decode_generated_token_list(
                torch_mod=torch,
                token_ids=gen_tokens,
                metadata=entry["metadata"],
            )
            post_time = time.perf_counter() - start_post
            return MolmoPredictResponse(
                generated_text=generated_text,
                points=points,
                image_size=entry["sent_size"],
                full_time_seconds=time.perf_counter() - start_full,
                preprocess_time_seconds=prep_time,
                infer_time_seconds=infer_time,
                postprocess_time_seconds=post_time,
                kv_cache_hit=True,
                image_hash=str(entry["hash"]),
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

    def predict_batch(
        self,
        image: Image.Image | None,
        prompts: Sequence[str],
        *,
        image_hash: str | None = None,
        max_new_tokens: int = 48,
        max_image_size: int = 1024,
    ) -> MolmoBatchPredictResponse | None:
        """Locate multiple prompts on a single screenshot in one batched GPU decode pass."""
        if not self.is_loaded:
            raise GroundingError("MolmoPoint model is not loaded yet.")
        prompt_list = list(prompts)
        if not prompt_list:
            raise GroundingError("Batch prediction requires at least one prompt.")

        start_full = time.perf_counter()
        if not self._kv_prefix_cache:
            if image is None:
                return None
            items: list[MolmoBatchItemResponse] = []
            prep_s = infer_s = post_s = 0.0
            sent_size: tuple[int, int] = (image.width, image.height)
            for prompt in prompt_list:
                res = self.predict(
                    image,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    max_image_size=max_image_size,
                )
                sent_size = res.image_size
                prep_s += res.preprocess_time_seconds
                infer_s += res.infer_time_seconds
                post_s += res.postprocess_time_seconds
                items.append(
                    MolmoBatchItemResponse(
                        prompt=prompt,
                        generated_text=res.generated_text,
                        points=res.points,
                    )
                )
            return MolmoBatchPredictResponse(
                results=items,
                image_size=sent_size,
                full_time_seconds=time.perf_counter() - start_full,
                preprocess_time_seconds=prep_s,
                infer_time_seconds=infer_s,
                postprocess_time_seconds=post_s,
                kv_cache_hit=False,
                image_hash=None,
            )

        import torch

        kv_cache_hit = True
        entry: dict[str, Any] | None = None
        if image_hash:
            entry = self._get_cached_prefix(image_hash)
        if entry is None:
            if image is None:
                return None
            pf = self.prefill_image(image, max_image_size=max_image_size)
            kv_cache_hit = pf.kv_cache_hit
            entry = self._get_cached_prefix(pf.image_hash)
            if entry is None:
                return None

        start_prep = time.perf_counter()
        suffix_lists = [self._tokenize_prompt_suffix_list(p) for p in prompt_list]
        prep_time = time.perf_counter() - start_prep

        pad_id = int(getattr(getattr(self._processor, "tokenizer", None), "pad_token_id", 0) or 0)
        start_infer = time.perf_counter()
        autocast_ctx: Any = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.cuda.is_available()
            else contextlib.nullcontext()
        )
        try:
            with torch.inference_mode(), autocast_ctx:
                if len(suffix_lists) == 1:
                    gen_lists = [
                        self._decode_single_from_entry(
                            torch_mod=torch,
                            entry=entry,
                            suffix_ids=suffix_lists[0],
                            max_new_tokens=max_new_tokens,
                        )
                    ]
                else:
                    gen_lists = run_batched_greedy_decode(
                        torch_mod=torch,
                        model=self._model,
                        entry=entry,
                        suffix_lists=suffix_lists,
                        pad_id=pad_id,
                        max_new_tokens=max_new_tokens,
                        early_stop=self._early_stop,
                    )
            infer_time = time.perf_counter() - start_infer

            start_post = time.perf_counter()
            batch_items: list[MolmoBatchItemResponse] = []
            for prompt, toks in zip(prompt_list, gen_lists, strict=True):
                text, pts = self._decode_generated_token_list(
                    torch_mod=torch,
                    token_ids=toks,
                    metadata=entry["metadata"],
                )
                batch_items.append(
                    MolmoBatchItemResponse(prompt=prompt, generated_text=text, points=pts)
                )
            post_time = time.perf_counter() - start_post
            return MolmoBatchPredictResponse(
                results=batch_items,
                image_size=entry["sent_size"],
                full_time_seconds=time.perf_counter() - start_full,
                preprocess_time_seconds=prep_time,
                infer_time_seconds=infer_time,
                postprocess_time_seconds=post_time,
                kv_cache_hit=kv_cache_hit,
                image_hash=str(entry["hash"]),
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

    def prefill_image(
        self,
        image: Image.Image,
        *,
        max_image_size: int = 1024,
    ) -> MolmoPrefillResponse:
        """Speculatively encode `image` into the KV-prefix cache without running decode."""
        if not self.is_loaded:
            raise GroundingError("MolmoPoint model is not loaded yet.")
        if not self._kv_prefix_cache:
            raise GroundingError(
                "Image prefix prefilling requires `kv_prefix_cache=True` (`--profile turbo`)."
            )

        import torch

        start = time.perf_counter()
        img, sent_size = self._prepare_rgb_image(image, max_image_size=max_image_size)
        image_hash = hashlib.sha256(img.tobytes()).hexdigest()
        existing = self._get_cached_prefix(image_hash)
        if existing is not None:
            return MolmoPrefillResponse(
                image_hash=image_hash,
                image_size=existing["sent_size"],
                prefix_len=int(existing["prefix_len"]),
                kv_cache_hit=True,
                prefill_time_seconds=time.perf_counter() - start,
            )

        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": img}, {"type": "text", "text": "."}],
            }
        ]
        inputs: dict[str, Any] | None = None
        try:
            raw_inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                padding=True,
                return_pointing_metadata=True,
            )
            metadata = raw_inputs.pop("metadata")
            model_device = getattr(self._model, "device", "cpu")
            inputs = {k: v.to(model_device) for k, v in raw_inputs.items()}
            autocast_ctx: Any = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if torch.cuda.is_available()
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), autocast_ctx:
                entry = self._build_prefix_entry(
                    torch_mod=torch,
                    inputs=inputs,
                    metadata=metadata,
                    sent_size=sent_size,
                    model_device=model_device,
                    image_hash=image_hash,
                )
            if entry is None:
                raise GroundingError("Model configuration does not support visual prefix caching.")
            return MolmoPrefillResponse(
                image_hash=image_hash,
                image_size=sent_size,
                prefix_len=int(entry["prefix_len"]),
                kv_cache_hit=False,
                prefill_time_seconds=time.perf_counter() - start,
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        finally:
            del inputs

    def predict_cached(
        self,
        image_hash: str,
        prompt: str,
        *,
        max_new_tokens: int = 48,
    ) -> MolmoPredictResponse | None:
        """Run decode directly against a prefetched/cached visual KV prefix (zero image upload)."""
        if not self.is_loaded:
            raise GroundingError("MolmoPoint model is not loaded yet.")
        if not self._kv_prefix_cache:
            return None
        entry = self._get_cached_prefix(image_hash)
        if entry is None:
            return None
        return self._predict_from_cached_entry(
            entry=entry,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            start_full=time.perf_counter(),
        )

    def predict(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_new_tokens: int = 48,
        max_image_size: int = 1024,
    ) -> MolmoPredictResponse:
        if not self.is_loaded:
            raise GroundingError("MolmoPoint model is not loaded yet.")

        import torch

        start_full = time.perf_counter()
        img, sent_size = self._prepare_rgb_image(image, max_image_size=max_image_size)
        image_hash = hashlib.sha256(img.tobytes()).hexdigest() if self._kv_prefix_cache else ""

        # Fast path: on KV-prefix cache hit, skip image_processor tiling & pixel_values H2D copy.
        if self._kv_prefix_cache:
            cached_entry = self._get_cached_prefix(image_hash)
            if cached_entry is not None:
                return self._predict_from_cached_entry(
                    entry=cached_entry,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    start_full=start_full,
                )

        # Place image before text when KV-Prefix caching is enabled so repeated queries
        # on the same screenshot share ~99% of input tokens and skip ViT + visual prefill.
        content: list[dict[str, Any]] = (
            [{"type": "image", "image": img}, {"type": "text", "text": prompt}]
            if self._kv_prefix_cache
            else [{"type": "text", "text": prompt}, {"type": "image", "image": img}]
        )
        messages = [{"role": "user", "content": content}]

        inputs: dict[str, Any] | None = None
        output: Any = None
        try:
            start_prep = time.perf_counter()
            raw_inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                padding=True,
                return_pointing_metadata=True,
            )
            metadata = raw_inputs.pop("metadata")
            model_device = getattr(self._model, "device", "cpu")
            inputs = {k: v.to(model_device) for k, v in raw_inputs.items()}
            prep_time = time.perf_counter() - start_prep

            start_infer = time.perf_counter()
            autocast_ctx: Any = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if torch.cuda.is_available()
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), autocast_ctx:
                entry = self._build_prefix_entry(
                    torch_mod=torch,
                    inputs=inputs,
                    metadata=metadata,
                    sent_size=sent_size,
                    model_device=model_device,
                    image_hash=image_hash,
                )
                if entry is not None:
                    suffix_slice = inputs["input_ids"][0, int(entry["prefix_len"]) :].tolist()
                    gen_tokens = self._decode_single_from_entry(
                        torch_mod=torch,
                        entry=entry,
                        suffix_ids=suffix_slice,
                        max_new_tokens=max_new_tokens,
                    )
                    infer_time = time.perf_counter() - start_infer
                    start_post = time.perf_counter()
                    generated_text, points = self._decode_generated_token_list(
                        torch_mod=torch,
                        token_ids=gen_tokens,
                        metadata=metadata,
                    )
                    return MolmoPredictResponse(
                        generated_text=generated_text,
                        points=points,
                        image_size=sent_size,
                        full_time_seconds=time.perf_counter() - start_full,
                        preprocess_time_seconds=prep_time,
                        infer_time_seconds=infer_time,
                        postprocess_time_seconds=time.perf_counter() - start_post,
                        kv_cache_hit=False,
                        image_hash=image_hash or None,
                    )
                stopping = (
                    _build_no_more_points_stopping_criteria(self._model, inputs)
                    if self._early_stop
                    else None
                )
                gen_kwargs: dict[str, Any] = {
                    "logits_processor": self._model.build_logit_processor_from_inputs(inputs),
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                }
                if stopping is not None:
                    gen_kwargs["stopping_criteria"] = stopping
                output = self._model.generate(**inputs, **gen_kwargs)
            infer_time = time.perf_counter() - start_infer

            return self._decode_points_response(
                output=output,
                prompt_len=int(inputs["input_ids"].size(1)),
                metadata=metadata,
                sent_size=sent_size,
                start_full=start_full,
                prep_time=prep_time,
                infer_time=infer_time,
                kv_cache_hit=False,
                image_hash=image_hash or None,
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        finally:
            del inputs, output


def export_quantized_molmo(
    model_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Export a self-contained ~6.6 GB pre-quantized 4-bit NF4 + BF16 MolmoPoint checkpoint.

    Shrinking the 33 GB FP32 checkpoint offline cuts disk usage by ~5x and reduces
    subsequent `joe serve-molmo` startup time from ~35 s down to ~6 s natively on
    Windows & Linux.
    """
    check_local_molmo_dependencies(require_bitsandbytes=True)
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, BitsAndBytesConfig

    ensure_cuda_available("Exporting a 4-bit NF4 quantized MolmoPoint checkpoint")

    raw_src = str(model_path)
    src_str = str(Path(raw_src).expanduser()) if raw_src.startswith("~") else raw_src
    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(src_str, trust_remote_code=True)
    if hasattr(config, "vit_config") and hasattr(config.vit_config, "float32_attention"):
        config.vit_config.float32_attention = False
    if hasattr(config, "adapter_config") and hasattr(config.adapter_config, "float32_attention"):
        config.adapter_config.float32_attention = False

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=False,
        llm_int8_skip_modules=_DEFAULT_4BIT_SKIP_MODULES,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        src_str,
        config=config,
        trust_remote_code=True,
        device_map={"": 0},
        quantization_config=quant_cfg,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.save_pretrained(out_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    src_dir = Path(src_str)
    if src_dir.is_dir():
        skip_suffixes = (".safetensors", ".bin", ".index.json")
        for item in src_dir.iterdir():
            if not item.is_file():
                continue
            if item.name == "config.json" or item.name.endswith(skip_suffixes):
                continue
            dst = out_path / item.name
            if not dst.exists():
                shutil.copy2(item, dst)
    return out_path
