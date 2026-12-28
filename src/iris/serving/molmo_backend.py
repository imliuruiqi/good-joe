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
from pathlib import Path
from typing import Any

from PIL import Image

from iris.core.errors import GroundingError
from iris.serving.molmo_kernels import (
    _apply_linux_torch_compile,
    _build_no_more_points_stopping_criteria,
    _fuse_molmo_embeddings_and_lm_head,
    _upgrade_bnb4_to_dualpath_int4,
    check_local_molmo_dependencies,
)
from iris.serving.molmo_schemas import (
    _DEFAULT_4BIT_SKIP_MODULES,
    MolmoPredictResponse,
    QuantBackend,
)

logger = logging.getLogger("iris.serving.molmo")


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
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "unloaded"
        self._cached_prefix: dict[str, Any] | None = None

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
        if is_prequantized or self._quant_backend == "none":
            return None
        import torch
        from transformers import BitsAndBytesConfig

        if self._quant_backend == "bnb4":
            if not use_cuda:
                raise GroundingError(
                    "4-bit NF4 quantization requires CUDA, but torch.cuda.is_available() is False. "
                    "Ensure PyTorch CUDA wheels are installed (`uv sync --extra molmo-local`) or "
                    "pass `--no-4bit`."
                )
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=self._cpu_offload,
                llm_int8_skip_modules=_DEFAULT_4BIT_SKIP_MODULES,
            )
        if not use_cuda:
            raise GroundingError("`torchao-fp8` quantization requires CUDA.")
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
        self._device = str(getattr(self._model, "device", "cuda" if use_cuda else "cpu"))
        if self._warmup and use_cuda:
            self._run_warmup()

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
        self._cached_prefix = None
        self._model = None
        self._processor = None
        self._device = "unloaded"
        gc.collect()
        with contextlib.suppress(ImportError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _generate_with_kv_prefix(
        self,
        *,
        torch_mod: Any,
        inputs: dict[str, Any],
        model_device: Any,
        image_hash: str,
        gen_kwargs: dict[str, Any],
    ) -> tuple[Any, bool]:
        if not (self._kv_prefix_cache and hasattr(self._model.config, "image_end_token_id")):
            return self._model.generate(**inputs, **gen_kwargs), False

        img_end = (inputs["input_ids"][0] == self._model.config.image_end_token_id).nonzero(
            as_tuple=False
        )
        if img_end.numel() == 0:
            return self._model.generate(**inputs, **gen_kwargs), False

        prefix_len = int(img_end[-1].item()) + 1
        kv_cache_hit = False
        if (
            self._cached_prefix is None
            or self._cached_prefix["hash"] != image_hash
            or self._cached_prefix["prefix_len"] != prefix_len
        ):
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
            self._cached_prefix = {
                "hash": image_hash,
                "prefix_len": prefix_len,
                "kv": pref_out.past_key_values,
                "image_data": pref_out.image_data,
            }
        else:
            kv_cache_hit = True

        kv_cache = self._cached_prefix["kv"]
        full_len = int(inputs["input_ids"].shape[1])
        if full_len - prefix_len > 1:
            self._model.model(
                input_ids=inputs["input_ids"][:, prefix_len : full_len - 1],
                attention_mask=inputs["attention_mask"][:, : full_len - 1],
                past_key_values=kv_cache,
                cache_position=torch_mod.arange(prefix_len, full_len - 1, device=model_device),
                use_cache=True,
            )
        output = self._model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            past_key_values=kv_cache,
            image_data=self._cached_prefix["image_data"],
            **gen_kwargs,
        )
        kv_cache.crop(prefix_len)
        return output, kv_cache_hit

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
        img = image if image.mode == "RGB" else image.convert("RGB")
        if max(img.size) > max_image_size:
            img = img.copy()
            img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
        sent_size = (img.width, img.height)

        # Place image before text when KV-Prefix caching is enabled so repeated queries
        # on the same screenshot share ~99% of input tokens and skip ViT + visual prefill.
        content: list[dict[str, Any]] = (
            [{"type": "image", "image": img}, {"type": "text", "text": prompt}]
            if self._kv_prefix_cache
            else [{"type": "text", "text": prompt}, {"type": "image", "image": img}]
        )
        messages = [{"role": "user", "content": content}]
        image_hash = hashlib.sha256(img.tobytes()).hexdigest() if self._kv_prefix_cache else ""

        inputs: dict[str, Any] | None = None
        output: Any = None
        generated_tokens: Any = None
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

            with torch.inference_mode(), autocast_ctx:
                output, kv_cache_hit = self._generate_with_kv_prefix(
                    torch_mod=torch,
                    inputs=inputs,
                    model_device=model_device,
                    image_hash=image_hash,
                    gen_kwargs=gen_kwargs,
                )
            infer_time = time.perf_counter() - start_infer

            start_post = time.perf_counter()
            generated_tokens = output[:, inputs["input_ids"].size(1) :]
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
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        finally:
            del inputs, output, generated_tokens


def export_quantized_molmo(
    model_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Export a self-contained ~6.6 GB pre-quantized 4-bit NF4 + BF16 MolmoPoint checkpoint.

    Shrinking the 33 GB FP32 checkpoint offline cuts disk usage by ~5x and reduces
    subsequent `iris serve-molmo` startup time from ~35 s down to ~6 s natively on
    Windows & Linux.
    """
    check_local_molmo_dependencies(require_bitsandbytes=True)
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise GroundingError(
            "Exporting a 4-bit NF4 quantized MolmoPoint checkpoint requires CUDA."
        )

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
