"""Pure-PyTorch Native CUDA TinyGEMM INT4 (`aten._weight_int4pack_mm`) for MolmoPoint-GUI-8B.

Zero external quantization libraries required (no bitsandbytes, no torchao, no mslk)!
Works natively on BOTH Windows and Linux in eager mode, and stacks with `torch.compile` on Linux.
Streams shards one-by-one from the original FP32 checkpoint so CPU RAM stays < 4 GB.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import safe_open
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)

DATA_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/data")
OUT_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/results")
ORIG_DIR = Path("/home/rqliu/models/MolmoPoint-GUI-8B")


class NoMorePointsStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_token_id: int) -> None:
        self._stop_token_id = stop_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
        return input_ids[:, -1] == self._stop_token_id


class FusedMolmo2Embedding(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.weight)


class FusedExtendedLmHead(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, hidden_states: torch.Tensor, slice_indices: Any = None) -> torch.Tensor:
        if slice_indices is not None:
            hidden_states = hidden_states[:, slice_indices, :]
        return F.linear(hidden_states, self.weight)


class NativeInt4Linear(nn.Module):
    """Drop-in Linear using PyTorch's built-in CUDA TinyGEMM `aten._weight_int4pack_mm`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 128,
        inner_k_tiles: int = 8,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.inner_k_tiles = inner_k_tiles
        self.register_buffer("w_packed", None, persistent=True)
        self.register_buffer("scales_and_zeros", None, persistent=True)
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), requires_grad=False)
            if has_bias
            else None
        )

    @classmethod
    def from_bf16_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        group_size: int = 128,
        inner_k_tiles: int = 8,
    ) -> NativeInt4Linear:
        # weight: [out_features, in_features] on cuda in bfloat16/float32
        out_f, in_f = weight.shape
        mod = cls(
            in_f,
            out_f,
            group_size=group_size,
            inner_k_tiles=inner_k_tiles,
            has_bias=bias is not None,
        )
        w = weight.to(device="cuda:0", dtype=torch.float32)
        n_groups = in_f // group_size
        w_g = w.view(out_f, n_groups, group_size)
        w_min = w_g.amin(dim=-1)  # [out_f, n_groups]
        w_max = w_g.amax(dim=-1)
        scale = (w_max - w_min).clamp(min=1e-7) / 15.0
        # TinyGEMM convention: dequant(q) = (q - 8) * scale + mid_point, where mid_point = w_min + 8 * scale
        zero = w_min + 8.0 * scale
        q = torch.clamp(torch.round((w_g - zero.unsqueeze(-1)) / scale.unsqueeze(-1)) + 8.0, 0, 15)
        q_u8 = q.view(out_f, in_f).to(torch.uint8).contiguous()
        # PyTorch 2.11 `_convert_weight_to_int4pack` takes uint8 [N, K // 2] with two 4-bit values per byte
        q_packed_u8 = ((q_u8[:, 0::2] << 4) | q_u8[:, 1::2]).contiguous()
        w_packed = torch.ops.aten._convert_weight_to_int4pack(q_packed_u8, inner_k_tiles)
        # scales_and_zeros: [n_groups, out_f, 2] in bfloat16
        sz = torch.stack([scale.t(), zero.t()], dim=-1).to(torch.bfloat16).contiguous()
        mod.w_packed = w_packed
        mod.scales_and_zeros = sz
        if bias is not None:
            mod.bias = nn.Parameter(bias.to(device="cuda:0", dtype=torch.bfloat16), requires_grad=False)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).to(torch.bfloat16)
        out = torch.ops.aten._weight_int4pack_mm(
            x_2d, self.w_packed, self.group_size, self.scales_and_zeros
        )
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)


def sanity_check_int4() -> None:
    torch.manual_seed(0)
    w = torch.randn(4096, 4096, device="cuda:0", dtype=torch.bfloat16) * 0.02
    x = torch.randn(1, 4096, device="cuda:0", dtype=torch.bfloat16)
    ref = F.linear(x, w)
    lin4 = NativeInt4Linear.from_bf16_weight(w, group_size=128, inner_k_tiles=8)
    out = lin4(x)
    cos = F.cosine_similarity(ref.float(), out.float()).item()
    rel_err = (ref.float() - out.float()).norm().item() / ref.float().norm().item()
    # Quick GEMV speed check (1000 iters)
    for _ in range(20):
        _ = lin4(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        _ = lin4(x)
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / 200 * 1e6
    print(f"TinyGEMM sanity: cos={cos:.5f}, rel_err={rel_err:.4f}, 4096x4096 GEMV={us:.1f} us", flush=True)
    assert cos > 0.99, f"TinyGEMM quantization sanity failed: cos={cos}"


def load_molmo_native_int4(*, compile_llm: bool = False, max_crops: int = 6) -> tuple[Any, Any, float]:
    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(ORIG_DIR, trust_remote_code=True)
    cfg.vit_config.float32_attention = False
    cfg.adapter_config.float32_attention = False
    proc = AutoProcessor.from_pretrained(ORIG_DIR, trust_remote_code=True, padding_side="left")
    proc.image_processor.max_crops = max_crops

    # Instantiate empty model on meta device (0 RAM, 0 VRAM!)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)

    # Identify all LLM block Linear layer names to quantize to NativeInt4Linear
    int4_targets: set[str] = set()
    for name, mod in model.named_modules():
        if name.startswith("model.transformer.blocks.") and isinstance(mod, nn.Linear):
            if mod.in_features % 128 == 0 and mod.out_features % 8 == 0:
                int4_targets.add(name)

    print(f"Quantizing {len(int4_targets)} LLM Linear layers to NativeInt4Linear (TinyGEMM)...", flush=True)

    # Stream safetensors shards one-by-one from disk directly to CUDA!
    index_path = ORIG_DIR / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, sf in weight_map.items():
        shard_to_keys.setdefault(sf, []).append(k)

    # First materialize non-quantized buffers/params on CUDA as we stream shards
    pending_biases: dict[str, torch.Tensor] = {}
    quantized_weights: dict[str, torch.Tensor] = {}

    def _set_module(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
        parts = dotted.split(".")
        parent = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)

    def _set_param_or_buf(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
        parts = dotted.split(".")
        parent = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        if attr in parent._parameters:
            parent._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
        else:
            parent._buffers[attr] = tensor

    for shard_name, keys in sorted(shard_to_keys.items()):
        with safe_open(ORIG_DIR / shard_name, framework="pt", device="cpu") as f:
            for key in keys:
                mod_name = key.rsplit(".", 1)[0]
                param_kind = key.rsplit(".", 1)[-1]
                if mod_name in int4_targets:
                    t_cpu = f.get_tensor(key)
                    if param_kind == "weight":
                        bias = pending_biases.pop(mod_name, None)
                        mod4 = NativeInt4Linear.from_bf16_weight(t_cpu, bias=bias, group_size=128, inner_k_tiles=8)
                        _set_module(model, mod_name, mod4)
                        quantized_weights[mod_name] = True  # type: ignore[assignment]
                    elif param_kind == "bias":
                        if mod_name in quantized_weights:
                            # Attach bias directly
                            parts = mod_name.split(".")
                            m = model
                            for p in parts:
                                m = getattr(m, p)
                            m.bias = nn.Parameter(t_cpu.to(device="cuda:0", dtype=torch.bfloat16), requires_grad=False)
                        else:
                            pending_biases[mod_name] = t_cpu
                    del t_cpu
                else:
                    t_gpu = f.get_tensor(key).to(device="cuda:0", dtype=torch.bfloat16)
                    _set_param_or_buf(model, key, t_gpu)

    # Re-materialize any remaining meta buffers (e.g. RoPE inv_freq) on cuda:0
    for name, buf in list(model.named_buffers()):
        if buf is not None and buf.device.type == "meta":
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            if hasattr(parent, "rope_init_fn"):
                inv_freq, _ = parent.rope_init_fn(parent.config, device="cuda:0")
                parent._buffers[parts[-1]] = inv_freq
            else:
                parent._buffers[parts[-1]] = torch.zeros_like(buf, device="cuda:0")

    # Fuse split embeddings & lm_head
    wte = model.model.transformer.wte
    if hasattr(wte, "embedding") and hasattr(wte, "new_embedding"):
        fused_wte = torch.cat([wte.embedding.data, wte.new_embedding.data], dim=0).contiguous()
        model.model.transformer.wte = FusedMolmo2Embedding(fused_wte)
        del wte
    lm_head = model.lm_head
    if hasattr(lm_head, "output_embeddings") and hasattr(lm_head, "new_output_embeddings"):
        fused_lm = torch.cat(
            [lm_head.output_embeddings.data, lm_head.new_output_embeddings.data], dim=0
        ).contiguous()
        model.lm_head = FusedExtendedLmHead(fused_lm)
        del lm_head

    model.eval()
    gc.collect()
    torch.cuda.empty_cache()

    if compile_llm:
        torch._dynamo.config.cache_size_limit = 64
        model.model.vit = torch.compile(model.model.vit, mode="default", dynamic=True)
        for blk in model.model.transformer.blocks:
            blk.mlp = torch.compile(blk.mlp, mode="default", dynamic=True)
            blk.self_attn.att_proj = torch.compile(blk.self_attn.att_proj, mode="default", dynamic=True)
            blk.self_attn.attn_out = torch.compile(blk.self_attn.attn_out, mode="default", dynamic=True)

    return model, proc, time.perf_counter() - t0


def main() -> None:
    compile_llm = "--compile" in sys.argv
    tag = "native_int4_compile" if compile_llm else "native_int4_eager"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sanity_check_int4()

    torch.cuda.reset_peak_memory_stats()
    model, proc, load_s = load_molmo_native_int4(compile_llm=compile_llm, max_crops=6)
    torch.cuda.reset_peak_memory_stats()
    vram_loaded = torch.cuda.memory_allocated() / (1024**3)
    print(f"[{tag}] Loaded in {load_s:.2f}s | VRAM loaded: {vram_loaded:.2f} GB", flush=True)

    def predict_one(img_rgb: Image.Image, prompt_text: str) -> tuple[list[list[float]], tuple[int, int], float, float, int]:
        t_full = time.perf_counter()
        img = img_rgb
        if max(img.size) > 1024:
            img = img.copy()
            img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        sent_size = (img.width, img.height)

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}, {"type": "image", "image": img}]}]
        raw_inputs = proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
            return_pointing_metadata=True,
        )
        metadata = raw_inputs.pop("metadata")
        inputs = {k: v.to("cuda:0") for k, v in raw_inputs.items()}

        t_inf = time.perf_counter()
        lp = model.build_logit_processor_from_inputs(inputs)
        bounds = model.model.build_token_bounds(inputs["image_token_pooling"])
        stopping = StoppingCriteriaList([NoMorePointsStoppingCriteria(bounds.no_more_points_token_id)])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(
                **inputs,
                logits_processor=lp,
                stopping_criteria=stopping,
                max_new_tokens=48,
                do_sample=False,
            )
        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t_inf) * 1000.0

        gen_tokens = output[:, inputs["input_ids"].size(1) :]
        n_gen = int(gen_tokens.size(1))
        gen_text = str(
            proc.post_process_image_text_to_text(
                gen_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )[0]
        )
        raw_pts = model.extract_image_points(
            gen_text, metadata["token_pooling"], metadata["subpatch_mapping"], metadata["image_sizes"]
        )
        pts = [[float(v) for v in p] for p in raw_pts]
        full_ms = (time.perf_counter() - t_full) * 1000.0
        del inputs, output, gen_tokens
        return pts, sent_size, infer_ms, full_ms, n_gen

    warm_img = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    t_warm = time.perf_counter()
    for p in ("Point to the green Save Changes button", "Point to the red Clear Cache button")[: (2 if compile_llm else 1)]:
        _ = predict_one(warm_img, p)
    warmup_s = time.perf_counter() - t_warm
    print(f"[{tag}] Warmup done in {warmup_s:.2f}s", flush=True)

    all_infer, all_full, all_dists, all_gen = [], [], [], []
    all_hits, all_total = 0, 0
    suites_res: dict[str, Any] = {}
    for suite in ("standard_ui", "dense_ide"):
        gt = json.loads((DATA_DIR / f"{suite}_gt.json").read_text(encoding="utf-8"))
        orig_w, orig_h = gt["width"], gt["height"]
        orig_img = Image.open(DATA_DIR / f"{suite}.png").convert("RGB")
        hits = 0
        for item in gt["targets"]:
            box = item["box"]
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            pts, sent_size, infer_ms, full_ms, n_gen = predict_one(orig_img, f"Point to {item['prompt']}")
            all_infer.append(infer_ms)
            all_full.append(full_ms)
            all_gen.append(n_gen)
            all_total += 1
            hit = False
            dist_px = None
            if pts and len(pts[0]) >= 4 and not (math.isnan(pts[0][2]) or math.isnan(pts[0][3])):
                px = pts[0][2] / sent_size[0] * orig_w
                py = pts[0][3] / sent_size[1] * orig_h
                hit = (box[0] <= px <= box[2]) and (box[1] <= py <= box[3])
                dist_px = round(math.hypot(px - cx, py - cy), 1)
                all_dists.append(dist_px)
            if hit:
                hits += 1
                all_hits += 1
            else:
                print(f"    MISS [{suite}/{item['name']}] dist={dist_px}px n_gen={n_gen}", flush=True)
        suites_res[suite] = f"{hits}/{len(gt['targets'])}"

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "tag": tag,
        "load_s": round(load_s, 2),
        "warmup_s": round(warmup_s, 2),
        "vram_loaded_gb": round(vram_loaded, 2),
        "vram_peak_gb": round(vram_peak, 2),
        "hits": f"{all_hits}/{all_total}",
        "hit_pct": round(100.0 * all_hits / all_total, 1),
        "mean_dist_px": round(sum(all_dists) / len(all_dists), 1) if all_dists else None,
        "mean_infer_ms": round(sum(all_infer) / len(all_infer), 1),
        "mean_full_ms": round(sum(all_full) / len(all_full), 1),
        "mean_gen_tok": round(sum(all_gen) / len(all_gen), 1),
        "suites": suites_res,
    }
    print(f"SUMMARY {json.dumps(res)}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
