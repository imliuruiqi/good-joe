import os
"""Linux-only advanced MolmoPoint-GUI-8B benchmarks on RTX 5080 (Blackwell SM120 + Triton).

Tests:
1. `fast_lp_bnb4`: Pre-quantized 6.6GB bnb4 + Fused Emb/LM + EarlyStop + FastMolmoPointLogitProcessor
2. `int4_compile`: TorchAoConfig(Int4WeightOnlyConfig(128)) + Fused Emb/LM + EarlyStop + FastLP + torch.compile
3. `fp8_wo_compile`: TorchAoConfig(Float8WeightOnlyConfig()) + Fused Emb/LM + EarlyStop + FastLP + torch.compile
4. `fp8_dyn_compile`: TorchAoConfig(Float8DynamicActivationFloat8WeightConfig()) + Fused + EarlyStop + FastLP + torch.compile
5. `bnb4_compile`: Pre-quantized bnb4 + Fused + EarlyStop + FastLP + torch.compile on ViT & blocks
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
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    LogitsProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
    TorchAoConfig,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "results"
ORIG_DIR = Path(os.environ.get("IRIS_MOLMO_MODEL_PATH", "/path/to/MolmoPoint-GUI-8B"))
BNB4_DIR = Path(os.environ.get("IRIS_MOLMO_BNB4_PATH", "/path/to/MolmoPoint-GUI-8B-bnb4"))
SKIP_MODULES = ["vit", "connector", "build_vit_embedding", "point_predictor", "lm_head"]


class NoMorePointsStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_token_id: int) -> None:
        self._stop_token_id = stop_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
        return input_ids[:, -1] == self._stop_token_id


class FastMolmoPointLogitProcessor(LogitsProcessor):
    """O(1)-state, single-sync drop-in replacement for MolmoPointLogitProcessor (batch_size=1).

    Replaces the 6+ full-sequence GPU boolean scans & implicit CUDA syncs per decode token
    with a single scalar `.item()` check and O(1) Python state tracking.
    """

    def __init__(
        self,
        bounds: Any,
        *,
        prevent_repeats: bool,
        force_patch_sorted: bool,
        force_subpatch_sorted: bool,
        prompt_len: int,
    ) -> None:
        self.b = bounds
        self.prevent_repeats = prevent_repeats
        self.force_patch_sorted = force_patch_sorted
        self.force_subpatch_sorted = force_subpatch_sorted
        self.prompt_len = prompt_len
        self._no_more_points = False
        self._last_complete_patch: int | None = None
        self._last_complete_subpatch: int | None = None
        self._pending_patch: int | None = None
        self._pending_subpatch: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        b = self.b
        seq_len = int(input_ids.shape[1])
        # Only inspect the newly generated token (prompt tokens cannot be point tokens)
        if seq_len > self.prompt_len:
            tok = int(input_ids[0, -1].item())
        else:
            tok = -1

        if tok == b.no_more_points_token_id:
            self._no_more_points = True
        elif b.patch_start <= tok < b.patch_end:
            self._pending_patch = tok
            self._pending_subpatch = None
        elif b.subpatch_start <= tok < b.subpatch_end:
            self._pending_subpatch = tok
            if not b.n_locations:
                self._last_complete_patch = self._pending_patch
                self._last_complete_subpatch = tok
        elif b.n_locations and b.location_start <= tok < b.location_end:
            self._last_complete_patch = self._pending_patch
            self._last_complete_subpatch = self._pending_subpatch

        neg_inf = -float("inf")
        if self._no_more_points:
            scores[0, b.patch_start : b.location_end] = neg_inf
        elif tok < b.patch_start or tok >= b.subpatch_end:
            scores[0, b.subpatch_start : b.location_end] = neg_inf
            if self.force_patch_sorted and self._last_complete_patch is not None:
                scores[0, b.patch_start : self._last_complete_patch] = neg_inf
            if (
                self.prevent_repeats
                and self.force_subpatch_sorted
                and self._last_complete_subpatch is not None
                and self._last_complete_subpatch == (b.subpatch_end - 1)
                and self._last_complete_patch is not None
            ):
                scores[0, self._last_complete_patch] = neg_inf
        elif b.patch_start <= tok < b.patch_end:
            scores[0, : b.subpatch_start] = neg_inf
            scores[0, b.subpatch_end :] = neg_inf
            if self.force_subpatch_sorted and self._last_complete_patch == tok:
                assert self._last_complete_subpatch is not None
                end_mask = (
                    self._last_complete_subpatch + 1
                    if self.prevent_repeats
                    else self._last_complete_subpatch
                )
                scores[0, b.subpatch_start : end_mask] = neg_inf
        elif b.n_locations and b.subpatch_start <= tok < b.subpatch_end:
            scores[0, : b.location_start] = neg_inf
            scores[0, b.location_end :] = neg_inf
        return scores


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


def fuse_embeddings_and_lm_head(model: Any) -> None:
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
    gc.collect()
    torch.cuda.empty_cache()


def run_mode(mode: str) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    if mode in ("fast_lp_bnb4", "bnb4_compile"):
        src = BNB4_DIR
        proc = AutoProcessor.from_pretrained(src, trust_remote_code=True, padding_side="left")
        proc.image_processor.max_crops = 6
        model = AutoModelForImageTextToText.from_pretrained(
            src,
            trust_remote_code=True,
            device_map={"": 0},
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            Float8WeightOnlyConfig,
            Int4WeightOnlyConfig,
        )

        cfg = AutoConfig.from_pretrained(ORIG_DIR, trust_remote_code=True)
        cfg.vit_config.float32_attention = False
        cfg.adapter_config.float32_attention = False
        proc = AutoProcessor.from_pretrained(ORIG_DIR, trust_remote_code=True, padding_side="left")
        proc.image_processor.max_crops = 6

        qmap = {
            "int4_compile": Int4WeightOnlyConfig(group_size=128, version=1),
            "fp8_wo_compile": Float8WeightOnlyConfig(),
            "fp8_dyn_compile": Float8DynamicActivationFloat8WeightConfig(),
        }
        ao_cfg = TorchAoConfig(quant_type=qmap[mode], modules_to_not_convert=SKIP_MODULES)
        model = AutoModelForImageTextToText.from_pretrained(
            ORIG_DIR,
            config=cfg,
            trust_remote_code=True,
            device_map={"": 0},
            quantization_config=ao_cfg,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

    fuse_embeddings_and_lm_head(model)

    compiled = mode.endswith("_compile")
    if compiled:
        torch._dynamo.config.cache_size_limit = 64
        # Compile pure tensor modules (no DynamicCache inside!) so all 36 layers fuse cleanly
        # with zero recompile_limit fallbacks.
        model.model.vit = torch.compile(model.model.vit, mode="default", dynamic=True)
        for blk in model.model.transformer.blocks:
            blk.mlp = torch.compile(blk.mlp, mode="default", dynamic=True)
            blk.self_attn.att_proj = torch.compile(
                blk.self_attn.att_proj, mode="default", dynamic=True
            )
            blk.self_attn.attn_out = torch.compile(
                blk.self_attn.attn_out, mode="default", dynamic=True
            )

    load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    vram_loaded = torch.cuda.memory_allocated() / (1024**3)
    print(f"[{mode}] Loaded in {load_s:.2f}s | VRAM loaded: {vram_loaded:.2f} GB", flush=True)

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
        bounds = model.model.build_token_bounds(inputs["image_token_pooling"])
        lp = [
            FastMolmoPointLogitProcessor(
                bounds,
                prevent_repeats=model.config.mask_repeats in ["all", "inference"],
                force_patch_sorted=model.config.mask_patches in ["always", "inference"],
                force_subpatch_sorted=model.config.mask_subpatches in ["always", "inference"],
                prompt_len=int(inputs["input_ids"].shape[1]),
            )
        ]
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

    # Warmup (3 runs for torch.compile to finish tracing & autotuning all dynamic shapes)
    warm_img = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    t_warm = time.perf_counter()
    for w_prompt in (
        "Point to the green Save Changes button",
        "Point to the red Clear Cache button",
        "Point to the red X close button in the top right corner",
    )[: (3 if compiled else 1)]:
        _ = predict_one(warm_img, w_prompt)
    warmup_s = time.perf_counter() - t_warm
    print(f"[{mode}] Warmup done in {warmup_s:.2f}s", flush=True)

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
        "tag": mode,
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
    (OUT_DIR / f"linux_{mode}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_mode(sys.argv[1])
