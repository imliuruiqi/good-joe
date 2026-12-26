import os
"""Benchmark pre-quantized 6.6GB MolmoPoint-GUI-8B + Fused Embedding/LM-Head + Early Stopping.

Eliminates two hidden 1.25 GB/token GPU memcpy bugs in MolmoPoint's modeling code:
1. `Molmo2Embedding.forward`: `torch.cat([self.embedding, self.new_embedding], dim=0)` every token!
2. `ExtendedLmHead.__call__`: `torch.concatenate([self.output_embeddings, self.new_output_embeddings], dim=0)` every token!
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "results"
ORIG_DIR = Path(os.environ.get("IRIS_MOLMO_MODEL_PATH", "/path/to/MolmoPoint-GUI-8B"))
SAVE_DIR = Path(os.environ.get("IRIS_MOLMO_BNB4_PATH", "/path/to/MolmoPoint-GUI-8B-bnb4"))


class NoMorePointsStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_token_id: int) -> None:
        self._stop_token_id = stop_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
        return input_ids[:, -1] == self._stop_token_id


class FusedMolmo2Embedding(nn.Module):
    """Drop-in replacement for Molmo2Embedding with pre-concatenated weights (saves 1.25GB copy/step)."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.weight)


class FusedExtendedLmHead(nn.Module):
    """Drop-in replacement for ExtendedLmHead with pre-concatenated weights (saves 1.25GB copy/step)."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, hidden_states: torch.Tensor, slice_indices: Any = None) -> torch.Tensor:
        if slice_indices is not None:
            hidden_states = hidden_states[:, slice_indices, :]
        return F.linear(hidden_states, self.weight)


def fuse_embeddings_and_lm_head(model: Any) -> None:
    """Pre-concatenate split embedding & lm_head weights once at load time."""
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


def ensure_processor_files() -> None:
    # Copy tokenizer / processor / custom remote code files if missing in SAVE_DIR
    skip_suffixes = (".safetensors", ".bin", ".index.json")
    for src in ORIG_DIR.iterdir():
        if not src.is_file():
            continue
        if src.name == "config.json" or src.name.endswith(skip_suffixes):
            continue
        dst = SAVE_DIR / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def main() -> None:
    ensure_processor_files()
    disk_gb = sum(f.stat().st_size for f in SAVE_DIR.rglob("*") if f.is_file()) / (1024**3)
    print(f"Pre-quantized checkpoint dir: {SAVE_DIR} ({disk_gb:.2f} GB on disk)", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(SAVE_DIR, trust_remote_code=True, padding_side="left")
    processor.image_processor.max_crops = 6
    model = AutoModelForImageTextToText.from_pretrained(
        SAVE_DIR,
        trust_remote_code=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    fuse_embeddings_and_lm_head(model)
    load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    vram_loaded = torch.cuda.memory_allocated() / (1024**3)
    print(f"Reloaded + fused in {load_s:.2f}s | VRAM loaded: {vram_loaded:.2f} GB", flush=True)

    def predict_one(img_rgb: Image.Image, prompt_text: str) -> tuple[list[list[float]], tuple[int, int], float, float, int]:
        t_full = time.perf_counter()
        img = img_rgb
        if max(img.size) > 1024:
            img = img.copy()
            img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        sent_size = (img.width, img.height)

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}, {"type": "image", "image": img}]}]
        raw_inputs = processor.apply_chat_template(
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
            processor.post_process_image_text_to_text(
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

    # Warmup
    warm_img = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    _ = predict_one(warm_img, "Point to the green Save Changes button")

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
                print(f"    MISS [{suite}/{item['name']}] dist={dist_px}px", flush=True)
        suites_res[suite] = f"{hits}/{len(gt['targets'])}"

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "tag": "bnb4_prequant_fused_earlystop",
        "disk_gb": round(disk_gb, 2),
        "load_s": round(load_s, 2),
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
    (OUT_DIR / "molmo_fused_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
