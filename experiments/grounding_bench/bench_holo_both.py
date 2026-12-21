"""Benchmark Holo1.5-3B (BF16) on both standard_ui and dense_ide (17 targets total)."""

from __future__ import annotations

import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

DATA_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/data")
OUT_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/results")
MODEL_ID = "Hcompany/Holo1.5-3B"


def parse_xy(text: str) -> tuple[float, float] | None:
    m = re.search(r'"x"\s*:\s*([0-9.]+).*?"y"\s*:\s*([0-9.]+)', text, re.S)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"[\(\[\s]([0-9]{1,4}(?:\.[0-9]+)?)\s*,\s*([0-9]{1,4}(?:\.[0-9]+)?)[\)\]\s]?", text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def main() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    load_s = time.perf_counter() - t0
    vram_loaded = torch.cuda.memory_allocated() / (1024**3)
    print(f"Loaded {MODEL_ID} BF16 in {load_s:.2f}s | VRAM loaded: {vram_loaded:.2f} GB", flush=True)

    suites = ["standard_ui", "dense_ide"]
    suite_metrics: dict[str, Any] = {}
    all_infer: list[float] = []
    all_hits = 0
    all_total = 0
    all_dists: list[float] = []

    def run_one(resized: Image.Image, prompt_text: str) -> tuple[str, tuple[float, float] | None, float]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": resized},
                    {
                        "type": "text",
                        "text": (
                            f"Localize an element on the GUI image according to my instructions "
                            f"and output a click position as Click(x, y) with x num pixels from "
                            f"the left edge and y num pixels from the top edge.\n{prompt_text}"
                        ),
                    },
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[resized], padding=True, return_tensors="pt").to("cuda")
        t_inf = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t_inf) * 1000.0
        gen_ids = out_ids[:, inputs["input_ids"].size(1) :]
        out_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        del inputs, out_ids, gen_ids
        return out_text, parse_xy(out_text), infer_ms

    # Warmup
    wimg = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    wimg.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    _ = run_one(wimg, "the green Save Changes button")

    for suite in suites:
        gt = json.loads((DATA_DIR / f"{suite}_gt.json").read_text(encoding="utf-8"))
        orig_w, orig_h = gt["width"], gt["height"]
        orig_img = Image.open(DATA_DIR / f"{suite}.png").convert("RGB")
        resized = orig_img.copy()
        resized.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        rw, rh = resized.size
        annotated = orig_img.copy()
        draw = ImageDraw.Draw(annotated)

        hits = 0
        dists: list[float] = []
        infers: list[float] = []
        for item in gt["targets"]:
            box = item["box"]
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            out_text, xy, infer_ms = run_one(resized, item["prompt"])
            infers.append(infer_ms)
            all_infer.append(infer_ms)
            all_total += 1
            hit = False
            dist_px = None
            if xy is not None:
                px = xy[0] / rw * orig_w
                py = xy[1] / rh * orig_h
                hit = (box[0] <= px <= box[2]) and (box[1] <= py <= box[3])
                dist_px = round(math.hypot(px - cx, py - cy), 1)
                dists.append(dist_px)
                all_dists.append(dist_px)
                color = (0, 220, 0) if hit else (255, 0, 255)
                draw.rectangle(box, outline=color, width=2)
                draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=color, outline=(0, 0, 0), width=1)
            if hit:
                hits += 1
                all_hits += 1
            else:
                print(f"    MISS [{suite}/{item['name']}] dist={dist_px}px raw={out_text!r}", flush=True)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        annotated.save(OUT_DIR / f"holo15_3b_bf16_{suite}.png")
        suite_metrics[suite] = {
            "hits": hits,
            "total": len(gt["targets"]),
            "mean_dist_px": round(sum(dists) / len(dists), 1) if dists else None,
            "mean_infer_ms": round(sum(infers) / len(infers), 1),
        }

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "tag": "holo15_3b_bf16",
        "load_s": round(load_s, 2),
        "vram_loaded_gb": round(vram_loaded, 2),
        "vram_peak_gb": round(vram_peak, 2),
        "total_hits": all_hits,
        "total_targets": all_total,
        "hit_rate_pct": round(100.0 * all_hits / all_total, 1),
        "mean_dist_px": round(sum(all_dists) / len(all_dists), 1) if all_dists else None,
        "mean_infer_ms": round(sum(all_infer) / len(all_infer), 1),
        "suites": suite_metrics,
    }
    print(
        f"RESULT holo15_3b_bf16: {all_hits}/{all_total} ({res['hit_rate_pct']}%) | "
        f"dist={res['mean_dist_px']}px | infer={res['mean_infer_ms']}ms | "
        f"vram_loaded={res['vram_loaded_gb']}GB | vram_peak={res['vram_peak_gb']}GB | "
        f"std={suite_metrics['standard_ui']['hits']}/{suite_metrics['standard_ui']['total']} "
        f"ide={suite_metrics['dense_ide']['hits']}/{suite_metrics['dense_ide']['total']}",
        flush=True,
    )
    (OUT_DIR / "holo15_both_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
