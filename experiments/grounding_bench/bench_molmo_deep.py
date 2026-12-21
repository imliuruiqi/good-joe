"""Deep MolmoPoint-GUI-8B optimization benchmark on standard + dense IDE benchmarks.

Tests hidden levers discovered in `config.json` & `preprocessor_config.json`:
1. `dtype=torch.bfloat16` (fixes `config.json` `"dtype": "float32"` loading unquantized layers in FP32)
2. `float32_attention=False` in `vit_config` and `adapter_config`
3. `processor.image_processor.max_crops` sweep (48 -> 6 -> 4 -> 2)
4. `llm_int8_skip_modules` on vs off (VRAM vs dense-UI accuracy)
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
from PIL import Image, ImageDraw
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

DATA_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/data")
OUT_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/results")
MODEL_PATH = "/home/rqliu/models/MolmoPoint-GUI-8B"

SKIP_MODULES = [
    "vit",
    "connector",
    "build_vit_embedding",
    "point_predictor",
    "lm_head",
]


def run_suite(
    tag: str,
    *,
    force_bf16: bool,
    disable_fp32_attn: bool,
    max_crops: int,
    use_skip_modules: bool,
    max_image_size: int = 1024,
) -> dict[str, Any]:
    print(f"\n========== {tag} ==========", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if disable_fp32_attn:
        if hasattr(cfg, "vit_config") and hasattr(cfg.vit_config, "float32_attention"):
            cfg.vit_config.float32_attention = False
        if hasattr(cfg, "adapter_config") and hasattr(cfg.adapter_config, "float32_attention"):
            cfg.adapter_config.float32_attention = False

    bnb_kwargs: dict[str, Any] = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": torch.bfloat16,
        "llm_int8_enable_fp32_cpu_offload": False,
    }
    if use_skip_modules:
        bnb_kwargs["llm_int8_skip_modules"] = SKIP_MODULES

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, padding_side="left")
    processor.image_processor.max_crops = max_crops

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_PATH,
        config=cfg,
        trust_remote_code=True,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(**bnb_kwargs),
        dtype=torch.bfloat16 if force_bf16 else "auto",
        low_cpu_mem_usage=True,
    )
    load_s = time.perf_counter() - t0
    vram_loaded = torch.cuda.memory_allocated() / (1024**3)
    print(f"Loaded in {load_s:.2f}s | VRAM loaded: {vram_loaded:.2f} GB | max_crops={max_crops}", flush=True)

    suites = ["standard_ui", "dense_ide"]
    suite_metrics: dict[str, Any] = {}
    all_infer: list[float] = []
    all_full: list[float] = []
    all_hits = 0
    all_total = 0
    all_dists: list[float] = []
    sample_shapes: dict[str, Any] = {}

    def predict_one(img_rgb: Image.Image, prompt_text: str) -> tuple[list[list[float]], tuple[int, int], float, float, dict[str, Any]]:
        t_full = time.perf_counter()
        img = img_rgb
        if max(img.size) > max_image_size:
            img = img.copy()
            img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
        sent_size = (img.width, img.height)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image", "image": img},
                ],
            }
        ]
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
        shapes = {
            "input_ids": list(raw_inputs["input_ids"].shape),
            "pixel_values": list(raw_inputs["pixel_values"].shape) if "pixel_values" in raw_inputs else None,
        }
        inputs = {k: v.to(model.device) for k, v in raw_inputs.items()}

        t_inf = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(
                **inputs,
                logits_processor=model.build_logit_processor_from_inputs(inputs),
                max_new_tokens=48,
                do_sample=False,
            )
        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t_inf) * 1000.0

        gen_tokens = output[:, inputs["input_ids"].size(1) :]
        gen_text = str(
            processor.post_process_image_text_to_text(
                gen_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )[0]
        )
        raw_pts = model.extract_image_points(
            gen_text,
            metadata["token_pooling"],
            metadata["subpatch_mapping"],
            metadata["image_sizes"],
        )
        pts = [[float(v) for v in p] for p in raw_pts]
        full_ms = (time.perf_counter() - t_full) * 1000.0
        del inputs, output, gen_tokens
        return pts, sent_size, infer_ms, full_ms, shapes

    # Warmup
    warm_img = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    _, _, _, _, sample_shapes = predict_one(warm_img, "Point to the green Save Changes button")
    print(f"Input tensor shapes: {sample_shapes}", flush=True)

    for suite in suites:
        gt = json.loads((DATA_DIR / f"{suite}_gt.json").read_text(encoding="utf-8"))
        orig_w, orig_h = gt["width"], gt["height"]
        orig_img = Image.open(DATA_DIR / f"{suite}.png").convert("RGB")
        annotated = orig_img.copy()
        draw = ImageDraw.Draw(annotated)

        hits = 0
        dists: list[float] = []
        infers: list[float] = []
        for item in gt["targets"]:
            box = item["box"]
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            pts, sent_size, infer_ms, full_ms, _ = predict_one(orig_img, f"Point to {item['prompt']}")
            infers.append(infer_ms)
            all_infer.append(infer_ms)
            all_full.append(full_ms)
            all_total += 1

            hit = False
            dist_px = None
            if pts and len(pts[0]) >= 4 and not (math.isnan(pts[0][2]) or math.isnan(pts[0][3])):
                px = pts[0][2] / sent_size[0] * orig_w
                py = pts[0][3] / sent_size[1] * orig_h
                hit = (box[0] <= px <= box[2]) and (box[1] <= py <= box[3])
                dist_px = round(math.hypot(px - cx, py - cy), 1)
                dists.append(dist_px)
                all_dists.append(dist_px)
                color = (0, 220, 0) if hit else (255, 0, 255)
                draw.rectangle(box, outline=color, width=2)
                draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=color, outline=(0, 0, 0), width=1)
            else:
                draw.rectangle(box, outline=(255, 0, 0), width=2)

            if hit:
                hits += 1
                all_hits += 1
            if not hit:
                print(f"    MISS [{suite}/{item['name']}] dist={dist_px}px", flush=True)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        annotated.save(OUT_DIR / f"molmo_{tag}_{suite}.png")
        suite_metrics[suite] = {
            "hits": hits,
            "total": len(gt["targets"]),
            "mean_dist_px": round(sum(dists) / len(dists), 1) if dists else None,
            "mean_infer_ms": round(sum(infers) / len(infers), 1),
        }

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "tag": tag,
        "load_s": round(load_s, 2),
        "vram_loaded_gb": round(vram_loaded, 2),
        "vram_peak_gb": round(vram_peak, 2),
        "shapes": sample_shapes,
        "total_hits": all_hits,
        "total_targets": all_total,
        "hit_rate_pct": round(100.0 * all_hits / all_total, 1),
        "mean_dist_px": round(sum(all_dists) / len(all_dists), 1) if all_dists else None,
        "mean_infer_ms": round(sum(all_infer) / len(all_infer), 1),
        "mean_full_ms": round(sum(all_full) / len(all_full), 1),
        "suites": suite_metrics,
    }
    print(
        f"RESULT {tag}: {all_hits}/{all_total} ({res['hit_rate_pct']}%) | "
        f"dist={res['mean_dist_px']}px | infer={res['mean_infer_ms']}ms | "
        f"vram_loaded={res['vram_loaded_gb']}GB | vram_peak={res['vram_peak_gb']}GB | "
        f"std={suite_metrics['standard_ui']['hits']}/{suite_metrics['standard_ui']['total']} "
        f"ide={suite_metrics['dense_ide']['hits']}/{suite_metrics['dense_ide']['total']}",
        flush=True,
    )

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    selected = sys.argv[1:] or [
        "baseline_fp32_auto",
        "bf16_fix_crops48",
        "bf16_fix_crops6",
        "bf16_fix_crops4",
        "bf16_fix_crops2",
        "bf16_noskip_crops6",
    ]
    plan: dict[str, dict[str, Any]] = {
        "baseline_fp32_auto": dict(force_bf16=False, disable_fp32_attn=False, max_crops=48, use_skip_modules=True),
        "bf16_fix_crops48": dict(force_bf16=True, disable_fp32_attn=True, max_crops=48, use_skip_modules=True),
        "bf16_fix_crops6": dict(force_bf16=True, disable_fp32_attn=True, max_crops=6, use_skip_modules=True),
        "bf16_fix_crops4": dict(force_bf16=True, disable_fp32_attn=True, max_crops=4, use_skip_modules=True),
        "bf16_fix_crops2": dict(force_bf16=True, disable_fp32_attn=True, max_crops=2, use_skip_modules=True),
        "bf16_noskip_crops6": dict(force_bf16=True, disable_fp32_attn=True, max_crops=6, use_skip_modules=False),
    }
    results = []
    for key in selected:
        results.append(run_suite(key, **plan[key]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "molmo_deep_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
