"""Benchmark next-level MolmoPoint-GUI-8B optimizations on RTX 5080 (Blackwell SM120).

Tests:
1. `bnb4_earlystop`: bnb 4-bit + BF16 fix + max_crops=6 + Early Stopping on `no_more_points_token_id`
2. `bnb4_earlystop_prefix`: + assistant prefix `<points coords="` prefill
3. `torchao_fp8_earlystop`: torchao Float8WeightOnly on LLM blocks (zero bnb!) + early stopping
4. `torchao_int4_earlystop`: torchao Int4WeightOnly on LLM blocks (tiny VRAM + zero bnb!) + early stopping
5. `torchao_fp8_compile`: torchao Float8WeightOnly + torch.compile on LLM blocks + early stopping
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
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

DATA_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/data")
OUT_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/results")
MODEL_PATH = "/home/rqliu/models/MolmoPoint-GUI-8B"
SKIP_MODULES = ["vit", "connector", "build_vit_embedding", "point_predictor", "lm_head"]


class NoMorePointsStoppingCriteria(StoppingCriteria):
    """Stop generation immediately once MolmoPoint emits `no_more_points_token_id`.

    All point triples `<POINT_p><POINT_s><POINT_l><id>` precede `no_more_points_token_id`.
    Everything after it (the echoed natural-language label and `</point><|im_end|>`) is
    unused by `extract_image_points()`, so stopping here yields bit-identical coordinates
    while cutting ~65-75% of decode steps.
    """

    def __init__(self, stop_token_id: int) -> None:
        self._stop_token_id = stop_token_id

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs: Any,
    ) -> torch.BoolTensor:
        return input_ids[:, -1] == self._stop_token_id


def _load_base_cfg_and_processor(max_crops: int = 6) -> tuple[Any, Any]:
    cfg = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(cfg, "vit_config") and hasattr(cfg.vit_config, "float32_attention"):
        cfg.vit_config.float32_attention = False
    if hasattr(cfg, "adapter_config") and hasattr(cfg.adapter_config, "float32_attention"):
        cfg.adapter_config.float32_attention = False
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, padding_side="left")
    processor.image_processor.max_crops = max_crops
    return cfg, processor


def _quantize_llm_blocks_torchao(model: Any, mode: str) -> None:
    from torchao.quantization import (
        Float8WeightOnlyConfig,
        Int4WeightOnlyConfig,
        Int8WeightOnlyConfig,
        quantize_,
    )

    if mode == "fp8":
        qcfg = Float8WeightOnlyConfig()
    elif mode == "int8":
        qcfg = Int8WeightOnlyConfig()
    elif mode == "int4":
        qcfg = Int4WeightOnlyConfig(group_size=128)
    else:
        raise ValueError(f"Unknown torchao mode: {mode}")

    # Quantize ONLY the 36 LLM transformer blocks; keep vit, connector, point_predictor, lm_head in BF16!
    quantize_(model.model.transformer.blocks, qcfg)


def eval_variant(
    tag: str,
    *,
    quant_mode: str,  # "bnb4" | "fp8" | "int8" | "int4"
    early_stop: bool = True,
    prefix_prefill: bool = False,
    compile_blocks: bool = False,
    max_crops: int = 6,
) -> dict[str, Any]:
    print(f"\n========== {tag} ==========", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    cfg, processor = _load_base_cfg_and_processor(max_crops=max_crops)

    if quant_mode == "bnb4":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=False,
            llm_int8_skip_modules=SKIP_MODULES,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_PATH,
            config=cfg,
            trust_remote_code=True,
            device_map={"": 0},
            quantization_config=quant_cfg,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        # Load BF16 on CPU first (16 GB RAM -> fits easily), quantize blocks on GPU block-by-block
        # to stay well inside 16 GB VRAM during quantization!
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_PATH,
            config=cfg,
            trust_remote_code=True,
            device_map=None,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        # Move non-block modules to GPU first, then move & quantize each transformer block one by one
        # so peak VRAM never exceeds the quantized footprint!
        model.model.vit.to("cuda:0")
        model.model.connector.to("cuda:0")
        if hasattr(model.model, "build_vit_embedding") and model.model.build_vit_embedding is not None:
            model.model.build_vit_embedding.to("cuda:0")
        model.model.point_predictor.to("cuda:0")
        model.model.transformer.wte.to("cuda:0")
        model.model.transformer.ln_f.to("cuda:0")
        if hasattr(model.model.transformer, "rotary_emb"):
            model.model.transformer.rotary_emb.to("cuda:0")
        if hasattr(model.model.transformer, "rotary_embs"):
            model.model.transformer.rotary_embs.to("cuda:0")
        model.lm_head.to("cuda:0")

        from torchao.quantization import (
            Float8WeightOnlyConfig,
            Int4WeightOnlyConfig,
            Int8WeightOnlyConfig,
            quantize_,
        )

        qcfg_map = {
            "fp8": Float8WeightOnlyConfig(),
            "int8": Int8WeightOnlyConfig(),
            "int4": Int4WeightOnlyConfig(group_size=128),
        }
        qcfg = qcfg_map[quant_mode]
        for blk in model.model.transformer.blocks:
            blk.to("cuda:0")
            quantize_(blk, qcfg)
        torch.cuda.empty_cache()

    if compile_blocks:
        for i in range(len(model.model.transformer.blocks)):
            model.model.transformer.blocks[i] = torch.compile(
                model.model.transformer.blocks[i],
                mode="default",
                dynamic=True,
            )

    load_s = time.perf_counter() - t0
    vram_loaded = torch.cuda.memory_allocated() / (1024**3)
    print(f"Loaded in {load_s:.2f}s | VRAM loaded: {vram_loaded:.2f} GB", flush=True)

    prefix_ids = (
        processor.tokenizer.encode('<points coords="', add_special_tokens=False)
        if prefix_prefill
        else []
    )
    if prefix_prefill:
        print(f"Prefix tokens ('<points coords=\"'): {prefix_ids} (len={len(prefix_ids)})", flush=True)

    def predict_one(img_rgb: Image.Image, prompt_text: str) -> tuple[list[list[float]], tuple[int, int], float, float, int]:
        t_full = time.perf_counter()
        img = img_rgb
        if max(img.size) > 1024:
            img = img.copy()
            img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        sent_size = (img.width, img.height)

        messages = [
            {"role": "user", "content": [{"type": "text", "text": prompt_text}, {"type": "image", "image": img}]}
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

        if prefix_ids:
            prefix_t = torch.tensor([prefix_ids], dtype=raw_inputs["input_ids"].dtype)
            raw_inputs["input_ids"] = torch.cat([raw_inputs["input_ids"], prefix_t], dim=1)
            if "attention_mask" in raw_inputs:
                ones = torch.ones((1, len(prefix_ids)), dtype=raw_inputs["attention_mask"].dtype)
                raw_inputs["attention_mask"] = torch.cat([raw_inputs["attention_mask"], ones], dim=1)

        inputs = {k: v.to("cuda:0") for k, v in raw_inputs.items()}

        t_inf = time.perf_counter()
        lp = model.build_logit_processor_from_inputs(inputs)
        stopping = None
        if early_stop and "image_token_pooling" in inputs:
            bounds = model.model.build_token_bounds(inputs["image_token_pooling"])
            if bounds.no_more_points_token_id >= 0:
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

    # Warmup (2x for torch.compile to trigger both prefill & decode graphs)
    warm_img = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    for _ in range(2 if compile_blocks else 1):
        _ = predict_one(warm_img, "Point to the green Save Changes button")

    suites = ["standard_ui", "dense_ide"]
    suite_metrics: dict[str, Any] = {}
    all_infer: list[float] = []
    all_full: list[float] = []
    all_gen: list[int] = []
    all_hits = 0
    all_total = 0
    all_dists: list[float] = []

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
            pts, sent_size, infer_ms, full_ms, n_gen = predict_one(orig_img, f"Point to {item['prompt']}")
            infers.append(infer_ms)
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
                dists.append(dist_px)
                all_dists.append(dist_px)
                color = (0, 220, 0) if hit else (255, 0, 255)
                draw.rectangle(box, outline=color, width=2)
                draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=color, outline=(0, 0, 0), width=1)
            if hit:
                hits += 1
                all_hits += 1
            else:
                print(f"    MISS [{suite}/{item['name']}] dist={dist_px}px n_gen={n_gen}", flush=True)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        annotated.save(OUT_DIR / f"turbo_{tag}_{suite}.png")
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
        "total_hits": all_hits,
        "total_targets": all_total,
        "hit_rate_pct": round(100.0 * all_hits / all_total, 1),
        "mean_dist_px": round(sum(all_dists) / len(all_dists), 1) if all_dists else None,
        "mean_infer_ms": round(sum(all_infer) / len(all_infer), 1),
        "mean_full_ms": round(sum(all_full) / len(all_full), 1),
        "mean_gen_tokens": round(sum(all_gen) / len(all_gen), 1),
        "suites": suite_metrics,
    }
    print(
        f"RESULT {tag}: {all_hits}/{all_total} ({res['hit_rate_pct']}%) | "
        f"dist={res['mean_dist_px']}px | infer={res['mean_infer_ms']}ms | "
        f"full={res['mean_full_ms']}ms | gen_tok={res['mean_gen_tokens']} | "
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
        "bnb4_earlystop",
        "bnb4_earlystop_prefix",
        "torchao_fp8_earlystop",
        "torchao_int4_earlystop",
        "torchao_fp8_compile",
    ]
    plan: dict[str, dict[str, Any]] = {
        "bnb4_earlystop": dict(quant_mode="bnb4", early_stop=True, prefix_prefill=False, compile_blocks=False),
        "bnb4_earlystop_prefix": dict(quant_mode="bnb4", early_stop=True, prefix_prefill=True, compile_blocks=False),
        "torchao_fp8_earlystop": dict(quant_mode="fp8", early_stop=True, prefix_prefill=False, compile_blocks=False),
        "torchao_int4_earlystop": dict(quant_mode="int4", early_stop=True, prefix_prefill=False, compile_blocks=False),
        "torchao_fp8_compile": dict(quant_mode="fp8", early_stop=True, prefix_prefill=False, compile_blocks=True),
    }
    results = []
    for key in selected:
        try:
            results.append(eval_variant(key, **plan[key]))
        except Exception as exc:
            print(f"ERROR in {key}: {exc!r}", flush=True)
            results.append({"tag": key, "error": repr(exc)})
            gc.collect()
            torch.cuda.empty_cache()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "molmo_turbo_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
