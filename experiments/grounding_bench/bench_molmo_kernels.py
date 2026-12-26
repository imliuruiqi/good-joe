import os
"""Test Windows-native eager quantization kernels on RTX 5080 (zero Triton required) + compiled variants.

Configs (pass one config name per process to keep RAM clean):
- `fp8_dyn`: torchao Float8DynamicActivationFloat8WeightConfig (uses native cuBLASLt _scaled_mm FP8!)
- `fp8_wo_compile`: torchao Float8WeightOnlyConfig + torch.compile
- `int4_wo_eager`: torchao Int4WeightOnlyConfig(group_size=128) (uses aten::_weight_int4pack_mm CUDA!)
- `int4_wo_compile`: torchao Int4WeightOnlyConfig(group_size=128) + torch.compile
- `int8_dyn`: torchao Int8DynamicActivationInt8WeightConfig
- `bnb4_save_reload`: test saving & reloading pre-quantized bnb 4-bit checkpoint (disk size & load time!)
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "results"
MODEL_PATH = os.environ.get("IRIS_MOLMO_MODEL_PATH", "/path/to/MolmoPoint-GUI-8B")
SKIP_MODULES = ["vit", "connector", "build_vit_embedding", "point_predictor", "lm_head"]


class NoMorePointsStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_token_id: int) -> None:
        self._stop_token_id = stop_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
        return input_ids[:, -1] == self._stop_token_id


def load_cfg_proc(max_crops: int = 6) -> tuple[Any, Any]:
    cfg = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    cfg.vit_config.float32_attention = False
    cfg.adapter_config.float32_attention = False
    proc = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, padding_side="left")
    proc.image_processor.max_crops = max_crops
    return cfg, proc


def load_and_quantize_torchao(cfg: Any, qcfg: Any, *, compile_blocks: bool = False) -> Any:
    from transformers import TorchAoConfig

    ao_cfg = TorchAoConfig(quant_type=qcfg, modules_to_not_convert=SKIP_MODULES)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_PATH,
        config=cfg,
        trust_remote_code=True,
        device_map={"": 0},
        quantization_config=ao_cfg,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    torch.cuda.empty_cache()

    if compile_blocks:
        for i in range(len(model.model.transformer.blocks)):
            model.model.transformer.blocks[i] = torch.compile(
                model.model.transformer.blocks[i], mode="default", dynamic=True
            )
    return model


def eval_17(tag: str, model: Any, processor: Any, load_s: float, *, warmup_runs: int = 1) -> dict[str, Any]:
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

    warm_img = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    for _ in range(warmup_runs):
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
                print(f"    MISS [{suite}/{item['name']}] dist={dist_px}px n_gen={n_gen}", flush=True)
        suites_res[suite] = f"{hits}/{len(gt['targets'])}"

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "tag": tag,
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
    (OUT_DIR / f"kernel_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    mode = sys.argv[1]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()

    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        Int4WeightOnlyConfig,
        Int8DynamicActivationInt8WeightConfig,
    )

    cfg, proc = load_cfg_proc(max_crops=6)
    t0 = time.perf_counter()

    if mode == "fp8_dyn":
        model = load_and_quantize_torchao(cfg, Float8DynamicActivationFloat8WeightConfig())
        eval_17(mode, model, proc, time.perf_counter() - t0)
    elif mode == "fp8_wo_compile":
        model = load_and_quantize_torchao(cfg, Float8WeightOnlyConfig(), compile_blocks=True)
        eval_17(mode, model, proc, time.perf_counter() - t0, warmup_runs=2)
    elif mode == "int4_wo_eager":
        model = load_and_quantize_torchao(cfg, Int4WeightOnlyConfig(group_size=128))
        eval_17(mode, model, proc, time.perf_counter() - t0)
    elif mode == "int4_wo_compile":
        model = load_and_quantize_torchao(cfg, Int4WeightOnlyConfig(group_size=128), compile_blocks=True)
        eval_17(mode, model, proc, time.perf_counter() - t0, warmup_runs=2)
    elif mode == "int8_dyn":
        model = load_and_quantize_torchao(cfg, Int8DynamicActivationInt8WeightConfig())
        eval_17(mode, model, proc, time.perf_counter() - t0)
    elif mode == "bnb4_save_reload":
        save_dir = Path(os.environ.get("IRIS_MOLMO_BNB4_PATH", "/path/to/MolmoPoint-GUI-8B-bnb4"))
        if not save_dir.exists():
            print("Quantizing & saving pre-quantized bnb4-bf16 checkpoint...", flush=True)
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=False,
                llm_int8_skip_modules=SKIP_MODULES,
            )
            m0 = AutoModelForImageTextToText.from_pretrained(
                MODEL_PATH,
                config=cfg,
                trust_remote_code=True,
                device_map={"": 0},
                quantization_config=quant_cfg,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            m0.save_pretrained(save_dir)
            proc.save_pretrained(save_dir)
            # Copy custom remote python files so trust_remote_code works offline
            for pyf in Path(MODEL_PATH).glob("*.py"):
                shutil.copy2(pyf, save_dir / pyf.name)
            del m0
            gc.collect()
            torch.cuda.empty_cache()
        disk_gb = sum(f.stat().st_size for f in save_dir.rglob("*") if f.is_file()) / (1024**3)
        print(f"Pre-quantized checkpoint disk size: {disk_gb:.2f} GB", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t_reload = time.perf_counter()
        proc2 = AutoProcessor.from_pretrained(save_dir, trust_remote_code=True, padding_side="left")
        proc2.image_processor.max_crops = 6
        model2 = AutoModelForImageTextToText.from_pretrained(
            save_dir,
            trust_remote_code=True,
            device_map={"": 0},
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        res = eval_17(mode, model2, proc2, time.perf_counter() - t_reload)
        res["disk_gb"] = round(disk_gb, 2)
        print(f"PREQUANT_DISK_GB={disk_gb:.2f} | RELOAD_S={res['load_s']}", flush=True)
        (OUT_DIR / f"kernel_{mode}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
