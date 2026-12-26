import os
"""Fine-grained CUDA timing breakdown of MolmoPoint-GUI-8B inference.

Measures exact time spent in:
- processor (image tiling + tokenization)
- ViT + connector
- LLM prefill (first forward pass)
- LLM decode (per token) & total generated tokens
- PointPredictor & LogitsProcessor
- extract_image_points
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_PATH = os.environ.get("IRIS_MOLMO_MODEL_PATH", "/path/to/MolmoPoint-GUI-8B")
SKIP_MODULES = ["vit", "connector", "build_vit_embedding", "point_predictor", "lm_head"]


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    cfg.vit_config.float32_attention = False
    cfg.adapter_config.float32_attention = False

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, padding_side="left")
    processor.image_processor.max_crops = 6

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

    # Instrument submodules with CUDA-synced timing hooks
    timings: dict[str, list[float]] = {
        "vit": [],
        "connector": [],
        "transformer": [],
        "point_predictor": [],
        "lm_head": [],
    }
    starts: dict[str, float] = {}

    def make_pre(name: str) -> Any:
        def hook(_mod: Any, _inp: Any) -> None:
            torch.cuda.synchronize()
            starts[name] = time.perf_counter()

        return hook

    def make_post(name: str) -> Any:
        def hook(_mod: Any, _inp: Any, _out: Any) -> None:
            torch.cuda.synchronize()
            timings[name].append((time.perf_counter() - starts[name]) * 1000.0)

        return hook

    for name, mod in [
        ("vit", model.model.vit),
        ("connector", model.model.connector),
        ("transformer", model.model.transformer),
        ("point_predictor", model.model.point_predictor),
        ("lm_head", model.lm_head),
    ]:
        mod.register_forward_pre_hook(make_pre(name))
        mod.register_forward_hook(make_post(name))

    orig_img = Image.open(DATA_DIR / "dense_ide.png").convert("RGB")
    img = orig_img.copy()
    img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    def run_once(prompt: str, clear_timings: bool = True) -> dict[str, Any]:
        if clear_timings:
            for v in timings.values():
                v.clear()
        t0 = time.perf_counter()
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image", "image": img}]}]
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
        inputs = {k: v.to(model.device) for k, v in raw_inputs.items()}
        t_prep = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        lp = model.build_logit_processor_from_inputs(inputs)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(**inputs, logits_processor=lp, max_new_tokens=48, do_sample=False)
        torch.cuda.synchronize()
        t_gen = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        gen_tokens = output[:, inputs["input_ids"].size(1) :]
        gen_text = str(
            processor.post_process_image_text_to_text(
                gen_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )[0]
        )
        pts = model.extract_image_points(
            gen_text, metadata["token_pooling"], metadata["subpatch_mapping"], metadata["image_sizes"]
        )
        t_post = (time.perf_counter() - t2) * 1000.0
        return {
            "prompt": prompt,
            "input_len": int(inputs["input_ids"].size(1)),
            "gen_len": int(gen_tokens.size(1)),
            "gen_text": gen_text,
            "pts": [[round(float(x), 1) for x in p] for p in pts],
            "prep_ms": round(t_prep, 1),
            "gen_ms": round(t_gen, 1),
            "post_ms": round(t_post, 1),
            "vit_ms": round(sum(timings["vit"]), 1),
            "connector_ms": round(sum(timings["connector"]), 1),
            "prefill_transformer_ms": round(timings["transformer"][0], 1) if timings["transformer"] else 0.0,
            "decode_transformer_total_ms": round(sum(timings["transformer"][1:]), 1),
            "decode_steps": max(0, len(timings["transformer"]) - 1),
            "decode_per_token_ms": round(
                sum(timings["transformer"][1:]) / max(1, len(timings["transformer"]) - 1), 1
            ),
            "point_predictor_ms": round(sum(timings["point_predictor"]), 1),
            "lm_head_ms": round(sum(timings["lm_head"]), 1),
            "unaccounted_gen_ms": round(
                t_gen
                - sum(timings["vit"])
                - sum(timings["connector"])
                - sum(timings["transformer"])
                - sum(timings["point_predictor"])
                - sum(timings["lm_head"]),
                1,
            ),
        }

    # Warmup
    _ = run_once("Point to the config.py editor tab")
    # Profile 3 real queries
    for q in [
        "Point to the config.py editor tab",
        "Point to the small green play triangle button on the top right of the editor bar",
        "Point to the Python 3.12.8 (.venv) selector in the bottom right status bar",
    ]:
        info = run_once(q)
        print("\n--- Profile ---", flush=True)
        for k, v in info.items():
            print(f"  {k:28s}: {v}", flush=True)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
