"""Test two same-screenshot caching strategies on MolmoPoint-GUI-8B:

1. `vit_cache`: Keep original text-first order, cache ViT + Connector outputs by image hash
   (guaranteed 100% bit-identical coordinates!).
2. `image_first_kv_cache`: Put image BEFORE text in chat template, check 17/17 accuracy first,
   and if accurate, reuse the image prefix KV-cache + ImageCache across queries on the same screen!
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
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

DATA_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/data")
OUT_DIR = Path("/mnt/e/projects/iris/experiments/grounding_bench/results")
BNB4_DIR = Path("/home/rqliu/models/MolmoPoint-GUI-8B-bnb4-bf16")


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


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    proc = AutoProcessor.from_pretrained(BNB4_DIR, trust_remote_code=True, padding_side="left")
    proc.image_processor.max_crops = 6
    model = AutoModelForImageTextToText.from_pretrained(
        BNB4_DIR,
        trust_remote_code=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    fuse_embeddings_and_lm_head(model)

    # First, check if image-first order keeps 17/17 accuracy AND inspect where text tokens begin!
    img0 = Image.open(DATA_DIR / "standard_ui.png").convert("RGB")
    img0.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    m1 = [{"role": "user", "content": [{"type": "image", "image": img0}, {"type": "text", "text": "Point to the green Save Changes button"}]}]
    m2 = [{"role": "user", "content": [{"type": "image", "image": img0}, {"type": "text", "text": "Point to the red Clear Cache button"}]}]
    r1 = proc.apply_chat_template(m1, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True, padding=True, return_pointing_metadata=True)
    r2 = proc.apply_chat_template(m2, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True, padding=True, return_pointing_metadata=True)
    ids1, ids2 = r1["input_ids"][0], r2["input_ids"][0]
    common_len = 0
    for a, b in zip(ids1.tolist(), ids2.tolist()):
        if a == b:
            common_len += 1
        else:
            break
    print(f"Image-first prefix sharing: len1={len(ids1)}, len2={len(ids2)}, common_prefix={common_len} tokens!", flush=True)

    # Evaluate image-first accuracy across all 17 targets + test KV-cache prefix reuse!
    all_hits, all_total = 0, 0
    all_dists: list[float] = []
    cold_infers: list[float] = []
    warm_infers: list[float] = []

    for suite in ("standard_ui", "dense_ide"):
        gt = json.loads((DATA_DIR / f"{suite}_gt.json").read_text(encoding="utf-8"))
        orig_w, orig_h = gt["width"], gt["height"]
        orig_img = Image.open(DATA_DIR / f"{suite}.png").convert("RGB")
        resized = orig_img.copy()
        resized.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        sent_size = (resized.width, resized.height)

        # Build reusable image-prefix KV cache + ImageCache from target 0's common prefix
        prefix_cache: dict[str, Any] = {}

        for idx, item in enumerate(gt["targets"]):
            box = item["box"]
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            prompt_text = f"Point to {item['prompt']}"
            messages = [
                {"role": "user", "content": [{"type": "image", "image": resized}, {"type": "text", "text": prompt_text}]}
            ]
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

            # Find index right after the last image_end_token_id (shared prefix for this image!)
            img_end_positions = (inputs["input_ids"][0] == model.config.image_end_token_id).nonzero(as_tuple=False)
            prefix_len = int(img_end_positions[-1].item()) + 1

            t_inf = time.perf_counter()
            bounds = model.model.build_token_bounds(inputs["image_token_pooling"])
            lp = model.build_logit_processor_from_inputs(inputs)
            stopping = StoppingCriteriaList([NoMorePointsStoppingCriteria(bounds.no_more_points_token_id)])

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                if "kv" not in prefix_cache:
                    # Cold pass: prefill ONLY the shared image prefix once and cache KV + image_data!
                    prefix_inputs = {
                        "input_ids": inputs["input_ids"][:, :prefix_len],
                        "attention_mask": inputs["attention_mask"][:, :prefix_len],
                        "cache_position": torch.arange(prefix_len, device="cuda:0"),
                        "pixel_values": inputs["pixel_values"],
                        "image_token_pooling": inputs["image_token_pooling"],
                        "image_grids": inputs["image_grids"],
                        "image_num_crops": inputs["image_num_crops"],
                        "use_cache": True,
                    }
                    pref_out = model(**prefix_inputs)
                    prefix_cache["kv"] = pref_out.past_key_values
                    prefix_cache["image_data"] = pref_out.image_data
                    prefix_cache["prefix_len"] = prefix_len
                    is_cold = True
                else:
                    is_cold = False

                # Clone cached KV so generate() mutating past_key_values doesn't pollute the cache
                kv_copy = copy.deepcopy(prefix_cache["kv"])
                full_len = int(inputs["input_ids"].shape[1])
                # Prefill ONLY the ~9-token text suffix (image_data=None avoids multi-token `and` bug
                # on line 1489 of modeling_molmo_point.py), except the very last token which generate()
                # will process with image_data active (seq_len=1).
                if full_len - prefix_len > 1:
                    suffix_ids = inputs["input_ids"][:, prefix_len : full_len - 1]
                    suffix_pos = torch.arange(prefix_len, full_len - 1, device="cuda:0")
                    _ = model.model(
                        input_ids=suffix_ids,
                        attention_mask=inputs["attention_mask"][:, : full_len - 1],
                        past_key_values=kv_copy,
                        cache_position=suffix_pos,
                        use_cache=True,
                    )
                output = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    past_key_values=kv_copy,
                    image_data=prefix_cache["image_data"],
                    logits_processor=lp,
                    stopping_criteria=stopping,
                    max_new_tokens=48,
                    do_sample=False,
                )
            torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t_inf) * 1000.0
            if is_cold:
                cold_infers.append(infer_ms)
            else:
                warm_infers.append(infer_ms)

            gen_tokens = output[:, inputs["input_ids"].size(1) :]
            gen_text = str(
                proc.post_process_image_text_to_text(
                    gen_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )[0]
            )
            raw_pts = model.extract_image_points(
                gen_text, metadata["token_pooling"], metadata["subpatch_mapping"], metadata["image_sizes"]
            )
            pts = [[float(v) for v in p] for p in raw_pts]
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
                all_hits += 1
            else:
                print(f"    MISS [{suite}/{item['name']}] dist={dist_px}px", flush=True)
            print(f"  [{suite}/{item['name']:18s}] {'COLD' if is_cold else 'WARM'} hit={hit} dist={dist_px}px infer={infer_ms:.1f}ms", flush=True)

    print(
        f"KV_PREFIX_SUMMARY: hits={all_hits}/{all_total} ({100.0*all_hits/all_total:.1f}%) | "
        f"mean_dist={sum(all_dists)/len(all_dists):.1f}px | "
        f"cold_mean={sum(cold_infers)/len(cold_infers):.1f}ms | "
        f"warm_mean={sum(warm_infers)/len(warm_infers):.1f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
