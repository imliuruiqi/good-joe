"""Lean O(1)-state greedy decode and multi-target batched decode for MolmoPoint-GUI-8B."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


class FastItemLogitState:
    """O(1)-state per-item tracker matching `MolmoPointLogitProcessor` bit-for-bit.

    Replaces repeated full-sequence GPU boolean scans and implicit CUDA syncs with a
    single per-step token state transition.
    """

    def __init__(
        self,
        bounds: Any,
        *,
        prevent_repeats: bool,
        force_patch_sorted: bool,
        force_subpatch_sorted: bool,
    ) -> None:
        self._b = bounds
        self._prevent_repeats = prevent_repeats
        self._force_patch_sorted = force_patch_sorted
        self._force_subpatch_sorted = force_subpatch_sorted
        self._no_more_points = False
        self._last_complete_patch: int | None = None
        self._last_complete_subpatch: int | None = None
        self._pending_patch: int | None = None
        self._pending_subpatch: int | None = None

    def mask_scores(self, scores_row: Any, last_tok: int) -> None:
        """Apply MolmoPoint grammar constraints in-place to a 1-D logits row."""
        b = self._b
        if last_tok == b.no_more_points_token_id:
            self._no_more_points = True
        elif b.patch_start <= last_tok < b.patch_end:
            self._pending_patch = last_tok
            self._pending_subpatch = None
        elif b.subpatch_start <= last_tok < b.subpatch_end:
            self._pending_subpatch = last_tok
            if not b.n_locations:
                self._last_complete_patch = self._pending_patch
                self._last_complete_subpatch = last_tok
        elif b.n_locations and b.location_start <= last_tok < b.location_end:
            self._last_complete_patch = self._pending_patch
            self._last_complete_subpatch = self._pending_subpatch

        neg_inf = -float("inf")
        if self._no_more_points:
            scores_row[b.patch_start : b.location_end] = neg_inf
        elif last_tok < b.patch_start or last_tok >= b.subpatch_end:
            scores_row[b.subpatch_start : b.location_end] = neg_inf
            if self._force_patch_sorted and self._last_complete_patch is not None:
                scores_row[b.patch_start : self._last_complete_patch] = neg_inf
            if (
                self._prevent_repeats
                and self._force_subpatch_sorted
                and self._last_complete_subpatch is not None
                and self._last_complete_subpatch == (b.subpatch_end - 1)
                and self._last_complete_patch is not None
            ):
                scores_row[self._last_complete_patch] = neg_inf
        elif b.patch_start <= last_tok < b.patch_end:
            scores_row[: b.subpatch_start] = neg_inf
            scores_row[b.subpatch_end :] = neg_inf
            if (
                self._force_subpatch_sorted
                and self._last_complete_patch == last_tok
                and self._last_complete_subpatch is not None
            ):
                end_mask = (
                    self._last_complete_subpatch + 1
                    if self._prevent_repeats
                    else self._last_complete_subpatch
                )
                scores_row[b.subpatch_start : end_mask] = neg_inf
        elif b.n_locations and b.subpatch_start <= last_tok < b.subpatch_end:
            scores_row[: b.location_start] = neg_inf
            scores_row[b.location_end :] = neg_inf


def clone_prefix_kv_for_batch(prefix_kv: Any, batch_size: int) -> Any:
    """Create a batched `DynamicCache` by repeating a batch-1 visual prefix KV cache."""
    from transformers.cache_utils import DynamicCache

    batched = DynamicCache()
    for layer_idx, layer in enumerate(prefix_kv.layers):
        k = layer.keys.repeat(batch_size, 1, 1, 1).contiguous()
        v = layer.values.repeat(batch_size, 1, 1, 1).contiguous()
        batched.update(k, v, layer_idx)
    return batched


def compute_batched_combined_logits(
    *,
    torch_mod: Any,
    model: Any,
    last_h: Any,
    pre_ln_h: Any,
    image_data: Any,
    is_patch: Any,
    is_subpatch: Any,
    input_patch_ids: Any,
    last_predicted_patch_id: Any,
) -> Any:
    """Compute combined `[vocab | patch | subpatch | location]` logits for any batch size `B >= 1`.

    Works around upstream `PointPredictor.forward()` broadcasting bugs for `B > 1` while
    reusing a single un-duplicated batch-1 `image_data` across all prompts on the same image.
    """
    bs = int(last_h.shape[0])
    device = last_h.device
    pp = model.model.point_predictor
    dim = int(pp.config.text_config.hidden_size)
    if pp.x_norm is not None:
        x_norm = pp.x_norm(pre_ln_h)
    elif pp.config.norm_x:
        x_norm = pre_ln_h / math.sqrt(dim)
    else:
        x_norm = pre_ln_h

    patch_k = image_data.patch_k
    patch_k_mask = image_data.patch_k_mask
    subpatch_k_all = image_data.subpatch_k
    token_pooling = image_data.token_pooling
    vit_features_mask = token_pooling >= 0
    image_pos_ids = image_data.image_pos_ids

    image_q = pp.patch_q(x_norm)
    if (
        pp.patch_rotary is not None
        and last_predicted_patch_id is not None
        and image_pos_ids is not None
    ):
        lp_1d = last_predicted_patch_id[:, 0]
        safe_lp = lp_1d.clamp(min=0)
        rotate_by = image_pos_ids[0, safe_lp]
        rotate_by = torch_mod.where(lp_1d >= 0, rotate_by, 0)
        image_q = pp.patch_rotary(
            image_q.view(-1, image_q.shape[-1]),
            torch_mod.clamp(rotate_by, min=0),
        ).reshape(bs, 1, image_q.shape[-1])

    dots = torch_mod.matmul(image_q, patch_k.transpose(1, 2))
    if pp.config.norm_logits:
        dots = dots / math.sqrt(dots.shape[-1])
    patch_logits = torch_mod.where(patch_k_mask[:, None, :], dots, -100000000.0)

    subpatch_logits = None
    if torch_mod.any(is_patch):
        subpatch_point_q = pp.subpatch_q(x_norm[:, 0, :])
        safe_pids = input_patch_ids[:, 0].clamp(min=0)
        sp_k = subpatch_k_all[0, safe_pids]
        sp_logits = torch_mod.einsum("pd,pcd->pc", subpatch_point_q, sp_k)
        if pp.config.norm_logits:
            sp_logits = sp_logits / math.sqrt(patch_k.shape[-1])
        sp_mask = vit_features_mask[0, safe_pids]
        sp_logits = torch_mod.where(sp_mask, sp_logits, -100000.0)
        subpatch_logits = sp_logits[:, None, :]

    location_logits = None
    if torch_mod.any(is_subpatch) and pp.subpatch_loc_k is not None:
        location_logits = pp.subpatch_loc_k(pre_ln_h)

    logits = model.lm_head(last_h)
    n_patches, n_subpatches = token_pooling.shape[-2:]
    if model.config.no_more_points_class:
        n_patches += 1
    small_val = -100000.0

    patch_token_logits = logits[:, :, model.config.patch_token_id].clone()
    logits[:, :, model.config.patch_token_id] = small_val
    argmax_patch_logits = torch_mod.full(
        (bs, 1, n_patches), small_val, dtype=logits.dtype, device=device
    )
    selected_patches = torch_mod.argmax(patch_logits, dim=-1)
    b_idx = torch_mod.arange(bs, device=device)
    argmax_patch_logits[b_idx, 0, selected_patches[:, 0]] = patch_token_logits[:, 0]

    logits[:, :, model.config.subpatch_token_id] = small_val
    if subpatch_logits is None:
        subpatch_logits = torch_mod.full(
            (bs, 1, n_subpatches), small_val, dtype=logits.dtype, device=device
        )
    else:
        subpatch_logits = subpatch_logits.to(device=device, dtype=logits.dtype)

    logits[:, :, model.config.location_token_id] = small_val
    if location_logits is None:
        location_logits = torch_mod.full((bs, 1, 9), small_val, dtype=logits.dtype, device=device)
    else:
        location_logits = location_logits.to(device=device, dtype=logits.dtype)

    return torch_mod.cat([logits, argmax_patch_logits, subpatch_logits, location_logits], dim=-1)[
        :, 0, :
    ]


def _embed_next_tokens(
    *,
    torch_mod: Any,
    model: Any,
    bounds: Any,
    image_data: Any,
    vit_features_flat: Any,
    next_tok_tensor: Any,
    last_predicted_patch_id: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Embed a batch of newly generated tokens, injecting patch/subpatch visual features."""
    device = next_tok_tensor.device
    tok_2d = next_tok_tensor.unsqueeze(1)
    is_patch = (tok_2d >= bounds.patch_start) & (tok_2d < bounds.patch_end_without_no_more_points)
    is_no_more = tok_2d == bounds.no_more_points_token_id
    is_subpatch = (tok_2d >= bounds.subpatch_start) & (tok_2d < bounds.subpatch_end)
    is_location = (tok_2d >= bounds.location_start) & (tok_2d < bounds.location_end)
    input_patch_ids = torch_mod.where(is_patch, tok_2d - bounds.patch_start, -1)
    input_subpatch_ids = torch_mod.where(is_subpatch, tok_2d - bounds.subpatch_start, -1)

    mapped_ids = torch_mod.where(is_patch | is_no_more, model.model.patch_token_id, tok_2d)
    mapped_ids = torch_mod.where(is_subpatch, model.model.subpatch_token_id, mapped_ids)
    mapped_ids = torch_mod.where(is_location, model.model.location_token_id, mapped_ids)
    x = model.model.transformer.wte(mapped_ids)

    if torch_mod.any(is_patch):
        patch_mask = is_patch[:, 0]
        p_ids = input_patch_ids[patch_mask, 0]
        img_f0 = image_data.image_features0.view(-1, x.shape[-1])
        x[patch_mask, 0] = x[patch_mask, 0] + img_f0[p_ids]

    if torch_mod.any(is_subpatch):
        sub_mask = is_subpatch[:, 0]
        for_patches = last_predicted_patch_id[sub_mask, 0]
        s_ids = input_subpatch_ids[sub_mask, 0]
        vit_emb = model.model.build_vit_embedding(vit_features_flat[for_patches, s_ids])
        x[sub_mask, 0] = vit_emb.to(device=device, dtype=x.dtype)

    updated_last_patch = torch_mod.where(
        input_patch_ids == -1, last_predicted_patch_id, input_patch_ids
    )
    return x, is_patch, is_subpatch, input_patch_ids, updated_last_patch


def _prepare_left_padded_suffixes(
    *,
    torch_mod: Any,
    suffix_lists: Sequence[Sequence[int]],
    prefix_len: int,
    pad_id: int,
    device: Any,
) -> tuple[Any, Any, Any, Any]:
    """Build left-padded suffix IDs, full attention mask, suffix pos IDs, and first decode pos."""
    bs = len(suffix_lists)
    max_suf = max(len(s) for s in suffix_lists)
    suffix_ids = torch_mod.full((bs, max_suf), pad_id, dtype=torch_mod.long, device=device)
    suffix_mask = torch_mod.zeros((bs, max_suf), dtype=torch_mod.long, device=device)
    suffix_pos = torch_mod.zeros((bs, max_suf), dtype=torch_mod.long, device=device)
    next_pos = torch_mod.zeros((bs, 1), dtype=torch_mod.long, device=device)
    for i, s in enumerate(suffix_lists):
        seq_len = len(s)
        pad_n = max_suf - seq_len
        suffix_ids[i, pad_n:] = torch_mod.tensor(s, dtype=torch_mod.long, device=device)
        suffix_mask[i, pad_n:] = 1
        suffix_pos[i, pad_n:] = torch_mod.arange(
            prefix_len, prefix_len + seq_len, dtype=torch_mod.long, device=device
        )
        suffix_pos[i, :pad_n] = prefix_len
        next_pos[i, 0] = prefix_len + seq_len

    attn_mask = torch_mod.cat(
        [torch_mod.ones((bs, prefix_len), dtype=torch_mod.long, device=device), suffix_mask],
        dim=1,
    )
    return suffix_ids, attn_mask, suffix_pos, next_pos


def _extract_eos_set(model: Any) -> set[int]:
    eos_cfg = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(eos_cfg, list):
        return set(eos_cfg)
    if isinstance(eos_cfg, int):
        return {eos_cfg}
    return set()


def _get_or_cache_vit_features_flat(torch_mod: Any, entry: dict[str, Any], device: Any) -> Any:
    vit_features_flat = entry.get("vit_features_flat")
    if vit_features_flat is not None:
        return vit_features_flat
    image_data = entry["image_data"]
    token_pooling = image_data.token_pooling.to(device=device)
    image_features_mask = torch_mod.any(token_pooling >= 0, dim=-1)
    vit_features = image_data.vit_features.to(device=device)
    vit_features_flat = vit_features.reshape(
        -1, token_pooling.shape[-1], vit_features.shape[-1]
    )[image_features_mask.view(-1)]
    entry["vit_features_flat"] = vit_features_flat
    return vit_features_flat


def _make_logit_states(model: Any, bounds: Any, bs: int) -> list[FastItemLogitState]:
    return [
        FastItemLogitState(
            bounds,
            prevent_repeats=model.config.mask_repeats in ["all", "inference"],
            force_patch_sorted=model.config.mask_patches in ["always", "inference"],
            force_subpatch_sorted=model.config.mask_subpatches in ["always", "inference"],
        )
        for _ in range(bs)
    ]


def run_cudagraph_single_decode(
    *,
    torch_mod: Any,
    model: Any,
    runner: Any,
    entry: dict[str, Any],
    suffix_list: Sequence[int],
    max_new_tokens: int,
    early_stop: bool,
) -> list[int]:
    """Run single-item greedy decode using a pre-captured `CudaGraphDecodeRunner`."""
    device = model.device
    prefix_len = int(entry["prefix_len"])
    image_data = entry["image_data"]
    bounds = model.model.build_token_bounds(entry["image_token_pooling"])
    stop_id = int(bounds.no_more_points_token_id) if early_stop else -1
    eos_set = _extract_eos_set(model)
    vit_features_flat = _get_or_cache_vit_features_flat(torch_mod, entry, device)
    state = _make_logit_states(model, bounds, 1)[0]

    suffix_ids = torch_mod.tensor([list(suffix_list)], dtype=torch_mod.long, device=device)
    last_h, pre_ln_h = runner.prepare_query(
        image_hash=str(entry["hash"]),
        prefix_kv=entry["kv"],
        prefix_len=prefix_len,
        suffix_ids=suffix_ids,
    )

    generated: list[int] = []
    last_predicted_patch_id = torch_mod.full((1, 1), -1, dtype=torch_mod.long, device=device)
    is_patch = torch_mod.zeros((1, 1), dtype=torch_mod.bool, device=device)
    is_subpatch = torch_mod.zeros((1, 1), dtype=torch_mod.bool, device=device)
    input_patch_ids = torch_mod.full((1, 1), -1, dtype=torch_mod.long, device=device)
    last_tok = -1
    cur_pos = prefix_len + len(suffix_list)

    for _ in range(max_new_tokens):
        scores = compute_batched_combined_logits(
            torch_mod=torch_mod,
            model=model,
            last_h=last_h,
            pre_ln_h=pre_ln_h,
            image_data=image_data,
            is_patch=is_patch,
            is_subpatch=is_subpatch,
            input_patch_ids=input_patch_ids,
            last_predicted_patch_id=last_predicted_patch_id,
        )
        state.mask_scores(scores[0], last_tok)
        next_tok_tensor = torch_mod.argmax(scores, dim=-1)
        tok = int(next_tok_tensor.item())
        generated.append(tok)
        last_tok = tok
        if tok == stop_id or tok in eos_set:
            break

        x, is_patch, is_subpatch, input_patch_ids, last_predicted_patch_id = _embed_next_tokens(
            torch_mod=torch_mod,
            model=model,
            bounds=bounds,
            image_data=image_data,
            vit_features_flat=vit_features_flat,
            next_tok_tensor=next_tok_tensor,
            last_predicted_patch_id=last_predicted_patch_id,
        )
        last_h, pre_ln_h = runner.step(x, cur_pos)
        cur_pos += 1
    return generated


def run_batched_greedy_decode(
    *,
    torch_mod: Any,
    model: Any,
    entry: dict[str, Any],
    suffix_lists: Sequence[Sequence[int]],
    pad_id: int,
    max_new_tokens: int,
    early_stop: bool,
) -> list[list[int]]:
    """Run left-padded suffix prefill + greedy decode for `B >= 1` prompts sharing one image prefix.

    When `B == 1`, reuses `entry["kv"]` in-place and restores it via O(1) `kv.crop(prefix_len)`.
    When `B > 1`, clones `entry["kv"]` to a temporary batched cache so `entry["kv"]` stays clean.
    """
    bs = len(suffix_lists)
    device = model.device
    prefix_len = int(entry["prefix_len"])
    image_data = entry["image_data"]
    bounds = model.model.build_token_bounds(entry["image_token_pooling"])
    stop_id = int(bounds.no_more_points_token_id) if early_stop else -1
    eos_set = _extract_eos_set(model)
    vit_features_flat = _get_or_cache_vit_features_flat(torch_mod, entry, device)
    states = _make_logit_states(model, bounds, bs)

    suffix_ids, attn_mask, suffix_pos, next_pos = _prepare_left_padded_suffixes(
        torch_mod=torch_mod,
        suffix_lists=suffix_lists,
        prefix_len=prefix_len,
        pad_id=pad_id,
        device=device,
    )
    max_suf = int(suffix_ids.shape[1])
    cache_pos = torch_mod.arange(
        prefix_len, prefix_len + max_suf, dtype=torch_mod.long, device=device
    )

    generated: list[list[int]] = [[] for _ in range(bs)]
    finished = [False] * bs
    last_predicted_patch_id = torch_mod.full((bs, 1), -1, dtype=torch_mod.long, device=device)
    kv_cache = entry["kv"] if bs == 1 else clone_prefix_kv_for_batch(entry["kv"], bs)

    try:
        out = model.model.transformer(
            inputs_embeds=model.model.transformer.wte(suffix_ids),
            attention_mask=attn_mask,
            position_ids=suffix_pos,
            past_key_values=kv_cache,
            cache_position=cache_pos,
            use_cache=True,
            output_pre_ln_state=True,
        )
        last_h = out.last_hidden_state[:, -1:, :]
        pre_ln_h = out.pre_ln_hidden_state[:, -1:, :]

        cur_cache_idx = prefix_len + max_suf
        is_patch = torch_mod.zeros((bs, 1), dtype=torch_mod.bool, device=device)
        is_subpatch = torch_mod.zeros((bs, 1), dtype=torch_mod.bool, device=device)
        input_patch_ids = torch_mod.full((bs, 1), -1, dtype=torch_mod.long, device=device)
        last_toks = [-1] * bs

        for _ in range(max_new_tokens):
            scores = compute_batched_combined_logits(
                torch_mod=torch_mod,
                model=model,
                last_h=last_h,
                pre_ln_h=pre_ln_h,
                image_data=image_data,
                is_patch=is_patch,
                is_subpatch=is_subpatch,
                input_patch_ids=input_patch_ids,
                last_predicted_patch_id=last_predicted_patch_id,
            )
            for i in range(bs):
                if not finished[i]:
                    states[i].mask_scores(scores[i], last_toks[i])

            next_tok_tensor = torch_mod.argmax(scores, dim=-1)
            for i, tok in enumerate(next_tok_tensor.tolist()):
                if not finished[i]:
                    generated[i].append(int(tok))
                    last_toks[i] = int(tok)
                    if tok == stop_id or tok in eos_set:
                        finished[i] = True
            if all(finished):
                break

            x, is_patch, is_subpatch, input_patch_ids, last_predicted_patch_id = _embed_next_tokens(
                torch_mod=torch_mod,
                model=model,
                bounds=bounds,
                image_data=image_data,
                vit_features_flat=vit_features_flat,
                next_tok_tensor=next_tok_tensor,
                last_predicted_patch_id=last_predicted_patch_id,
            )
            attn_mask = torch_mod.cat(
                [attn_mask, torch_mod.ones((bs, 1), dtype=torch_mod.long, device=device)], dim=1
            )
            step_cache_pos = torch_mod.tensor([cur_cache_idx], dtype=torch_mod.long, device=device)
            step_out = model.model.transformer(
                inputs_embeds=x,
                attention_mask=attn_mask,
                position_ids=next_pos,
                past_key_values=kv_cache,
                cache_position=step_cache_pos,
                use_cache=True,
                output_pre_ln_state=True,
            )
            last_h, pre_ln_h = step_out.last_hidden_state, step_out.pre_ln_hidden_state
            next_pos = next_pos + 1
            cur_cache_idx += 1
    finally:
        if bs == 1:
            kv_cache.crop(prefix_len)
        else:
            del kv_cache

    return generated
