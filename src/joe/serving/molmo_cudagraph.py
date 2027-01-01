"""Windows/Linux native CUDA Graph runner for single-step MolmoPoint M=1 decode."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("joe.serving.molmo")


class _StaticLayerKV:
    """Minimal CUDA-Graph-safe static KV cache implementing HF Cache `.update()`."""

    def __init__(
        self,
        *,
        torch_mod: Any,
        num_layers: int,
        num_kv_heads: int,
        max_len: int,
        head_dim: int,
        dtype: Any,
        device: Any,
    ) -> None:
        self.max_len = max_len
        self.k_cache = [
            torch_mod.zeros((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch_mod.zeros((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self._seen = 0

    def load_prefix(self, prefix_kv: Any, prefix_len: int) -> None:
        """Copy visual prefix KV slots `[0 : prefix_len]` into the static buffer once per image."""
        for idx, layer in enumerate(prefix_kv.layers):
            self.k_cache[idx][:, :, :prefix_len, :].copy_(layer.keys[:, :, :prefix_len, :])
            self.v_cache[idx][:, :, :prefix_len, :].copy_(layer.values[:, :, :prefix_len, :])
        self._seen = prefix_len

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        if cache_kwargs is None or "cache_position" not in cache_kwargs:
            raise RuntimeError("Static decode KV cache requires `cache_position` in cache_kwargs.")
        cache_pos = cache_kwargs["cache_position"]
        self.k_cache[layer_idx].index_copy_(2, cache_pos, key_states)
        self.v_cache[layer_idx].index_copy_(2, cache_pos, value_states)
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        _ = layer_idx
        return self._seen


class CudaGraphDecodeRunner:
    """Captures the 36-layer `MolmoPointTextModel` M=1 decode step into a single CUDA Graph.

    Eliminates ~900 per-token Python/WDDM kernel launches by pre-allocating a fixed-size
    static KV buffer (~288 MB for `max_cache_len=2048`) and precomputing RoPE cos/sin tables
    (avoiding `@dynamic_rope_update` host syncs during graph capture).
    """

    def __init__(self, model: Any, *, max_cache_len: int = 2048) -> None:
        import torch

        self._torch = torch
        self._model = model
        self._transformer = model.model.transformer
        self._max_len = max_cache_len
        cfg = self._transformer.config
        self._device = model.device
        self._dtype = torch.bfloat16

        self.static_kv = _StaticLayerKV(
            torch_mod=torch,
            num_layers=int(cfg.num_hidden_layers),
            num_kv_heads=int(cfg.num_key_value_heads),
            max_len=max_cache_len,
            head_dim=int(cfg.head_dim),
            dtype=self._dtype,
            device=self._device,
        )
        self._loaded_hash: str | None = None

        pos_all = torch.arange(max_cache_len, dtype=torch.long, device=self._device).unsqueeze(0)
        dummy_x = torch.empty((1, 1, int(cfg.hidden_size)), dtype=self._dtype, device=self._device)
        if getattr(cfg, "rope_scaling_layers", None) is not None:
            cos_def, sin_def = self._transformer.rotary_embs["default"](dummy_x, pos_all)
            cos_scl, sin_scl = self._transformer.rotary_embs["scaling"](dummy_x, pos_all)
            self._cos_def = cos_def[0].contiguous()
            self._sin_def = sin_def[0].contiguous()
            self._cos_scl: Any = cos_scl[0].contiguous()
            self._sin_scl: Any = sin_scl[0].contiguous()
            self._rope_scaling_layers: set[int] = set(cfg.rope_scaling_layers)
        else:
            cos_def, sin_def = self._transformer.rotary_emb(dummy_x, pos_all)
            self._cos_def = cos_def[0].contiguous()
            self._sin_def = sin_def[0].contiguous()
            self._cos_scl = None
            self._sin_scl = None
            self._rope_scaling_layers = set()

        self._static_x = torch.zeros(
            (1, 1, int(cfg.hidden_size)), dtype=self._dtype, device=self._device
        )
        self._static_cache_pos = torch.zeros((1,), dtype=torch.long, device=self._device)
        self._static_pos_ids = torch.zeros((1, 1), dtype=torch.long, device=self._device)
        self._static_attn_mask = torch.zeros(
            (1, 1, 1, max_cache_len), dtype=torch.bool, device=self._device
        )
        self._static_last_h = torch.empty_like(self._static_x)
        self._static_pre_ln_h = torch.empty_like(self._static_x)
        self._graph: Any = None

    @property
    def max_cache_len(self) -> int:
        return self._max_len

    @property
    def is_captured(self) -> bool:
        return self._graph is not None

    def reset_prefix(self) -> None:
        """Invalidate the currently loaded visual prefix hash."""
        self._loaded_hash = None

    def _run_blocks(
        self,
        hidden_states: Any,
        *,
        attention_mask: Any,
        position_ids: Any,
        cache_position: Any,
    ) -> tuple[Any, Any]:
        pos_def = (
            self._cos_def[cache_position].unsqueeze(0),
            self._sin_def[cache_position].unsqueeze(0),
        )
        pos_scl = (
            (
                self._cos_scl[cache_position].unsqueeze(0),
                self._sin_scl[cache_position].unsqueeze(0),
            )
            if self._cos_scl is not None and self._sin_scl is not None
            else pos_def
        )
        for layer_idx, block in enumerate(self._transformer.blocks):
            pe = pos_scl if layer_idx in self._rope_scaling_layers else pos_def
            out = block(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=self.static_kv,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=pe,
            )
            hidden_states = out[0]
        return hidden_states, self._transformer.ln_f(hidden_states)

    def capture(self) -> None:
        """Warm up on a side stream and capture the single-step M=1 decode graph."""
        torch = self._torch
        self._static_cache_pos.fill_(0)
        self._static_pos_ids.fill_(0)
        self._static_attn_mask.zero_()
        self._static_attn_mask[0, 0, 0, 0] = True

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(side_stream),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=self._dtype),
        ):
            for _ in range(3):
                pl, lh = self._run_blocks(
                    self._static_x,
                    attention_mask=self._static_attn_mask,
                    position_ids=self._static_pos_ids,
                    cache_position=self._static_cache_pos,
                )
                self._static_pre_ln_h.copy_(pl)
                self._static_last_h.copy_(lh)
        torch.cuda.current_stream().wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode(), torch.autocast(
            "cuda", dtype=self._dtype
        ):
            pl, lh = self._run_blocks(
                self._static_x,
                attention_mask=self._static_attn_mask,
                position_ids=self._static_pos_ids,
                cache_position=self._static_cache_pos,
            )
            self._static_pre_ln_h.copy_(pl)
            self._static_last_h.copy_(lh)
        self._graph = graph
        self._loaded_hash = None

    def prepare_query(
        self,
        *,
        image_hash: str,
        prefix_kv: Any,
        prefix_len: int,
        suffix_ids: Any,
    ) -> tuple[Any, Any]:
        """Load visual prefix KV once per image and prefill the text suffix into static KV."""
        torch = self._torch
        if self._loaded_hash != image_hash:
            self.static_kv.load_prefix(prefix_kv, prefix_len)
            self._loaded_hash = image_hash

        suf_len = int(suffix_ids.shape[1])
        total_len = prefix_len + suf_len
        cache_pos = torch.arange(prefix_len, total_len, dtype=torch.long, device=self._device)
        pos_ids = cache_pos.unsqueeze(0)

        mask = torch.zeros((1, 1, suf_len, self._max_len), dtype=torch.bool, device=self._device)
        mask[:, :, :, :prefix_len] = True
        mask[:, :, :, prefix_len:total_len] = torch.tril(
            torch.ones((suf_len, suf_len), dtype=torch.bool, device=self._device)
        )

        hidden_states = self._transformer.wte(suffix_ids)
        pre_ln_all, _ = self._run_blocks(
            hidden_states,
            attention_mask=mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
        )
        pre_ln = pre_ln_all[:, -1:, :]
        last_h = self._transformer.ln_f(pre_ln)

        self._static_attn_mask.zero_()
        self._static_attn_mask[0, 0, 0, :total_len] = True
        return last_h, pre_ln

    def step(self, x: Any, cur_pos: int) -> tuple[Any, Any]:
        """Replay the captured 36-layer decode graph for token embedding `x` at `cur_pos`."""
        self._static_x.copy_(x)
        self._static_cache_pos.fill_(cur_pos)
        self._static_pos_ids.fill_(cur_pos)
        self._static_attn_mask[0, 0, 0, cur_pos] = True
        self._graph.replay()
        return self._static_last_h, self._static_pre_ln_h
