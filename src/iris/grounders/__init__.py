"""UI element grounding implementations and factory."""

from __future__ import annotations

from iris.core.config import GrounderKind, IrisConfig, OpenAIGrounderPreset
from iris.grounders.cached import CachingGrounder
from iris.grounders.molmo import MolmoPointHttpGrounder
from iris.grounders.openai_vision import OpenAIVisionGrounder
from iris.grounders.zoom import ZoomInGrounder


def create_grounder(
    config: IrisConfig | None = None,
    *,
    kind: GrounderKind | None = None,
    base_url: str | None = None,
    model: str | None = None,
    preset: OpenAIGrounderPreset | None = None,
    api_key: str | None = None,
) -> MolmoPointHttpGrounder | OpenAIVisionGrounder:
    """Create a Grounder client from `IrisConfig` (`molmo` or `openai`)."""
    cfg = config or IrisConfig()
    resolved_kind: GrounderKind = kind or cfg.grounder_kind
    if resolved_kind == "openai":
        return OpenAIVisionGrounder(
            base_url=base_url or cfg.openai_grounder_url,
            model=model or cfg.openai_grounder_model,
            preset=preset or cfg.openai_grounder_preset,
            api_key=api_key if api_key is not None else cfg.openai_grounder_api_key,
        )
    return MolmoPointHttpGrounder(base_url=base_url or cfg.molmo_url)


__all__ = [
    "CachingGrounder",
    "MolmoPointHttpGrounder",
    "OpenAIVisionGrounder",
    "ZoomInGrounder",
    "create_grounder",
]
