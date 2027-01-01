"""UI element grounding implementations and factory."""

from __future__ import annotations

from joe.core.config import GrounderKind, JoeConfig, MolmoProfileKind, OpenAIGrounderPreset
from joe.grounders.cached import CachingGrounder
from joe.grounders.molmo import MolmoPointHttpGrounder
from joe.grounders.molmo_local import LocalMolmoGrounder
from joe.grounders.openai_vision import OpenAIVisionGrounder
from joe.grounders.zoom import ZoomInGrounder


def create_grounder(
    config: JoeConfig | None = None,
    *,
    kind: GrounderKind | None = None,
    base_url: str | None = None,
    model: str | None = None,
    preset: OpenAIGrounderPreset | None = None,
    api_key: str | None = None,
    molmo_profile: MolmoProfileKind | None = None,
) -> MolmoPointHttpGrounder | LocalMolmoGrounder | OpenAIVisionGrounder:
    """Create a Grounder client from `JoeConfig` (`molmo`, `molmo_local`, or `openai`)."""
    cfg = config or JoeConfig()
    resolved_kind: GrounderKind = kind or cfg.grounder_kind
    if resolved_kind == "openai":
        return OpenAIVisionGrounder(
            base_url=base_url or cfg.openai_grounder_url,
            model=model or cfg.openai_grounder_model,
            preset=preset or cfg.openai_grounder_preset,
            api_key=api_key if api_key is not None else cfg.openai_grounder_api_key,
        )
    if resolved_kind == "molmo_local":
        return LocalMolmoGrounder(
            model_path=model or cfg.molmo_model_path,
            profile=molmo_profile or cfg.molmo_profile,
        )
    return MolmoPointHttpGrounder(base_url=base_url or cfg.molmo_url)


__all__ = [
    "CachingGrounder",
    "LocalMolmoGrounder",
    "MolmoPointHttpGrounder",
    "OpenAIVisionGrounder",
    "ZoomInGrounder",
    "create_grounder",
]
