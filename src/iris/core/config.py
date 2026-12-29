"""Configuration models for Iris components powered by pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

VerificationPolicy = Literal["always", "on_no_change", "never"]
GrounderKind = Literal["molmo", "molmo_local", "openai"]
MolmoProfileKind = Literal["balanced", "fast", "turbo", "fp8"]
DriverKind = Literal["auto", "windows", "linux", "android", "rdp", "remote"]
CaptureBackend = Literal["auto", "dxgi", "gdi"]
OpenAIGrounderPreset = Literal["holo15", "holo2", "ui_venus", "qwen_vl"]


class FailSafeConfig(BaseModel):
    """Fail-safe settings to immediately abort automation if cursor enters a corner."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    corner_margin_px: int = Field(default=8, ge=1)


class DriverConfig(BaseModel):
    """OS driver configuration."""

    model_config = ConfigDict(frozen=True)

    fail_safe: FailSafeConfig = Field(default_factory=FailSafeConfig)
    capture_backend: CaptureBackend = "auto"
    post_action_delay_s: float = Field(default=0.05, ge=0.0)
    check_elevated_window: bool = True
    abort_on_esc: bool = True
    detect_human_takeover: bool = True
    takeover_threshold_px: int = Field(default=80, ge=10)
    highlight_clicks: bool = False
    highlight_duration_ms: int = Field(default=220, ge=50, le=2000)


class RdpConfig(BaseModel):
    """Agentless Remote Desktop Protocol (RDP) driver settings."""

    model_config = ConfigDict(frozen=True)

    host: str | None = None
    port: int = Field(default=3389, ge=1, le=65535)
    username: str | None = None
    password: str | None = Field(default=None, repr=False)
    domain: str | None = None
    width: int = Field(default=1920, ge=640, le=3840)
    height: int = Field(default=1080, ge=480, le=2160)
    show_wallpaper: bool = False
    use_fast_path_input: bool = True
    initial_frame_wait_s: float = Field(default=1.5, ge=0.0, le=30.0)
    chars_per_second: float = Field(default=30.0, gt=0.0)


class RemoteDriverConfig(BaseModel):
    """HTTP client settings for connecting to a remote `iris worker` daemon."""

    model_config = ConfigDict(frozen=True)

    url: str | None = None
    token: str | None = Field(default=None, repr=False)
    timeout_s: float = Field(default=30.0, gt=0.0)
    max_image_size: int | None = Field(default=None, ge=320, le=7680)
    jpeg_quality: int = Field(default=90, ge=50, le=100)
    lossless: bool = False


class TraceConfig(BaseModel):
    """Observability and visual trace artifact settings."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    output_dir: Path = Path(".iris_traces")
    save_raw_screenshots: bool = False
    max_image_size: int | None = Field(default=None, ge=320)
    async_writes: bool = False


class CacheConfig(BaseModel):
    """Visual patch cache settings for repeated script actions."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    cache_dir: Path = Path(".iris_cache")
    patch_radius_px: int = Field(default=32, ge=8)
    search_margin_ratio: float = Field(default=0.15, gt=0.0, le=1.0)
    similarity_threshold: float = Field(default=0.92, gt=0.0, le=1.0)


class IrisConfig(BaseSettings):
    """Top-level settings aggregating all Iris subsystems.

    Automatically loads `IRIS_*` environment variables and `.env` files, including nested
    fields via `__` (e.g. `IRIS_DRIVER__FAIL_SAFE__ENABLED=false`, `IRIS_MOLMO_URL=...`).
    Explicit constructor arguments always override environment and `.env` values.
    """

    model_config = SettingsConfigDict(
        env_prefix="IRIS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    grounder_kind: GrounderKind = "molmo"
    molmo_url: str = "http://127.0.0.1:8000"
    molmo_model_path: str = "allenai/MolmoPoint-GUI-8B"
    molmo_profile: MolmoProfileKind = "turbo"
    openai_grounder_url: str = "http://127.0.0.1:8080/v1"
    openai_grounder_model: str = "Hcompany/Holo1.5-3B"
    openai_grounder_preset: OpenAIGrounderPreset = "holo15"
    openai_grounder_api_key: str | None = None
    driver_kind: DriverKind = "auto"
    adb_serial: str | None = None
    adb_path: str = "adb"
    adb_server_port: int | None = Field(default=None, ge=1, le=65535)
    dry_run: bool = False
    vision_model: str | None = None
    vision_thinking_budget: int | None = Field(default=0, ge=0)
    max_grounder_drift_ratio: float = Field(default=0.18, ge=0.0, le=1.0)
    cache_dir: Path | None = None
    experience_dir: Path | None = None
    trace_dir: Path | None = None

    driver: DriverConfig = Field(default_factory=DriverConfig)
    rdp: RdpConfig = Field(default_factory=RdpConfig)
    remote: RemoteDriverConfig = Field(default_factory=RemoteDriverConfig)
    trace: TraceConfig = Field(default_factory=TraceConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    verification_policy: VerificationPolicy = "on_no_change"
    # Default 0: send only the current screenshot + full text history (saves ~65-75% image tokens)
    max_recent_screenshots: int = Field(default=0, ge=0, le=20)
    speculative_prefetch: bool = True
    default_wait_timeout_s: float = Field(default=10.0, gt=0.0)
    default_poll_interval_s: float = Field(default=0.5, gt=0.0)

    def with_overrides(
        self,
        *,
        driver_kind: DriverKind | None = None,
        adb_serial: str | None = None,
        adb_server_port: int | None = None,
        rdp_host: str | None = None,
        rdp_port: int | None = None,
        rdp_username: str | None = None,
        rdp_password: str | None = None,
        remote_url: str | None = None,
        remote_token: str | None = None,
        grounder_kind: GrounderKind | None = None,
        dry_run: bool | None = None,
        vision_thinking_budget: int | None = None,
    ) -> IrisConfig:
        """Return a copy of this config with any non-None runtime overrides applied."""
        updates: dict[str, object] = {}
        if driver_kind is not None:
            updates["driver_kind"] = driver_kind
        if adb_serial is not None:
            updates["adb_serial"] = adb_serial
        if adb_server_port is not None:
            updates["adb_server_port"] = adb_server_port
        rdp_updates: dict[str, object] = {}
        if rdp_host is not None:
            rdp_updates["host"] = rdp_host
        if rdp_port is not None:
            rdp_updates["port"] = rdp_port
        if rdp_username is not None:
            rdp_updates["username"] = rdp_username
        if rdp_password is not None:
            rdp_updates["password"] = rdp_password
        if rdp_updates:
            updates["rdp"] = self.rdp.model_copy(update=rdp_updates)
        remote_updates: dict[str, object] = {}
        if remote_url is not None:
            remote_updates["url"] = remote_url
        if remote_token is not None:
            remote_updates["token"] = remote_token
        if remote_updates:
            updates["remote"] = self.remote.model_copy(update=remote_updates)
        if grounder_kind is not None:
            updates["grounder_kind"] = grounder_kind
        if dry_run is not None and dry_run != self.dry_run:
            updates["dry_run"] = dry_run
        if vision_thinking_budget is not None:
            updates["vision_thinking_budget"] = vision_thinking_budget
        return self.model_copy(update=updates) if updates else self
