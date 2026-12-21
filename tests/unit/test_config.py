"""Unit tests for pydantic-settings powered IrisConfig."""

from __future__ import annotations

from pathlib import Path

import pytest

from iris.core.config import IrisConfig


def test_iris_config_reads_env_and_nested_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IRIS_MOLMO_URL", "http://127.0.0.1:9001")
    monkeypatch.setenv("IRIS_VISION_MODEL", "google-gla:gemini-2.5-flash")
    monkeypatch.setenv("IRIS_VERIFICATION_POLICY", "always")
    monkeypatch.setenv("IRIS_DRIVER__POST_ACTION_DELAY_S", "0.2")
    monkeypatch.setenv("IRIS_DRIVER__FAIL_SAFE__CORNER_MARGIN_PX", "16")

    cfg = IrisConfig()
    assert cfg.molmo_url == "http://127.0.0.1:9001"
    assert cfg.vision_model == "google-gla:gemini-2.5-flash"
    assert cfg.verification_policy == "always"
    assert cfg.driver.post_action_delay_s == pytest.approx(0.2)
    assert cfg.driver.fail_safe.corner_margin_px == 16

    # Explicit kwargs override environment variables
    override = IrisConfig(molmo_url="http://custom:8080", verification_policy="never")
    assert override.molmo_url == "http://custom:8080"
    assert override.verification_policy == "never"


def test_iris_config_loads_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "IRIS_MOLMO_URL=http://dotenv-host:8000\n"
        "IRIS_CACHE_DIR=.custom_cache\n"
        "UNRELATED_API_KEY=ignored_by_iris_config\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for var in ("IRIS_MOLMO_URL", "IRIS_CACHE_DIR", "IRIS_VISION_MODEL"):
        monkeypatch.delenv(var, raising=False)

    cfg = IrisConfig()
    assert cfg.molmo_url == "http://dotenv-host:8000"
    assert cfg.cache_dir == Path(".custom_cache")
