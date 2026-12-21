"""Unit tests for native MolmoPoint FastAPI serving app, grounder roundtrip, and CLI."""

from __future__ import annotations

import base64
import importlib.util
from io import BytesIO
from unittest.mock import MagicMock

import httpx
import pytest
from PIL import Image
from pytest_mock import MockerFixture
from typer.testing import CliRunner

from iris.cli.app import app as cli_app
from iris.core.errors import GroundingError
from iris.core.types import Screenshot
from iris.grounders import MolmoPointHttpGrounder
from iris.serving import (
    MolmoPredictResponse,
    PointingBackend,
    check_local_molmo_dependencies,
    create_molmo_app,
)


def _make_fake_backend(mocker: MockerFixture, *, loaded: bool = True) -> MagicMock:
    backend: MagicMock = mocker.MagicMock(spec=PointingBackend)
    backend.is_loaded = loaded
    backend.model_path = "/models/MolmoPoint-GUI-8B"
    backend.device = "cuda:0" if loaded else "unloaded"
    backend.predict.return_value = MolmoPredictResponse(
        generated_text='<points coords="1 1 512 288">red button</points>',
        points=[[1.0, 0.0, 512.0, 288.0]],
        image_size=(1024, 576),
        full_time_seconds=0.35,
        preprocess_time_seconds=0.02,
        infer_time_seconds=0.32,
        postprocess_time_seconds=0.01,
    )
    return backend


async def test_molmo_server_health_and_grounder_roundtrip(mocker: MockerFixture) -> None:
    backend = _make_fake_backend(mocker, loaded=True)
    fastapi_app = create_molmo_app(backend=backend)
    transport = httpx.ASGITransport(app=fastapi_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://molmo.local") as client:
        grounder = MolmoPointHttpGrounder("http://molmo.local", max_image_size=1024, client=client)
        assert await grounder.health_check() is True

        shot = Screenshot.from_pil(Image.new("RGB", (3840, 2160), color=(30, 30, 30)))
        result = await grounder.locate(shot, "red SUBMIT button")

    assert result.source == "model"
    assert result.point.x == pytest.approx(0.5, abs=1e-3)
    assert result.point.y == pytest.approx(0.5, abs=1e-3)
    backend.predict.assert_called_once()


async def test_molmo_server_handles_unloaded_and_invalid_image(mocker: MockerFixture) -> None:
    unloaded = _make_fake_backend(mocker, loaded=False)
    app_unloaded = create_molmo_app(backend=unloaded)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_unloaded),
        base_url="http://molmo.local",
    ) as client:
        grounder = MolmoPointHttpGrounder("http://molmo.local", client=client)
        assert await grounder.health_check() is False

        buf = BytesIO()
        Image.new("RGB", (64, 64)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        resp = await client.post("/predict", json={"prompt": "Point to x", "image_base64": b64})
        assert resp.status_code == 503

    loaded = _make_fake_backend(mocker, loaded=True)
    app_loaded = create_molmo_app(backend=loaded)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_loaded),
        base_url="http://molmo.local",
    ) as client:
        bad = await client.post(
            "/predict",
            json={"prompt": "Point to x", "image_base64": "!!!not-base64!!!"},
        )
        assert bad.status_code == 400


def test_check_local_molmo_dependencies_reports_missing_packages(mocker: MockerFixture) -> None:
    mocker.patch.object(importlib.util, "find_spec", return_value=None)
    with pytest.raises(GroundingError, match="uv sync --extra molmo-local"):
        check_local_molmo_dependencies(require_bitsandbytes=True)


def test_cli_serve_molmo_help_and_invocation(mocker: MockerFixture) -> None:
    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["serve-molmo", "--help"])
    assert help_res.exit_code == 0
    assert "--model-path" in help_res.stdout
    assert "--4bit" in help_res.stdout

    mock_run = mocker.patch("iris.cli.app.run_molmo_server")
    run_res = runner.invoke(
        cli_app,
        ["serve-molmo", "--model-path", "E:/models/Molmo", "--port", "8123", "--no-4bit"],
    )
    assert run_res.exit_code == 0
    mock_run.assert_called_once_with(
        model_path="E:/models/Molmo",
        host="127.0.0.1",
        port=8123,
        load_in_4bit=False,
        cpu_offload=True,
        max_crops=6,
        early_stop=True,
        dual_path_int4=False,
        kv_prefix_cache=False,
        quant_backend=None,
        compile_model=False,
    )

    mock_run.reset_mock()
    turbo_res = runner.invoke(
        cli_app,
        [
            "serve-molmo",
            "--model-path",
            "E:/models/Molmo-bnb4",
            "--no-cpu-offload",
            "--dual-path-int4",
            "--kv-prefix-cache",
            "--quant-backend",
            "torchao-fp8",
            "--compile",
        ],
    )
    assert turbo_res.exit_code == 0
    mock_run.assert_called_once_with(
        model_path="E:/models/Molmo-bnb4",
        host="127.0.0.1",
        port=8000,
        load_in_4bit=True,
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=True,
        kv_prefix_cache=True,
        quant_backend="torchao-fp8",
        compile_model=True,
    )


def test_cli_quantize_molmo_invocation(mocker: MockerFixture, tmp_path: object) -> None:
    runner = CliRunner()
    out_dir = str(tmp_path) + "/Molmo-bnb4"
    mock_export = mocker.patch("iris.cli.app.export_quantized_molmo", return_value=out_dir)
    res = runner.invoke(
        cli_app,
        ["quantize-molmo", "--model-path", "E:/models/Molmo", "--out", out_dir],
    )
    assert res.exit_code == 0
    assert mock_export.call_count == 1
    assert mock_export.call_args[0][0] == "E:/models/Molmo"


def test_molmo_predict_request_defaults_and_skip_modules() -> None:
    from iris.serving.molmo import _DEFAULT_4BIT_SKIP_MODULES, MolmoPredictRequest

    req = MolmoPredictRequest(prompt="Point to button", image_base64="AA==")
    assert req.max_new_tokens == 48
    assert "vit" in _DEFAULT_4BIT_SKIP_MODULES
    assert "connector" in _DEFAULT_4BIT_SKIP_MODULES
    assert "point_predictor" in _DEFAULT_4BIT_SKIP_MODULES
    assert "lm_head" in _DEFAULT_4BIT_SKIP_MODULES


def test_molmo_grounder_default_max_new_tokens() -> None:
    grounder = MolmoPointHttpGrounder("http://molmo.local")
    assert grounder._max_new_tokens == 48


def test_linux_compile_guard_on_non_linux(mocker: MockerFixture) -> None:
    from iris.serving.molmo import _apply_linux_torch_compile

    mocker.patch("iris.serving.molmo.sys.platform", "win32")
    with pytest.raises(GroundingError, match="Linux/WSL2"):
        _apply_linux_torch_compile(object(), compile_llm_linears=False)


def test_transformers_backend_warmup_runs_and_clears_prefix(mocker: MockerFixture) -> None:
    from iris.serving.molmo import TransformersMolmoBackend

    backend = TransformersMolmoBackend("allenai/MolmoPoint-GUI-8B", warmup=True)
    backend._cached_prefix = {"image_hash": "stale"}
    mock_predict = mocker.patch.object(
        backend,
        "predict",
        return_value=MolmoPredictResponse(
            generated_text="",
            points=[],
            image_size=(640, 360),
            full_time_seconds=0.1,
            preprocess_time_seconds=0.02,
            infer_time_seconds=0.07,
            postprocess_time_seconds=0.01,
        ),
    )

    backend._run_warmup()

    mock_predict.assert_called_once()
    args, kwargs = mock_predict.call_args
    assert isinstance(args[0], Image.Image)
    assert args[0].size == (640, 360)
    assert kwargs["max_new_tokens"] == 4
    assert backend._cached_prefix is None


def test_transformers_backend_warmup_swallows_errors(mocker: MockerFixture) -> None:
    from iris.serving.molmo import TransformersMolmoBackend

    backend = TransformersMolmoBackend("allenai/MolmoPoint-GUI-8B", warmup=True)
    backend._cached_prefix = {"image_hash": "stale"}
    mocker.patch.object(backend, "predict", side_effect=RuntimeError("boom"))

    backend._run_warmup()

    assert backend._cached_prefix is None
