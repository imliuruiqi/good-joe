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

from joe.cli.app import app as cli_app
from joe.core.errors import GroundingError
from joe.core.types import Screenshot
from joe.grounders import MolmoPointHttpGrounder
from joe.serving import (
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

        bad_bin = await client.post(
            "/predict/binary",
            params={"prompt": "Point to x"},
            content=b"not-an-image",
            headers={"Content-Type": "image/jpeg"},
        )
        assert bad_bin.status_code == 400

        buf = BytesIO()
        Image.new("RGB", (64, 64), color=(10, 20, 30)).save(buf, format="JPEG")
        ok_bin = await client.post(
            "/predict/binary",
            params={"prompt": "Point to x", "max_new_tokens": 32, "max_image_size": 512},
            content=buf.getvalue(),
            headers={"Content-Type": "image/jpeg"},
        )
        assert ok_bin.status_code == 200
        assert ok_bin.json()["points"] == [[1.0, 0.0, 512.0, 288.0]]


def test_check_local_molmo_dependencies_reports_missing_packages(mocker: MockerFixture) -> None:
    mocker.patch.object(importlib.util, "find_spec", return_value=None)
    with pytest.raises(GroundingError) as exc_info:
        check_local_molmo_dependencies(require_bitsandbytes=True)
    msg = str(exc_info.value)
    assert "torchvision" in msg
    assert "pytorch.org" in msg
    assert "good-joe[molmo-local]" in msg
    assert "uv sync --extra molmo-local" in msg


def test_ensure_cuda_available_distinguishes_cpu_only_and_driver_errors(
    mocker: MockerFixture,
) -> None:
    import sys
    import types

    from joe.serving.molmo_backend import TransformersMolmoBackend
    from joe.serving.molmo_kernels import ensure_cuda_available

    fake_cpu_torch = types.SimpleNamespace(
        __version__="2.16.0",
        version=types.SimpleNamespace(cuda=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    mocker.patch.dict(sys.modules, {"torch": fake_cpu_torch})
    with pytest.raises(GroundingError, match=r"CPU-only PyTorch.*pytorch\.org"):
        ensure_cuda_available("4-bit NF4 quantization", allow_no_4bit_hint=True)

    backend = TransformersMolmoBackend("allenai/MolmoPoint-GUI-8B")
    with pytest.raises(GroundingError, match=r"pre-quantized.*CPU-only PyTorch"):
        backend._build_quant_config(use_cuda=False, is_prequantized=True)

    fake_cuda_torch = types.SimpleNamespace(
        __version__="2.11.0+cu128",
        version=types.SimpleNamespace(cuda="12.8"),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    mocker.patch.dict(sys.modules, {"torch": fake_cuda_torch})
    with pytest.raises(GroundingError, match=r"built for CUDA 12\.8"):
        ensure_cuda_available("4-bit NF4 quantization")


def test_cli_serve_molmo_help_and_invocation(mocker: MockerFixture) -> None:
    from joe.core.config import JoeConfig

    mocker.patch("joe.cli.serving.load_config", return_value=JoeConfig(_env_file=None))
    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["serve-molmo", "--help"])
    assert help_res.exit_code == 0
    assert "--model-path" in help_res.stdout
    assert "--profile" in help_res.stdout

    mock_run = mocker.patch("joe.cli.serving.run_molmo_server")
    run_res = runner.invoke(
        cli_app,
        ["serve-molmo", "--model-path", "/models/Molmo", "--port", "8123", "--no-4bit"],
    )
    assert run_res.exit_code == 0
    mock_run.assert_called_once_with(
        model_path="/models/Molmo",
        host="127.0.0.1",
        port=8123,
        load_in_4bit=False,
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=True,
        kv_prefix_cache=True,
        quant_backend="none",
        compile_model=False,
    )

    mock_run.reset_mock()
    turbo_res = runner.invoke(
        cli_app,
        [
            "serve-molmo",
            "-m",
            "/models/Molmo-bnb4",
            "--profile",
            "turbo",
        ],
    )
    assert turbo_res.exit_code == 0
    mock_run.assert_called_once_with(
        model_path="/models/Molmo-bnb4",
        host="127.0.0.1",
        port=8000,
        load_in_4bit=True,
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=True,
        kv_prefix_cache=True,
        quant_backend="bnb4",
        compile_model=False,
    )

    mock_run.reset_mock()
    fp8_res = runner.invoke(
        cli_app,
        ["serve-molmo", "-m", "/models/Molmo", "-P", "fp8", "--host", "0.0.0.0"],
    )
    assert fp8_res.exit_code == 0
    mock_run.assert_called_once_with(
        model_path="/models/Molmo",
        host="0.0.0.0",
        port=8000,
        load_in_4bit=False,
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=False,
        kv_prefix_cache=False,
        quant_backend="torchao-fp8",
        compile_model=True,
    )

    bad_res = runner.invoke(cli_app, ["serve-molmo", "--profile", "invalid"])
    assert bad_res.exit_code != 0


def test_cli_quantize_molmo_invocation(mocker: MockerFixture, tmp_path: object) -> None:
    runner = CliRunner()
    out_dir = str(tmp_path) + "/Molmo-bnb4"
    mock_export = mocker.patch("joe.cli.serving.export_quantized_molmo", return_value=out_dir)
    res = runner.invoke(
        cli_app,
        ["quantize-molmo", "--model-path", "/models/Molmo", "--out", out_dir],
    )
    assert res.exit_code == 0
    assert mock_export.call_count == 1
    assert mock_export.call_args[0][0] == "/models/Molmo"


def test_molmo_predict_request_defaults_and_skip_modules() -> None:
    from joe.serving.molmo import _DEFAULT_4BIT_SKIP_MODULES, MolmoPredictRequest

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
    from joe.serving.molmo import _apply_linux_torch_compile

    mocker.patch("joe.serving.molmo.sys.platform", "win32")
    with pytest.raises(GroundingError, match="Linux/WSL2"):
        _apply_linux_torch_compile(object(), compile_llm_linears=False)


async def test_molmo_server_stats_endpoint_and_timing_headers(mocker: MockerFixture) -> None:
    backend = _make_fake_backend(mocker, loaded=True)
    backend.predict.side_effect = [
        MolmoPredictResponse(
            generated_text='<points coords="1 1 512 288">btn</points>',
            points=[[1.0, 0.0, 512.0, 288.0]],
            image_size=(1024, 576),
            full_time_seconds=0.45,
            preprocess_time_seconds=0.02,
            infer_time_seconds=0.42,
            postprocess_time_seconds=0.01,
            kv_cache_hit=False,
        ),
        MolmoPredictResponse(
            generated_text='<points coords="1 1 300 200">btn2</points>',
            points=[[1.0, 0.0, 300.0, 200.0]],
            image_size=(1024, 576),
            full_time_seconds=0.26,
            preprocess_time_seconds=0.015,
            infer_time_seconds=0.24,
            postprocess_time_seconds=0.005,
            kv_cache_hit=True,
        ),
    ]
    fastapi_app = create_molmo_app(backend=backend)
    transport = httpx.ASGITransport(app=fastapi_app)

    buf = BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    async with httpx.AsyncClient(transport=transport, base_url="http://molmo.local") as client:
        r1 = await client.post(
            "/predict",
            json={"prompt": "Point to Save", "image_base64": b64},
            headers={"X-Request-Id": "req-001"},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Request-Id"] == "req-001"
        assert float(r1.headers["X-Process-Time-Ms"]) >= 0.0
        assert r1.headers["X-Infer-Time-Ms"] == "420.00"
        assert r1.headers["X-KV-Cache-Hit"] == "false"

        r2 = await client.post("/predict", json={"prompt": "Point to Cancel", "image_base64": b64})
        assert r2.status_code == 200
        assert r2.headers["X-KV-Cache-Hit"] == "true"

        r_bad = await client.post(
            "/predict", json={"prompt": "bad", "image_base64": "!!!not-base64!!!"}
        )
        assert r_bad.status_code == 400

        stats_resp = await client.get("/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["total_requests"] == 3
        assert stats["success_requests"] == 2
        assert stats["error_requests"] == 1
        assert stats["kv_cache_hits"] == 1
        assert stats["kv_cache_misses"] == 1
        assert stats["kv_cache_hit_rate"] == pytest.approx(0.5)
        assert stats["infer_latency"]["count"] == 2
        assert stats["infer_latency"]["min_ms"] == pytest.approx(240.0)
        assert stats["infer_latency"]["max_ms"] == pytest.approx(420.0)
        assert len(stats["recent_requests"]) == 3
        assert stats["recent_requests"][0]["status"] == 400
        assert stats["recent_requests"][2]["request_id"] == "req-001"

        reset_resp = await client.post("/stats/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["total_requests"] == 0


async def test_molmo_server_max_body_size_and_telemetry_exclude(mocker: MockerFixture) -> None:
    from joe.serving.molmo import _exclude_telemetry_scope

    assert _exclude_telemetry_scope({"path": "/health"}) is True
    assert _exclude_telemetry_scope({"path": "/stats"}) is True
    assert _exclude_telemetry_scope({"path": "/stats/reset"}) is True
    assert _exclude_telemetry_scope({"path": "/predict"}) is False

    backend = _make_fake_backend(mocker, loaded=True)
    app_limited = create_molmo_app(backend=backend, max_body_size=128)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_limited),
        base_url="http://molmo.local",
    ) as client:
        oversized = await client.post(
            "/predict",
            json={"prompt": "Point to x", "image_base64": "A" * 512},
        )
        assert oversized.status_code == 413


def test_uvicorn_log_config_unifies_uvicorn_and_joe_serving() -> None:
    from joe.serving.molmo import _build_uvicorn_log_config

    cfg = _build_uvicorn_log_config()
    fmt = cfg["formatters"]["unified"]
    assert fmt["()"] == "uvicorn.logging.DefaultFormatter"
    assert "%(asctime)s" in fmt["fmt"]
    assert "%(levelprefix)s" in fmt["fmt"]
    loggers = cfg["loggers"]
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "joe.serving"):
        assert name in loggers
        assert loggers[name]["handlers"] == ["default"]
        assert loggers[name]["propagate"] is False


def test_transformers_backend_warmup_runs_and_clears_prefix(mocker: MockerFixture) -> None:
    from joe.serving.molmo import TransformersMolmoBackend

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
    from joe.serving.molmo import TransformersMolmoBackend

    backend = TransformersMolmoBackend("allenai/MolmoPoint-GUI-8B", warmup=True)
    backend._cached_prefix = {"image_hash": "stale"}
    mocker.patch.object(backend, "predict", side_effect=RuntimeError("boom"))

    backend._run_warmup()

    assert backend._cached_prefix is None


async def test_molmo_server_prefill_cached_and_batch_roundtrip(mocker: MockerFixture) -> None:
    from joe.serving import (
        MolmoBatchItemResponse,
        MolmoBatchPredictResponse,
        MolmoPrefillResponse,
    )

    backend = _make_fake_backend(mocker, loaded=True)
    backend.prefill_image = MagicMock(
        return_value=MolmoPrefillResponse(
            image_hash="hash-abc",
            image_size=(1024, 576),
            prefix_len=983,
            kv_cache_hit=False,
            prefill_time_seconds=0.18,
        )
    )
    backend.predict_cached = MagicMock(
        return_value=MolmoPredictResponse(
            generated_text="<points>ok</points>",
            points=[[1.0, 0.0, 512.0, 288.0]],
            image_size=(1024, 576),
            full_time_seconds=0.16,
            preprocess_time_seconds=0.001,
            infer_time_seconds=0.155,
            postprocess_time_seconds=0.004,
            kv_cache_hit=True,
            image_hash="hash-abc",
        )
    )
    backend.predict_batch = MagicMock(
        return_value=MolmoBatchPredictResponse(
            results=[
                MolmoBatchItemResponse(
                    prompt="Point to A",
                    generated_text="<points>A</points>",
                    points=[[1.0, 0.0, 256.0, 144.0]],
                ),
                MolmoBatchItemResponse(
                    prompt="Point to B",
                    generated_text="<points>B</points>",
                    points=[[1.0, 0.0, 768.0, 432.0]],
                ),
            ],
            image_size=(1024, 576),
            full_time_seconds=0.32,
            preprocess_time_seconds=0.001,
            infer_time_seconds=0.31,
            postprocess_time_seconds=0.009,
            kv_cache_hit=True,
            image_hash="hash-abc",
        )
    )

    fastapi_app = create_molmo_app(backend=backend)
    transport = httpx.ASGITransport(app=fastapi_app)
    shot = Screenshot.from_pil(Image.new("RGB", (1920, 1080), color=(20, 40, 60)))

    async with httpx.AsyncClient(transport=transport, base_url="http://molmo.local") as client:
        grounder = MolmoPointHttpGrounder("http://molmo.local", max_image_size=1024, client=client)

        # 1. Speculative prefetch + zero-upload cached locate
        prefetched_hash = await grounder.prefetch(shot)
        assert prefetched_hash == "hash-abc"
        res = await grounder.locate(shot, "OK button")
        assert res.point.x == pytest.approx(0.5, abs=1e-3)
        backend.prefill_image.assert_called_once()
        backend.predict_cached.assert_called_once()
        backend.predict.assert_not_called()

        # 2. Cached batch locate (uses prefetched image_hash, zero image upload)
        batch_res = await grounder.locate_batch(shot, ["A", "B"])
        assert len(batch_res) == 2
        assert batch_res[0].point.x == pytest.approx(0.25, abs=1e-3)
        assert batch_res[1].point.x == pytest.approx(0.75, abs=1e-3)
        backend.predict_batch.assert_called_once()

        # 3. Cache miss (404) transparently falls back to /predict/binary
        backend.predict_cached.return_value = None
        fallback_res = await grounder.locate(shot, "Retry button")
        assert fallback_res.point.x == pytest.approx(0.5, abs=1e-3)
        backend.predict.assert_called_once()


def test_fast_item_logit_state_enforces_molmo_grammar() -> None:
    import types

    torch = pytest.importorskip("torch")

    from joe.serving.molmo_decode import FastItemLogitState

    bounds = types.SimpleNamespace(
        patch_start=100,
        patch_end=111,
        no_more_points_token_id=110,
        subpatch_start=111,
        subpatch_end=115,
        location_start=115,
        location_end=124,
        n_locations=9,
    )
    state = FastItemLogitState(
        bounds,
        prevent_repeats=True,
        force_patch_sorted=True,
        force_subpatch_sorted=True,
    )

    # Normal text token -> mask subpatch & location, keep vocab & patch
    scores = torch.zeros(130)
    state.mask_scores(scores, 42)
    assert torch.isinf(scores[111:124]).all()
    assert (scores[100:111] == 0).all()

    # Patch token -> ONLY subpatch tokens allowed
    scores = torch.zeros(130)
    state.mask_scores(scores, 105)
    assert torch.isinf(scores[:111]).all()
    assert (scores[111:115] == 0).all()
    assert torch.isinf(scores[115:]).all()

    # Subpatch token -> ONLY location tokens allowed
    scores = torch.zeros(130)
    state.mask_scores(scores, 112)
    assert torch.isinf(scores[:115]).all()
    assert (scores[115:124] == 0).all()
    assert torch.isinf(scores[124:]).all()

    # Location token completes point -> next patch must be >= 105
    scores = torch.zeros(130)
    state.mask_scores(scores, 118)
    assert torch.isinf(scores[100:105]).all()
    assert (scores[105:111] == 0).all()

    # No-more-points token -> mask ALL point tokens
    scores = torch.zeros(130)
    state.mask_scores(scores, 110)
    assert torch.isinf(scores[100:124]).all()
