"""Unit tests for ZoomInGrounder two-stage coarse-to-fine coordinate mapping."""

from __future__ import annotations

import pytest
from PIL import Image

from iris.core.protocols import Grounder
from iris.core.types import GroundingResult, NormalizedPoint, Screenshot
from iris.grounders import ZoomInGrounder
from tests.unit.conftest import GrounderFactory


async def test_zoom_in_grounder_maps_cropped_refinement_back_to_global_coords(
    make_grounder: GrounderFactory,
) -> None:
    shot = Screenshot.from_pil(Image.new("RGB", (3840, 2160), color=(20, 20, 20)))
    inner = make_grounder(
        side_effect=[
            GroundingResult(point=NormalizedPoint(x=0.5, y=0.5), source="model"),
            GroundingResult(point=NormalizedPoint(x=0.75, y=0.25), source="model"),
        ]
    )
    zoom = ZoomInGrounder(inner, crop_ratio=0.4)
    assert isinstance(zoom, Grounder)

    res = await zoom.locate(shot, "tiny icon")
    assert inner.locate.await_count == 2
    first_shot: Screenshot = inner.locate.await_args_list[0].args[0]
    second_shot: Screenshot = inner.locate.await_args_list[1].args[0]
    assert (first_shot.width, first_shot.height) == (3840, 2160)
    assert (second_shot.width, second_shot.height) == (round(3840 * 0.4), round(2160 * 0.4))
    assert res.point.x == pytest.approx(0.6, abs=1e-4)
    assert res.point.y == pytest.approx(0.4, abs=1e-4)
    assert res.box is not None


async def test_zoom_in_grounder_edge_clamping_and_hint_shortcut(
    make_grounder: GrounderFactory,
) -> None:
    shot = Screenshot.from_pil(Image.new("RGB", (2000, 1000)))
    inner = make_grounder(NormalizedPoint(x=0.5, y=0.5))
    zoom = ZoomInGrounder(inner, crop_ratio=0.3, skip_coarse_if_hint=True)

    res = await zoom.locate(shot, "top-left logo", hint=NormalizedPoint(x=0.02, y=0.02))
    assert inner.locate.await_count == 1
    assert res.point.x == pytest.approx(0.15, abs=1e-4)
    assert res.point.y == pytest.approx(0.15, abs=1e-4)
