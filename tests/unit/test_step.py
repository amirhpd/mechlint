"""Reading cylinder axes out of STEP: the one thing a mesh cannot tell drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mechlint.core import step


def test_an_axis_has_no_sense() -> None:
    """A bore read from either end is the same bore."""
    assert step.canonical_direction(np.array([0.0, -2.0, 0.0])) == pytest.approx([0, 1, 0])
    assert step.canonical_direction(np.array([0.0, 0.0, 3.0])) == pytest.approx([0, 0, 1])
    assert step.canonical_direction(np.array([-1.0, 1.0, 0.0])) == pytest.approx(
        [np.sqrt(0.5), -np.sqrt(0.5), 0]
    )


def test_half_faces_and_a_counterbore_are_one_axis() -> None:
    """CAD splits a bore into two half-faces, and a counterbore adds a second radius on
    the same line. To a joint, all of that is one axis."""
    y = np.array([0.0, 1.0, 0.0])
    axes = step.group_axes(
        [
            (np.array([1.5, 10.0, 137.0]), y, 4.0),  # one half of the bore
            (np.array([1.5, -20.0, 137.0]), -y, 4.0),  # the other half, read the other way
            (np.array([1.5, 0.0, 137.0]), y, 5.55),  # the counterbore
            (np.array([0.0, 0.0, 0.0]), y, 2.5),  # a different bore
            (np.array([1.5, 0.0, 137.0]), np.array([0.0, 0.0, 1.0]), 2.0),  # crossing, not same
        ]
    )

    assert len(axes) == 3
    bore = next(
        axis for axis in axes if axis.point_mm[2] == pytest.approx(137.0) and axis.faces > 1
    )
    assert bore.radii_mm == [4.0, 5.55]
    assert bore.faces == 3
    assert bore.point_mm == pytest.approx((1.5, 0.0, 137.0))  # foot of the perpendicular


def test_a_missing_file_is_named() -> None:
    with pytest.raises(FileNotFoundError, match="nope.step"):
        step.read_step(Path("nope.step"))


def test_a_real_step_part_gives_its_bores(tmp_path: Path) -> None:
    pytest.importorskip("build123d", reason="needs the optional [step] extra")
    from tests.unit.cad_builder import BORE_RADIUS_MM, write_parts

    part = step.read_step(write_parts(tmp_path) / "arm.step")

    assert part.bounds_mm[0] == pytest.approx((-10, -10, -10), abs=1e-3)
    assert part.bounds_mm[1] == pytest.approx((10, 10, 110), abs=1e-3)
    bores = sorted(part.axes, key=lambda axis: axis.point_mm[2])
    assert [axis.point_mm[2] for axis in bores] == pytest.approx([0.0, 100.0], abs=1e-6)
    assert all(axis.direction == pytest.approx((0, 1, 0)) for axis in bores)
    assert all(axis.radii_mm == [BORE_RADIUS_MM] for axis in bores)
