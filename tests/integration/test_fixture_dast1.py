"""The pinned DAST-1 fixture is the thing every later milestone is measured against.

These tests do not check mechlint's own logic so much as the fixture's integrity:
if the geometry or the chain silently changes, the M1 and M2 expectations built
on top of it become fiction. See tests/fixtures/dast1/PROVENANCE.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yourdfpy

from mechlint.core import units
from mechlint.core.config import MechlintConfig
from mechlint.core.geometry import mass_properties

PLA_DENSITY = 1240.0

#: Recorded from these exact bytes with trimesh 5.1.0. Meshes are in millimetres.
#: (watertight, volume cm^3 or None, extents mm)
MESH_BASELINE = {
    "base_1.stl": (False, None, (168.337, 208.337, 94.000)),
    "base_2.stl": (True, 42.742, (26.000, 86.000, 90.000)),
    "link_1.stl": (True, 190.575, (33.000, 82.700, 213.000)),
    "link_2.stl": (False, None, (63.500, 65.200, 159.500)),
    "link_3.stl": (False, None, (26.000, 76.000, 177.000)),
    "link_4.stl": (False, None, (58.000, 57.750, 48.000)),
    "link_5.stl": (True, 40.781, (26.000, 76.000, 86.000)),
    "tip.stl": (True, 49.014, (65.331, 56.578, 167.064)),
}

#: Link origins in base_link at all-zero joints, in URDF units (decimetres).
FK_ZERO = {
    "base_link": (0.0, 0.0, 0.0),
    "base_2_link": (0.0, 0.0, 1.685),
    "link_1": (0.0, 0.0, 1.685),
    "link_2": (0.0, -0.084, 3.055),
    "link_3": (-0.2725, -0.168, 4.115),
    "link_4": (-0.2725, -0.168, 5.025),
    "link_5": (-0.2975, -0.1505, 4.755),
    "tip_link": (-0.2975, -0.1505, 5.465),
    "tip": (-0.2975, -0.1505, 7.131),
}

#: Each joint's drive stall torque at its own supply, real N*m, as the xacro states it.
#: The URDF declares ten times these (effort_scale), because the model is in decimetres.
STALL_NM = {
    "joint_1": 2.36,
    "joint_2": 11.04,
    "joint_3": 11.04,
    "joint_4": 1.10,
    "joint_5": 1.10,
    "joint_6": 1.10,
}


def test_the_fixture_is_complete(dast1_dir: Path) -> None:
    for name in ("dast1.urdf", "mechlint.yaml", "PROVENANCE.md"):
        assert (dast1_dir / name).is_file(), name
    for name in ("description.urdf.xacro", "control.xacro", "inertials.xacro"):
        assert (dast1_dir / "urdf" / name).is_file(), name
    stls = sorted(p.stem for p in (dast1_dir / "meshes").glob("*.stl"))
    stps = sorted(p.stem for p in (dast1_dir / "meshes").glob("*.stp"))
    assert len(stls) == 8
    assert stps == stls  # every part has its STEP, for drift


def test_no_absolute_paths_leaked_into_the_expanded_urdf(dast1_urdf: Path) -> None:
    """The fixture has to work on a machine that has never heard of dast_1."""
    text = dast1_urdf.read_text()
    assert "/home/" not in text
    assert "/opt/ros" not in text


@pytest.mark.parametrize("name", sorted(MESH_BASELINE))
def test_mesh_baseline_still_holds(dast1_dir: Path, name: str) -> None:
    watertight, volume_cm3, extents_mm = MESH_BASELINE[name]
    mp = mass_properties(dast1_dir / "meshes" / name, scale=units.MM, density_kg_m3=PLA_DENSITY)

    assert mp.watertight is watertight
    assert mp.convex_hull_fallback is not watertight
    assert mp.extents_m == pytest.approx(tuple(e * units.MM for e in extents_mm), abs=1e-5)

    if volume_cm3 is not None:
        assert mp.volume_m3 * 1e6 == pytest.approx(volume_cm3, abs=1e-3)
        # Solid PLA: an upper bound on the printed shell, before infill.
        assert mp.mass_kg == pytest.approx(volume_cm3 * 1e-6 * PLA_DENSITY, rel=1e-3)


def test_four_meshes_are_not_watertight(dast1_dir: Path) -> None:
    """The reason this robot is a good fixture: M001 has something to find."""
    open_meshes = {
        p.name
        for p in sorted((dast1_dir / "meshes").glob("*.stl"))
        if not mass_properties(p, scale=units.MM).watertight
    }
    assert open_meshes == {"base_1.stl", "link_2.stl", "link_3.stl", "link_4.stl"}


def _load_urdf(dast1_dir: Path) -> yourdfpy.URDF:
    def resolve(fname: str) -> str:
        return str(dast1_dir / fname.removeprefix("package://description/"))

    return yourdfpy.URDF.load(str(dast1_dir / "dast1.urdf"), filename_handler=resolve)


def test_the_chain_is_the_one_the_plan_describes(dast1_dir: Path) -> None:
    urdf = _load_urdf(dast1_dir)

    assert urdf.robot.name == "dast_1"
    assert urdf.actuated_joint_names == [f"joint_{i}" for i in range(1, 7)]
    for name in FK_ZERO:
        assert name in urdf.link_map


def test_forward_kinematics_at_zero(dast1_dir: Path) -> None:
    urdf = _load_urdf(dast1_dir)
    urdf.update_cfg(np.zeros(6))

    for link, expected in FK_ZERO.items():
        origin = urdf.get_transform(link, "base_link")[:3, 3]
        assert origin == pytest.approx(expected, abs=1e-6), link


def test_the_model_is_in_decimetres(dast1_dir: Path) -> None:
    """7.14 URDF units of reach is 0.714 m only if one unit is a decimetre. Nothing in
    the URDF itself says so -- which is exactly what check U001 is for."""
    urdf = _load_urdf(dast1_dir)
    urdf.update_cfg(np.zeros(6))
    reach_units = float(np.linalg.norm(urdf.get_transform("tip", "base_link")[:3, 3]))

    assert reach_units == pytest.approx(7.138790, abs=1e-6)

    scale = MechlintConfig.from_yaml(dast1_dir / "mechlint.yaml").robot.model_scale
    low, high = units.PLAUSIBLE_REACH_M
    assert low < reach_units * float(scale) < high
    assert not low < reach_units < high  # unscaled, it is out of the plausible band


def test_every_link_takes_its_inertial_from_inertials_xacro(dast1_dir: Path) -> None:
    """No placeholders left: each link with geometry calls its generated macro, so the
    tensors are mechlint's own numbers, not the old ixx = iyy = izz = 1.0."""
    text = (dast1_dir / "dast1.urdf").read_text()
    assert 'ixx="1.0"' not in text

    urdf = _load_urdf(dast1_dir)
    massive = {name for name, link in urdf.link_map.items() if link.inertial is not None}
    assert massive == {
        "base_link", "base_2_link", "link_1", "link_2", "link_3", "link_4", "link_5",
        "tip_link", "kinect_link",
    }  # fmt: skip
    assert urdf.link_map["kinect_link"].inertial.mass == pytest.approx(0.5)


def test_effort_limits_are_scaled_stall_torques(dast1_dir: Path) -> None:
    """U007 fodder: effort x model_scale must equal the stall torque, which is what the
    xacro's effort_scale = 10 achieves on this decimetre model."""
    urdf = _load_urdf(dast1_dir)
    scale = float(MechlintConfig.from_yaml(dast1_dir / "mechlint.yaml").robot.model_scale)

    for joint, stall in STALL_NM.items():
        effort = urdf.joint_map[joint].limit.effort
        assert effort * scale == pytest.approx(stall, abs=1e-9), joint
