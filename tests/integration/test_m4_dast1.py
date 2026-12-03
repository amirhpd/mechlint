"""M4 on the real robot: does DAST-1's URDF still describe its CATIA parts?

Every joint of the 6-DOF arm is checked at both ends against the STEP files the
parts were exported as. Eleven of the twelve ends sit exactly on their bores. The
twelfth is pinned here as a finding, not a tolerance: in ``link_1.stp`` the joint_3
bore is at x = +1.5 mm, where the URDF puts the axis at x = 0. Joint-to-joint
spacing barely notices (137.000 against 137.008 mm) -- the axis offset is what
shows it, which is why drift measures offsets and reports spacing beside them.

The stale base_link inertial PROVENANCE.md describes is the other pinned
finding: 291.9 g in the URDF, 588.3 g from today's base_1.stl.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mechlint.cli.main import app
from mechlint.core.checks import Severity
from mechlint.core.config import MechlintConfig
from mechlint.core.drift import DriftReport, drift
from mechlint.core.urdf import PackageResolver, RobotModel

pytest.importorskip("build123d", reason="needs the optional [step] extra")

runner = CliRunner()

LINKS_WITH_STEP = {
    "base_link",
    "base_2_link",
    "link_1",
    "link_2",
    "link_3",
    "link_4",
    "link_5",
    "tip_link",
}


@pytest.fixture(scope="module")
def config(dast1_dir: Path) -> MechlintConfig:
    return MechlintConfig.from_yaml(dast1_dir / "mechlint.yaml")


@pytest.fixture(scope="module")
def model(config: MechlintConfig) -> RobotModel:
    resolver = PackageResolver(
        {name: config.resolve(path) for name, path in config.robot.package_paths.items()}
    )
    return RobotModel.load(
        config.description_path,
        xacro_args=config.robot.xacro_args,
        resolver=resolver,
        model_scale=float(config.robot.model_scale),
    )


@pytest.fixture(scope="module")
def report(model: RobotModel, config: MechlintConfig) -> DriftReport:
    return drift(model, config)


def test_every_part_has_its_step_and_they_are_the_same_parts(report: DriftReport) -> None:
    """PROVENANCE.md says each .stp is the .stl of the same name, in the same frame."""
    assert {part.link for part in report.parts} == LINKS_WITH_STEP
    assert all(part.same_part for part in report.parts)
    assert max(part.bounds_error_mm or 0.0 for part in report.parts) < 0.05
    assert "D007" not in {f.check for f in report.findings}


def test_every_joint_end_finds_its_bore(report: DriftReport) -> None:
    assert len(report.axes) == 12  # six joints, two ends each
    assert report.unmatched == []


def test_eleven_ends_sit_on_their_bores(report: DriftReport) -> None:
    on = [a for a in report.axes if (a.joint, a.side) != ("joint_3", "parent")]

    assert len(on) == 11
    assert all(a.offset_mm == pytest.approx(0.0, abs=1e-6) for a in on)


def test_the_joint_3_bore_in_link_1_is_off_by_one_and_a_half_millimetres(
    report: DriftReport,
) -> None:
    axis = next(a for a in report.axes if (a.joint, a.side) == ("joint_3", "parent"))

    assert axis.part == "link_1.stp"
    assert axis.offset_mm == pytest.approx(1.5, abs=1e-6)
    assert axis.offset_xyz_mm == pytest.approx((1.5, 0.0, 0.0), abs=1e-6)
    # The joint origin that would agree with the CAD, in decimetres like the rest.
    assert axis.cad_xyz == pytest.approx((0.015, -0.084, 1.37), abs=1e-9)
    assert axis.ok is False

    (finding,) = [f for f in report.findings if f.check == "D001"]
    assert finding.severity is Severity.FAIL
    assert finding.subject == "joint_3 in link_1.stp"


def test_spacing_hides_what_the_offset_shows(report: DriftReport) -> None:
    (spacing,) = report.spacings

    assert spacing.link == "link_1"
    assert spacing.joints == ("joint_2", "joint_3")
    assert spacing.urdf_mm == pytest.approx(137.0)
    assert spacing.cad_mm == pytest.approx(137.0082, abs=1e-4)


def test_the_stale_base_inertial_is_reported_and_nothing_else(report: DriftReport) -> None:
    stale = [m for m in report.masses if not m.ok]
    (finding,) = [f for f in report.findings if f.check == "D005"]

    assert [m.link for m in stale] == ["base_link"]
    assert stale[0].urdf_mass_kg == pytest.approx(0.291878)
    assert stale[0].computed_mass_kg == pytest.approx(0.588284, abs=1e-6)
    assert stale[0].convex_hull
    # Nothing carries the base, so this is a warning; the STEP gives the closed figure.
    assert finding.severity is Severity.WARN
    assert stale[0].step_mass_kg == pytest.approx(0.1327, abs=1e-4)


def test_every_geometry_file_is_hashed_relative_to_the_project(report: DriftReport) -> None:
    paths = {f.path for f in report.files}

    assert len(paths) == 16  # 8 STL + 8 STEP; the kinect is a box
    assert "meshes/link_1.stl" in paths and "meshes/link_1.stp" in paths
    assert all(not p.startswith("/") for p in paths)  # a baseline compares across machines


def test_the_fixture_is_its_own_baseline(
    model: RobotModel, config: MechlintConfig, report: DriftReport, tmp_path: Path
) -> None:
    baseline = tmp_path / "mechlint-drift.json"
    baseline.write_text(report.model_dump_json())

    again = drift(model, config, baseline=baseline)

    assert again.changes == []
    assert "D006" not in again.skipped


def test_the_cli_and_check_agree(dast1_dir: Path) -> None:
    config = str(dast1_dir / "mechlint.yaml")
    alone = runner.invoke(app, ["drift", "-c", config, "-f", "json"])
    everything = runner.invoke(app, ["check", "-c", config, "-f", "json"])

    assert alone.exit_code == everything.exit_code == 1
    assert (
        json.loads(alone.output)["findings"] == json.loads(everything.output)["drift"]["findings"]
    )
