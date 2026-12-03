"""drift on a small arm made in build123d: every check with exactly one thing wrong."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mechlint.cli.main import app
from mechlint.core import step
from mechlint.core.checks import Severity
from mechlint.core.config import MechlintConfig
from mechlint.core.drift import DriftError, drift
from mechlint.core.inertia import compute_inertia
from mechlint.core.urdf import RobotModel
from tests.unit.cad_builder import arm_urdf, write_parts

pytest.importorskip("build123d", reason="needs the optional [step] extra")

runner = CliRunner()


@pytest.fixture(scope="module")
def cad(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The parts, exported once: OCCT is the slow part of these tests."""
    return write_parts(tmp_path_factory.mktemp("cad"))


@pytest.fixture
def meshes(cad: Path, tmp_path: Path) -> Path:
    """A private copy, for the tests that change a file."""
    return Path(shutil.copytree(cad, tmp_path / "meshes"))


def _model(path: Path) -> RobotModel:
    return RobotModel.load(path)


def _config(directory: Path, urdf: Path, **extra: object) -> MechlintConfig:
    body = {
        "robot": {"description": urdf.name},
        "materials": {"default": {"material": "pla", "infill": 1.0}},
        **extra,
    }
    path = directory / "mechlint.yaml"
    path.write_text(yaml.safe_dump(body))
    return MechlintConfig.from_yaml(path)


def _ids(report: object, severity: Severity | None = None) -> list[str]:
    return [
        f.check
        for f in report.findings  # type: ignore[attr-defined]
        if severity is None or f.severity is severity
    ]


# --------------------------------------------------------------------------- D001


def test_a_urdf_that_matches_its_cad_passes(cad: Path, tmp_path: Path) -> None:
    report = drift(_model(arm_urdf(tmp_path, cad)))

    assert report.ok
    assert _ids(report) == []
    # Two joints, each at both of its ends.
    assert [(a.joint, a.side) for a in report.axes] == [
        ("j1", "parent"),
        ("j1", "child"),
        ("j2", "parent"),
        ("j2", "child"),
    ]
    assert all(a.found and a.ok for a in report.axes)
    assert all(a.offset_mm == pytest.approx(0.0, abs=1e-6) for a in report.axes)
    assert all(part.same_part for part in report.parts)


def test_a_joint_origin_two_millimetres_off_its_bore_fails(cad: Path, tmp_path: Path) -> None:
    report = drift(_model(arm_urdf(tmp_path, cad, j2="0 0 0.102")))
    parent = next(a for a in report.axes if a.joint == "j2" and a.side == "parent")
    child = next(a for a in report.axes if a.joint == "j2" and a.side == "child")

    assert not report.ok
    assert parent.offset_mm == pytest.approx(2.0, abs=1e-6)
    assert parent.offset_xyz_mm == pytest.approx((0, 0, -2.0), abs=1e-6)
    # The fix, in the URDF's own terms: where <origin xyz> would agree with the CAD.
    assert parent.cad_xyz == pytest.approx((0, 0, 0.1), abs=1e-9)
    assert child.ok  # the hand's own frame is still on its bore
    finding = next(f for f in report.findings if f.check == "D001")
    assert finding.severity is Severity.FAIL
    assert finding.subject == "j2 in arm.step"
    assert 'xyz="0 0 0.1"' in finding.message


def test_joint_to_joint_is_compared_with_hole_to_hole(cad: Path, tmp_path: Path) -> None:
    report = drift(_model(arm_urdf(tmp_path, cad, j2="0 0 0.102")))
    (spacing,) = report.spacings

    assert spacing.link == "arm"
    assert spacing.joints == ("j1", "j2")
    assert spacing.urdf_mm == pytest.approx(102.0)
    assert spacing.cad_mm == pytest.approx(100.0)
    assert spacing.difference_mm == pytest.approx(-2.0)


def test_the_tolerance_is_a_setting(cad: Path, tmp_path: Path) -> None:
    urdf = arm_urdf(tmp_path, cad, j2="0 0 0.102")

    assert drift(_model(urdf), tolerance_mm=3.0).ok
    config = _config(tmp_path, urdf, drift={"tolerance_mm": 3.0})
    assert drift(_model(urdf), config).ok


def test_an_axis_with_no_bore_is_not_judged_and_says_so(cad: Path, tmp_path: Path) -> None:
    """Every bore runs along y. A joint about x has nothing to be compared with, and
    that is reported -- never counted as a pass."""
    report = drift(_model(arm_urdf(tmp_path, cad, axis="1 0 0")))

    assert report.ok
    assert len(report.unmatched) == len(report.axes) == 4
    assert all(a.ok is None for a in report.axes)
    assert set(_ids(report, Severity.INFO)) == {"D001"}
    assert report.spacings == []


def test_a_bore_beyond_the_search_radius_is_not_found(cad: Path, tmp_path: Path) -> None:
    report = drift(_model(arm_urdf(tmp_path, cad, j2="0 0 0.115")), search_mm=10.0)
    parent = next(a for a in report.axes if a.joint == "j2" and a.side == "parent")

    assert not parent.found  # 15 mm from the nearest bore, outside 10
    assert report.ok


def test_no_step_at_all_skips_d001_with_the_reason(cad: Path, tmp_path: Path) -> None:
    only_meshes = tmp_path / "stl"
    only_meshes.mkdir()
    for mesh in cad.glob("*.stl"):
        shutil.copy(mesh, only_meshes)
    report = drift(_model(arm_urdf(tmp_path, only_meshes)))

    assert "D001" in report.skipped
    assert "no STEP" in report.skipped["D001"]
    assert report.axes == []


def test_without_the_step_extra_d001_is_skipped_with_the_install_hint(
    cad: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(path: object) -> None:
        raise step.StepUnavailable()

    monkeypatch.setattr(step, "read_step", unavailable)
    report = drift(_model(arm_urdf(tmp_path, cad)))

    assert "mechlint[step]" in report.skipped["D001"]
    assert "D007" in report.skipped
    assert report.ok


# --------------------------------------------------------------------------- D007


def test_a_step_from_another_frame_is_not_measured(cad: Path, tmp_path: Path) -> None:
    urdf = arm_urdf(tmp_path, cad)
    config = _config(tmp_path, urdf, parts={"arm": str(cad / "arm_shifted.step")})
    report = drift(_model(urdf), config)
    arm = next(part for part in report.parts if part.link == "arm")

    assert arm.step is not None and arm.step.endswith("arm_shifted.step")
    assert arm.same_part is False
    assert arm.bounds_error_mm == pytest.approx(5.0, abs=1e-3)
    assert _ids(report, Severity.WARN) == ["D007"]
    assert {a.link for a in report.axes} == {"base", "hand"}  # nothing measured on the arm


def test_parts_names_a_step_that_does_not_exist(cad: Path, tmp_path: Path) -> None:
    urdf = arm_urdf(tmp_path, cad)
    config = _config(tmp_path, urdf, parts={"arm": "nope.step"})
    arm = next(part for part in drift(_model(urdf), config).parts if part.link == "arm")

    assert arm.step is None
    assert "does not exist" in (arm.note or "")


# --------------------------------------------------------------------------- sidecar


def test_a_sidecar_names_the_axis_so_nothing_is_searched(cad: Path, tmp_path: Path) -> None:
    """A part authored in build123d knows its own axes: no STEP needed, no guessing."""
    meshes = tmp_path / "named"
    meshes.mkdir()
    for mesh in cad.glob("*.stl"):
        shutil.copy(mesh, meshes)
    (meshes / "arm.features.json").write_text(
        json.dumps(
            {
                "units": "mm",
                "axes": {
                    "j1": {"point": [0, 0, 0], "direction": [0, 1, 0], "radius": 3},
                    "j2": {"point": [0, 0, 100], "direction": [0, -1, 0]},
                },
            }
        )
    )
    report = drift(_model(arm_urdf(tmp_path, meshes, j2="0 0 0.101")))
    by_joint = {a.joint: a for a in report.axes}

    assert "D001" not in report.skipped
    assert {a.link for a in report.axes} == {"arm"}
    assert all(a.named for a in report.axes)
    assert by_joint["j1"].offset_mm == pytest.approx(0.0, abs=1e-9)
    assert by_joint["j1"].radii_mm == [3.0]
    assert by_joint["j2"].offset_mm == pytest.approx(1.0)
    assert not report.ok


def test_a_sidecar_naming_an_unknown_joint_is_reported(cad: Path, tmp_path: Path) -> None:
    meshes = tmp_path / "named"
    shutil.copytree(cad, meshes)
    (meshes / "arm.features.json").write_text(
        json.dumps({"axes": {"j9": {"point": [0, 0, 0], "direction": [0, 1, 0]}}})
    )
    arm = next(p for p in drift(_model(arm_urdf(tmp_path, meshes))).parts if p.link == "arm")

    assert "j9" in (arm.note or "")


# --------------------------------------------------------------------------- D005


def _true_masses(urdf: Path, config: MechlintConfig) -> dict[str, float]:
    report = compute_inertia(_model(urdf), config)
    return {link.link: link.mass_kg for link in report.links}


def test_a_stale_mass_fails_on_a_carried_link_and_warns_on_the_base(
    cad: Path, tmp_path: Path
) -> None:
    urdf = arm_urdf(tmp_path, cad)
    true = _true_masses(urdf, _config(tmp_path, urdf))
    urdf = arm_urdf(
        tmp_path,
        cad,
        masses={"base": true["base"] * 2, "arm": true["arm"] * 1.2, "hand": true["hand"]},
    )
    report = drift(_model(urdf), _config(tmp_path, urdf))
    by_link = {f.subject: f for f in report.findings if f.check == "D005"}

    assert set(by_link) == {"base", "arm"}
    assert by_link["arm"].severity is Severity.FAIL  # j1 carries it
    assert by_link["base"].severity is Severity.WARN  # nothing carries the base
    assert "no torque moves" in by_link["base"].message
    arm = next(m for m in report.masses if m.link == "arm")
    assert arm.ratio == pytest.approx(1.2)
    assert not report.ok


def test_masses_that_match_pass(cad: Path, tmp_path: Path) -> None:
    urdf = arm_urdf(tmp_path, cad)
    urdf = arm_urdf(tmp_path, cad, masses=_true_masses(urdf, _config(tmp_path, urdf)))
    report = drift(_model(urdf), _config(tmp_path, urdf))

    assert len(report.masses) == 3
    assert all(m.ok for m in report.masses)
    assert report.ok


def test_d005_needs_the_config(cad: Path, tmp_path: Path) -> None:
    """Without mechlint.yaml the computed mass is solid PLA, which a printed part is not."""
    report = drift(_model(arm_urdf(tmp_path, cad, masses={"arm": 9.0})))

    assert "D005" in report.skipped
    assert report.masses == []


# --------------------------------------------------------------------------- D006


def test_the_baseline_is_an_earlier_report(meshes: Path, tmp_path: Path) -> None:
    urdf = arm_urdf(tmp_path, meshes)
    baseline = tmp_path / "mechlint-drift.json"
    baseline.write_text(drift(_model(urdf)).model_dump_json())

    unchanged = drift(_model(urdf), baseline=baseline)
    assert unchanged.changes == []
    assert "D006" not in _ids(unchanged)
    assert "D006" not in unchanged.skipped

    (meshes / "hand.stl").write_bytes((meshes / "base.stl").read_bytes())
    changed = drift(_model(urdf), baseline=baseline)

    assert [(c.path, c.status) for c in changed.changes] == [("meshes/hand.stl", "changed")]
    # hand.stl is now another part's bytes, so it no longer matches hand.step either.
    assert sorted(_ids(changed, Severity.WARN)) == ["D006", "D007"]
    assert changed.ok  # a change is something to review, not a failure


def test_files_added_and_removed_since_the_baseline(meshes: Path, tmp_path: Path) -> None:
    urdf = arm_urdf(tmp_path, meshes)
    report = json.loads(drift(_model(urdf)).model_dump_json())
    report["files"] = [f for f in report["files"] if f["path"] != "meshes/arm.stl"]
    report["files"].append({"path": "meshes/old.stl", "link": "arm", "sha256": "0" * 64})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(report))

    changes = {c.path: c.status for c in drift(_model(urdf), baseline=baseline).changes}

    assert changes == {"meshes/arm.stl": "added", "meshes/old.stl": "removed"}


def test_a_missing_baseline_is_skipped_with_how_to_make_one(cad: Path, tmp_path: Path) -> None:
    report = drift(_model(arm_urdf(tmp_path, cad)), baseline=tmp_path / "nope.json")

    assert "mechlint drift --format json" in report.skipped["D006"]


def test_a_baseline_that_is_not_a_report_is_refused(cad: Path, tmp_path: Path) -> None:
    junk = tmp_path / "junk.json"
    junk.write_text('{"hello": 1}')

    with pytest.raises(DriftError, match="not a mechlint drift report"):
        drift(_model(arm_urdf(tmp_path, cad)), baseline=junk)


# --------------------------------------------------------------------------- CLI


def test_the_cli_exits_1_on_drift_and_0_without(cad: Path, tmp_path: Path) -> None:
    good = arm_urdf(tmp_path, cad, name="good")
    bad = arm_urdf(tmp_path, cad, j2="0 0 0.102", name="bad")

    assert runner.invoke(app, ["drift", str(good)]).exit_code == 0
    result = runner.invoke(app, ["drift", str(bad)])
    assert result.exit_code == 1
    assert "D001  fail  j2 in arm.step" in result.output


def test_the_cli_json_is_its_own_next_baseline(meshes: Path, tmp_path: Path) -> None:
    urdf = arm_urdf(tmp_path, meshes)
    first = runner.invoke(app, ["drift", str(urdf), "-f", "json"])
    baseline = tmp_path / "accepted.json"
    baseline.write_text(first.output)

    again = runner.invoke(app, ["drift", str(urdf), "--baseline", str(baseline)])

    assert again.exit_code == 0
    assert "no geometry changed" in again.output


def test_the_cli_reports_a_bad_baseline_as_a_usage_error(cad: Path, tmp_path: Path) -> None:
    junk = tmp_path / "junk.json"
    junk.write_text("not json")
    result = runner.invoke(app, ["drift", str(arm_urdf(tmp_path, cad)), "-b", str(junk)])

    assert result.exit_code == 2
    assert "hint" in result.output


def test_parts_naming_a_link_the_model_lacks_is_d003(cad: Path, tmp_path: Path) -> None:
    """A STEP filed under a mistyped link is silently never measured; D003 says so."""
    from mechlint.core.checks import check_urdf

    urdf = arm_urdf(tmp_path, cad)
    config = _config(tmp_path, urdf, parts={"elbow": "arm.step"})
    subjects = [f.subject for f in check_urdf(_model(urdf), config).findings if f.check == "D003"]

    assert subjects == ["parts.elbow"]
