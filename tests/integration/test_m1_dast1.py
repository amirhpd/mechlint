"""M1 on the real robot: what `urdf-check` and `inertia` say about DAST-1 today.

M1 was signed off on the 5-DOF snapshot, whose placeholder tensors tripped U005/U006
(see git history). The 6-DOF design already carries mechlint's own inertials, so those
checks are covered by tests/unit/test_checks.py, and here the robot must come out clean
of them: what is left is U001 (the model is in decimetres) and M001 (four open meshes).

The numbers here are pinned. When a mesh changes, re-record them deliberately --
see tests/fixtures/dast1/PROVENANCE.md -- rather than loosening the tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mechlint.cli.main import app
from mechlint.core.checks import Severity, check_urdf
from mechlint.core.config import MechlintConfig
from mechlint.core.inertia import compute_inertia, inertials_xacro
from mechlint.core.urdf import PackageResolver, RobotModel

runner = CliRunner()

#: PLA at 1240 kg/m^3 and the 30 % infill in the fixture's mechlint.yaml, plus the
#: servos declared there, with their masses from the actuator database. Nothing printed
#: is weighed; the Kinect's 500 g is a datasheet figure given as measured_mass_g.
#: base_link, link_2, link_3 and link_4 come from a convex hull, so they are upper
#: bounds (M001).
MASS_BASELINE_G = {
    "base_link": 588.284,
    "base_2_link": 15.900,
    "link_1": 245.894,
    "link_2": 360.671,
    "link_3": 113.357,
    "link_4": 162.290,
    "link_5": 15.171,
    "tip_link": 18.233,
    "kinect_link": 500.000,
}

#: Servo masses from the actuator database, per link, as mechlint.yaml lists them.
SERVOS = {
    "base_link": [("ds3240", 58.0)],
    "link_1": [("ds51150_12v", 175.0)],
    "link_2": [("ds51150_12v", 175.0), ("mg996r", 55.0)],
    "link_4": [("mg996r", 55.0), ("mg996r", 55.0)],
}

LINKS_WITHOUT_GEOMETRY = {"world", "tip", "kinect_rgb_optical_frame"}


@pytest.fixture(scope="module")
def config(dast1_dir: Path) -> MechlintConfig:
    return MechlintConfig.from_yaml(dast1_dir / "mechlint.yaml")


@pytest.fixture(scope="module")
def model(config: MechlintConfig) -> RobotModel:
    """Loaded the way a user would: through the config, from the xacro, without ROS."""
    resolver = PackageResolver(
        {name: config.resolve(path) for name, path in config.robot.package_paths.items()}
    )
    return RobotModel.load(
        config.description_path,
        xacro_args=config.robot.xacro_args,
        resolver=resolver,
        model_scale=float(config.robot.model_scale),
    )


# --------------------------------------------------------------------------- urdf-check


def test_the_xacro_expands_without_a_sourced_ros_workspace(model: RobotModel) -> None:
    """The whole ROS-free-core promise, on a description written for ROS."""
    assert model.name == "dast_1"
    assert model.urdf.actuated_joint_names == [f"joint_{i}" for i in range(1, 7)]


def test_only_the_units_and_the_open_meshes_are_left(
    model: RobotModel, config: MechlintConfig
) -> None:
    """Warnings, not failures: the description is usable, it just says what it is."""
    report = check_urdf(model, config)

    assert {f.check for f in report.findings} == {"U001", "M001"}
    assert all(f.severity is Severity.WARN for f in report.findings)
    assert report.ok


def test_u001_names_the_decimetre_model(model: RobotModel, config: MechlintConfig) -> None:
    """0.714 m of reach is plausible; 7.14 URDF units of it is not metres."""
    u001 = next(f for f in check_urdf(model, config).findings if f.check == "U001")

    assert u001.severity is Severity.WARN
    assert "decimetres" in u001.message
    assert "0.714 m" in u001.message
    assert "millimetres" in u001.message  # the meshes, which are scaled by 0.01


def test_the_generated_inertials_raise_no_tensor_or_mass_check(
    model: RobotModel, config: MechlintConfig
) -> None:
    """inertials.xacro replaced the default_inertial macro: no U002-U006 left to find."""
    found = {f.check for f in check_urdf(model, config).findings}

    assert not found & {"U002", "U003", "U004", "U005", "U006"}


def test_u007_reads_the_scaled_efforts_as_real_torque(
    model: RobotModel, config: MechlintConfig
) -> None:
    """Each joint declares stall torque x 10 for the decimetre model; effort x model_scale
    is the real figure, so U007 has nothing to say about any of the six."""
    assert "U007" not in {f.check for f in check_urdf(model, config).findings}


def test_m001_names_the_four_open_meshes(model: RobotModel, config: MechlintConfig) -> None:
    open_meshes = {
        f.subject.split(": ")[1] for f in check_urdf(model, config).findings if f.check == "M001"
    }

    assert open_meshes == {"base_1.stl", "link_2.stl", "link_3.stl", "link_4.stl"}


# --------------------------------------------------------------------------- inertia


@pytest.mark.parametrize("link", sorted(MASS_BASELINE_G))
def test_the_computed_masses_hold(model: RobotModel, config: MechlintConfig, link: str) -> None:
    computed = {entry.link: entry for entry in compute_inertia(model, config).links}

    assert computed[link].mass_kg * 1e3 == pytest.approx(MASS_BASELINE_G[link], abs=1e-3)


def test_the_measured_mass_wins_over_the_estimate(
    model: RobotModel, config: MechlintConfig
) -> None:
    """The Kinect is a box primitive: PLA density says nothing about it, the datasheet does."""
    links = {link.link: link for link in compute_inertia(model, config).links}

    assert links["kinect_link"].mass_source == "measured"
    assert links["kinect_link"].mass_kg == pytest.approx(0.5)
    assert links["base_link"].mass_source == "estimated"
    assert links["base_link"].convex_hull_fallback  # base_1.stl is open


def test_the_urdf_base_mass_is_stale(model: RobotModel, config: MechlintConfig) -> None:
    """inertials.xacro was generated on 2026-11-19; base_1.stl was re-exported on 11-27.
    The URDF still says 291.9 g where the current mesh gives 588.3 g. Nothing a joint
    carries, so no torque moves -- but it is the mass mismatch drift reports (D005)."""
    base = next(link for link in compute_inertia(model, config).links if link.link == "base_link")

    assert model.declared_inertial("base_link").mass == pytest.approx(0.291878)
    assert base.mass_kg == pytest.approx(0.588284, abs=1e-6)


def test_the_kinect_on_its_stick_is_not_part_of_what_the_joints_hold(
    model: RobotModel, config: MechlintConfig
) -> None:
    """The Kinect is eye-to-hand: mounted on a stick beside the robot, 0.9 m behind the
    base, so no actuator carries it. Nothing in mechlint.yaml says so -- it falls out of
    the chain, because every joint between it and the root is fixed. Same for base_link."""
    report = compute_inertia(model, config)

    assert set(report.uncarried_links) == {"base_link", "kinect_link"}
    assert report.carried_mass_kg == pytest.approx(0.9315, abs=1e-4)
    assert report.total_mass_kg == pytest.approx(2.0198, abs=1e-4)


def test_the_two_totals_add_up(model: RobotModel, config: MechlintConfig) -> None:
    """A reader should never have to subtract two numbers out of a report themselves."""
    report = compute_inertia(model, config)

    assert report.carried_mass_kg + report.uncarried_mass_kg == pytest.approx(report.total_mass_kg)


def test_the_table_shows_both_totals(model: RobotModel, config: MechlintConfig) -> None:
    """One figure invites reading a tripod-mounted camera as part of the arm."""
    from mechlint.core.report import render_inertia

    table = render_inertia(compute_inertia(model, config))

    assert "carried by a joint           931.5 g" in table
    assert "not carried                 1088.3 g   base_link, kinect_link" in table


def test_the_six_servos_get_their_mass_from_the_actuator_database(
    model: RobotModel, config: MechlintConfig
) -> None:
    """mechlint.yaml names each servo by key and gives no mass: the database does."""
    report = compute_inertia(model, config)
    servos = {
        link.link: [(c.label, round(c.mass_kg * 1e3, 3)) for c in link.components]
        for link in report.links
        if link.components
    }

    assert report.pending_components == []
    assert servos == SERVOS
    sources = [c.source or "" for link in report.links for c in link.components]
    assert len(sources) == 6
    assert all("actuator db" in source for source in sources)


def test_an_inertial_is_written_for_every_link_with_geometry(
    model: RobotModel, config: MechlintConfig
) -> None:
    report = compute_inertia(model, config)
    written = {link.link for link in report.writable_links}
    text = inertials_xacro(report)

    assert written == set(MASS_BASELINE_G)
    assert written | LINKS_WITHOUT_GEOMETRY == set(model.link_names)
    for link in written:
        assert f"mechlint_inertial_{link}" in text


def test_the_generated_file_says_it_is_in_decimetres(
    model: RobotModel, config: MechlintConfig
) -> None:
    """The one number a reader of that file could get catastrophically wrong."""
    text = inertials_xacro(compute_inertia(model, config))

    assert "1 unit = 0.1 m" in text
    assert "DO NOT EDIT" in text


def test_the_generated_inertials_clear_the_tensor_checks(
    model: RobotModel, config: MechlintConfig
) -> None:
    """The round trip that matters: the numbers in the file mechlint writes, put back
    into the model, no longer trip U002-U006. Reading them out of the emitted XML
    rather than off the report is deliberate -- it is the unit conversion in that
    file, not the SI value behind it, that a simulator will actually load."""
    from xml.dom.minidom import parseString

    import numpy as np

    document = parseString(inertials_xacro(compute_inertia(model, config)))
    for macro in document.getElementsByTagName("xacro:macro"):
        link = macro.getAttribute("name").removeprefix("mechlint_inertial_")
        (block,) = macro.getElementsByTagName("inertia")
        (origin,) = macro.getElementsByTagName("origin")
        (mass,) = macro.getElementsByTagName("mass")

        declared = model.declared_inertial(link)
        declared.mass = float(mass.getAttribute("value"))
        declared.origin = np.eye(4)
        declared.origin[:3, 3] = [float(v) for v in origin.getAttribute("xyz").split()]
        names = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
        values = {name: float(block.getAttribute(name)) for name in names}
        declared.inertia = np.array(
            [
                [values["ixx"], values["ixy"], values["ixz"]],
                [values["ixy"], values["iyy"], values["iyz"]],
                [values["ixz"], values["iyz"], values["izz"]],
            ]
        )

    remaining = {f.check for f in check_urdf(model, config).findings}

    # The model is still in decimetres and the meshes are still open -- neither of
    # which is something an <inertial> block could have fixed.
    assert remaining == {"U001", "M001"}


# --------------------------------------------------------------------------- the CLI


def test_the_cli_finds_its_own_config(dast1_dir: Path, tmp_path: Path) -> None:
    """`mechlint check` in the robot's directory needs no arguments at all."""
    result = runner.invoke(app, ["check", "-c", str(dast1_dir / "mechlint.yaml"), "-f", "json"])
    payload = json.loads(result.output)

    # The URDF checks warn only and every judged joint holds 100 g -- but the joint_3
    # bore in link_1.stp is 1.5 mm off the URDF's axis, and that is a fail (D001).
    assert result.exit_code == 1
    assert payload["checks"]["robot"] == "dast_1"
    assert payload["checks"]["ok"] is True
    assert payload["torque"]["ok"] is True
    assert payload["drift"]["ok"] is False
    assert payload["ok"] is False


def test_the_cli_writes_inertials_for_the_fixture(dast1_dir: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["inertia", "-c", str(dast1_dir / "mechlint.yaml"), "-w", str(tmp_path)],
    )

    assert result.exit_code == 0
    text = (tmp_path / "inertials.xacro").read_text()
    for link in MASS_BASELINE_G:
        assert f'name="mechlint_inertial_{link}"' in text
