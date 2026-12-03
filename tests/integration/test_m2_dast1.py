"""M2 on the real robot: does DAST-1's drive train hold its joints?

The plan makes this milestone done when, on this fixture, mechlint prints a
per-joint worst-case torque at 0 / 100 / 200 g of payload and a pass or fail
per joint. On the 5-DOF snapshot, with an MG996R on every joint, the answer was
no (see git history), and that answer chose the 6-DOF drive train this fixture
now carries: a DS3240 at the shoulder yaw, two DS51150s on their own 12 V rail
for joints 2-3, and MG996Rs in the wrist. It holds 200 g, with the wrist at
about 1.1x -- and 300 g is where the wrist runs out.

The numbers are pinned. They move when the meshes, the infill or the actuator
database move, and each of those is a deliberate change that should show up here
as a deliberate edit -- not as a loosened tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mechlint.cli.main import app
from mechlint.core.actuators import bundled
from mechlint.core.checks import Severity
from mechlint.core.config import MechlintConfig
from mechlint.core.torque import torque_budget
from mechlint.core.urdf import PackageResolver, RobotModel

runner = CliRunner()

PAYLOADS_G = [0.0, 100.0, 200.0]

#: Worst-case |torque| in N*m at 0 / 100 / 200 g, over the sampled joint space.
#: joint_1 turns about the mounting axis, so gravity applies no torque about it at
#: any pose -- that is a zero, not a missing number.
TORQUE_BASELINE_NM = {
    "joint_1": (0.0000, 0.0000, 0.0000),
    "joint_2": (1.4185, 1.9423, 2.4682),
    "joint_3": (0.5686, 0.9680, 1.3679),
    "joint_4": (0.0371, 0.2716, 0.5061),
    "joint_5": (0.0258, 0.2316, 0.4376),
    "joint_6": (0.0311, 0.2641, 0.4971),
}

#: Each joint's drive, as mechlint.yaml assigns it, and the supply it runs on.
DRIVES = {
    "joint_1": ("ds3240", 6.0),
    "joint_2": ("ds51150_12v", 12.0),
    "joint_3": ("ds51150_12v", 12.0),
    "joint_4": ("mg996r", 6.0),
    "joint_5": ("mg996r", 6.0),
    "joint_6": ("mg996r", 6.0),
}

#: The figure each drive is judged against, read from the bundled database so a new
#: measurement does not break this file.
LIMITS = {joint: bundled()[key].torque_limit(volts) for joint, (key, volts) in DRIVES.items()}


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
def budget(model: RobotModel, config: MechlintConfig):
    return torque_budget(model, config, payloads_g=PAYLOADS_G)


# --------------------------------------------------------------------------- the numbers


@pytest.mark.parametrize("joint", sorted(TORQUE_BASELINE_NM))
def test_the_worst_case_torques_hold(budget, joint: str) -> None:
    computed = next(entry for entry in budget.joints if entry.joint == joint)

    assert [case.max_torque_Nm for case in computed.cases] == pytest.approx(
        TORQUE_BASELINE_NM[joint], abs=1e-3
    )


def test_gravity_comes_from_the_model_not_the_config(budget) -> None:
    """The fixture has a world frame, so the world-to-base rotation decides which way is
    down -- and it is what the simulator runs. `scenario.mount` is not consulted."""
    assert budget.gravity_source == "model"
    assert budget.implied_mount == "table"
    assert budget.gravity_m_s2 == pytest.approx((0.0, 0.0, -9.80665))


def test_the_payload_hangs_from_the_tip_link(budget) -> None:
    assert budget.payload_at == "tip"


def test_a_joint_carries_everything_below_it_and_nothing_beside_it(budget) -> None:
    """The Kinect is bolted to base_link on a stick. It is downstream of nothing."""
    joint_2 = next(entry for entry in budget.joints if entry.joint == "joint_2")

    assert "kinect_link" not in joint_2.downstream_links
    assert joint_2.downstream_mass_kg == pytest.approx(0.9156, abs=1e-4)


# --------------------------------------------------------------------------- the verdict


def test_the_answer_is_yes_up_to_200_g(budget) -> None:
    """This is the drive train of the 6-DOF design, signed off in one assertion."""
    assert all(entry.ok is True for entry in budget.joints)
    assert budget.unjudged == []
    assert budget.ok
    assert not [f for f in budget.findings if f.check == "T001"]


def test_the_wrist_is_where_the_margin_is_thin(budget) -> None:
    """At 200 g every wrist joint is within 30 % of its limit; joint_4 is the tightest."""
    worst = {entry.joint: entry.cases[-1].margin for entry in budget.joints}

    assert min(worst, key=lambda joint: worst[joint] or float("inf")) == "joint_4"
    assert worst["joint_4"] == pytest.approx(1.087, abs=1e-3)
    assert worst["joint_5"] == pytest.approx(1.257, abs=1e-3)
    assert worst["joint_6"] == pytest.approx(1.106, abs=1e-3)
    assert worst["joint_2"] == pytest.approx(2.236, abs=1e-3)  # the 12 V shoulder has room


def test_t001_names_the_lightest_payload_that_fails(model, config) -> None:
    """A joint that runs out at 300 g is a different problem from one that runs out at
    two kilos, and the finding should say which without comparing columns."""
    heavy = torque_budget(model, config, payloads_g=[200.0, 300.0, 1000.0, 2000.0])
    findings = {f.subject: f for f in heavy.findings if f.check == "T001"}

    assert set(findings) == {"joint_2", "joint_3", "joint_4", "joint_5", "joint_6"}
    for joint in ("joint_4", "joint_5", "joint_6"):
        assert "300 g payload" in findings[joint].message
    assert "1000 g payload" in findings["joint_2"].message
    assert "2000 g payload" in findings["joint_3"].message
    assert all(f.severity is Severity.FAIL for f in findings.values())


def test_every_joint_is_judged_against_its_own_supply(budget) -> None:
    """A margin is only worth what the number it is measured against is worth -- and the
    DS51150 is only an 11 N*m servo on its 12 V rail."""
    for entry in budget.joints:
        limit = LIMITS[entry.joint]
        assert entry.judged
        assert entry.actuator == DRIVES[entry.joint][0]
        assert entry.torque_basis == limit.basis
        assert entry.cases[0].available_Nm == pytest.approx(limit.torque_Nm)
        assert entry.confidence == "low"
        assert entry.source_url.startswith("http")


def test_the_shoulder_yaw_has_an_unbounded_margin_not_a_zero_one(budget) -> None:
    joint_1 = next(entry for entry in budget.joints if entry.joint == "joint_1")

    assert joint_1.cases[0].margin is None
    assert joint_1.ok is True
    assert "parallel to gravity" in joint_1.notes[0]


# --------------------------------------------------------------------------- what would fit


def test_the_database_can_say_what_would_hold_the_wrist_at_300_g(model, config) -> None:
    """The follow-up question, and the reason a curated database earns its keep."""
    heavy = torque_budget(model, config, payloads_g=[300.0])
    joint_4 = next(entry for entry in heavy.joints if entry.joint == "joint_4")
    needed = joint_4.cases[-1].required_Nm  # cases start at no payload
    found = bundled().matching(min_torque_Nm=needed, voltage=6.0, max_mass_g=100)

    assert needed == pytest.approx(2.0 * 0.7406, abs=1e-3)
    assert [a.key for a in found] == ["ds3240", "ds3225", "ds3218"]


# --------------------------------------------------------------------------- the CLI


def test_the_cli_prints_the_three_payload_columns(dast1_dir: Path) -> None:
    """The milestone's done-when, at the terminal."""
    result = runner.invoke(
        app,
        ["torque", "-c", str(dast1_dir / "mechlint.yaml"), "-P", "0", "-P", "100", "-P", "200"],
    )

    assert result.exit_code == 0
    for label in ("no payload", "100 g", "200 g"):
        assert label in result.output
    assert "worst margin" in result.output
    assert "safety factor 2" in result.output
    assert "joint_6" in result.output


def test_the_cli_can_try_a_different_servo_without_editing_the_file(dast1_dir: Path) -> None:
    result = runner.invoke(
        app,
        [
            "torque",
            "-c",
            str(dast1_dir / "mechlint.yaml"),
            "--actuator",
            "joint_2=ds3225",
            "--voltage",
            "6.8",
            "-f",
            "json",
        ],
    )
    payload = json.loads(result.output)
    joint_2 = next(j for j in payload["joints"] if j["joint"] == "joint_2")

    assert joint_2["actuator"] == "ds3225"
    assert joint_2["cases"][0]["available_Nm"] == pytest.approx(2.403)
    # 1.42 N*m of arm at a safety factor of 2 is more than 2.4: why joint_2 is a DS51150.
    assert joint_2["cases"][0]["ok"] is False
    assert result.exit_code == 1


def test_check_runs_both_halves_under_one_exit_code(dast1_dir: Path) -> None:
    result = runner.invoke(app, ["check", "-c", str(dast1_dir / "mechlint.yaml")])

    # Every joint holds and the URDF checks only warn; the fail is drift's (D001).
    assert result.exit_code == 1
    assert "U001" in result.output  # the checks half
    assert "worst margin" in result.output  # the torque half
    assert "D001  fail  joint_3 in link_1.stp" in result.output  # the drift half
    assert "D001  drift" not in result.output  # it ran, so it is not listed as not run
