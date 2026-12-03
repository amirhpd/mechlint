"""render: a picture for the human, written only where mechlint may write."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mechlint.cli.main import app
from mechlint.core.inertia import WriteRefused
from mechlint.core.urdf import RobotModel
from mechlint.render import render_pose
from mechlint.render.pose import SOFTWARE_TAG
from tests.unit.urdf_builder import box, inertial, write_urdf

pytest.importorskip("matplotlib", reason="needs the optional [render] extra")
from PIL import Image  # noqa: E402  -- matplotlib brings Pillow

runner = CliRunner()

#: Two boxes and a revolute joint: enough to draw, with nothing to load.
ARM = (
    f'<link name="base">{inertial(1.0, (0.01, 0.01, 0.01))}{box("0.1 0.1 0.1")}</link>'
    f'<link name="arm">{inertial(0.2, (0.001, 0.001, 0.0001))}'
    '<visual><origin xyz="0 0 0.15"/><geometry><box size="0.04 0.04 0.3"/></geometry></visual>'
    "</link>"
    '<joint name="shoulder" type="revolute"><parent link="base"/><child link="arm"/>'
    '<origin xyz="0 0 0.05"/><axis xyz="0 1 0"/>'
    '<limit lower="-1.5" upper="1.5" effort="5" velocity="1"/></joint>'
)


@pytest.fixture
def model(tmp_path: Path) -> RobotModel:
    return RobotModel.load(write_urdf(tmp_path, ARM))


def test_a_render_is_a_png_mechlint_can_recognise(model: RobotModel, tmp_path: Path) -> None:
    result = render_pose(model, output=tmp_path / "out.png", pose="zero")

    assert result.created
    assert result.pose == {"shoulder": 0.0}
    assert result.views[0] == "iso" and len(result.views) == 4
    assert result.triangles == 24  # two boxes, twelve triangles each
    with Image.open(result.path) as image:
        assert image.format == "PNG"
        assert image.info["Software"].startswith(SOFTWARE_TAG)
        assert json.loads(image.info["Description"]) == {"pose": {"shoulder": 0.0}}


def test_the_result_says_what_is_not_geometry(model: RobotModel, tmp_path: Path) -> None:
    """Overlays are drawn on top of parts; a model must not read an arrow as a bracket."""
    result = render_pose(model, output=tmp_path / "out.png", pose="zero")

    assert any("axis" in item for item in result.overlay)
    assert any("frame" in item for item in result.overlay)
    assert "never from this image" in result.note


def test_a_joint_can_be_set_on_top_of_the_pose(model: RobotModel, tmp_path: Path) -> None:
    result = render_pose(model, output=tmp_path, pose="zero", joints={"shoulder": 0.7})

    assert result.path == tmp_path / "mechlint-render.png"  # a directory gets the default name
    assert result.pose == {"shoulder": 0.7}
    assert result.overrides == {"shoulder": 0.7}
    with pytest.raises(ValueError, match="no movable joint called 'elbow'"):
        render_pose(model, output=tmp_path, pose="zero", joints={"elbow": 0.1})


def test_the_worst_pose_comes_from_torque(model: RobotModel, tmp_path: Path) -> None:
    """With nothing assigned, the worst joint is the one with the most torque: the
    shoulder, with the arm out flat at a joint limit."""
    result = render_pose(model, output=tmp_path / "out.png")

    assert "worst case for shoulder" in result.pose_source
    assert abs(result.pose["shoulder"]) == pytest.approx(1.5)


def test_only_its_own_pictures_are_overwritten(model: RobotModel, tmp_path: Path) -> None:
    mine = tmp_path / "out.png"
    render_pose(model, output=mine, pose="zero")
    again = render_pose(model, output=mine, pose="zero")
    assert not again.created

    theirs = tmp_path / "photo.png"
    Image.new("RGB", (4, 4)).save(theirs)
    with pytest.raises(WriteRefused, match="not written by mechlint"):
        render_pose(model, output=theirs, pose="zero")
    assert render_pose(model, output=theirs, pose="zero", force=True).path == theirs


def test_an_unknown_pose_is_refused(model: RobotModel, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown pose"):
        render_pose(model, output=tmp_path / "out.png", pose="sideways")  # type: ignore[arg-type]


def test_the_cli_writes_where_it_is_told(tmp_path: Path) -> None:
    urdf = write_urdf(tmp_path, ARM)
    out = tmp_path / "pic.png"
    result = runner.invoke(
        app, ["render", str(urdf), "-o", str(out), "--pose", "zero", "-j", "shoulder=0.3"]
    )

    assert result.exit_code == 0, result.output
    assert out.is_file()
    assert "shoulder = +0.300" in result.output
    assert "not geometry" in result.output


def test_the_cli_refuses_a_foreign_file_with_a_hint(tmp_path: Path) -> None:
    urdf = write_urdf(tmp_path, ARM)
    theirs = tmp_path / "photo.png"
    Image.new("RGB", (4, 4)).save(theirs)
    result = runner.invoke(app, ["render", str(urdf), "-o", str(theirs), "--pose", "zero"])

    assert result.exit_code == 2
    assert "hint" in result.output


def test_the_cli_rejects_a_joint_value_that_is_not_a_number(tmp_path: Path) -> None:
    urdf = write_urdf(tmp_path, ARM)
    result = runner.invoke(app, ["render", str(urdf), "-o", str(tmp_path), "-j", "shoulder=up"])

    assert result.exit_code == 2
