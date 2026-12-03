"""A picture of the arm at one pose: iso plus three orthographic views, in one PNG.

For the human. A render is how somebody checks at a glance that the worst case
``torque`` found is the pose they expected -- arm out flat, not folded into the
base -- and it is never where a number comes from: every number is in a tool
result already, and ``RenderResult.overlay`` lists everything drawn that is not
the robot's geometry, so nothing in the picture is mistaken for a part.

Drawn headless with matplotlib's Agg canvas, without touching the global
backend, so importing this from a server or a test changes nothing else. Each
view projects every triangle itself and paints them back to front, flat-shaded:
orthographic views of a mechanism need nothing more, and it is fast enough for
tens of thousands of triangles.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from mechlint import __version__
from mechlint.core import chain
from mechlint.core.config import MechlintConfig
from mechlint.core.inertia import WriteRefused
from mechlint.core.torque import TorqueReport, torque_budget
from mechlint.core.urdf import RobotModel

#: What a directory target is filled in with.
DEFAULT_FILENAME = "mechlint-render.png"

#: Written into every PNG this module makes. It is what lets a later run overwrite
#: its own picture and refuse anybody else's.
SOFTWARE_TAG = "mechlint"

PoseName = Literal["worst", "zero"]

#: Geometry is grey; every overlay uses a colour no part is drawn in.
_FIXED_GREY = np.array([0.80, 0.80, 0.78])
_MOVING_GREYS = (np.array([0.62, 0.66, 0.72]), np.array([0.72, 0.74, 0.78]))
_AXIS_COLOUR = "#e8710a"
_TRIAD_COLOURS = ("#d62728", "#2ca02c", "#1f77b4")
_PAYLOAD_COLOUR = "#c51b8a"


class RenderUnavailable(RuntimeError):
    """The ``[render]`` extra is not installed."""

    def __init__(self) -> None:
        super().__init__("rendering needs matplotlib, which is not installed")
        self.message = str(self)
        self.hint = "pip install 'mechlint[render]'"


class View(NamedTuple):
    name: str
    forward: tuple[float, float, float]
    up: tuple[float, float, float]


#: In the model's root frame, +z up. ``forward`` is the way the camera looks.
VIEWS: tuple[View, ...] = (
    View("iso", (-1.0, 1.0, -1.0), (0.0, 0.0, 1.0)),
    View("front, looking along +y", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    View("side, looking along -x", (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    View("top, looking down -z", (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
)


class RenderResult(BaseModel):
    """What ``render`` drew and where it put it."""

    model_config = ConfigDict(frozen=True)

    path: Path
    created: bool = Field(description="False when an earlier mechlint render was replaced.")
    robot: str
    pose: dict[str, float] = Field(description="Joint values drawn, in rad or m.")
    pose_source: str = Field(description="Where the pose came from, in words.")
    views: list[str] = Field(default_factory=list)
    overlay: list[str] = Field(
        default_factory=list,
        description="Everything drawn that is not the robot's geometry. None of it is a part.",
    )
    note: str = "A picture for a human. Quote numbers from the tool results, never from this image."
    omitted: list[str] = Field(
        default_factory=list,
        description="Links with geometry that are not drawn: fixed to the world beside the "
        "arm, like a camera on a stand. Drawing them would shrink the arm to fit them in.",
    )
    triangles: int = 0
    overrides: dict[str, float] = Field(
        default_factory=dict, description="Joint values given for this call, over the base pose."
    )


def target_path(path: Path) -> Path:
    path = Path(path)
    return path / DEFAULT_FILENAME if path.is_dir() else path


def render_pose(
    model: RobotModel,
    config: MechlintConfig | None = None,
    *,
    output: Path,
    pose: PoseName = "worst",
    joints: Mapping[str, float] | None = None,
    torque: TorqueReport | None = None,
    actuators: Any = None,
    payloads_g: list[float] | None = None,
    force: bool = False,
    size_px: tuple[int, int] = (1600, 1300),
) -> RenderResult:
    """Draw the robot at a pose and write it as a PNG.

    ``pose`` is the base: ``"worst"`` is the pose ``torque`` finds hardest for its
    least-margin joint, ``"zero"`` is every joint at zero. ``joints`` then sets
    any joint to a value of its own. Refuses to overwrite a file that is not an
    earlier mechlint render, unless ``force``.
    """
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as error:
        raise RenderUnavailable() from error

    target = target_path(output)
    existed = target.is_file()
    if existed and not force and not _is_ours(target):
        raise WriteRefused(
            f"{target} was not written by mechlint render",
            hint="mechlint only overwrites its own renders. Pass force, or write elsewhere.",
        )

    urdf = model.urdf
    names = chain.dof_joints(urdf)
    values, source, payload_link = _base_pose(
        model, config, pose, names, torque, actuators, payloads_g
    )
    overrides = _overrides(names, joints)
    values.update(overrides)
    q = np.array([[values[name] for name in names]]) if names else np.zeros((1, 0))
    poses = {link: frames[0] for link, frames in chain.forward_kinematics(urdf, q).items()}

    drawn = _arm_links(model)
    omitted = [
        name for name in model.link_names if name not in drawn and _has_geometry(model, name)
    ]
    triangles, colours = _triangles(model, poses, drawn)
    overlay_items = _overlay_items(model, poses, names, payload_link)
    centre, span = _frame(triangles, overlay_items)

    width, height = size_px
    figure = Figure(figsize=(width / 100, height / 100), dpi=100)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    for view, ax in zip(VIEWS, axes.ravel(), strict=True):
        _draw(ax, view, triangles, colours, overlay_items, centre, span)

    figure.suptitle(f"{model.name} — {source}", fontsize=13)
    figure.text(
        0.5,
        0.012,
        "   ".join(f"{name} {value:+.3f}" for name, value in values.items())
        + "   (rad / m)   ·   "
        + "orange: joint axes · red/green/blue: joint frame x/y/z"
        + (" · magenta: payload" if payload_link else "")
        + " · not geometry",
        ha="center",
        fontsize=8,
        color="#444444",
    )
    figure.subplots_adjust(left=0.04, right=0.98, top=0.93, bottom=0.05, wspace=0.08, hspace=0.12)

    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        target,
        format="png",
        metadata={
            "Software": f"{SOFTWARE_TAG} {__version__}",
            "Title": f"{model.name}: {source}",
            "Description": json.dumps({"pose": values}),
        },
    )

    return RenderResult(
        path=target,
        created=not existed,
        robot=model.name,
        pose=values,
        pose_source=source,
        views=[view.name for view in VIEWS],
        overlay=_overlay_note(payload_link),
        omitted=omitted,
        triangles=len(triangles),
        overrides=overrides,
    )


# --------------------------------------------------------------------------- pose


def _base_pose(
    model: RobotModel,
    config: MechlintConfig | None,
    pose: str,
    names: list[str],
    torque: TorqueReport | None,
    actuators: Any,
    payloads_g: list[float] | None,
) -> tuple[dict[str, float], str, str | None]:
    if pose == "zero":
        return dict.fromkeys(names, 0.0), "every joint at zero", chain.tip(model.urdf)
    if pose != "worst":
        raise ValueError(f"unknown pose {pose!r}; use 'worst' or 'zero'")

    report = torque or torque_budget(model, config, actuators=actuators, payloads_g=payloads_g)
    worst = report.worst_joint
    if worst is None or worst.worst is None:
        return dict.fromkeys(names, 0.0), "every joint at zero (no joint to load)", None
    case = worst.worst
    load = case.payload_kg * 1e3
    what = "least margin" if worst.judged else "most torque"
    source = (
        f"worst case for {worst.joint} ({what}), "
        + ("no payload" if load == 0.0 else f"{load:g} g payload")
        + f" at {report.payload_at}"
    )
    values = {name: float(case.pose.get(name, 0.0)) for name in names}
    return values, source, report.payload_at


def _overrides(names: list[str], joints: Mapping[str, float] | None) -> dict[str, float]:
    given: dict[str, float] = {}
    for name, value in (joints or {}).items():
        if name not in names:
            raise ValueError(f"no movable joint called {name!r}; the model has: {', '.join(names)}")
        given[name] = float(value)
    return given


# --------------------------------------------------------------------------- geometry


def _arm_links(model: RobotModel) -> set[str]:
    """The links that make up the robot itself: everything that moves, and its base.

    A sensor bolted to the base a metre away is in the model, but it is not the arm,
    and framing the views around it would make the arm a thumbnail.
    """
    urdf = model.urdf
    joints = urdf.actuated_joint_names
    base = urdf.joint_map[joints[0]].parent if joints else urdf.base_link
    return chain.moving_links(urdf) | {base}


def _has_geometry(model: RobotModel, name: str) -> bool:
    return bool(model.geometries(name, which="visual-or-collision"))


def _triangles(
    model: RobotModel, poses: dict[str, np.ndarray], drawn: set[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Every visual triangle of the arm in the root frame, in metres, with a base colour."""
    moving = chain.moving_links(model.urdf)
    chunks, colours = [], []
    shade = 0
    for name in model.link_names:
        if name not in drawn:
            continue
        bodies = model.geometries(name, which="visual") or model.geometries(name, which="collision")
        if not bodies or name not in poses:
            continue
        pose = poses[name]
        if name in moving:
            base = _MOVING_GREYS[shade % len(_MOVING_GREYS)]
            shade += 1
        else:
            base = _FIXED_GREY
        for body in bodies:
            vertices = body.mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
            faces = vertices[body.mesh.faces] * model.model_scale
            chunks.append(faces)
            colours.append(np.broadcast_to(base, (len(faces), 3)))
    if not chunks:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    return np.concatenate(chunks), np.concatenate(colours)


class _Overlay(NamedTuple):
    kind: str
    label: str
    origin: np.ndarray
    vectors: tuple[np.ndarray, ...]


def _overlay_items(
    model: RobotModel, poses: dict[str, np.ndarray], names: list[str], payload_link: str | None
) -> list[_Overlay]:
    scale = model.model_scale
    items = []
    for name in names:
        joint = model.urdf.joint_map[name]
        child = poses.get(joint.child)
        if child is None:
            continue
        rotation = child[:3, :3]
        axis = rotation @ np.asarray(joint.axis, dtype=float)
        items.append(
            _Overlay(
                "joint",
                name,
                child[:3, 3] * scale,
                (axis / np.linalg.norm(axis), rotation[:, 0], rotation[:, 1], rotation[:, 2]),
            )
        )
    if payload_link is not None and payload_link in poses:
        items.append(_Overlay("payload", "payload", poses[payload_link][:3, 3] * scale, ()))
    return items


def _frame(triangles: np.ndarray, overlays: list[_Overlay]) -> tuple[np.ndarray, float]:
    """A centre and a size that fit the arm in every view, so all four share one scale."""
    points = [triangles.reshape(-1, 3)] if len(triangles) else []
    points += [item.origin[None, :] for item in overlays]
    if not points:
        return np.zeros(3), 1.0
    stacked = np.concatenate(points)
    low, high = stacked.min(axis=0), stacked.max(axis=0)
    return (low + high) / 2.0, float(max(np.linalg.norm(high - low), 1e-3))


# --------------------------------------------------------------------------- drawing


def _basis(view: View) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = np.asarray(view.forward, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(view.up, dtype=float))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return right, up, forward


def _draw(
    ax: Any,
    view: View,
    triangles: np.ndarray,
    colours: np.ndarray,
    overlays: list[_Overlay],
    centre: np.ndarray,
    span: float,
) -> None:
    from matplotlib.collections import PolyCollection

    right, up, forward = _basis(view)
    ax.set_title(view.name, fontsize=10)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("m", fontsize=7, labelpad=1)

    if len(triangles):
        flat = np.stack([triangles @ right, triangles @ up], axis=-1)
        depth = (triangles.mean(axis=1)) @ forward
        order = np.argsort(-depth)  # farthest first: painter's algorithm
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        lengths[lengths == 0.0] = 1.0
        light = -forward + 0.35 * up
        light /= np.linalg.norm(light)
        intensity = 0.45 + 0.55 * np.abs((normals / lengths[:, None]) @ light)
        faces = np.clip(colours * intensity[:, None], 0.0, 1.0)[order]
        ax.add_collection(
            PolyCollection(
                flat[order], facecolors=faces, edgecolors=faces, linewidths=0.15, zorder=1
            )
        )

    arrow = 0.07 * span
    triad = 0.035 * span
    labelled: list[np.ndarray] = []
    for item in overlays:
        at = np.array([item.origin @ right, item.origin @ up])
        if item.kind == "payload":
            ax.plot(*at, marker="X", markersize=9, color=_PAYLOAD_COLOUR, zorder=6)
            continue
        axis, *frame = item.vectors
        for vector, colour in zip(frame, _TRIAD_COLOURS, strict=True):
            tip = at + triad * np.array([vector @ right, vector @ up])
            ax.plot(*zip(at, tip, strict=True), color=colour, linewidth=1.0, zorder=4)
        tip = arrow * np.array([axis @ right, axis @ up])
        if np.linalg.norm(tip) > 1e-3 * span:
            ax.arrow(
                *at, *tip, color=_AXIS_COLOUR, width=0.004 * span, head_width=0.018 * span,
                length_includes_head=True, zorder=5,
            )  # fmt: skip
        else:  # the axis points at the camera: a dot is the honest drawing
            ax.plot(*at, marker="o", markersize=5, color=_AXIS_COLOUR, zorder=5)
        # Joints that share an origin (a wrist) would print their names on top of each
        # other; each later one steps down a line instead.
        stacked = sum(1 for seen in labelled if np.linalg.norm(seen - at) < 0.02 * span)
        labelled.append(at)
        ax.annotate(
            item.label,
            at,
            xytext=(6, 6 - 10 * stacked),
            textcoords="offset points",
            fontsize=7,
            color="#7a3b00",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.7},
            zorder=7,
        )

    middle = np.array([centre @ right, centre @ up])
    half = 0.55 * span
    ax.set_xlim(middle[0] - half, middle[0] + half)
    ax.set_ylim(middle[1] - half, middle[1] + half)


def _overlay_note(payload_link: str | None) -> list[str]:
    note = [
        "orange arrows: each movable joint's axis, positive by the right-hand rule; a dot "
        "where the axis points at the camera",
        "short red/green/blue lines: x/y/z of each joint's child frame",
        "labels: joint names",
    ]
    if payload_link is not None:
        note.append(f"magenta X: where the payload hangs ({payload_link})")
    note.append(
        "every overlay is drawn on top of the geometry, even where the arm would hide it; "
        "views are orthographic, in the model's root frame, +z up"
    )
    return note


def _is_ours(path: Path) -> bool:
    """Whether a PNG on disk carries mechlint's tag, i.e. is an earlier render."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            return str(image.info.get("Software", "")).startswith(SOFTWARE_TAG)
    except Exception:
        return False
