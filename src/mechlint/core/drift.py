"""Does the URDF still describe the CAD it was made from?

A STEP-to-URDF converter runs once. The robot then keeps changing: a part is
re-modelled, an STL is re-exported, a joint origin is typed in by hand. This
module re-asks the question on every run, in four parts:

* **D001** -- every joint axis has to pass through the bore the CAD gives it.
  For each joint, in both parts it connects, the cylindrical faces of the STEP
  file are searched for an axis parallel to the joint's, and the distance
  between the two is the drift. Hole-to-hole spacing per link comes out of the
  same matches and is reported next to the URDF's joint-to-joint distance.
* **D005** -- the ``<mass>`` in the URDF has to be the one mechlint computes
  from the geometry today. A stale ``inertials.xacro`` is the usual cause.
* **D006** -- geometry whose bytes changed since the last accepted report.
  The baseline is simply a committed ``mechlint drift --format json``.
* **D007** -- a STEP and the mesh of the same link have to be the same part, in
  the same frame, or nothing measured on the STEP applies to the URDF.

A STEP file is matched to a link by name: ``meshes/link_1.stl`` looks for
``meshes/link_1.step`` (or ``.stp``) beside it, and ``parts:`` in
``mechlint.yaml`` points anywhere else. A build123d part script can add a
sidecar, ``link_1.features.json``, that names its axes by joint -- then nothing
is searched for. Everything here is read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, computed_field

from mechlint.core import step, units
from mechlint.core.checks import Finding, Severity, finding
from mechlint.core.config import DriftConfig, MechlintConfig
from mechlint.core.geometry import Vec3, load_mesh
from mechlint.core.inertia import InertiaReport, compute_inertia
from mechlint.core.urdf import RobotModel

#: Next to a part, named after it: ``link_1.features.json``.
SIDECAR_SUFFIX = ".features.json"

#: The suffixes a STEP file beside a mesh is looked for under, in this order.
_STEP_SUFFIXES = (".step", ".stp", ".STEP", ".STP")

#: How far a bore's axis may tilt from the joint's and still be the bore the joint
#: turns in. A tilted bore is real drift too, but it is not what this check measures.
PARALLEL_DEG = 0.5

#: A STEP and a mesh whose bounding boxes differ by more than this fraction of the
#: part's size (and at least 1 mm) are not the same part in the same frame (D007).
SAME_PART_TOLERANCE = 0.01
SAME_PART_FLOOR_MM = 1.0

#: Joints whose axis is a line a bore can turn about. A prismatic axis is a slide
#: direction: its rods can sit anywhere, so there is no one bore to compare with.
_ROTARY = frozenset({"revolute", "continuous"})

#: Mass sources mechlint computed itself. The others ("urdf", "none") are the URDF's
#: own number handed back, which cannot disagree with itself.
_COMPUTED = frozenset({"estimated", "measured", "components"})


class DriftError(ValueError):
    """A drift input could not be read. Carries a hint about what to do."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


# --------------------------------------------------------------------------- results


class PartFile(BaseModel):
    """One mesh of one link, and the CAD file drift measured it against."""

    model_config = ConfigDict(frozen=True)

    link: str
    mesh: str = Field(description="The mesh the URDF references, relative to the project.")
    step: str | None = Field(default=None, description="The STEP file found for it, if any.")
    sidecar: str | None = Field(default=None, description="A named-feature JSON, if any.")
    same_part: bool | None = Field(
        default=None,
        description="Whether the STEP and the mesh have the same bounds in the same frame. "
        "None when there is no STEP to compare. False is check D007.",
    )
    bounds_error_mm: float | None = Field(
        default=None, description="Largest difference between the two bounding boxes, real mm."
    )
    step_volume_m3: float | None = Field(
        default=None, description="The STEP's own volume: exact, where an open mesh has none."
    )
    axes: int = Field(default=0, description="Cylinder axes found in the STEP.")
    note: str | None = None


class AxisMatch(BaseModel):
    """One joint axis, in one of the two parts it connects, against the CAD."""

    model_config = ConfigDict(frozen=True)

    joint: str
    side: Literal["parent", "child"] = Field(
        description="Which end of the joint this part is. The parent holds the joint origin; "
        "the child's own frame sits on the axis."
    )
    link: str
    part: str | None = Field(default=None, description="The file the axis was read from.")
    found: bool = Field(description="Whether a parallel CAD axis was inside the search radius.")
    named: bool = Field(
        default=False, description="True when a sidecar named this axis: nothing was searched."
    )
    offset_mm: float | None = Field(
        default=None, description="Distance between the URDF's axis and the CAD's, real mm."
    )
    offset_xyz_mm: Vec3 | None = Field(
        default=None,
        description="CAD axis minus URDF axis, in the link's frame, real mm: which way to move.",
    )
    angle_deg: float | None = Field(default=None, description="Tilt between the two axes.")
    radii_mm: list[float] = Field(
        default_factory=list, description="Radii of the cylinders on the matched CAD axis."
    )
    urdf_xyz: Vec3 = Field(description="The URDF's point on the axis, link frame, URDF units.")
    cad_xyz: Vec3 | None = Field(
        default=None,
        description="The point on the CAD axis nearest urdf_xyz, link frame, URDF units. On the "
        "parent side this is the joint <origin xyz> that would agree with the CAD.",
    )
    ok: bool | None = Field(default=None, description="None when not judged (nothing found).")


class Spacing(BaseModel):
    """Joint-to-joint distance in the URDF against hole-to-hole distance in the CAD."""

    model_config = ConfigDict(frozen=True)

    link: str
    joints: tuple[str, str]
    urdf_mm: float
    cad_mm: float

    @computed_field  # type: ignore[prop-decorator]
    @property
    def difference_mm(self) -> float:
        return self.cad_mm - self.urdf_mm


class MassDrift(BaseModel):
    """What the URDF says a link weighs, against what mechlint computes today."""

    model_config = ConfigDict(frozen=True)

    link: str
    urdf_mass_kg: float
    computed_mass_kg: float
    mass_source: str
    carried: bool
    convex_hull: bool = Field(
        default=False, description="The computed mass is from an open mesh's convex hull (M001)."
    )
    step_mass_kg: float | None = Field(
        default=None,
        description="The same link with its shell from the STEP's closed volume instead: "
        "context for a convex-hull figure, not what `inertia` writes.",
    )
    com_shift_mm: float | None = Field(
        default=None, description="Distance between the URDF's centre of mass and mechlint's."
    )
    ok: bool

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ratio(self) -> float:
        return self.urdf_mass_kg / self.computed_mass_kg


class FileHash(BaseModel):
    """One geometry file and its bytes, for the baseline."""

    model_config = ConfigDict(frozen=True)

    path: str
    link: str
    kind: Literal["mesh", "step", "sidecar"]
    sha256: str


class FileChange(BaseModel):
    """A geometry file that is not what the baseline recorded."""

    model_config = ConfigDict(frozen=True)

    path: str
    link: str | None = None
    status: Literal["changed", "added", "removed"]


class DriftReport(BaseModel):
    """One ``mechlint drift`` run. Its JSON is also the next run's baseline."""

    robot: str
    source: Path
    model_scale: float
    tolerance_mm: float
    search_mm: float
    mass_tolerance: float
    parts: list[PartFile] = Field(default_factory=list)
    axes: list[AxisMatch] = Field(default_factory=list)
    spacings: list[Spacing] = Field(default_factory=list)
    masses: list[MassDrift] = Field(default_factory=list)
    files: list[FileHash] = Field(default_factory=list)
    baseline: str | None = Field(default=None, description="The baseline compared with, if any.")
    changes: list[FileChange] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    skipped: dict[str, str] = Field(
        default_factory=dict, description="Check id -> why it did not run. Silence is not a pass."
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        return not any(f.severity is Severity.FAIL for f in self.findings)

    @property
    def unmatched(self) -> list[AxisMatch]:
        return [axis for axis in self.axes if not axis.found]


# --------------------------------------------------------------------------- compute


def drift(
    model: RobotModel,
    config: MechlintConfig | None = None,
    *,
    inertia: InertiaReport | None = None,
    actuators: Any = None,
    tolerance_mm: float | None = None,
    search_mm: float | None = None,
    mass_tolerance: float | None = None,
    baseline: str | Path | None = None,
) -> DriftReport:
    """Compare the URDF with its CAD: joint axes, masses, and what changed since the baseline.

    Every keyword overrides ``drift:`` in ``mechlint.yaml`` for this call.
    """
    settings = config.drift if config is not None else DriftConfig()
    tolerance = settings.tolerance_mm if tolerance_mm is None else tolerance_mm
    search = settings.search_mm if search_mm is None else search_mm
    mass_tol = settings.mass_tolerance if mass_tolerance is None else mass_tolerance
    for name, value in (("tolerance_mm", tolerance), ("search_mm", search), ("mass", mass_tol)):
        if value <= 0.0:
            raise ValueError(f"{name} must be positive, got {value:g}")

    root = config.base_dir if config is not None else model.path.parent
    findings: list[Finding] = []
    skipped: dict[str, str] = {}

    bodies = _bodies(model, config)
    cad = _Cad(model, root)
    for body in bodies:
        cad.read(body)
    if cad.unavailable is not None:
        reason = f"needs the [step] extra to read STEP files: {cad.unavailable.hint}"
        skipped["D001"] = reason
        skipped["D007"] = reason
    elif not any(body.step or body.sidecar for body in bodies):
        skipped["D001"] = (
            "no STEP file beside any mesh (link_1.stl -> link_1.step) and no parts: in "
            "mechlint.yaml; a mesh has no features to measure"
        )
    findings += cad.findings

    axes = [] if "D001" in skipped else _match_axes(model, cad, search, tolerance)
    findings += _d001(axes, tolerance, search)

    report_inertia = inertia
    masses: list[MassDrift] = []
    if config is None:
        skipped["D005"] = (
            "needs mechlint.yaml: without its materials and infill, mechlint's mass is "
            "solid PLA, and comparing that with a printed part says nothing"
        )
    else:
        report_inertia = report_inertia or compute_inertia(model, config, actuators=actuators)
        masses = _masses(model, report_inertia, cad, mass_tol)
        findings += _d005(masses, mass_tol)

    files = _hashes(bodies, model, root)
    baseline_path = (
        Path(baseline) if baseline is not None else (config.baseline_path if config else None)
    )
    changes: list[FileChange] = []
    if baseline_path is None:
        skipped["D006"] = (
            "no baseline: accept the current state with `mechlint drift --format json > "
            "mechlint-drift.json` and set drift.baseline in mechlint.yaml"
        )
    elif not baseline_path.is_file():
        skipped["D006"] = (
            f"baseline {baseline_path} does not exist yet: create it with "
            f"`mechlint drift --format json > {baseline_path.name}`"
        )
    else:
        before = _load_baseline(baseline_path)
        changes = _changes(before, files)
        findings += _d006(changes, before, masses)

    return DriftReport(
        robot=model.name,
        source=model.path,
        model_scale=model.model_scale,
        tolerance_mm=tolerance,
        search_mm=search,
        mass_tolerance=mass_tol,
        parts=[body.result for body in bodies],
        axes=axes,
        spacings=_spacings(axes, cad, model),
        masses=masses,
        files=files,
        baseline=None if baseline_path is None else _relative(baseline_path, root),
        changes=changes,
        findings=findings,
        skipped=skipped,
    )


# --------------------------------------------------------------------------- parts


@dataclass
class _Body:
    """One mesh of one link, with where its CAD lives and how it is placed."""

    link: str
    mesh: Path
    scale: np.ndarray
    origin: np.ndarray
    step: Path | None = None
    sidecar: Path | None = None
    result: PartFile = field(default=None)  # type: ignore[assignment]


@dataclass
class _Line:
    """An axis in a link's frame, URDF units."""

    point: np.ndarray
    direction: np.ndarray
    radii: list[float]
    part: str
    name: str | None = None


def _bodies(model: RobotModel, config: MechlintConfig | None) -> list[_Body]:
    """Every mesh a link draws with, and the STEP and sidecar found for each.

    Visual meshes first: they are the part as designed, while a collision mesh is
    often a simplified stand-in. A link that has only collision meshes uses those.
    """
    parts = config.parts if config is not None else {}
    found: list[_Body] = []
    for link in model.urdf.robot.links:
        elements = [v for v in link.visuals if _mesh_of(v) is not None] or [
            c for c in link.collisions if _mesh_of(c) is not None
        ]
        for index, element in enumerate(elements):
            mesh = _mesh_of(element)
            path = model.resolver.resolve_uri(mesh.filename, relative_to=model.path.parent)
            scale = np.ones(3) if mesh.scale is None else np.asarray(mesh.scale, dtype=float)
            origin = element.origin
            body = _Body(
                link=link.name,
                mesh=path,
                scale=np.broadcast_to(scale, (3,)).astype(float),
                origin=np.eye(4) if origin is None else np.asarray(origin, dtype=float),
            )
            if index == 0 and link.name in parts and config is not None:
                body.step = config.resolve(parts[link.name])
            else:
                body.step = _beside(path, _STEP_SUFFIXES)
            body.sidecar = _sidecar(body)
            found.append(body)
    return found


def _mesh_of(element: object) -> Any:
    geometry = getattr(element, "geometry", None)
    return None if geometry is None else geometry.mesh


def _beside(path: Path, suffixes: tuple[str, ...]) -> Path | None:
    for suffix in suffixes:
        candidate = path.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return None


def _sidecar(body: _Body) -> Path | None:
    for part in (body.step, body.mesh):
        if part is not None:
            candidate = part.with_name(part.stem + SIDECAR_SUFFIX)
            if candidate.is_file():
                return candidate
    return None


class _Cad:
    """Reads each body's CAD once and keeps its axes in the link's frame."""

    def __init__(self, model: RobotModel, root: Path) -> None:
        self.model = model
        self.root = root
        self.lines: dict[str, list[_Line]] = {}
        self.step_volume: dict[str, float] = {}
        self._no_volume: set[str] = set()
        self.findings: list[Finding] = []
        self.unavailable: step.StepUnavailable | None = None

    def closed_volumes(self) -> dict[str, float]:
        """Each link's volume from its STEP files, where every mesh of the link has one."""
        return {
            link: volume for link, volume in self.step_volume.items() if link not in self._no_volume
        }

    def mm_to_urdf(self) -> float:
        """URDF units per CAD millimetre. The mesh scale cancels out: a STEP is absolute."""
        return units.MM / self.model.model_scale

    def to_link(self, body: _Body, point_mm: np.ndarray) -> np.ndarray:
        return (body.origin @ np.append(np.asarray(point_mm) * self.mm_to_urdf(), 1.0))[:3]

    def direction_to_link(self, body: _Body, direction: np.ndarray) -> np.ndarray:
        turned = body.origin[:3, :3] @ np.asarray(direction, dtype=float)
        return turned / np.linalg.norm(turned)

    def read(self, body: _Body) -> None:
        result: dict[str, Any] = {
            "link": body.link,
            "mesh": _relative(body.mesh, self.root),
            "step": None if body.step is None else _relative(body.step, self.root),
            "sidecar": None if body.sidecar is None else _relative(body.sidecar, self.root),
        }
        if body.step is not None and not body.step.is_file():
            result["note"] = "parts: in mechlint.yaml names a STEP file that does not exist"
            body.step = None
            result["step"] = None
        if body.step is not None and self.unavailable is None:
            try:
                part = step.read_step(body.step)
            except step.StepUnavailable as error:
                self.unavailable = error
            except Exception as error:
                result["note"] = f"could not read the STEP file: {error}"
            else:
                result.update(self._compare(body, part))
                if result["same_part"]:
                    self.step_volume[body.link] = (
                        self.step_volume.get(body.link, 0.0) + part.volume_mm3 * units.MM**3
                    )
                    self.lines.setdefault(body.link, []).extend(
                        _Line(
                            point=self.to_link(body, np.asarray(axis.point_mm)),
                            direction=self.direction_to_link(body, np.asarray(axis.direction)),
                            radii=list(axis.radii_mm),
                            part=body.step.name,
                        )
                        for axis in part.axes
                    )
        if not result.get("same_part"):
            self._no_volume.add(body.link)
        if body.sidecar is not None:
            try:
                self.lines.setdefault(body.link, []).extend(self._named(body))
            except DriftError as error:
                result["note"] = error.message
        body.result = PartFile(**result)

    def _compare(self, body: _Body, part: step.StepPart) -> dict[str, Any]:
        """D007: the STEP and the mesh must be the same part, in the same frame."""
        mesh = load_mesh(body.mesh)
        mesh_bounds = np.asarray(mesh.bounds, dtype=float) * body.scale  # URDF units
        step_bounds = np.asarray(part.bounds_mm, dtype=float) * self.mm_to_urdf()
        to_mm = self.model.model_scale / units.MM
        error_mm = float(np.abs(mesh_bounds - step_bounds).max() * to_mm)
        size_mm = float((step_bounds[1] - step_bounds[0]).max() * to_mm)
        allowed = max(SAME_PART_FLOOR_MM, SAME_PART_TOLERANCE * size_mm)
        same = error_mm <= allowed
        if not same:
            self.findings.append(
                finding(
                    "D007",
                    Severity.WARN,
                    f"{body.link}: {body.step.name if body.step else ''}",
                    f"bounds differ from {body.mesh.name} by {error_mm:.1f} mm (allowed "
                    f"{allowed:.1f}); D001 not run for this part. If every part does this, "
                    "check robot.model_scale and the <mesh scale>",
                )
            )
        return {
            "same_part": same,
            "bounds_error_mm": error_mm,
            "step_volume_m3": part.volume_mm3 * units.MM**3,
            "axes": len(part.axes),
        }

    def _named(self, body: _Body) -> list[_Line]:
        """Axes a part script named by joint, in the part's own frame and units."""
        assert body.sidecar is not None
        try:
            raw = json.loads(body.sidecar.read_text())
            per_unit = units.resolve_scale(str(raw.get("units", "mm"))) / units.MM
            named = raw["axes"]
            lines = []
            for joint, axis in named.items():
                point = np.asarray(axis["point"], dtype=float).reshape(3) * per_unit
                direction = step.canonical_direction(
                    np.asarray(axis["direction"], dtype=float).reshape(3)
                )
                lines.append(
                    _Line(
                        point=self.to_link(body, point),
                        direction=self.direction_to_link(body, direction),
                        radii=[float(axis["radius"]) * per_unit] if "radius" in axis else [],
                        part=body.sidecar.name,
                        name=str(joint),
                    )
                )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise DriftError(
                f"{body.sidecar.name} is not a feature sidecar: {error}",
                'expected {"units": "mm", "axes": {"joint_3": {"point": [x, y, z], '
                '"direction": [dx, dy, dz]}}}',
            ) from error
        unknown = sorted(line.name for line in lines if line.name not in self.model.urdf.joint_map)
        if unknown:
            raise DriftError(f"{body.sidecar.name} names joints the model does not have: {unknown}")
        return lines


# --------------------------------------------------------------------------- D001


def _match_axes(
    model: RobotModel, cad: _Cad, search_mm: float, tolerance_mm: float
) -> list[AxisMatch]:
    """Each rotary joint, at both of its ends, against the nearest parallel CAD axis."""
    radius = search_mm * cad.mm_to_urdf()
    to_mm = model.model_scale / units.MM
    matches = []
    for joint in model.urdf.robot.joints:
        if joint.type not in _ROTARY or joint.axis is None:
            continue
        origin = np.eye(4) if joint.origin is None else np.asarray(joint.origin, dtype=float)
        axis = np.asarray(joint.axis, dtype=float)
        ends = (
            ("parent", joint.parent, origin[:3, 3], origin[:3, :3] @ axis),
            ("child", joint.child, np.zeros(3), axis),
        )
        for side, link, point, direction in ends:
            if link not in cad.lines:
                continue  # no CAD for this link: listed under parts, not judged here
            unit = direction / np.linalg.norm(direction)
            matches.append(
                _match(joint.name, side, link, point, unit, cad.lines[link], radius, to_mm)
            )
    return [
        axis
        if not axis.found or axis.offset_mm is None
        else axis.model_copy(update={"ok": axis.offset_mm <= tolerance_mm})
        for axis in matches
    ]


def _match(
    joint: str,
    side: Literal["parent", "child"],
    link: str,
    point: np.ndarray,
    direction: np.ndarray,
    lines: list[_Line],
    radius: float,
    to_mm: float,
) -> AxisMatch:
    named = [line for line in lines if line.name == joint]
    candidates = named or [line for line in lines if line.name is None]
    best: tuple[float, _Line, np.ndarray, float] | None = None
    for line in candidates:
        tilt = float(np.degrees(np.arccos(min(1.0, abs(float(line.direction @ direction))))))
        if not named and tilt > PARALLEL_DEG:
            continue
        foot = _foot(point, line)
        distance = float(np.linalg.norm(foot - point))
        if not named and distance > radius:
            continue
        if best is None or distance < best[0]:
            best = (distance, line, foot, tilt)

    base = {"joint": joint, "side": side, "link": link, "urdf_xyz": _vec3(point)}
    if best is None:
        part = lines[0].part if lines else None
        return AxisMatch(**base, part=part, found=False)
    distance, line, foot, tilt = best
    return AxisMatch(
        **base,
        part=line.part,
        found=True,
        named=bool(named),
        offset_mm=distance * to_mm,
        offset_xyz_mm=_vec3(_clean((foot - point) * to_mm)),
        angle_deg=tilt,
        radii_mm=line.radii,
        cad_xyz=_vec3(_clean(foot)),
    )


def _foot(point: np.ndarray, line: _Line) -> np.ndarray:
    """The point on ``line`` nearest ``point``."""
    return line.point + ((point - line.point) @ line.direction) * line.direction


def _d001(axes: list[AxisMatch], tolerance_mm: float, search_mm: float) -> list[Finding]:
    found: list[Finding] = []
    for axis in axes:
        if not axis.found:
            found.append(
                finding(
                    "D001",
                    Severity.INFO,
                    f"{axis.joint} in {axis.part or axis.link}",
                    f"no bore parallel to the joint axis within {search_mm:g} mm in {axis.link}; "
                    "not judged",
                )
            )
            continue
        assert axis.offset_mm is not None and axis.cad_xyz is not None
        if axis.offset_mm <= tolerance_mm:
            continue
        where = (
            f'the CAD puts it at <origin xyz="{_xyz(axis.cad_xyz)}"> in {axis.link}, the URDF '
            f'at "{_xyz(axis.urdf_xyz)}"'
            if axis.side == "parent"
            else f"{axis.link}'s own frame sits {axis.offset_mm:.2f} mm off the bore -- move "
            f"its meshes by {_xyz(tuple(-v for v in axis.offset_xyz_mm or (0, 0, 0)))} mm, or "
            "move the joint and its parent's bore together"
        )
        found.append(
            finding(
                "D001",
                Severity.FAIL,
                f"{axis.joint} in {axis.part}",
                f"axis is {axis.offset_mm:.2f} mm from the bore "
                f"(r {', '.join(f'{r:g}' for r in axis.radii_mm)} mm) -- {where}",
            )
        )
    return found


def _spacings(axes: list[AxisMatch], cad: _Cad, model: RobotModel) -> list[Spacing]:
    """Hole-to-hole against joint-to-joint, for every two parallel axes in one part."""
    to_mm = model.model_scale / units.MM
    by_link: dict[str, list[AxisMatch]] = {}
    for axis in axes:
        if axis.found:
            by_link.setdefault(axis.link, []).append(axis)
    spacings = []
    for link, matched in by_link.items():
        directions = {axis.joint: _urdf_direction(model, axis.joint, axis.side) for axis in matched}
        for i, first in enumerate(matched):
            for second in matched[i + 1 :]:
                a, b = directions[first.joint], directions[second.joint]
                if np.degrees(np.arccos(min(1.0, abs(float(a @ b))))) > PARALLEL_DEG:
                    continue
                urdf = _line_gap(np.asarray(first.urdf_xyz), np.asarray(second.urdf_xyz), a)
                cad_gap = _line_gap(np.asarray(first.cad_xyz), np.asarray(second.cad_xyz), a)
                spacings.append(
                    Spacing(
                        link=link,
                        joints=(first.joint, second.joint),
                        urdf_mm=urdf * to_mm,
                        cad_mm=cad_gap * to_mm,
                    )
                )
    return spacings


def _urdf_direction(model: RobotModel, joint_name: str, side: str) -> np.ndarray:
    joint = model.urdf.joint_map[joint_name]
    axis = np.asarray(joint.axis, dtype=float)
    if side == "parent" and joint.origin is not None:
        axis = np.asarray(joint.origin, dtype=float)[:3, :3] @ axis
    return axis / np.linalg.norm(axis)


def _line_gap(p: np.ndarray, q: np.ndarray, direction: np.ndarray) -> float:
    """Distance between two parallel lines through ``p`` and ``q``."""
    gap = q - p
    return float(np.linalg.norm(gap - (gap @ direction) * direction))


# --------------------------------------------------------------------------- D005


def _masses(
    model: RobotModel, inertia: InertiaReport, cad: _Cad, tolerance: float
) -> list[MassDrift]:
    """The URDF's ``<mass>`` against the mass mechlint computes from the same geometry."""
    step_volume = cad.closed_volumes()
    result = []
    for link in inertia.links:
        if link.mass_source not in _COMPUTED or link.mass_kg <= 0.0:
            continue
        if link.urdf_mass_kg is None or link.urdf_mass_kg <= 0.0:
            continue  # U006's finding, not drift's
        declared = model.declared_inertial(link.link)
        com_shift = None
        if declared is not None and declared.origin is not None:
            urdf_com = np.asarray(declared.origin, dtype=float)[:3, 3] * model.model_scale
            com_shift = float(np.linalg.norm(urdf_com - np.asarray(link.com_m)) / units.MM)
        step_mass = None
        if (
            link.convex_hull_fallback
            and link.mass_source == "estimated"
            and link.density_kg_m3 is not None
            and link.shell_mass_kg is not None
            and link.link in step_volume
        ):
            shell = link.density_kg_m3 * (link.infill or 1.0) * step_volume[link.link]
            step_mass = link.mass_kg - link.shell_mass_kg + shell
        relative = abs(link.urdf_mass_kg - link.mass_kg) / link.mass_kg
        result.append(
            MassDrift(
                link=link.link,
                urdf_mass_kg=link.urdf_mass_kg,
                computed_mass_kg=link.mass_kg,
                mass_source=link.mass_source,
                carried=link.carried,
                convex_hull=link.convex_hull_fallback,
                step_mass_kg=step_mass,
                com_shift_mm=com_shift,
                ok=relative <= tolerance,
            )
        )
    return result


def _d005(masses: list[MassDrift], tolerance: float) -> list[Finding]:
    found = []
    for mass in masses:
        if mass.ok:
            continue
        notes = []
        if mass.convex_hull:
            notes.append("computed from an open mesh's convex hull (M001), so an over-estimate")
            if mass.step_mass_kg is not None:
                notes.append(f"its STEP's closed volume gives {mass.step_mass_kg * 1e3:.1f} g")
        if mass.com_shift_mm is not None:
            notes.append(f"centres of mass {mass.com_shift_mm:.1f} mm apart")
        if not mass.carried:
            notes.append("no joint carries this link, so no torque moves")
        found.append(
            finding(
                "D005",
                Severity.FAIL if mass.carried else Severity.WARN,
                mass.link,
                f"URDF says {mass.urdf_mass_kg * 1e3:.1f} g, mechlint computes "
                f"{mass.computed_mass_kg * 1e3:.1f} g ({mass.mass_source}), "
                f"{mass.ratio:.2f}x, more than {tolerance:.0%} apart"
                + "".join(f"; {note}" for note in notes),
            )
        )
    return found


# --------------------------------------------------------------------------- D006


def _hashes(bodies: list[_Body], model: RobotModel, root: Path) -> list[FileHash]:
    """Every geometry file the model draws with, plus the CAD it was checked against."""
    seen: dict[str, FileHash] = {}
    for link in model.urdf.robot.links:
        for element in [*link.visuals, *link.collisions]:
            mesh = _mesh_of(element)
            if mesh is None:
                continue
            path = model.resolver.resolve_uri(mesh.filename, relative_to=model.path.parent)
            _add(seen, path, link.name, "mesh", root)
    for body in bodies:
        if body.step is not None:
            _add(seen, body.step, body.link, "step", root)
        if body.sidecar is not None:
            _add(seen, body.sidecar, body.link, "sidecar", root)
    return sorted(seen.values(), key=lambda item: item.path)


def _add(seen: dict[str, FileHash], path: Path, link: str, kind: str, root: Path) -> None:
    key = _relative(path, root)
    if key in seen or not path.is_file():
        return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    seen[key] = FileHash(path=key, link=link, kind=kind, sha256=digest)  # type: ignore[arg-type]


def _load_baseline(path: Path) -> dict[str, Any]:
    """The parts of an earlier drift report that a comparison needs, read leniently.

    Only ``files`` and ``masses`` are read, so a baseline written by an older
    mechlint still compares as long as those two kept their shape.
    """
    try:
        raw = json.loads(path.read_text())
        files = {item["path"]: item for item in raw["files"]}
        masses = {item["link"]: float(item["computed_mass_kg"]) for item in raw.get("masses", [])}
    except (OSError, ValueError, KeyError, TypeError, ValidationError) as error:
        raise DriftError(
            f"{path} is not a mechlint drift report: {error}",
            "the baseline is the JSON output of `mechlint drift --format json`",
        ) from error
    return {"files": files, "masses": masses}


def _changes(before: dict[str, Any], files: list[FileHash]) -> list[FileChange]:
    old: dict[str, dict[str, Any]] = before["files"]
    now = {item.path: item for item in files}
    changes = [
        FileChange(path=path, link=item.link, status="added" if path not in old else "changed")
        for path, item in now.items()
        if path not in old or old[path].get("sha256") != item.sha256
    ]
    changes += [
        FileChange(path=path, link=item.get("link"), status="removed")
        for path, item in old.items()
        if path not in now
    ]
    return sorted(changes, key=lambda change: change.path)


def _d006(
    changes: list[FileChange], before: dict[str, Any], masses: list[MassDrift]
) -> list[Finding]:
    now = {mass.link: mass.computed_mass_kg for mass in masses}
    found = []
    for change in changes:
        message = {
            "changed": "bytes differ from the baseline",
            "added": "not in the baseline",
            "removed": "in the baseline, no longer in the model",
        }[change.status]
        then = before["masses"].get(change.link)
        if then is not None and change.link in now and abs(now[change.link] - then) > 1e-9:
            message += f"; {change.link} {then * 1e3:.1f} g -> {now[change.link] * 1e3:.1f} g"
        found.append(finding("D006", Severity.WARN, change.path, message))
    return found


# --------------------------------------------------------------------------- helpers


def _relative(path: Path, root: Path) -> str:
    """A path as the project sees it, so a baseline compares across machines."""
    try:
        return Path(os.path.relpath(Path(path).resolve(), root.resolve())).as_posix()
    except ValueError:  # another drive, on Windows
        return Path(path).as_posix()


def _clean(values: np.ndarray) -> np.ndarray:
    """Float noise from a frame transform (1e-17 for a zero) rounded away, -0.0 included."""
    return np.round(np.asarray(values, dtype=float), 12) + 0.0


def _vec3(values: object) -> Vec3:
    a = np.asarray(values, dtype=float).reshape(3)
    return (float(a[0]), float(a[1]), float(a[2]))


def _xyz(values: tuple[float, ...]) -> str:
    return " ".join(f"{v:.6g}" for v in values)
