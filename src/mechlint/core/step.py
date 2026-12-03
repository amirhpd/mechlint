"""What a STEP file says that a mesh cannot: where its holes and bores are.

A triangle mesh has no features -- a bore is a few hundred facets that happen to
lie on a cylinder. A STEP file keeps the cylinder: its axis, its radius. That is
what ``drift`` compares the URDF's joint axes with, and it works with whatever
CAD wrote the file (CATIA, SolidWorks, Fusion, FreeCAD, build123d).

Reading STEP needs the OCCT kernel, which comes with the ``[step]`` extra
(build123d). It is imported here and nowhere else, lazily, so the core stays
light and a missing extra is a skipped check with a hint, not an ImportError.

Coordinates are millimetres in the part's own frame: OCCT converts every STEP to
millimetres on import, whatever unit the file was written in.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from mechlint.core.geometry import STEP_SUFFIXES, Vec3

#: Two cylinder faces whose axes are closer than this (mm, and radians) lie on one
#: axis. CAD splits a bore into two half-faces, and a counterbore is two radii on one
#: axis; both are one feature as far as a joint is concerned.
_SAME_LINE_MM = 1e-3
_SAME_DIRECTION = 1e-6


class StepUnavailable(RuntimeError):
    """The ``[step]`` extra is not installed. Carries the command that fixes it."""

    def __init__(self) -> None:
        super().__init__("reading STEP needs the OCCT kernel, which is not installed")
        self.message = str(self)
        self.hint = "pip install 'mechlint[step]' (build123d, which brings OCCT)"


class CadAxis(BaseModel):
    """One axis that one or more cylindrical faces turn about: a bore, a boss, a pin."""

    model_config = ConfigDict(frozen=True)

    point_mm: Vec3 = Field(description="The point on the axis closest to the part's origin.")
    direction: Vec3 = Field(description="Unit vector, sign normalised.")
    radii_mm: list[float] = Field(description="Every radius on this axis, smallest first.")
    faces: int = Field(description="How many cylindrical faces share the axis.")


class StepPart(BaseModel):
    """A STEP file reduced to what drift needs: its extent, volume and axes."""

    model_config = ConfigDict(frozen=True)

    path: Path
    bounds_mm: tuple[Vec3, Vec3]
    volume_mm3: float
    axes: list[CadAxis] = Field(default_factory=list)


def is_step(path: Path) -> bool:
    return path.suffix.lower() in STEP_SUFFIXES


def available() -> bool:
    """Whether the ``[step]`` extra is installed, without importing it twice."""
    try:
        import build123d  # noqa: F401
    except ImportError:
        return False
    return True


def read_step(path: str | Path) -> StepPart:
    """Bounds, volume and cylinder axes of a STEP part, in millimetres.

    Cached on the file's path, size and modification time: a run that reads the
    same part for two links reads it once, and an edited file is read again.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"STEP file not found: {path}")
    stat = path.stat()
    return _read(path, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=64)
def _read(path: Path, _size: int, _mtime: int) -> StepPart:
    try:
        from build123d import GeomType, import_step
    except ImportError as error:
        raise StepUnavailable() from error

    shape = import_step(str(path))
    box = shape.bounding_box(optimal=True)
    cylinders = []
    for face in shape.faces():
        if face.geom_type != GeomType.CYLINDER:
            continue
        axis = face.axis_of_rotation
        point = np.array([axis.position.X, axis.position.Y, axis.position.Z], dtype=float)
        direction = np.array([axis.direction.X, axis.direction.Y, axis.direction.Z], dtype=float)
        cylinders.append((point, direction, float(face.radius)))
    return StepPart(
        path=path,
        bounds_mm=(_vec3(tuple(box.min)), _vec3(tuple(box.max))),
        volume_mm3=float(shape.volume),
        axes=group_axes(cylinders),
    )


def group_axes(cylinders: list[tuple[np.ndarray, np.ndarray, float]]) -> list[CadAxis]:
    """Merge cylinder faces that turn about the same line into one axis each.

    Each axis is stored by its canonical form -- direction with a positive leading
    component, point at the foot of the perpendicular from the origin -- so two
    faces of the same bore compare equal however the CAD happened to orient them.
    """
    groups: list[tuple[np.ndarray, np.ndarray, list[float]]] = []
    for point, direction, radius in cylinders:
        unit = canonical_direction(direction)
        foot = point - (point @ unit) * unit
        for g_point, g_direction, radii in groups:
            if np.linalg.norm(np.cross(g_direction, unit)) > _SAME_DIRECTION:
                continue
            if np.linalg.norm(foot - g_point) <= _SAME_LINE_MM:
                radii.append(radius)
                break
        else:
            groups.append((foot, unit, [radius]))
    return [
        CadAxis(
            point_mm=_vec3(point),
            direction=_vec3(direction),
            radii_mm=sorted({round(r, 4) for r in radii}),
            faces=len(radii),
        )
        for point, direction, radii in groups
    ]


def canonical_direction(direction: np.ndarray) -> np.ndarray:
    """A unit vector whose first non-zero component is positive.

    An axis has no sense -- a bore is the same bore read from either end -- so
    ``[0, -1, 0]`` and ``[0, 1, 0]`` must become the same thing.
    """
    unit = np.asarray(direction, dtype=float)
    unit = unit / np.linalg.norm(unit)
    for value in unit:
        if abs(value) > 1e-12:
            return unit if value > 0 else -unit
    return unit


def _vec3(values: object) -> Vec3:
    a = np.asarray(values, dtype=float).reshape(3)
    return (float(a[0]), float(a[1]), float(a[2]))
