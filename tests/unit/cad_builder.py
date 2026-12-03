"""A two-joint arm made in build123d, as STEP + STL, for drift tests that need real CAD.

Everything is in millimetres, the way a CAD export is, and the URDF is in metres
with ``<mesh scale="0.001 ...">``. Three parts:

* ``base``  -- a 30 x 20 x 60 block standing on z = 0, a bore along y at z = 50;
* ``arm``   -- a 20 x 20 x 120 bar from z = -10 to 110, bores along y at z = 0 and 100;
* ``hand``  -- a 20 x 20 x 30 block from z = -10 to 20, a bore along y at z = 0.

So the matching URDF has ``j1`` at ``0 0 0.05`` and ``j2`` at ``0 0 0.1``, both about y.
"""

from __future__ import annotations

from pathlib import Path

BORE_RADIUS_MM = 3.0


def _parts() -> dict[str, object]:
    from build123d import Box, Cylinder, Pos, Rot

    def bore(z: float) -> object:
        return Pos(0, 0, z) * Rot(90, 0, 0) * Cylinder(BORE_RADIUS_MM, 60)

    return {
        "base": Pos(0, 0, 30) * Box(30, 20, 60) - bore(50),
        "arm": Pos(0, 0, 50) * Box(20, 20, 120) - bore(0) - bore(100),
        "hand": Pos(0, 0, 5) * Box(20, 20, 30) - bore(0),
    }


def write_parts(directory: Path) -> Path:
    """Export every part as ``<name>.step`` and ``<name>.stl`` into ``directory``."""
    from build123d import Pos, export_step, export_stl

    directory.mkdir(parents=True, exist_ok=True)
    for name, part in _parts().items():
        export_step(part, str(directory / f"{name}.step"))
        export_stl(part, str(directory / f"{name}.stl"))
    # The arm again, 5 mm to the side: the same part, exported in another frame.
    export_step(Pos(5, 0, 0) * _parts()["arm"], str(directory / "arm_shifted.step"))
    return directory


def _link(name: str, meshes: Path, mass: float | None) -> str:
    inertial = (
        ""
        if mass is None
        else f'<inertial><origin xyz="0 0 0"/><mass value="{mass}"/>'
        '<inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>'
    )
    mesh = f'<mesh filename="{meshes / name}.stl" scale="0.001 0.001 0.001"/>'
    return (
        f'<link name="{name}">{inertial}<visual><geometry>{mesh}</geometry></visual>'
        f"<collision><geometry>{mesh}</geometry></collision></link>"
    )


def arm_urdf(
    directory: Path,
    meshes: Path,
    *,
    j1: str = "0 0 0.05",
    j2: str = "0 0 0.1",
    axis: str = "0 1 0",
    masses: dict[str, float] | None = None,
    name: str = "arm",
) -> Path:
    """The URDF for :func:`write_parts`, with anything a test wants to get wrong."""
    masses = masses or {}
    joints = "".join(
        f'<joint name="{joint}" type="revolute"><parent link="{parent}"/>'
        f'<child link="{child}"/><origin xyz="{xyz}" rpy="0 0 0"/><axis xyz="{axis}"/>'
        '<limit lower="-1.5" upper="1.5" effort="5" velocity="1"/></joint>'
        for joint, parent, child, xyz in (("j1", "base", "arm", j1), ("j2", "arm", "hand", j2))
    )
    links = "".join(_link(link, meshes, masses.get(link)) for link in ("base", "arm", "hand"))
    path = directory / f"{name}.urdf"
    path.write_text(f'<?xml version="1.0"?>\n<robot name="{name}">{links}{joints}</robot>\n')
    return path
