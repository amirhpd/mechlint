"""mechlint's tools over MCP: the same functions the CLI calls, as JSON.

Eight tools, in the order ``docs/llms.md`` tells a host to call them:
``inspect_robot`` to see the chain, ``check_urdf`` to find out whether its
numbers can be trusted, ``check_drift`` to find out whether it still matches the
CAD, ``compute_inertia`` to get real numbers, ``torque_budget`` to find out
whether the motors hold, and ``list_actuators`` to find one that would. Those six
are read-only and say so. Two write, and each writes only a file mechlint
generated: ``write_inertials`` an includable xacro, ``render_pose`` a PNG for the
human to look at.

Every what-if -- a heavier payload, another servo, a different supply, a link
that came out lighter than the model says -- is an argument, never a file edit,
and every result echoes the overrides it was given so the answer carries its own
assumptions.

Run it with ``mechlint-mcp``; the README has the ``.mcp.json`` that points a
host at it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from mechlint import __version__
from mechlint.core import units
from mechlint.core.actuators import load_database
from mechlint.core.checks import check_urdf as run_check_urdf
from mechlint.core.config import MechlintConfig
from mechlint.core.drift import drift as run_drift
from mechlint.core.inertia import DEFAULT_FILENAME
from mechlint.core.inertia import compute_inertia as run_compute_inertia
from mechlint.core.inertia import write_inertials as run_write_inertials
from mechlint.core.torque import DEFAULT_SAMPLES
from mechlint.core.torque import torque_budget as run_torque_budget
from mechlint.core.urdf import DescriptionError, PackageResolver, RobotModel
from mechlint.render import DEFAULT_FILENAME as RENDER_FILENAME
from mechlint.render import render_pose as run_render_pose

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations
except ImportError as error:  # pragma: no cover - depends on how mechlint was installed
    # ModuleNotFoundError and not a bare ImportError, because that is what it is:
    # tools that probe for an optional import (pytest.importorskip among them) treat
    # the two differently, and only this one means "not installed" rather than "broken".
    raise ModuleNotFoundError(
        "the MCP server needs the optional dependency: pip install 'mechlint[mcp]'",
        name="mcp",
    ) from error

INSTRUCTIONS = """
mechlint computes the mechanics of a robot from its CAD and URDF. Every number
you report about mass, inertia or scale must come from one of these tools, not
from arithmetic of your own and not from a picture.

Call inspect_robot first, then check_urdf. Inertia computed from a model that
check_urdf flags with U005 or U006 is arithmetic on placeholders: say so before
quoting it. Quote check IDs (U001, M001) rather than describing findings in
prose; docs/checks.md explains each one.

Torque answers "does this servo hold this joint?". Never answer it from the
inertia table by hand -- torque_budget searches thousands of poses for the worst
one, and the pose is most of the answer. It is static: gravity holding, nothing
accelerating, which is why it applies a safety factor and prints it. Report the
margin and the actuator's confidence together; a 1.2x margin against a `low`
confidence datasheet is not a pass. Each joint is judged at its own supply_V and
through its own transmission (a gear stage multiplies the actuator's torque), so
available_Nm is the torque at the joint, not the motor's figure. When a joint fails,
call list_actuators with min_torque_Nm set to the failing case's motor_required_Nm --
the required torque divided by any transmission -- and voltage set to that joint's
supply_V, to say what would fit instead.

A URDF's <limit effort> is in the simulator's units, not real N*m: the simulator reads
lengths as metres, so on a model with model_scale 0.1 a correct effort is the real
torque x 10. inspect_robot's `effort` and torque_budget's `effort_limit_model` are the
URDF figure as written; `effort_Nm` and `effort_limit_Nm` are real N*m. Compare real
with real, and quote both when model_scale is not 1.

Answer what-if questions with arguments, never by editing mechlint.yaml: payload_g,
voltage, joint_actuators, actuator_db, mount, payload_at and link_mass_g all override
the file for one call and come back in the result's `overrides`. Quote them alongside
the numbers. voltage is one number for every joint, or {joint: volts} for some. What
the user tells you that is not a hypothesis -- "joint_2 is an MG996R at 6 V", "joint_4
goes through a 1:2 belt" -- is a fact about their robot, and belongs in mechlint.yaml
(actuators.joints takes {actuator, voltage, transmission: {ratio, efficiency}}): offer to
write it there.

check_drift answers "does the URDF still match the CAD?": D001 is a joint axis that
misses the bore the STEP file puts it in, and its message gives the <origin xyz> that
would agree; D005 is a <mass> that is not what the geometry gives today (a stale
inertials.xacro); D006 is geometry changed since the committed baseline. Quote the
offset and the part file. An axis with found=false was not judged -- say so, do not
call it a pass.

render_pose draws the arm at a pose -- by default the worst case torque_budget finds --
as a PNG for the user to open. It is for them, not for you: never read a number off
it, and pass on its `overlay` list, which says what in the picture is not geometry.

Two tools write, each only a file mechlint generated, never the description:
write_inertials (an includable xacro; it refuses a report computed with overrides)
and render_pose (a PNG). Ask before calling write_inertials.
""".strip()

server: MCPServer = MCPServer(
    name="mechlint",
    version=__version__,
    instructions=INSTRUCTIONS,
)

#: Set on every tool here. The wire form is readOnlyHint/openWorldHint; mcp 2.x takes
#: the snake_case names in Python. "Not an open world" means the answers come from
#: files on this machine, so a host may cache and repeat a call without side effects.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

Config = Annotated[
    str | None,
    Field(description="Path to mechlint.yaml. Everything else defaults to what it says."),
]
Description = Annotated[
    str | None,
    Field(description="URDF or xacro to read, if not the one the config names."),
]
ModelScale = Annotated[
    float | str | None,
    Field(description="Metres per URDF unit, or a unit name such as 'dm'. Overrides the config."),
]
PackagePaths = Annotated[
    dict[str, str] | None,
    Field(description="{package: directory}, to resolve package:// without a ROS shell."),
]
XacroArgs = Annotated[dict[str, str] | None, Field(description="{name: value} passed to xacro.")]
ActuatorDb = Annotated[
    str | None,
    Field(
        description="Extra actuator YAML, merged over the bundled table. Overrides the "
        "config's own actuator_db for this call."
    ),
]
LinkMasses = Annotated[
    dict[str, float] | None,
    Field(
        description="{link: grams} for this call only: suppose a link weighed this instead. "
        "Replaces the whole link mass, shell and components together."
    ),
]


def _load(
    config: str | None,
    description: str | None,
    model_scale: float | str | None,
    package_paths: dict[str, str] | None,
    xacro_args: dict[str, str] | None,
) -> tuple[MechlintConfig | None, RobotModel]:
    """The same precedence the CLI uses: call argument, then config, then default."""
    project = MechlintConfig.from_yaml(config) if config else None

    if description is None:
        if project is None:
            raise ValueError("give either 'config' (a mechlint.yaml) or 'description' (a URDF)")
        source: Path = project.description_path
    else:
        source = Path(description)

    packages: dict[str, Path] = {}
    if project is not None:
        packages = {
            name: project.resolve(path) for name, path in project.robot.package_paths.items()
        }
    packages.update({name: Path(path) for name, path in (package_paths or {}).items()})

    arguments = dict(project.robot.xacro_args) if project is not None else {}
    arguments.update(xacro_args or {})

    raw = (
        model_scale
        if model_scale is not None
        else (project.robot.model_scale if project is not None else 1.0)
    )
    return project, RobotModel.load(
        source,
        xacro_args=arguments,
        resolver=PackageResolver(packages),
        model_scale=units.resolve_scale(raw),
    )


def _database(project: MechlintConfig | None, actuator_db: str | None) -> Any:
    """The bundled table, extended by the project's own YAML, then by this call's.

    Every tool that judges a motor goes through here, so the CLI and the chat see the
    same servos: a project that ships its own YAML must not be told, by one door out
    of two, that its own servo is unknown.
    """
    if actuator_db is not None:
        return load_database(Path(actuator_db))
    return load_database(project.actuator_db_path if project else None)


def _soft(call: Any) -> dict[str, Any]:
    """A failure is a result, not a traceback: ``{ok: false, error, hint}``."""
    try:
        return {"ok": True, **call()}
    except DescriptionError as error:
        return {"ok": False, "error": error.message, "hint": error.hint}
    except Exception as error:
        # Anything carrying its own hint (WriteRefused, and DescriptionError above)
        # has one worth passing on: a model can act on "write elsewhere", not on a
        # bare exception string.
        return {"ok": False, "error": str(error), "hint": getattr(error, "hint", "")}


@server.tool(annotations=READ_ONLY)
def inspect_robot(
    config: Config = None,
    description: Description = None,
    model_scale: ModelScale = None,
    package_paths: PackagePaths = None,
    xacro_args: XacroArgs = None,
) -> dict[str, Any]:
    """List a robot's links and joints, its reach in metres, and the scale it is modelled in.

    Read this before anything else: it says which links carry geometry, which
    already declare a mass, and how far the arm reaches. It computes no physics.
    """

    def run() -> dict[str, Any]:
        _, model = _load(config, description, model_scale, package_paths, xacro_args)
        return model.summary().model_dump(mode="json")

    return _soft(run)


@server.tool(annotations=READ_ONLY)
def check_urdf(
    config: Config = None,
    description: Description = None,
    actuator_db: ActuatorDb = None,
    model_scale: ModelScale = None,
    package_paths: PackagePaths = None,
    xacro_args: XacroArgs = None,
) -> dict[str, Any]:
    """Check a URDF's physical sanity: units, inertia tensors, masses, meshes (U0xx, M0xx).

    Returns one finding per problem, each with a stable check ID and a fix.
    ``skipped`` lists the checks that need a milestone which has not landed --
    they are not passes. Run this before quoting any number from the URDF.
    """

    def run() -> dict[str, Any]:
        project, model = _load(config, description, model_scale, package_paths, xacro_args)
        database = _database(project, actuator_db)
        return run_check_urdf(model, project, actuators=database).model_dump(mode="json")

    return _soft(run)


@server.tool(annotations=READ_ONLY)
def check_drift(
    config: Config = None,
    description: Description = None,
    baseline: Annotated[
        str | None,
        Field(
            description="An earlier `mechlint drift --format json`, to report geometry changed "
            "since (D006). Overrides drift.baseline in the config."
        ),
    ] = None,
    tolerance_mm: Annotated[
        float | None,
        Field(description="How far a joint axis may sit from its bore (D001), real mm."),
    ] = None,
    actuator_db: ActuatorDb = None,
    model_scale: ModelScale = None,
    package_paths: PackagePaths = None,
    xacro_args: XacroArgs = None,
) -> dict[str, Any]:
    """Does the URDF still describe the CAD? Joint axes against STEP bores, masses, changed files.

    For every revolute joint, in both parts it connects, the STEP file beside the
    mesh (link_1.stl -> link_1.step) is searched for a bore parallel to the joint
    axis; ``offset_mm`` is how far apart the two are, and D001 fails past
    ``tolerance_mm``. On the parent side, ``cad_xyz`` is the joint <origin xyz> that
    would agree with the CAD. ``spacings`` compares joint-to-joint distance with
    hole-to-hole. ``masses`` compares each <mass> with what compute_inertia gives
    today (D005, a stale inertial). ``changes`` lists geometry whose bytes differ
    from the baseline (D006). Axes with ``found: false`` were not judged.
    """

    def run() -> dict[str, Any]:
        project, model = _load(config, description, model_scale, package_paths, xacro_args)
        report = run_drift(
            model,
            project,
            actuators=_database(project, actuator_db),
            tolerance_mm=tolerance_mm,
            baseline=baseline,
        )
        return report.model_dump(mode="json")

    return _soft(run)


@server.tool(annotations=READ_ONLY)
def compute_inertia(
    config: Config = None,
    description: Description = None,
    link_mass_g: LinkMasses = None,
    actuator_db: ActuatorDb = None,
    model_scale: ModelScale = None,
    package_paths: PackagePaths = None,
    xacro_args: XacroArgs = None,
) -> dict[str, Any]:
    """Mass, centre of mass and inertia tensor per link, in SI, from the meshes and mechlint.yaml.

    Each link says whether its mass was ``measured``, ``estimated`` from the
    mesh, or simply taken from the URDF. ``pending_components`` lists masses
    mechlint could not resolve -- a servo missing from that list is a torque
    number that will be wrong later. ``link_mass_g`` is the what-if door -- "suppose
    arm_2 came out at 80 g" -- and comes back in ``overrides``. This tool writes
    nothing: ``write_inertials`` is what turns the same numbers into a file.
    """

    def run() -> dict[str, Any]:
        project, model = _load(config, description, model_scale, package_paths, xacro_args)
        report = run_compute_inertia(
            model,
            project,
            actuators=_database(project, actuator_db),
            link_masses_g=link_mass_g,
        )
        return report.model_dump(mode="json")

    return _soft(run)


@server.tool(annotations=READ_ONLY)
def torque_budget(
    config: Config = None,
    description: Description = None,
    payload_g: Annotated[
        list[float] | None,
        Field(description="Payloads at the tip, in grams. One result column per value."),
    ] = None,
    voltage: Annotated[
        float | dict[str, float] | None,
        Field(
            description="Supply volts for this call. One number puts every joint on that "
            "supply; {joint: volts} changes only the joints named. Overrides the config."
        ),
    ] = None,
    joint_actuators: Annotated[
        dict[str, str] | None,
        Field(
            description="{joint: actuator key} for this call only, to try a different servo. "
            "The joint keeps its own supply and transmission."
        ),
    ] = None,
    mount: Annotated[
        str | list[float] | None,
        Field(description="'table', 'ceiling' or [gx, gy, gz]. Overrides the model itself."),
    ] = None,
    payload_at: Annotated[
        str | None,
        Field(
            description="Link the payload hangs from. Default: the deepest moving link, "
            "which is where a gripper is."
        ),
    ] = None,
    link_mass_g: LinkMasses = None,
    actuator_db: ActuatorDb = None,
    samples: Annotated[int | None, Field(description="Poses to search. Default 2048.")] = None,
    model_scale: ModelScale = None,
    package_paths: PackagePaths = None,
    xacro_args: XacroArgs = None,
) -> dict[str, Any]:
    """Worst-case static joint torque, and whether the assigned actuator holds it (T001).

    For each joint: the largest gravity torque over the sampled joint space, the
    pose it happens at, the torque available at the joint -- the actuator's stall
    torque at that joint's supply (``supply_V``), times its transmission if it has
    one -- and the margin against the safety factor. To find a replacement, search
    ``list_actuators`` with ``motor_required_Nm``, not ``required_Nm``: it is already
    divided by the gear stage. Static only -- gravity holding, nothing
    accelerating -- so it under-states a moving robot; the safety factor is in the
    result, quote it. ``margin`` is null where gravity applies no torque about the
    axis at all, which is not a failure but an unbounded margin. Every argument here
    overrides mechlint.yaml for this call only and is echoed back in the result, so
    a what-if answer carries its own assumptions.
    """

    def run() -> dict[str, Any]:
        project, model = _load(config, description, model_scale, package_paths, xacro_args)
        database = _database(project, actuator_db)
        result = run_torque_budget(
            model,
            project,
            actuators=database,
            payloads_g=payload_g,
            voltage=voltage,
            assignments=joint_actuators,
            mount=mount,
            payload_at=payload_at,
            link_masses_g=link_mass_g,
            samples=samples or DEFAULT_SAMPLES,
        )
        return result.model_dump(mode="json")

    return _soft(run)


@server.tool(annotations=READ_ONLY)
def list_actuators(
    actuator: Annotated[
        str | None, Field(description="One key, to get that entry in full with its source.")
    ] = None,
    min_torque_Nm: Annotated[
        float | None, Field(description="Only entries that reach this torque at `voltage`.")
    ] = None,
    max_mass_g: Annotated[float | None, Field(description="Only entries no heavier.")] = None,
    kind: Annotated[
        str | None, Field(description="hobby_servo, smart_servo, stepper or dc_gearmotor.")
    ] = None,
    voltage: Annotated[
        float | None, Field(description="Supply volts. Without it, each entry's recommended one.")
    ] = None,
    config: Config = None,
    actuator_db: ActuatorDb = None,
) -> dict[str, Any]:
    """The actuator database: what each motor delivers, how heavy it is, and where that came from.

    This is the "what would fit instead?" tool. Every torque is a datasheet figure
    unless ``torque_at_voltage.basis`` says "measured torque" (a bench measurement,
    which replaces the datasheet for that entry), and every entry carries
    ``confidence`` plus the ``source_url`` it was read from -- cite them. Torque is
    stored per supply voltage for servos and as one holding torque for steppers, so a
    comparison across kinds only means something at a stated voltage.
    """

    def run() -> dict[str, Any]:
        project = MechlintConfig.from_yaml(config) if config else None
        database = _database(project, actuator_db)
        if actuator is not None:
            return {"actuator": database[actuator].model_dump(mode="json")}
        found = database.matching(
            min_torque_Nm=min_torque_Nm,
            voltage=voltage,
            max_mass_g=max_mass_g,
            kind=kind,  # type: ignore[arg-type]
        )
        return {
            "voltage_V": voltage,
            "count": len(found),
            "actuators": [
                {
                    **entry.model_dump(mode="json"),
                    "torque_at_voltage": entry.torque_limit(voltage).model_dump(mode="json"),
                }
                for entry in found
            ],
        }

    return _soft(run)


#: The tools that are not read-only. Not destructive either: each writes a single
#: generated file and refuses to overwrite anything it did not write, so a host can
#: present it as an ordinary write rather than a warning. Idempotent because the same
#: model produces the same file.
WRITES = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


@server.tool(annotations=WRITES)
def write_inertials(
    config: Config = None,
    description: Description = None,
    output_path: Annotated[
        str | None,
        Field(
            description="Where to write. A directory gets inertials.xacro inside it. "
            f"Default: {DEFAULT_FILENAME} beside the description."
        ),
    ] = None,
    force: Annotated[
        bool,
        Field(description="Overwrite a file mechlint did not generate. Ask the user first."),
    ] = False,
    actuator_db: ActuatorDb = None,
    model_scale: ModelScale = None,
    package_paths: PackagePaths = None,
    xacro_args: XacroArgs = None,
) -> dict[str, Any]:
    """Write the computed <inertial> blocks as a generated xacro the description can include.

    The only tool here that touches a file, and it touches exactly one: a
    generated ``inertials.xacro`` full of ``<xacro:macro>`` definitions. It never
    edits the URDF -- you include the file and swap one link's ``<inertial>`` for
    its macro at a time, so the diff shows what was accepted. It refuses to
    overwrite a file it did not generate, and refuses any report computed with
    overrides, because a what-if must not end up in a robot description. Ask
    before calling it: the numbers should have been reviewed first.
    """

    def run() -> dict[str, Any]:
        project, model = _load(config, description, model_scale, package_paths, xacro_args)
        report = run_compute_inertia(model, project, actuators=_database(project, actuator_db))
        target = Path(output_path) if output_path else model.path.parent / DEFAULT_FILENAME
        result = run_write_inertials(report, target, force=force)
        return result.model_dump(mode="json")

    return _soft(run)


@server.tool(annotations=WRITES)
def render_pose(
    config: Config = None,
    description: Description = None,
    pose: Annotated[
        str,
        Field(
            description="'worst' (default): the pose torque_budget finds hardest for its "
            "least-margin joint. 'zero': every joint at zero."
        ),
    ] = "worst",
    joints: Annotated[
        dict[str, float] | None,
        Field(description="{joint: rad or m}, set on top of `pose` for this picture."),
    ] = None,
    payload_g: Annotated[
        list[float] | None,
        Field(description="Payloads the worst case is searched at. Default: the config's."),
    ] = None,
    output_path: Annotated[
        str | None,
        Field(
            description=f"PNG to write. A directory gets {RENDER_FILENAME} inside it. "
            "Default: beside the description."
        ),
    ] = None,
    force: Annotated[
        bool,
        Field(description="Overwrite a file mechlint did not render. Ask the user first."),
    ] = False,
    actuator_db: ActuatorDb = None,
    model_scale: ModelScale = None,
    package_paths: PackagePaths = None,
    xacro_args: XacroArgs = None,
) -> dict[str, Any]:
    """Draw the arm at a pose -- iso plus three orthographic views -- as a PNG for the user.

    The picture is for the human: tell them the path. Never read a number off it;
    every number is in torque_budget's result already. ``overlay`` lists what is
    drawn that is not geometry (joint axes, frames, labels, the payload mark) --
    pass it on. Writes one PNG and overwrites only an earlier mechlint render.
    """

    def run() -> dict[str, Any]:
        project, model = _load(config, description, model_scale, package_paths, xacro_args)
        target = Path(output_path) if output_path else model.path.parent / RENDER_FILENAME
        result = run_render_pose(
            model,
            project,
            output=target,
            pose=pose,  # type: ignore[arg-type]
            joints=joints,
            actuators=_database(project, actuator_db),
            payloads_g=payload_g,
            force=force,
        )
        return result.model_dump(mode="json")

    return _soft(run)


def main() -> None:
    """Entry point for ``mechlint-mcp``. Speaks stdio, the transport hosts expect."""
    server.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
