# mechlint

**mechlint reads a robot's CAD and URDF, computes the physics — mass, inertia, joint torque —
checks them against actuator and printing limits, and exposes all of it to an LLM, so the model
answers *"does this servo have enough torque?"* with numbers from a tool, not a guess.**

> **Status: pre-alpha, M4.** Every command works — `inspect`, `inertia`, `urdf-check`, `torque`,
> `actuators`, `drift`, `render` and `check` — over the CLI and over MCP, with per-call what-if
> overrides and a runnable Q&A benchmark. Nothing here is on PyPI yet.

The unit of work is **the joint, not the part**. Every existing CAD-agent tool works on one
part; robot questions need the whole kinematic chain — what is downstream of this joint, how
heavy it is, how far out, and what motor is holding it. That is the gap mechlint fills.

It sits **downstream of CAD and upstream of the simulator**. It creates no geometry and runs no
physics engine.

```
 INPUTS                                 MECHLINT                     OUTPUTS                  USED BY
 ──────                                 ────────                     ───────                  ───────
 geometry   STEP / STL       ──┐                                ┌──► <inertial> blocks    →  URDF, Gazebo, MoveIt
 chain      URDF / xacro     ──┼──►   inertia · urdf-check      ├──► pass/fail report     →  CI (exit code, JSON)
 config     mechlint.yaml    ──┘      torque · drift · render ──┼──► JSON over MCP        →  Claude Code, Cursor, …
            (motors, materials,                                 └──► PNG renders          →  the human
             payload, mounting)
```

## Works with any CAD

mechlint reads files, not CAD sessions, so where the geometry came from is irrelevant: CATIA,
SolidWorks, Fusion, FreeCAD or build123d. The professional-CAD workflow — model in CATIA, export
STL for the printer and the URDF — is the primary one.

| You export | mechlint can do | Cannot do |
|---|---|---|
| STL only | mass, COM, inertia, watertightness, `torque`, mass drift | hole-to-hole `drift` (a mesh has no features) |
| STL **+ STEP** of the same part (recommended) | all of the above, plus exact volume and hole/axis positions from the STEP's cylindrical faces → full `drift` | — |

## Three doors into the same functions

| Who | How | Gets |
|---|---|---|
| A human at a terminal | `mechlint torque --payload 100` | A table and an exit code |
| A human in a chat | Natural language; the LLM calls the MCP tools | An explanation that quotes tool numbers |
| CI | `mechlint check` in GitHub Actions or `colcon test` | Red or green on the PR |

The library itself contains **no AI**: same inputs, same numbers, no network, no API key. The
conversation happens outside it, in whatever LLM host you already use. That is what makes the
maths testable without a model, reproducible, and separable — you can always tell which part of
an answer is physics (the tool output) and which is interpretation (the model's prose).
[`docs/llms.md`](docs/llms.md) makes it a rule: every number in the answer must be traceable to
a tool result.

## Commands

| Question | Command | Status |
|---|---|---|
| What is in this robot — links, joints, reach, and what unit is it drawn in? | `mechlint inspect` | **works** |
| How heavy is each link, and what is its inertia tensor in the link frame? | `mechlint inertia` | **works** |
| Is my URDF physically sane — units, tensors, masses, meshes? | `mechlint urdf-check` | **works** |
| Run everything and fail CI if anything fails. | `mechlint check` | **works** |
| Does servo X hold joint N at the worst pose, with payload P, at voltage V? | `mechlint torque` | **works** |
| Which servos in the database would? | `mechlint actuators` | **works** |
| Does the URDF still match the CAD after I changed a part? | `mechlint drift` | **works** (`[step]` extra for hole axes) |
| Show me the arm at the worst-case pose. | `mechlint render` | **works** (`[render]` extra) |

Exit codes: `0` all checks passed, `1` a check failed, `2` usage error or unreadable input.
Every command takes `--format table|json|markdown`, and any of them can be pointed at a robot
three ways: a `mechlint.yaml`, a URDF or xacro path, or both with the arguments winning.

```bash
mechlint inspect                         # the chain first: links, joints, reach, scale
mechlint urdf-check                      # reads ./mechlint.yaml
mechlint check robot.urdf.xacro -s dm -p description=src/description
mechlint inertia --write src/description/urdf/    # generates inertials.xacro, nothing else
mechlint torque -P 0 -P 100 -P 200       # one column per payload; 0 g is always included
mechlint torque --actuator joint_2=ds3225 -V 6.8  # what-if, without editing the file
mechlint torque -V joint_2=12 -V joint_3=12        # only those joints on a 12 V rail
mechlint torque --link-mass link_2=80 --mount ceiling  # so is this
mechlint torque --payload-at link_5 --actuator-db my_servos.yaml
mechlint actuators --min-torque 2.0 --max-mass 100 # what would fit instead
mechlint drift                           # URDF joint axes against the STEP bores; stale masses
mechlint drift -f json > mechlint-drift.json       # accept today's geometry as the baseline
mechlint render -o worst.png             # the arm at the pose torque finds hardest
mechlint render --pose zero -j joint_2=1.2         # or any pose you name
```

The facts that are in neither the CAD nor the URDF live in `mechlint.yaml`, next to the
description:

```yaml
robot:
  description: urdf/arm.urdf.xacro
  model_scale: 0.1                 # metres per URDF unit; this model is in decimetres

materials:
  default: { material: pla, infill: 0.30 }
  links:
    link_1: { measured_mass_g: 212 }   # weighed: wins over the estimate

components:                        # mass that is not in the meshes
  # List a servo under the link it is bolted to, the joint's parent or its child.
  # With only `drives:` it sits on that joint, in the frame of the link you list it
  # under; give `at: [x, y, z]` (URDF units) when it is off the axis.
  base_link: [ { actuator: ds3240,      drives: joint_1 } ]   # bolted to the parent
  link_1:    [ { actuator: ds51150_12v, drives: joint_2 } ]   # bolted to the child
  link_2:    [ { actuator: n20_50,      drives: joint_3 } ]

actuators:
  voltage: 6.0                     # default for every joint that does not say otherwise
  joints:
    joint_1: ds3240                # short form: actuator only, default voltage
    joint_2: { actuator: ds51150_12v, voltage: 12.0 }        # its own rail
    joint_3:
      actuator: n20_50
      voltage: 5.0
      # ratio = joint-side teeth / motor-side teeth: a small gear on the motor driving
      # one twice its size is 2.0. Efficiency is optional; left out, the stage is ideal.
      transmission: { ratio: 2.0, efficiency: 0.95 }
    joint_4: null                  # no actuator yet: torque reported, not judged

scenario: { mount: table, payload_g: 100, safety_factor: 2.0 }
```

Each joint is judged at its own voltage and against the torque that reaches the joint — through a
transmission, the actuator's figure × ratio × efficiency, and the report names both numbers.

Payload, voltage, actuator, actuator table, mounting, where the payload hangs and link mass are
all **arguments, not file edits**: a what-if never touches `mechlint.yaml`, and the report prints
a `what-if:` banner listing exactly what was changed, so a hypothetical is never mistaken for the
committed project.

mechlint writes two things, both generated and both on request. `inertia --write` — and its MCP
twin `write_inertials` — writes an `inertials.xacro`. It refuses to overwrite a file it did not
generate, and refuses any run that used a what-if override, because a hypothetical has no
business in a robot description. What it produces is one `xacro:macro` per link, so you include
the file and swap in the links you accept, one at a time, and see each in the diff. `render`
writes a PNG, and overwrites only an earlier mechlint render.

## Drift: does the URDF still match the CAD?

A STEP-to-URDF converter runs once; the robot keeps changing. `mechlint drift` re-asks on every
run. Export a STEP next to each STL (`link_1.stl` → `link_1.step`, or name it under `parts:` in
`mechlint.yaml`), and for every revolute joint, at both of the parts it connects, drift finds the
STEP's bore parallel to the joint axis and measures how far apart the two are:

```
joint axes against the CAD bores
  joint    end     part        bore                 offset
  joint_2  child   link_1.stp  r 2.5, 4, 8.5       0.00 mm
  joint_3  parent  link_1.stp  r 2 … 7.85 (5)    1.50 mm !
  ...
  D001  fail  joint_3 in link_1.stp  axis is 1.50 mm from the bore (r 2, 4, 5.55, 5.75,
              7.85 mm) -- the CAD puts it at <origin xyz="0.015 -0.084 1.37"> in link_1,
              the URDF at "0 -0.084 1.37"
```

Bores come from the STEP's cylindrical faces, so any CAD's export works. Joint-to-joint spacing
against hole-to-hole is reported alongside — on DAST-1 it reads 137.000 against 137.008 mm,
which is why the offset, not the spacing, is what gets judged. Drift also compares every
`<mass>` with what `inertia` computes today (`D005`, a stale `inertials.xacro`), and every
geometry file's hash with a committed baseline — an earlier `drift --format json` — (`D006`).
A part authored in build123d can name its axes by joint in a `link_1.features.json` sidecar,
and then nothing is searched for. `mechlint check` runs drift too.

## The actuator database

Geometry comes from the CAD and the chain from the URDF, but *how much torque this servo
delivers at this voltage* exists only on a datasheet — and hobby-servo datasheets are marketing.
So every entry in [`actuators.yaml`](src/mechlint/data/actuators.yaml) carries the URL it was
read from, the date it was read, and a confidence, and every report prints that confidence next
to the margin. A 1.2× margin against a `low`-confidence number is not a pass.

```
  key          name             torque     mass  conf   basis
  ds3225       DS3225MG      2.403 N*m     60 g  low    stall torque at 6.8 V
  xl430_w250   XL430-W250-T  1.400 N*m     57 g  high   stall torque at 11.1 V
  mg996r       MG996R        1.079 N*m     55 g  low    stall torque at 6 V
```

Two kinds of limit, because two kinds of motor: a brushed servo's stall torque scales with its
supply, so it is stored per voltage and never interpolated between listed points; a stepper's is
set by its driver current, so it gets one holding torque and the current it holds at. Add your
own with `actuator_db: my_servos.yaml` in `mechlint.yaml`, or `--actuator-db`.

`mechlint torque` is **static** — gravity holding, nothing accelerating — so it under-states a
moving robot. That is what the safety factor is for, and every report prints it rather than
folding it silently into the verdict.

## From a chat

Install the extra and point your host at the server:

```bash
uv tool install "mechlint[mcp]"    # provides mechlint-mcp
```

```json
{
  "mcpServers": {
    "mechlint": { "command": "mechlint-mcp", "args": [] }
  }
}
```

Eight tools. `inspect_robot`, `check_urdf`, `check_drift`, `compute_inertia`, `torque_budget`
and `list_actuators` are annotated read-only. Two write, each only a file mechlint generates and
never your URDF: `write_inertials` an `inertials.xacro`, `render_pose` a PNG for you to open. Each takes the same
`config` / `description` / `model_scale` arguments the CLI does, plus the same per-call
overrides, and every result carries an `overrides` block echoing what it was given. [`docs/llms.md`](docs/llms.md) is the policy the host model should
follow.

[`tests/bench/`](tests/bench/) turns that policy into a gate: sixteen questions a person would
actually ask about DAST-1, each tied to the tool call that answers it and the number the answer
must contain.

```bash
uv run python -m tests.bench.run     # no LLM, no API key, no network
```

## Non-goals

mechlint deliberately does **not** do these, and will point you at the tool that does:

- **Generic printability** (walls, overhangs, manifold) — [build123d-mcp](https://github.com/pzfreo/build123d-mcp) does it. It owns the *part*; mechlint owns the *mechanism*. The interop contract is a STEP or STL file on disk.
- **FEA / stress analysis** — out of scope.
- **Motion planning, gripper force, BOM/cost, GUI.**
- **Editing CAD.** mechlint never writes geometry. The files it generates are an
  `inertials.xacro` that your description includes and the PNGs `render` draws — your URDF,
  meshes and config are never touched in place.

## Landscape

| Tool | What it does | Relation |
|---|---|---|
| [build123d](https://github.com/gumyr/build123d) | Parametric CAD as Python (OCCT) | Dependency for STEP input, optional extra `[step]` |
| [build123d-mcp](https://github.com/pzfreo/build123d-mcp) | MCP: run build123d code, render, measure, printability, fit | Recommended companion, not wrapped, not required |
| [trimesh](https://github.com/mikedh/trimesh) | Mesh loading, watertightness, volume, inertia | Dependency; the STL path needs nothing else |
| [yourdfpy](https://github.com/clemense/yourdfpy) | URDF parsing with mesh loading | Dependency |
| [xacro](https://pypi.org/project/xacro/) | xacro without a sourced ROS shell | Dependency |
| [Pinocchio](https://github.com/stack-of-tasks/pinocchio) | Rigid-body dynamics (RNEA), collision | Optional extra `[dyn]`, roadmap |
| STEP-to-URDF converters | One-shot export: STEP in, URDF with inertia out | Complementary — they run once, mechlint re-runs on every change and catches the drift |
| `check_urdf` (urdfdom) | Structural URDF validation, no physics | `mechlint urdf-check` is a superset; the `U0xx` IDs are designed to be proposed upstream — a `D0xx` never can, because it needs something outside the URDF to disagree with |

## ROS

The core is **ROS-free** and installs from pip; a separate `mechlint_ros` ament package (M5)
adds `ros2 run`, `ament_index` resolution of `package://`, and a `colcon test` hook. Inputs are
exactly what ROS uses — URDF or xacro, `package://` URIs, mesh `scale`, joint `<limit>`s — and
`package://` resolves via `ament_index` when a ROS shell is sourced, else via
`--package-path description=/path`, so the core never imports `rclpy`.

## Development

```bash
uv sync --extra mcp --extra step --extra render  # the venv, every extra the suite tests
uv run pytest        # the suite, benchmark included
uv run ruff check .  # lint
uv run ruff format . # format
uv run mechlint --help
```

Without an extra the suite still passes: the MCP tests and the benchmark skip without `mcp`, the
STEP and drift tests without `step`, the render tests without `render`.

There is no CI workflow yet; run the three commands above before pushing.

Requires Python 3.10–3.14 — the floor is what ROS 2 Humble ships, so mechlint installs on
Humble (3.10), Jazzy (3.12) and Lyrical (3.14) alike. The test suite runs the same whether or
not a ROS setup.bash has been sourced.

`tests/fixtures/dast1/` is a pinned snapshot of
[DAST-1](https://github.com/amirhpd/dast_1), a 3D-printed 6-DOF arm that is wrong in exactly the
ways mechlint exists to catch — see its
[`PROVENANCE.md`](tests/fixtures/dast1/PROVENANCE.md).

## Licence

Apache-2.0.
