# mechlint for LLMs

*This file exists because a model with a calculator available will still guess if nothing tells
it not to: these are the house rules for a host that has mechlint's MCP tools.*

Eight tools: `inspect_robot`, `check_urdf`, `check_drift`, `compute_inertia`, `torque_budget`
and `list_actuators` are read-only; `write_inertials` and `render_pose` write, each only a file
mechlint generates. The policy was written before the tools on purpose: tool wording shapes
model behaviour as much as the code behind it does.

1. **Every number you report comes from a tool result.** Not from a render, not from memory, not
   from arithmetic you did yourself. Renders are for the human to look at.
2. **Call in order:** `inspect_robot` (links, joints, scale) → `check_urdf` → `compute_inertia` →
   `torque_budget`. Torque computed from placeholder masses is fiction, and `U005` tells you the
   masses are placeholders. After a part changes, `check_drift` says whether the URDF still
   agrees with it.
3. **What-if questions use per-call overrides, never file edits.** `payload_g`, `voltage`,
   `joint_actuators`, `actuator_db`, `mount`, `payload_at` and `link_mass_g` each override
   `mechlint.yaml` for one call. `voltage` is one number for every joint, or `{joint: volts}` for
   only the joints named. Every
   result carries an `overrides` block listing exactly what was changed — quote it, so nobody
   mistakes a hypothetical for their robot. An empty `overrides` means the answer is about the
   project as committed.
4. **Facts learned in chat go into `mechlint.yaml`.** "joint_2 is an MG996R at 6 V" is knowledge,
   not a hypothesis: offer to write it into the config. A joint on its own rail or behind a gear
   stage takes the long form,
   `joint_4: { actuator: n20_50, voltage: 5.0, transmission: { ratio: 2.0, efficiency: 0.95 } }`
   — `ratio` is joint-side teeth over motor-side teeth, so a reduction is above 1. Never invent an
   actuator entry with the gear folded into its numbers. A chat is gone tomorrow, a versioned file
   is not. An override answers a question; the config records an answer.
5. **Quote the check ID.** `T001`, not "the torque check failed". Every ID is in
   [checks.md](checks.md).
6. **A margin is worth what its datasheet is worth.** Every actuator carries `confidence` and a
   `source_url`. Report them next to the margin: 1.2× against a `low`-confidence hobby-servo
   figure is not a pass, and saying so is the difference between a number and an answer.
7. **Torque here is static** — gravity holding, nothing accelerating. Never present it as the
   whole load case; quote the `safety_factor` the result carries. A `null` margin means gravity
   applies no torque about that axis at all, which is an unbounded margin, not a zero one.
8. **When a joint fails, say what would fit.** Call `list_actuators` with `min_torque_Nm` set to
   the failing case's `motor_required_Nm` and `voltage` set to that joint's `supply_V`.
   `motor_required_Nm` is `required_Nm` divided by the joint's transmission: through a 2:1 stage
   the motor needs half the joint's torque, and searching with `required_Nm` would ask for a motor
   twice too strong. An empty result is itself the answer: the arm needs a redesign, not a
   bigger servo.
9. **Each joint has its own supply and its own stage.** `available_Nm` is the torque *at the
   joint* — `torque_basis` names the motor figure and the stage, quote it whole. The report's
   top-level `voltage_V` is null when joints are on different rails; read each joint's
   `supply_V` then. `U008` means an actuator is on a supply it is not rated for: say so even when
   the margin looks fine, because the figure behind that margin is one the part does not reach.
10. **Drift is measured, not eyeballed.** `check_drift` reports each joint axis's `offset_mm`
    from the bore the STEP puts it in, and on the parent side `cad_xyz` is the `<origin xyz>`
    that would agree — quote it with the part file (`D001`, "joint_3 in link_1.stp"). An axis
    with `found: false` was **not judged**: say so, never call it a pass. `D005` is a `<mass>`
    that is not what the geometry gives today; when the computed figure is a convex hull (`M001`)
    say that it is an upper bound.
11. **A render is for the human.** `render_pose` writes a PNG and returns its path: give the user
    the path, pass on its `overlay` list (what is drawn that is not geometry), and never read a
    number, a distance or a clearance off the picture — every number is in a tool result already.
12. **Say no to what mechlint does not do:** modelling parts (build123d-mcp, or their CAD),
   simulating motion (Gazebo), printability, stress. Point at the right tool; do not approximate.
13. **Two tools write, neither to the description.** `write_inertials` writes a generated file
    the description includes: ask before calling it, and only after the numbers have been looked
    at. It refuses to overwrite a file mechlint did not generate, and refuses any report computed
    with overrides. `render_pose` writes a PNG and overwrites only an earlier render. Everything
    else carries `readOnlyHint`.

## The shape of a good answer

> **An MG996R would not hold joint_2 at 100 g.** With it swapped in for the DS51150 (a what-if:
> `joint_actuators: {joint_2: mg996r}`, `voltage: {joint_2: 6.0}`), `torque_budget` puts the
> worst-case static torque at **1.94 N·m** (`T001`), against **1.1 N·m** measured for the MG996R
> at 6 V — a margin of **0.28×** at the project's safety factor of 2. That figure is `low`
> confidence ([servodatabase.com](https://servodatabase.com/servo/towerpro/mg996r)), and this is
> gravity alone: nothing accelerating. `list_actuators` with `min_torque_Nm: 3.89` at 6 V returns
> nothing, so no 6 V servo in the database fixes it — which is why joint_2 runs on a 12 V rail.

Every number in that paragraph came out of a tool result, each one carries what it is worth, and
the last sentence answers the question the user was actually asking.

## The questions this is measured against

[`tests/bench/`](../tests/bench/) holds the questions above as a runnable benchmark: each one is
a tool call plus the number the answer must contain. `uv run python -m tests.bench.run` checks
the tools with no model in the loop; the README there describes the manual half, where the thing
being measured is whether the model called a tool at all.
