# Checks

*This file exists so a failure like `U005` can be one short line in the terminal instead of a
paragraph: the message names the ID, and this table says what it means and how to fix it.*

IDs are the contract with CI and with the `urdfdom` proposal (M5), so they are never reused
or renumbered. Only `U0xx` is proposable
upstream: those are judgements about the URDF alone, while a `D0xx` needs something outside it
to disagree with.

Every ID below runs, and every report lists what it did *not* run rather than passing it
silently. `U007` and `T001` need `actuators.joints` in `mechlint.yaml` to say which servo is on
which joint. `T001` is its own command — `mechlint torque` — because it searches thousands of
poses rather than reading the file once, and `D001`, `D005`, `D006` and `D007` are
`mechlint drift`'s, because they read the CAD as well as the URDF. `mechlint check` runs all
three.

`D001` needs a STEP file per part: `meshes/link_1.stl` is matched with `meshes/link_1.step` (or
`.stp`) beside it, and `parts: { link_1: cad/arm.step }` in `mechlint.yaml` points anywhere else.
A part authored in build123d can add `link_1.features.json` beside it, naming its axes by joint —
`{"units": "mm", "axes": {"joint_3": {"point": [x, y, z], "direction": [0, 1, 0]}}}`, in the
part's own frame — and then nothing is searched for. Tolerances live under `drift:`
(`tolerance_mm`, default 0.5; `search_mm`, 10; `mass_tolerance`, 0.05) and `drift.baseline`
names the committed report `D006` compares with.

Every actuator check judges a joint **at that joint's own supply** — its `voltage` in
`actuators.joints`, else `actuators.voltage` — and against the torque that reaches the
**joint**: through a `transmission`, that is the actuator's figure × `ratio` × `efficiency`.

| ID | Means | Fix |
|---|---|---|
| U001 | Reach outside 0.05–3 m, or mesh `scale` implies non-metre units | Set `robot.model_scale`, or convert the model. A decimetre model has wrong Gazebo dynamics by construction. |
| U002 | Inertia tensor not positive definite | Recompute it — no rigid body has such a tensor. `mechlint inertia` writes a correct one. |
| U003 | Triangle inequality violated (`ixx + iyy >= izz`, and permutations) | Same. |
| U004 | Principal moments off by >10× from what the link's own geometry implies at the declared mass, about the declared `<origin>` | Usually a tensor computed in the wrong length unit, for a different part, or about the link origin when it belongs about the centre of mass. |
| U005 | Identical tensors on links of different sizes | A `default_inertial` macro: nobody has computed the physics yet. Run `mechlint inertia`. Two copies of the same part are not flagged. |
| U006 | Mass zero or negative, geometry with no `<inertial>` at all, or one mass shared by links of different sizes | Same, for mass. Weigh the part, or let `inertia` estimate it. |
| U007 | `<limit effort>` exceeds the torque the assigned actuator delivers at the joint, at the joint's voltage (through its transmission, if it has one), once converted to the model's units — or, on a model smaller than metres, is at or below the *real* figure, i.e. was never scaled (warn) | Set the limit to what the drive delivers ÷ `robot.model_scale`. Effort is in the **simulator's** units, not real N·m: a simulator reads every length as metres, so on a decimetre model every lever arm, and every gravity torque, is 10× the real one, and the effort has to be too (masses are real kg and need no scaling). On DAST-1 (`model_scale: 0.1`) a DS51150 that stalls at 11.04 N·m needs `effort="110.4"`; at `11.04` the shoulder cannot hold the arm in Gazebo. The message shows both, e.g. `110.4 model-N*m = 11.04 N*m real`. Above the ceiling is a fail: a controller tuned against fiction is untuned. Unscaled is a warn, because a low clamp promises nothing the servo cannot do and a limit set low on purpose looks the same from the URDF. Stall torque, not rated: the limit is a ceiling, and stall is the ceiling. When the supply is not a listed datasheet voltage, the message says which row was used and whether that over- or under-states the part. Needs `actuators.joints`. |
| U008 | An actuator's supply is outside its rated voltage range — or, with no range given, below every voltage its datasheet lists (warn) | Put the joint on a rail it is rated for (`voltage` on that joint in `actuators.joints`), or pick an actuator for this supply. Fires whatever `<limit effort>` says: outside the range the datasheet figure is not what the part delivers, and the only figure available usually *over*-states it. |
| M001 | Mesh not watertight | An open mesh has no defined inside, so mass properties are unreliable. mechlint uses the convex hull and marks it — an over-estimate. Export STEP, or fix the export settings. |
| T001 | Worst-case static torque exceeds stall torque ÷ safety factor | Stronger servo, mass inboard, or shorter link. Fires at the *lightest* payload that already fails, because a joint that cannot hold the arm up empty is a different problem from one that runs out at 200 g. Static only — gravity holding, nothing accelerating — which is why the safety factor exists; it is a convention, not physics, and every report prints it. `mechlint actuators --min-torque` says what would fit instead. |
| D001 | A joint axis in the URDF is more than `drift.tolerance_mm` from the bore the CAD gives it, in either part the joint connects. Bores are the STEP's cylindrical faces, so this works with any CAD's export; joint-to-joint against hole-to-hole spacing is reported alongside. An axis with no parallel bore within `search_mm` is listed as *not judged* (info), never as a pass | One of the two is stale. On the parent side the message gives the `<origin xyz>` that agrees with the CAD; on the child side the child's meshes sit off its frame. This is why mechlint re-runs on every change instead of converting STEP to URDF once. |
| D002 | `scenario.mount` disagrees with the world-to-base rotation in the model | The model wins — it is what the simulator runs. Fix whichever of the two is stale. A grounded URDF already states its mounting, so `mount` is only read when there is no world frame. |
| D003 | `mechlint.yaml` names a link or joint the model does not have | A rename on one side only. `extra: forbid` catches a mistyped *key*; nothing else catches a mistyped link *name*, and a servo attached to a link that does not exist is silently dropped — making the robot lighter than it is. |
| D004 | A component that only says `drives: J` is listed under a link that is neither `J`'s parent nor its child | mechlint places a `drives`-only component on its joint, in the frame of the link it is listed under: at the joint origin for the parent, at the child's own origin for the child (the child frame sits on the joint axis). Under any other link there is nothing to infer, so the mass is left out and reported rather than guessed a link away. Move it to the link it is bolted to, or give it an `at:`. |
| D005 | A link's `<mass>` is more than `drift.mass_tolerance` from the mass `mechlint inertia` computes from today's geometry and `mechlint.yaml`. Fail on a link a joint carries, warn on one nothing carries (the base) | The `<inertial>` was written for an older version of the part, or by hand: re-run `mechlint inertia --write`. When the computed figure is a convex hull (M001), the message adds what the STEP's closed volume gives, for scale. Needs `mechlint.yaml`: without its materials, mechlint's mass is solid PLA. |
| D006 | A mesh, STEP or sidecar differs from the accepted baseline — changed, added or removed — with the link's mass before and after when it moved (warn) | Look at what changed (D001 and D005 say whether the URDF still agrees), then accept it: `mechlint drift --format json > mechlint-drift.json`, committed. The baseline is just an earlier report; nothing else is written. |
| D007 | A STEP and the mesh of the same link have different bounds — beyond 1 % of the part, or 1 mm (warn) | One is from an older version of the part, or exported in another frame; nothing measured on that STEP applies to the URDF, so `D001` is not run for it. If every part does this, `robot.model_scale` or the `<mesh scale>` is wrong. |

Prefixes: `U` URDF sanity · `M` mesh · `T` torque · `D` drift.

Severities: **fail** sets a non-zero exit code from `mechlint check`; **warn** reports only;
**info** is context, such as which masses were measured and which estimated. They are fixed:
a project cannot yet downgrade a check it disagrees with, and no milestone schedules that.
