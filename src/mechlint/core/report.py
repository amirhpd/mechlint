"""One result object, four ways of showing it.

Every command computes a pydantic model and nothing else; this module turns
that model into the terminal table, the JSON an MCP client or CI reads, and the
markdown a pull request can carry. Keeping the rendering here is what makes the
three doors -- terminal, chat, CI -- show the same numbers by construction.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, computed_field, model_validator

from mechlint.core.actuators import Actuator
from mechlint.core.checks import CHECKS, DRIFT_CHECKS, CheckReport, Finding, Severity
from mechlint.core.drift import DriftReport
from mechlint.core.inertia import InertiaReport
from mechlint.core.torque import JointTorque, TorqueCase, TorqueReport
from mechlint.core.urdf import JointSummary, RobotSummary
from mechlint.render.pose import RenderResult

SEVERITY_ORDER = {Severity.FAIL: 0, Severity.WARN: 1, Severity.INFO: 2}


def to_json(report: BaseModel | list[BaseModel]) -> str:
    """Any result object as JSON -- including a plain list, which ``actuators`` returns."""
    if isinstance(report, list):
        return json.dumps([item.model_dump(mode="json") for item in report], indent=2)
    return report.model_dump_json(indent=2)


# --------------------------------------------------------------------------- overrides


def _override_notes(overrides: dict[str, object]) -> list[str]:
    """The per-call what-ifs as short phrases, in the order the report stores them."""
    phrases: list[str] = []
    for name, value in overrides.items():
        if name == "payload_g" and isinstance(value, list):
            phrases.append("payload " + ", ".join(f"{float(g):g} g" for g in value))
        elif name == "voltage_V" and isinstance(value, dict):
            phrases += [f"{joint} at {float(volts):g} V" for joint, volts in value.items()]
        elif name == "voltage_V":
            phrases.append(f"{float(value):g} V")  # type: ignore[arg-type]
        elif name == "link_mass_g" and isinstance(value, dict):
            phrases += [f"{link} {float(grams):g} g" for link, grams in value.items()]
        elif name == "joint_actuators" and isinstance(value, dict):
            phrases += [f"{joint} = {key or 'none'}" for joint, key in value.items()]
        elif name == "samples":
            phrases.append(f"{value} poses")
        elif name == "payload_at":
            phrases.append(f"payload at {value}")
        else:
            phrases.append(f"{name.replace('_', ' ')} {value}")
    return phrases


def _overrides_banner(overrides: dict[str, object]) -> list[str]:
    """Loud, because the numbers under it are not the committed project's."""
    if not overrides:
        return []
    return [f"  what-if: {' · '.join(_override_notes(overrides))} — not the committed project", ""]


def _overrides_line(overrides: dict[str, object]) -> list[str]:
    if not overrides:
        return []
    return [
        f"> **What-if run.** {' · '.join(_override_notes(overrides))}. "
        "These numbers describe a hypothetical, not the committed project.",
        "",
    ]


# --------------------------------------------------------------------------- the chain


def render_summary(summary: RobotSummary) -> str:
    """The chain before any physics: what carries geometry, what moves, how far it reaches."""
    moving = sum(1 for link in summary.links if link.moves)
    lines = [
        f"{summary.robot} — {summary.source}",
        "  ·  ".join(
            (
                f"model scale: {summary.model_scale:g} m per URDF unit",
                f"reach {summary.reach_m:.3f} m to {summary.reach_link}",
                f"{len(summary.actuated_joints)} actuated joint"
                + ("" if len(summary.actuated_joints) == 1 else "s"),
                f"{moving} of {len(summary.links)} links move",
            )
        ),
    ]

    links = [
        (
            link.name,
            "yes" if link.moves else "no",
            ", ".join(dict.fromkeys(link.geometry)) or "—",
            "—" if link.watertight is None else ("yes" if link.watertight else "no"),
            "—" if link.declared_mass_kg is None else f"{link.declared_mass_kg * 1e3:.1f} g",
        )
        for link in summary.links
    ]
    lines += ["", *_columns(("link", "moves", "geometry", "watertight", "mass in URDF"), links)]

    joints = [
        (joint.name, joint.type, f"{joint.parent} → {joint.child}", *_axis_limits(joint))
        for joint in summary.joints
    ]
    lines += [
        "",
        *_columns(("joint", "type", "parent → child", "axis", "limits", "effort"), joints),
    ]

    # No verdict here on purpose: inspect computes nothing, so it can pass judgement on
    # nothing. What the numbers mean is `urdf-check`'s answer, and it has the check IDs.
    lines += [
        "",
        "  this command computes no physics: run `mechlint urdf-check` for the verdict "
        "and `mechlint inertia` for real masses",
    ]
    return "\n".join(lines)


def _axis_limits(joint: JointSummary) -> tuple[str, str, str]:
    """A fixed joint has no axis, no travel and no effort, whatever the URDF defaulted to."""
    if joint.type == "fixed":
        return "—", "—", "—"
    axis = "—" if joint.axis is None else _vector(joint.axis)
    span = (
        "—"
        if joint.lower is None or joint.upper is None
        else f"{joint.lower:+.2f} .. {joint.upper:+.2f}"
    )
    return axis, span, _effort(joint)


def _effort(joint: JointSummary) -> str:
    """Effort in real N*m, with the URDF's own figure beside it when the model is not in metres.

    The URDF number is in the simulator's units -- lengths read as metres -- so on a
    decimetre model it is ten times the real torque. Printing it bare as N*m is how
    a correctly scaled limit came to look like a tenfold over-claim.
    """
    if joint.effort is None or joint.effort_Nm is None:
        return "—"
    if joint.effort == joint.effort_Nm:
        return f"{joint.effort:g} N*m"
    return f"{joint.effort_Nm:.4g} N*m ({joint.effort:g} in URDF)"


def _columns(headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    """A table whose columns fit their contents. Joint names are long and vary by project."""
    widths = [
        max(len(heading), *(len(row[index]) for row in rows)) if rows else len(heading)
        for index, heading in enumerate(headings)
    ]

    # The last column is right-aligned: it is the numeric one in both tables here.
    def line(cells: tuple[str, ...]) -> str:
        body = "  ".join(
            cell.ljust(width) for cell, width in zip(cells[:-1], widths[:-1], strict=True)
        )
        return f"  {body}  {cells[-1]:>{widths[-1]}}"

    return [line(headings), *(line(row) for row in rows)]


def summary_markdown(summary: RobotSummary) -> str:
    lines = [
        f"# mechlint inspect — {summary.robot}",
        "",
        f"`{summary.source}` · model scale {summary.model_scale:g} m per URDF unit · reach "
        f"{summary.reach_m:.3f} m to `{summary.reach_link}` · "
        f"{len(summary.actuated_joints)} actuated joints",
        "",
        "| Link | Moves | Geometry | Watertight | Mass in URDF |",
        "|---|---|---|---|---|",
    ]
    for link in summary.links:
        kinds = ", ".join(dict.fromkeys(link.geometry)) or "—"
        watertight = "—" if link.watertight is None else ("yes" if link.watertight else "no")
        declared = "—" if link.declared_mass_kg is None else f"{link.declared_mass_kg * 1e3:.1f} g"
        lines.append(
            f"| `{link.name}` | {'yes' if link.moves else 'no'} | {kinds} | "
            f"{watertight} | {declared} |"
        )
    lines += [
        "",
        "| Joint | Type | Parent → child | Axis | Limits | Effort |",
        "|---|---|---|---|---|---|",
    ]
    for joint in summary.joints:
        axis, span, effort = _axis_limits(joint)
        lines.append(
            f"| `{joint.name}` | {joint.type} | `{joint.parent}` → `{joint.child}` | "
            f"{axis} | {span} | {effort.replace('N*m', 'N·m')} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- checks


def render_checks(report: CheckReport, *, fixes: bool = True) -> str:
    header = [
        f"{report.robot} — {report.source}",
        f"model scale: {report.model_scale:g} m per URDF unit",
        "",
    ]
    if not report.findings:
        return "\n".join([*header, "no findings", *_skipped(report.skipped)])

    findings = sorted(report.findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.check))
    width = max(len(f.subject) for f in findings)
    rows = [
        f"  {f.check}  {f.severity.value:<4}  {f.subject:<{width}}  {f.message}" for f in findings
    ]

    tally = report.counts()
    summary = ", ".join(f"{tally[s]} {s.value}" for s in Severity if tally[s])
    body = [*header, *rows, "", f"  {summary or 'nothing found'}"]

    if fixes:
        seen = sorted({f.check for f in findings})
        body += ["", "how to fix:"]
        body += [f"  {check}  {CHECKS[check].fix}" for check in seen]
    return "\n".join([*body, *_skipped(report.skipped)])


def _skipped(skipped: dict[str, str]) -> list[str]:
    if not skipped:
        return []
    return ["", "not run:"] + [f"  {key}  {reason}" for key, reason in sorted(skipped.items())]


def checks_markdown(report: CheckReport) -> str:
    lines = [
        f"# mechlint — {report.robot}",
        "",
        f"`{report.source}` · model scale {report.model_scale:g} m per URDF unit · "
        f"**{'pass' if report.ok else 'fail'}**",
        "",
        "| ID | Severity | Subject | Finding |",
        "|---|---|---|---|",
    ]
    findings = sorted(report.findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.check))
    lines += [
        f"| [{f.check}](checks.md) | {f.severity.value} | `{f.subject}` | {f.message} |"
        for f in findings
    ] or ["| — | — | — | no findings |"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- inertia


def render_inertia(report: InertiaReport) -> str:
    links = [link for link in report.links if link.mass_source != "none"]
    header = [
        f"{report.robot} — {report.source}",
        f"model scale: {report.model_scale:g} m per URDF unit",
        "",
        f"  {'link':<26}{'mass':>10}  {'source':<10}{'centre of mass (m)':<28}{'in URDF':>10}",
    ]
    header[3:3] = _overrides_banner(report.overrides)
    rows = []
    for link in links:
        com = "(" + ", ".join(f"{v:+.4f}" for v in link.com_m) + ")"
        declared = "—" if link.urdf_mass_kg is None else f"{link.urdf_mass_kg * 1e3:.1f} g"
        flag = " *" if link.convex_hull_fallback else ""
        rows.append(
            f"  {link.link:<26}{link.mass_kg * 1e3:>8.1f} g  "
            f"{link.mass_source:<10}{com:<28}{declared:>10}{flag}"
        )

    # Two totals, because one is misleading. The base and anything bolted to the world
    # beside the robot are in the model but held up by nothing, so adding them into a
    # single figure invites reading a tripod-mounted camera as part of the arm.
    footer = [
        "",
        f"  {'carried by a joint':<26}{report.carried_mass_kg * 1e3:>8.1f} g"
        "   every joint torque comes from this",
        f"  {'not carried':<26}{report.uncarried_mass_kg * 1e3:>8.1f} g"
        f"   {', '.join(report.uncarried_links)}",
        f"  {'total':<26}{report.total_mass_kg * 1e3:>8.1f} g",
    ]
    if any(link.convex_hull_fallback for link in links):
        footer.append("  * convex hull used; the mass is an upper bound (M001)")

    pending = report.pending_components
    if pending:
        labels = ", ".join(sorted({c.label for c in pending}))
        footer += [
            "",
            f"  {len(pending)} component masses missing ({labels}):",
            f"  {pending[0].hint}",
        ]
    return "\n".join([*header, *rows, *footer, *_skipped(report.skipped)])


def inertia_markdown(report: InertiaReport) -> str:
    lines = [
        f"# mechlint inertia — {report.robot}",
        "",
        f"`{report.source}` · model scale {report.model_scale:g} m per URDF unit",
        "",
        "| Link | Mass | Source | Centre of mass (m) | URDF today |",
        "|---|---|---|---|---|",
    ]
    lines[4:4] = _overrides_line(report.overrides)
    for link in report.links:
        if link.mass_source == "none":
            continue
        com = ", ".join(f"{v:+.4f}" for v in link.com_m)
        declared = "—" if link.urdf_mass_kg is None else f"{link.urdf_mass_kg * 1e3:.1f} g"
        lines.append(
            f"| `{link.link}` | {link.mass_kg * 1e3:.1f} g | {link.mass_source} | "
            f"{com} | {declared} |"
        )
    lines += [
        "",
        f"**Carried by a joint {report.carried_mass_kg * 1e3:.1f} g** — every joint torque comes "
        f"from this. Not carried: {report.uncarried_mass_kg * 1e3:.1f} g "
        f"({', '.join(report.uncarried_links) or 'nothing'}). "
        f"Total {report.total_mass_kg * 1e3:.1f} g.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- torque


def render_torque(report: TorqueReport) -> str:
    payloads = report.payloads_g
    header = [
        f"{report.robot} — {report.source}",
        f"model scale: {report.model_scale:g} m per URDF unit",
        "  ·  ".join(
            part
            for part in (
                f"gravity {_vector(report.gravity_m_s2)} m/s^2 from the {report.gravity_source}"
                + (f" ({report.implied_mount})" if report.implied_mount else ""),
                f"safety factor {report.safety_factor:g}",
                _supply(report),
                f"{report.samples} pose" + ("" if report.samples == 1 else "s"),
                f"payload at {report.payload_at}" if report.payload_at else "",
            )
            if part
        ),
        "",
        *_overrides_banner(report.overrides),
        f"  {'joint':<9}{'actuator':<14}{'available':>10}"
        + "".join(f"{_payload_label(g):>19}" for g in payloads),
        f"  {'':<9}{'':<14}{'N*m':>10}" + "".join(f"{'N*m  margin':>19}" for _ in payloads),
    ]

    rows = [
        f"  {joint.joint:<9}{joint.actuator_name or '—':<14}"
        + (f"{joint.cases[0].available_Nm:>10.3f}" if joint.judged else f"{'—':>10}")
        + "".join(_cell(case) for case in joint.cases)
        for joint in report.joints
    ]

    footer = ["", "  " + "  ·  ".join(_summary(report))]

    worst = report.worst_joint
    if worst is not None and worst.worst is not None:
        pose = "  ".join(f"{name} {value:+.3f}" for name, value in worst.worst.pose.items())
        footer += [
            "",
            f"  worst pose ({worst.joint}, {_payload_label(worst.worst.payload_kg * 1e3)}): {pose}",
        ]

    footer += [
        "",
        f"  margin = available / (worst torque × safety factor {report.safety_factor:g}); "
        "a joint passes at margin >= 1",
    ]
    # One line per drive, not per joint: five joints driven by the same servo on the same
    # rail cite the same datasheet, and printing it five times buries the notes underneath.
    for driven, joint in _drive_groups(report):
        footer.append(
            f"  {', '.join(driven)}: {joint.actuator_name} {joint.torque_basis}, "
            f"{joint.confidence} confidence — {joint.source_url}"
        )
    for joint in report.joints:
        footer += [f"  {joint.joint}: {note}" for note in joint.notes]
    if report.unjudged:
        footer.append(f"  reported but not judged: {', '.join(report.unjudged)}")

    fixes = sorted({f.check for f in report.findings})
    if fixes:
        footer += ["", "how to fix:"] + [f"  {check}  {CHECKS[check].fix}" for check in fixes]
    return "\n".join([*header, *rows, *footer, *_skipped(report.skipped)])


def _supply(report: TorqueReport) -> str:
    """The supply for the header: one voltage, or a pointer to the per-joint ones."""
    if report.voltage_V:
        return f"{report.voltage_V:g} V"
    supplies = {j.supply_V for j in report.joints if j.actuator is not None}
    return "supply per joint" if len(supplies) > 1 else ""


def _drive_groups(report: TorqueReport) -> list[tuple[list[str], JointTorque]]:
    """Judged joints grouped by what drives them: same actuator, same basis.

    Grouped on the basis and not on the actuator key, because one servo on two rails,
    or behind a gear stage on only one joint, delivers two different torques.
    """
    groups: dict[tuple[str | None, str | None], list[JointTorque]] = {}
    for joint in report.joints:
        if joint.judged:
            groups.setdefault((joint.actuator, joint.torque_basis), []).append(joint)
    return [([j.joint for j in joints], joints[0]) for joints in groups.values()]


def _payload_label(grams: float) -> str:
    return "no payload" if grams == 0.0 else f"{grams:g} g"


def _cell(case: TorqueCase) -> str:
    """One payload column: the torque, and the margin with a verdict when judged."""
    if case.ok is None:
        margin = ""
    elif case.margin is None:
        # Gravity applies no torque about this axis, so no actuator can be too weak for it.
        margin = "inf"
    else:
        margin = f"{case.margin:.2f}x" + ("" if case.ok else "!")
    return f"{case.max_torque_Nm:>11.3f}{margin:>8}"


def _summary(report: TorqueReport) -> list[str]:
    parts = [f"{len(report.joints)} joints"]
    judged = [j for j in report.joints if j.judged]
    if judged:
        margins = {
            j.joint: min(c.margin for c in j.cases if c.margin is not None)
            for j in judged
            if any(c.margin is not None for c in j.cases)
        }
        if margins:
            tightest = min(margins, key=lambda name: margins[name])
            parts.append(f"worst margin {margins[tightest]:.2f}x at {tightest}")
        failed = [j.joint for j in judged if j.ok is False]
        parts.append(f"{len(failed)} of {len(judged)} fail" if failed else "all judged joints pass")
    if report.unjudged:
        parts.append(f"{len(report.unjudged)} not judged")
    return parts


def _vector(values: tuple[float, float, float]) -> str:
    return "[" + ", ".join(f"{v:g}" for v in values) + "]"


def torque_markdown(report: TorqueReport) -> str:
    payloads = report.payloads_g
    lines = [
        f"# mechlint torque — {report.robot}",
        "",
        f"`{report.source}` · gravity {_vector(report.gravity_m_s2)} m/s² from the "
        f"{report.gravity_source} · safety factor {report.safety_factor:g}"
        + (f" · {_supply(report)}" if _supply(report) else "")
        + f" · {report.samples} pose{'' if report.samples == 1 else 's'}"
        + f" · **{'pass' if report.ok else 'fail'}**",
        "",
        *_overrides_line(report.overrides),
        "| Joint | Actuator | Available N·m | "
        + " | ".join(f"{_payload_label(g)} N·m (margin)" for g in payloads)
        + " |",
        "|---|---|---|" + "---|" * len(payloads),
    ]
    for joint in report.joints:
        available = f"{joint.cases[0].available_Nm:.3f}" if joint.judged else "—"
        cells = [
            f"{case.max_torque_Nm:.3f}"
            + (
                ""
                if case.margin is None
                else f" ({case.margin:.2f}× {'pass' if case.ok else '**fail**'})"
            )
            for case in joint.cases
        ]
        lines.append(
            f"| `{joint.joint}` | {joint.actuator_name or '—'} | {available} | "
            + " | ".join(cells)
            + " |"
        )
    drives = _drive_groups(report)
    if drives:
        lines.append("")
        lines += [
            f"- {', '.join(f'`{name}`' for name in driven)}: {joint.actuator_name} — "
            f"{(joint.torque_basis or '').replace('N*m', 'N·m')}, {joint.confidence} confidence"
            for driven, joint in drives
        ]
    lines += ["", "| ID | Severity | Subject | Finding |", "|---|---|---|---|"]
    lines += [
        f"| [{f.check}](checks.md) | {f.severity.value} | `{f.subject}` | {f.message} |"
        for f in report.findings
    ] or ["| — | — | — | nothing exceeds its actuator |"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- drift


def _findings_rows(findings: list[Finding]) -> list[str]:
    if not findings:
        return []
    ordered = sorted(findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.check))
    width = max(len(f.subject) for f in ordered)
    return [
        f"  {f.check}  {f.severity.value:<4}  {f.subject:<{width}}  {f.message}" for f in ordered
    ]


def _radii(radii: list[float]) -> str:
    if not radii:
        return "—"
    if len(radii) <= 3:
        return "r " + ", ".join(f"{r:g}" for r in radii)
    return f"r {radii[0]:g} … {radii[-1]:g} ({len(radii)})"


def _axis_state(offset: float | None, ok: bool | None, found: bool) -> str:
    if not found:
        return "not found"
    return f"{offset:.2f} mm" + ("  " if ok is not False else " !")


def render_drift(report: DriftReport) -> str:
    """CAD against URDF: axes, spacing, masses, what changed since the baseline."""
    lines = [
        f"{report.robot} — {report.source}",
        "  ·  ".join(
            (
                f"model scale: {report.model_scale:g} m per URDF unit",
                f"axis tolerance {report.tolerance_mm:g} mm",
                f"search {report.search_mm:g} mm",
                f"mass tolerance {report.mass_tolerance:.0%}",
            )
        ),
    ]

    if report.axes:
        rows = [
            (
                axis.joint,
                axis.side,
                axis.part or "—",
                _radii(axis.radii_mm),
                _axis_state(axis.offset_mm, axis.ok, axis.found),
            )
            for axis in report.axes
        ]
        lines += [
            "",
            "joint axes against the CAD bores",
            *_columns(("joint", "end", "part", "bore", "offset"), rows),
        ]

    if report.spacings:
        rows = [
            (
                spacing.link,
                f"{spacing.joints[0]} ↔ {spacing.joints[1]}",
                f"{spacing.urdf_mm:.3f} mm",
                f"{spacing.cad_mm:.3f} mm",
                f"{spacing.difference_mm:+.3f} mm",
            )
            for spacing in report.spacings
        ]
        lines += [
            "",
            "joint-to-joint (URDF) against hole-to-hole (CAD), parallel axes in one part",
            *_columns(("link", "axes", "URDF", "CAD", "difference"), rows),
        ]

    if report.masses:
        rows = [
            (
                mass.link,
                f"{mass.urdf_mass_kg * 1e3:.1f} g",
                f"{mass.computed_mass_kg * 1e3:.1f} g" + (" *" if mass.convex_hull else ""),
                "—" if mass.com_shift_mm is None else f"{mass.com_shift_mm:.1f} mm",
                f"{mass.ratio:.2f}x" + ("  " if mass.ok else " !"),
            )
            for mass in report.masses
        ]
        lines += [
            "",
            "<inertial> in the URDF against the mass mechlint computes",
            *_columns(("link", "URDF", "computed", "COM apart", "ratio"), rows),
        ]
        if any(mass.convex_hull for mass in report.masses):
            lines.append("  * convex hull of an open mesh: an upper bound (M001)")

    without = sorted({part.link for part in report.parts if part.step is None and not part.sidecar})
    if without and "D001" not in report.skipped:
        lines += ["", f"  no STEP, so no axes measured: {', '.join(without)}"]
    notes = [f"  {part.link}: {part.note}" for part in report.parts if part.note]
    if notes:
        lines += ["", *notes]

    if report.baseline is not None:
        lines += [
            "",
            f"  baseline {report.baseline}: "
            + (
                f"{len(report.changes)} file(s) differ" if report.changes else "no geometry changed"
            ),
        ]

    rows_ = _findings_rows(report.findings)
    lines += ["", *rows_] if rows_ else ["", "  no findings"]
    tally = {s: sum(1 for f in report.findings if f.severity is s) for s in Severity}
    summary = ", ".join(f"{tally[s]} {s.value}" for s in Severity if tally[s])
    if summary:
        lines += ["", f"  {summary}"]
    fixes = sorted({f.check for f in report.findings if f.severity is not Severity.INFO})
    if fixes:
        lines += ["", "how to fix:"] + [f"  {check}  {CHECKS[check].fix}" for check in fixes]
    return "\n".join([*lines, *_skipped(report.skipped)])


def drift_markdown(report: DriftReport) -> str:
    lines = [
        f"# mechlint drift — {report.robot}",
        "",
        f"`{report.source}` · axis tolerance {report.tolerance_mm:g} mm · mass tolerance "
        f"{report.mass_tolerance:.0%} · **{'pass' if report.ok else 'fail'}**",
    ]
    if report.axes:
        lines += ["", "| Joint | End | Part | Bore | Offset |", "|---|---|---|---|---|"]
        for axis in report.axes:
            state = _axis_state(axis.offset_mm, axis.ok, axis.found)
            state = state.replace(" !", " **fail**").rstrip()
            lines.append(
                f"| `{axis.joint}` | {axis.side} | {axis.part or '—'} | "
                f"{_radii(axis.radii_mm)} mm | {state} |"
            )
    if report.spacings:
        lines += ["", "| Link | Axes | URDF | CAD | Difference |", "|---|---|---|---|---|"]
        lines += [
            f"| `{s.link}` | `{s.joints[0]}` ↔ `{s.joints[1]}` | {s.urdf_mm:.3f} mm | "
            f"{s.cad_mm:.3f} mm | {s.difference_mm:+.3f} mm |"
            for s in report.spacings
        ]
    if report.masses:
        lines += ["", "| Link | URDF | Computed | Ratio |", "|---|---|---|---|"]
        lines += [
            f"| `{m.link}` | {m.urdf_mass_kg * 1e3:.1f} g | {m.computed_mass_kg * 1e3:.1f} g"
            + (" (convex hull)" if m.convex_hull else "")
            + f" | {m.ratio:.2f}×{'' if m.ok else ' **stale**'} |"
            for m in report.masses
        ]
    lines += ["", "| ID | Severity | Subject | Finding |", "|---|---|---|---|"]
    findings = sorted(report.findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.check))
    lines += [
        f"| [{f.check}](checks.md) | {f.severity.value} | `{f.subject}` | {f.message} |"
        for f in findings
    ] or ["| — | — | — | the URDF agrees with the CAD |"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- render


def render_picture(result: RenderResult) -> str:
    """What was drawn, where it went, and what in it is not geometry."""
    state = "wrote" if result.created else "replaced"
    lines = [
        f"{state} {result.path}",
        f"  {result.robot} — {result.pose_source}",
        "  " + "   ".join(f"{name} {value:+.3f}" for name, value in result.pose.items()),
        f"  views: {', '.join(result.views)}",
    ]
    if result.overrides:
        lines.append(
            "  set for this call: "
            + ", ".join(f"{name} = {value:+.3f}" for name, value in result.overrides.items())
        )
    if result.omitted:
        lines.append(f"  not drawn (fixed beside the arm): {', '.join(result.omitted)}")
    lines += ["", "not geometry:"] + [f"  {item}" for item in result.overlay]
    return "\n".join([*lines, "", f"  {result.note}"])


def picture_markdown(result: RenderResult) -> str:
    lines = [
        f"# mechlint render — {result.robot}",
        "",
        f"![{result.pose_source}]({result.path.name})",
        "",
        f"{result.pose_source}. Pose: "
        + ", ".join(f"`{name}` {value:+.3f}" for name, value in result.pose.items())
        + ".",
        "",
        "Not geometry:",
        "",
        *[f"- {item}" for item in result.overlay],
        "",
        f"*{result.note}*",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- actuators


def render_actuators(actuators: list[Actuator], *, voltage: float | None = None) -> str:
    if not actuators:
        return "no actuator in the database meets that requirement"
    keys = max(len(a.key) for a in actuators) + 2
    names = max(len(a.name) for a in actuators) + 2
    lines = [f"  {'key':<{keys}}{'name':<{names}}{'torque':>9}  {'mass':>7}  {'conf':<7}basis"]
    for actuator in actuators:
        limit = actuator.torque_limit(voltage)
        lines.append(
            f"  {actuator.key:<{keys}}{actuator.name:<{names}}{limit.torque_Nm:>7.3f} N*m  "
            f"{actuator.mass_g:>5.0f} g  {actuator.confidence:<7}{limit.basis}"
        )
    lines += [
        "",
        f"  {len(actuators)} actuators"
        + (f" at {voltage:g} V" if voltage is not None else " at their recommended voltage"),
        "  every torque above is a datasheet figure unless its basis says measured; "
        "`conf` is how much the datasheet is worth",
    ]
    return "\n".join(lines)


def actuator_detail(actuator: Actuator) -> str:
    """Everything known about one actuator, including where it came from."""
    lines = [f"  {label:<16}{value}" for label, value in _detail_rows(actuator)]
    if actuator.note:
        lines += ["", "  " + " ".join(actuator.note.split())]
    return "\n".join(lines)


def _detail_rows(actuator: Actuator) -> list[tuple[str, str]]:
    """One actuator as label/value pairs, so the table and the markdown cannot drift apart.

    The last three rows are the point of the whole database: what the source was, when it
    was read, and what it actually said in its own units.
    """
    rows: list[tuple[str, str]] = [
        ("name", f"{actuator.name} ({actuator.vendor})"),
        ("kind", actuator.kind),
    ]
    if actuator.measured_torque_Nm:
        rows.append(
            (
                "measured torque",
                ", ".join(
                    f"{value:.3f} N*m @ {volts:g} V"
                    for volts, value in sorted(actuator.measured_torque_Nm.items())
                )
                + "  (used instead of the datasheet)",
            )
        )
    if actuator.stall_torque_Nm:
        rows.append(
            (
                "stall torque",
                ", ".join(
                    f"{value:.3f} N*m @ {volts:g} V"
                    for volts, value in sorted(actuator.stall_torque_Nm.items())
                ),
            )
        )
    if actuator.holding_torque_Nm is not None:
        current = f" @ {actuator.rated_current_A:g} A" if actuator.rated_current_A else ""
        rows.append(("holding torque", f"{actuator.holding_torque_Nm:.3f} N*m{current}"))
    if actuator.rated_torque_Nm is not None:
        rows.append(("rated torque", f"{actuator.rated_torque_Nm:.3f} N*m"))
    if actuator.no_load_speed_rpm:
        rows.append(
            (
                "no-load speed",
                ", ".join(
                    f"{value:g} rpm @ {volts:g} V"
                    for volts, value in sorted(actuator.no_load_speed_rpm.items())
                ),
            )
        )
    if actuator.recommended_voltage is not None:
        rows.append(("recommended", f"{actuator.recommended_voltage:g} V"))
    if actuator.voltage_range is not None:
        rows.append(
            ("voltage range", f"{actuator.voltage_range[0]:g} - {actuator.voltage_range[1]:g} V")
        )
    if actuator.gear_ratio is not None:
        rows.append(("gear ratio", f"{actuator.gear_ratio:g}:1"))
    if actuator.axes > 1:
        rows.append(("axes", f"{actuator.axes} (mass below covers the whole unit)"))
    rows.append(("mass", f"{actuator.mass_g:g} g"))
    if actuator.dims_mm is not None:
        rows.append(("dimensions", " × ".join(f"{v:g}" for v in actuator.dims_mm) + " mm"))
    for label, value in (("mounting", actuator.mounting), ("interface", actuator.interface)):
        if value:
            rows.append((label, value))
    if actuator.price_hint:
        rows.append(("price hint", actuator.price_hint))
    rows += [
        ("confidence", actuator.confidence),
        ("source", f"{actuator.source_url} (read {actuator.source_date})"),
        ("as quoted", actuator.source),
    ]
    return rows


def actuators_markdown(actuators: list[Actuator], *, voltage: float | None = None) -> str:
    if not actuators:
        return "No actuator in the database meets that requirement.\n"
    lines = [
        "# mechlint actuators",
        "",
        "Torque at "
        + (f"{voltage:g} V" if voltage is not None else "each entry's recommended voltage")
        + ". Every figure is a datasheet number unless its basis says measured — `confidence` "
        "says how much the datasheet is worth.",
        "",
        "| Key | Name | Vendor | Torque | Mass | Confidence | Basis | Source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for actuator in actuators:
        limit = actuator.torque_limit(voltage)
        lines.append(
            f"| `{actuator.key}` | {actuator.name} | {actuator.vendor} | "
            f"{limit.torque_Nm:.3f} N·m | {actuator.mass_g:g} g | {actuator.confidence} | "
            f"{limit.basis} | [datasheet]({actuator.source_url}) |"
        )
    return "\n".join(lines) + "\n"


def actuator_detail_markdown(actuator: Actuator) -> str:
    lines = [
        f"# {actuator.name}",
        "",
        f"`{actuator.key}` · {actuator.vendor} · {actuator.kind} · "
        f"**{actuator.confidence}** confidence",
        "",
    ]
    lines += [f"- **{label}** — {value}" for label, value in _detail_rows(actuator)]
    if actuator.note:
        lines += ["", " ".join(actuator.note.split())]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- everything


class FullReport(BaseModel):
    """Both reports under one exit code -- what ``mechlint check`` is.

    A model rather than two printed tables, because CI and an MCP client read
    this door as JSON and need one object with one ``ok`` in it.
    """

    checks: CheckReport
    torque: TorqueReport | None = None
    drift: DriftReport | None = None

    @model_validator(mode="after")
    def _ran_here_is_not_skipped(self) -> FullReport:
        """``urdf-check`` lists T001 as "run `mechlint torque`" and the drift checks as
        "run `mechlint drift`". Here they just ran, so neither report says otherwise."""
        ran: set[str] = set()
        if self.torque is not None:
            ran.add("T001")
        if self.drift is not None:
            ran.update(DRIFT_CHECKS)
        self.checks = _without_skipped(self.checks, ran)
        if self.torque is not None:
            self.torque = _without_skipped(self.torque, ran)
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        return (
            self.checks.ok
            and (self.torque is None or self.torque.ok)
            and (self.drift is None or self.drift.ok)
        )


def _without_skipped(report: Any, ran: set[str]) -> Any:
    if not ran & set(report.skipped):
        return report
    return report.model_copy(
        update={"skipped": {k: v for k, v in report.skipped.items() if k not in ran}}
    )


def render_full(report: FullReport) -> str:
    parts = [render_checks(report.checks)]
    if report.torque is not None:
        parts += ["", "=" * 78, "", render_torque(report.torque)]
    if report.drift is not None:
        parts += ["", "=" * 78, "", render_drift(report.drift)]
    return "\n".join(parts)


def full_markdown(report: FullReport) -> str:
    parts = [checks_markdown(report.checks)]
    if report.torque is not None:
        parts.append(torque_markdown(report.torque))
    if report.drift is not None:
        parts.append(drift_markdown(report.drift))
    return "\n".join(parts)
