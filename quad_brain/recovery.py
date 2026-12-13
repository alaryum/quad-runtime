"""Composable recovery programs: a diagnosis builds its own repair from a few primitives.

Intelligence stays with the model: it composes steps nobody predefined ("split the stuck
task, make it wait for the parts, ask a specialist about part 2, hold the agent that keeps
timing out"). The organization validates the WHOLE program before anything runs, an
independent reviewer accepts it, and then every ledger step commits in ONE database
transaction (all or nothing).

Effects are not transactions (P7): no primitive performs an external side effect itself.
Each writes a ledger intent (a task, a dependency, a help request, a hold, a cancelled lease),
and the organization's ordinary routines carry out the resulting sends with their own
stable effect ids, crash reconciliation and timeouts. A held agent keeps its current work; a
reassigned task's late reply is preserved, never applied (live work is never corrupted).

Steps may refer to tasks opened by earlier steps as ``#n`` (n = step number, 1-based).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

MAX_STEPS = 4
MAX_SPLIT_PARTS = 4
MAX_HOLD_SECONDS = 24 * 3600
# The whole normalized program must fit the incident record intact (it is never cut).
MAX_PROGRAM_CHARS = 2400

# Plain verb -> op. One verb per primitive; the model composes them.
VERBS: dict[str, str] = {
    "OPEN": "open_task", "RETIRE": "retire_task", "SPLIT": "split_task", "DEPEND": "depend",
    "REASSIGN": "reassign", "ASK": "ask", "PAUSE": "pause_agent", "REPLAN": "revise_strategy",
}
OPS = frozenset(VERBS.values())
# Ops that create tasks other steps can reference as #n.
PRODUCERS = frozenset({"open_task", "split_task"})

USAGE = ("OPEN: title :: goal [needs a,b] [after T|#n] | RETIRE: T :: why | SPLIT: T :: part | part | "
         "DEPEND: T|#n :: on T|#n | REASSIGN: T :: why | ASK: question [for T|#n] [needs a,b] | "
         "PAUSE: agent [for 60m] :: why | REPLAN: concern. #n = task(s) step n opened.")


class ProgramError(ValueError):
    """The recovery program cannot run as written; the message says what to fix."""


def usage() -> str:
    return USAGE


def _brackets(rest: str) -> tuple[str, dict[str, str]]:
    found: dict[str, str] = {}

    def take(m: re.Match[str]) -> str:
        key, _, val = m.group(1).strip().partition(" ")
        found[key.lower()] = val.strip()
        return ""
    return re.sub(r"\[([^\]]+)\]", take, rest).strip(), found


def _list(value: str) -> list[str]:
    return [p.strip().strip("`.;") for p in re.split(r"[,\s]+", value) if p.strip().strip("`.;")]


def _seconds(text: str) -> int | None:
    m = re.fullmatch(r"\s*(\d{1,5})\s*(m|min|minutes?|h|hours?)?\s*", text or "", re.IGNORECASE)
    if not m:
        return None
    n = int(m.group(1))
    return n * 3600 if (m.group(2) or "m").lower().startswith("h") else n * 60


def parse_step(verb: str, rest: str) -> dict[str, Any]:
    """One plain step line -> an op dict (validation happens on the whole program)."""
    op = VERBS[verb]
    body, opts = _brackets(rest)
    left, sep, right = body.partition("::")
    left, right = left.strip(), right.strip()
    step: dict[str, Any] = {"op": op}
    if op == "open_task":
        step.update(title=left, objective=right or left)
        if opts.get("needs"):
            step["required_capabilities"] = [c.strip() for c in opts["needs"].split(",") if c.strip()]
        if opts.get("after"):
            step["after"] = _list(opts["after"])
    elif op == "retire_task":
        step.update(task_id=left.split()[0] if left else "", reason=right)
    elif op == "split_task":
        step.update(task_id=left.split()[0] if left else "", parts=[p.strip() for p in right.split("|") if p.strip()])
    elif op == "depend":
        targets = re.sub(r"^on\b\s*", "", right, flags=re.IGNORECASE)
        step.update(task=left.split()[0] if left else "", on=_list(targets))
    elif op == "reassign":
        step.update(task_id=left.split()[0] if left else "", reason=right)
    elif op == "ask":
        step.update(question=body.strip())
        if opts.get("for"):
            step["task"] = opts["for"].split()[0]
        if opts.get("needs"):
            step["capabilities"] = [c.strip() for c in opts["needs"].split(",") if c.strip()]
    elif op == "pause_agent":
        step.update(agent_id=left.split()[0] if left else "", reason=right)
        if opts.get("for"):
            step["seconds"] = _seconds(opts["for"])
    elif op == "revise_strategy":
        step.update(concern=body.strip())
    return step


def _text(step: Mapping[str, Any], key: str, i: int, *, minimum: int = 1, limit: int = 2000) -> str:
    value = str(step.get(key) or "").strip()
    if len(value) < minimum:
        raise ProgramError(f"step {i + 1} ({step.get('op')}): {key} is missing or too short")
    return value[:limit]


def _has_dep_path(deps: Mapping[str, set[str]], start: str, target: str) -> bool:
    pending, seen = [start], set()
    while pending:
        cur = pending.pop()
        if cur == target:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        pending.extend(deps.get(cur, ()))
    return False


def _step_ref_nodes(r: str, producers: Mapping[int, list[str]]) -> list[str]:
    m = re.fullmatch(r"#(\d+)", r)
    return list(producers[int(m.group(1)) - 1]) if m else [r]


def validate(snapshot: Mapping[str, Any], raw: Any, *, subject_task: str | None = None,
             preserve_pinned_assignments: bool = False) -> list[dict[str, Any]]:
    """Check a whole program sequentially against simulated projected state; return normalized steps or raise.

    References: a task id that exists, or ``#n`` naming an EARLIER step that opens tasks.
    Earlier steps update the simulated state (statuses, dependencies, active leases) so
    inconsistent compositions (retiring then splitting, cycles, duplicate deps, retiring an
    active task without first reassigning it) fail before review or execution.
    """
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_STEPS:
        raise ProgramError(f"a recovery program has at most {MAX_STEPS} steps")
    research = snapshot.get("research") or {}
    tasks = research.get("tasks") or {}
    assignments = research.get("assignments") or {}
    agents = ((snapshot.get("sessions") or {}).get("agents")) or {}

    sim_status: dict[str, str] = {}
    sim_deps: dict[str, set[str]] = {}
    sim_active: dict[str, list[str]] = {}
    sim_branch: dict[str, tuple[str | None, str | None]] = {}
    for tid, t in tasks.items():
        if not isinstance(t, Mapping):
            continue
        key = str(tid)
        sim_status[key] = str(t.get("status") or "open")
        sim_deps[key] = {str(d) for d in (t.get("dependencies") or []) if d}
        sim_branch[key] = (
            str(t["opportunity_id"]) if t.get("opportunity_id") else None,
            str(t["branch_id"]) if t.get("branch_id") else None,
        )
    for aid, asgn in sorted(assignments.items()):
        if isinstance(asgn, Mapping) and asgn.get("status") == "active" and asgn.get("task_id"):
            sim_active.setdefault(str(asgn["task_id"]), []).append(str(aid))

    producers: dict[int, list[str]] = {}
    out: list[dict[str, Any]] = []

    def ref(value: Any, i: int, *, statuses: set[str] | None = None) -> str:
        r = str(value or "").strip()
        m = re.fullmatch(r"#(\d+)", r)
        if m:
            n = int(m.group(1))
            if n - 1 not in producers or n - 1 >= i:
                raise ProgramError(f"step {i + 1}: {r} must name an earlier OPEN or SPLIT step")
            nodes = producers[n - 1]
            if statuses is not None:
                for node in nodes:
                    if sim_status.get(node) not in statuses:
                        raise ProgramError(
                            f"step {i + 1}: {r} ({node}) is {sim_status.get(node)}, not {'/'.join(sorted(statuses))}"
                        )
            return r
        if r not in sim_status:
            raise ProgramError(f"step {i + 1}: {r!r} is not a task")
        if statuses is not None and sim_status[r] not in statuses:
            raise ProgramError(f"step {i + 1}: task {r} is {sim_status[r]}, not {'/'.join(sorted(statuses))}")
        return r

    def _check_branch_dep(task_node: str, dep_node: str, i: int) -> None:
        t_opp, t_br = sim_branch.get(task_node, (None, None))
        d_opp, d_br = sim_branch.get(dep_node, (None, None))
        if t_opp and t_opp == d_opp and t_br and d_br:
            raise ProgramError(f"step {i + 1}: independent branches cannot depend on each other ({task_node} -> {dep_node})")

    for i, step in enumerate(raw):
        if not isinstance(step, Mapping) or step.get("op") not in OPS:
            raise ProgramError(f"step {i + 1} must be one of: {', '.join(sorted(OPS))}")
        op = str(step["op"])
        reason = str(step.get("reason") or "").strip()
        norm: dict[str, Any] = {"op": op, "reason": (reason if len(reason) >= 8 else f"incident recovery: {op}")[:400]}
        if op == "open_task":
            norm["title"] = _text(step, "title", i, limit=200)
            norm["objective"] = _text(step, "objective", i, minimum=12)
            caps = step.get("required_capabilities") or []
            if not isinstance(caps, list) or len(caps) > 16:
                raise ProgramError(f"step {i + 1}: required_capabilities must be a short list")
            norm["required_capabilities"] = [str(c)[:120] for c in caps]
            norm["after"] = [ref(a, i, statuses={"open", "active", "awaiting_review", "completed"})
                             for a in (step.get("after") or [])]
            vnode = f"__step_{i + 1}"
            producers[i] = [vnode]
            sim_status[vnode] = "open"
            sim_deps[vnode] = {n for a in norm["after"] for n in _step_ref_nodes(a, producers)}
            sim_branch[vnode] = (None, None)
        elif op == "retire_task":
            tid = ref(step.get("task_id"), i, statuses={"open", "proposed"})
            nodes = _step_ref_nodes(tid, producers)
            for node in nodes:
                if sim_active.get(node):
                    raise ProgramError(
                        f"step {i + 1}: task {node} has an active assignment; REASSIGN it before retiring"
                    )
                sim_status[node] = "retired"
            norm["task_id"] = tid
        elif op == "split_task":
            tid = ref(step.get("task_id"), i, statuses={"open"})
            if re.fullmatch(r"#\d+", tid):
                raise ProgramError(f"step {i + 1}: SPLIT targets an existing task, not {tid}")
            if sim_active.get(tid):
                raise ProgramError(
                    f"step {i + 1}: task {tid} has an active assignment; REASSIGN it before splitting"
                )
            parts = [str(p).strip() for p in (step.get("parts") or []) if str(p).strip()]
            if not 2 <= len(parts) <= MAX_SPLIT_PARTS:
                raise ProgramError(f"step {i + 1}: SPLIT needs 2-{MAX_SPLIT_PARTS} parts separated by |")
            if any(len(p) < 12 for p in parts):
                raise ProgramError(f"step {i + 1}: each part needs a concrete goal (12+ characters)")
            norm["task_id"] = tid
            norm["parts"] = [p[:2000] for p in parts]
            vnodes = [f"__step_{i + 1}_{k + 1}" for k in range(len(parts))]
            producers[i] = vnodes
            for vnode in vnodes:
                sim_status[vnode] = "open"
                sim_deps[vnode] = set()
                sim_branch[vnode] = (None, None)
                sim_deps.setdefault(tid, set()).add(vnode)
        elif op == "depend":
            norm["task"] = ref(step.get("task"), i, statuses={"open", "proposed"})
            on = [ref(o, i, statuses={"open", "proposed", "active", "awaiting_review", "completed"})
                  for o in (step.get("on") or [])]
            if not on:
                raise ProgramError(f"step {i + 1}: DEPEND needs at least one task to wait on")
            task_nodes = _step_ref_nodes(norm["task"], producers)
            dep_nodes = [n for o in on for n in _step_ref_nodes(o, producers)]
            for tnode in task_nodes:
                for dnode in dep_nodes:
                    if tnode == dnode:
                        raise ProgramError(f"step {i + 1}: a task cannot wait on itself ({tnode})")
                    if dnode in sim_deps.get(tnode, set()):
                        raise ProgramError(f"step {i + 1}: dependency {tnode} -> {dnode} already exists")
                    if _has_dep_path(sim_deps, dnode, tnode):
                        raise ProgramError(f"step {i + 1}: dependency {tnode} -> {dnode} would create a cycle")
                    _check_branch_dep(tnode, dnode, i)
                    sim_deps.setdefault(tnode, set()).add(dnode)
            norm["on"] = on
        elif op == "reassign":
            tid = ref(step.get("task_id"), i, statuses={"open", "active"})
            if re.fullmatch(r"#\d+", tid):
                raise ProgramError(f"step {i + 1}: REASSIGN targets an existing task, not {tid}")
            norm["task_id"] = tid
            if preserve_pinned_assignments and "assignment_ids" in step and isinstance(step["assignment_ids"], list):
                pinned = sorted(str(a) for a in step["assignment_ids"] if str(a).strip())
                live_active = set(sim_active.get(tid) or [])
                unexpected = sorted(live_active - set(pinned))
                if unexpected:
                    raise ProgramError(
                        f"step {i + 1}: task {tid} now has unreviewed active assignment(s) {', '.join(unexpected)}; "
                        "cannot reassign unrelated live work"
                    )
                norm["assignment_ids"] = pinned
            else:
                norm["assignment_ids"] = sorted(sim_active.get(tid) or [])
            sim_active[tid] = []
            if sim_status.get(tid) == "active":
                sim_status[tid] = "open"
        elif op == "ask":
            norm["question"] = _text(step, "question", i, minimum=8)
            target = step.get("task") or subject_task
            if not target:
                raise ProgramError(f"step {i + 1}: ASK needs [for <task>]")
            norm["task"] = ref(target, i, statuses={"open", "active"})
            norm["capabilities"] = [str(c)[:120] for c in (step.get("capabilities") or [])][:16]
        elif op == "pause_agent":
            agent_id = str(step.get("agent_id") or "").strip()
            if agent_id not in agents:
                raise ProgramError(f"step {i + 1}: {agent_id!r} is not a registered agent")
            seconds = step.get("seconds") or 3600
            if isinstance(seconds, bool) or not isinstance(seconds, int) or not 60 <= seconds <= MAX_HOLD_SECONDS:
                raise ProgramError(f"step {i + 1}: a pause lasts 1m to 24h")
            norm.update(agent_id=agent_id, seconds=seconds)
        elif op == "revise_strategy":
            norm["concern"] = _text(step, "concern", i, minimum=12)
        out.append(norm)
    size = len(json.dumps(out, ensure_ascii=False))
    if size > MAX_PROGRAM_CHARS:
        raise ProgramError(f"the recovery program is {size} characters; keep it under {MAX_PROGRAM_CHARS} (shorter goals)")
    return out


def describe(steps: list[Mapping[str, Any]]) -> str:
    """The program in plain numbered lines, as a reviewer reads it."""
    lines: list[str] = []
    for i, st in enumerate(steps, start=1):
        op = st.get("op")
        if op == "open_task":
            extra = (f" [needs {', '.join(st['required_capabilities'])}]" if st.get("required_capabilities") else "") + (
                f" [after {', '.join(st['after'])}]" if st.get("after") else "")
            line = f"OPEN {st['title']} :: {st['objective']}{extra}"
        elif op == "retire_task":
            line = f"RETIRE {st['task_id']} :: {st['reason']}"
        elif op == "split_task":
            line = f"SPLIT {st['task_id']} into: " + " | ".join(st["parts"]) + " (the original then waits for the parts)"
        elif op == "depend":
            line = f"DEPEND {st['task']} on {', '.join(st['on'])}"
        elif op == "reassign":
            pinned = [str(a) for a in (st.get("assignment_ids") or []) if a]
            target_note = f"active lease {', '.join(pinned)}" if pinned else "its active lease"
            line = f"REASSIGN {st['task_id']} ({target_note} is cancelled; a late reply is kept, not applied) :: {st['reason']}"
        elif op == "ask":
            line = f"ASK for {st['task']}: {st['question']}" + (f" [needs {', '.join(st['capabilities'])}]" if st.get("capabilities") else "")
        elif op == "pause_agent":
            line = f"PAUSE {st['agent_id']} for {int(st['seconds']) // 60}m (no new work; current work continues) :: {st['reason']}"
        else:
            line = f"REPLAN: {st.get('concern')}"
        lines.append(f"{i}. {line}")
    return "\n".join(lines)


def produced_tasks(steps: list[Mapping[str, Any]], tag: str) -> dict[int, list[str]]:
    """Deterministic ids of the tasks each producing step opens (stable across crash replays)."""
    produced: dict[int, list[str]] = {}
    for i, step in enumerate(steps):
        if step.get("op") == "open_task":
            produced[i] = [f"T-rec-{tag}-{i}"]
        elif step.get("op") == "split_task":
            produced[i] = [f"T-rec-{tag}-{i}-{k + 1}" for k in range(len(step.get("parts") or []))]
    return produced


def program_digest(commands: list[tuple[str, str, dict[str, Any]]]) -> str:
    """Deterministic SHA-256 fingerprint of a compiled command batch."""
    canonical = json.dumps(commands, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compile_program(snapshot: Mapping[str, Any], steps: list[Mapping[str, Any]], *, tag: str,
                    incident_id: str, subject_task: str | None = None) -> tuple[list[tuple[str, str, dict[str, Any]]], list[str], list[str]]:
    """Normalized steps -> (ledger commands, opened task ids, action labels).

    Re-validates the complete program sequentially against the live ``snapshot`` before
    emitting commands so state drift between diagnosis/review and execution fails cleanly
    without partial mutation. Command ids are derived from the review tag and step index
    (and pinned assignment ids for REASSIGN), so crash replay is identical.
    """
    validated = validate(snapshot, list(steps), subject_task=subject_task, preserve_pinned_assignments=True)
    produced = produced_tasks(validated, tag)
    research = snapshot.get("research") or {}
    assignments = research.get("assignments") or {}
    tasks = research.get("tasks") or {}

    def resolve(r: str) -> list[str]:
        m = re.fullmatch(r"#(\d+)", r)
        return produced[int(m.group(1)) - 1] if m else [r]

    commands: list[tuple[str, str, dict[str, Any]]] = []
    labels: list[str] = []
    why = lambda s: f"incident {incident_id}: {s.get('reason')}"[:400]  # noqa: E731
    for i, step in enumerate(validated):
        t = f"{tag}-{i}"
        op = step["op"]
        if op == "open_task":
            tid = produced[i][0]
            commands.append((f"recover-open-{t}", "research.open", {
                "task_id": tid, "title": step["title"], "objective": step["objective"],
                "required_capabilities": list(step.get("required_capabilities") or []),
                "dependencies": [d for a in step.get("after") or [] for d in resolve(a)],
                "require_independent_review": True}))
            labels.append(f"open_task:{tid}")
        elif op == "retire_task":
            for k, tid in enumerate(resolve(step["task_id"])):
                cid = f"recover-retire-{t}" if k == 0 else f"recover-retire-{t}-{k}"
                commands.append((cid, "research.retire_task", {"task_id": tid, "reason": why(step)}))
            labels.append(f"retire_task:{step['task_id']}")
        elif op == "split_task":
            original = tasks.get(step["task_id"]) or {}
            for k, (part, tid) in enumerate(zip(step["parts"], produced[i]), start=1):
                commands.append((f"recover-split-{t}-{k}", "research.open", {
                    "task_id": tid, "title": f"{original.get('title') or step['task_id']} (part {k})"[:200],
                    "objective": f"{part}\n(Part {k} of {len(step['parts'])} of task {step['task_id']}: "
                                 f"{str(original.get('objective') or '')[:500]})",
                    "required_capabilities": list(original.get("required_capabilities") or []),
                    "require_independent_review": True}))
                # The original resumes once its parts are done (it integrates them).
                commands.append((f"recover-split-dep-{t}-{k}", "research.add_dependency",
                                 {"task_id": step["task_id"], "dependency_id": tid}))
            labels.append(f"split_task:{step['task_id']}->{','.join(produced[i])}")
        elif op == "depend":
            for task_id in resolve(step["task"]):
                for k, dep in enumerate(d for o in step["on"] for d in resolve(o)):
                    commands.append((f"recover-dep-{t}-{task_id}-{k}", "research.add_dependency",
                                     {"task_id": task_id, "dependency_id": dep}))
            labels.append(f"depend:{step['task']}<-{','.join(step['on'])}")
        elif op == "reassign":
            pinned = step.get("assignment_ids")
            if isinstance(pinned, list):
                active = [aid for aid in pinned
                          if isinstance(assignments.get(aid), Mapping)
                          and assignments[aid].get("task_id") == step["task_id"]
                          and assignments[aid].get("status") == "active"]
            else:
                active = [aid for aid, a in sorted(assignments.items())
                          if isinstance(a, Mapping) and a.get("task_id") == step["task_id"] and a.get("status") == "active"]
            for k, aid in enumerate(active):
                commands.append((f"recover-reassign-{t}-{k}", "research.cancel_assignment",
                                 {"assignment_id": aid, "reason": why(step)}))
            labels.append(f"reassign:{step['task_id']}" + ("" if active else ":already_free"))
        elif op == "ask":
            for k, task_id in enumerate(resolve(step["task"])):
                commands.append((f"recover-ask-{t}-{k}", "research.request_help", {
                    "help_id": f"help-rec-{t}-{k}", "task_id": task_id,
                    "capabilities": list(step.get("capabilities") or []), "question": step["question"]}))
            labels.append(f"ask:{step['task']}")
        elif op == "pause_agent":
            commands.append((f"recover-hold-{t}", "sessions.hold",
                             {"agent_id": step["agent_id"], "seconds": int(step["seconds"]), "reason": why(step)}))
            labels.append(f"pause_agent:{step['agent_id']}")
        elif op == "revise_strategy":
            # Recorded in the incident's accepted program; strategy reassessment reads it as a reason.
            labels.append("revise_strategy")
    opened = [tid for i in sorted(produced) for tid in produced[i]]
    return commands, opened, labels


__all__ = ["MAX_STEPS", "OPS", "VERBS", "USAGE", "ProgramError", "compile_program", "describe", "parse_step",
           "produced_tasks", "program_digest", "usage", "validate"]
