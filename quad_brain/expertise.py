"""Durable Agent Expertise Dossier domain for genuine cross-problem specialization.

Fixed-weight models cannot update weights, so QUAD builds specialization by
persisting each agent's *independently verified* playbooks, failure modes,
calibration lessons, and cross-project transfers—then automatically injecting
that compact dossier into future briefings and 48-hour Quadron rotations.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


_LESSON_KINDS = frozenset({"proven_method", "verified_pitfall", "calibration_note", "domain_heuristic"})


def initial_state() -> dict[str, Any]:
    return {"project": None, "dossiers": {}, "transfers": []}


def _text(value: Any, name: str, *, limit: int = 1200) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    cleaned = value.strip()
    if len(cleaned) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")
    return cleaned


def _string_list(value: Any, name: str, *, limit: int = 12) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"{name} must be a list of at most {limit} strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings")
        val = item.strip()
        if val not in out:
            out.append(val)
    return out


def decide(view: Mapping[str, Any], command: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Turn ``expertise.*`` commands into deterministic facts."""
    kind = command.get("kind")
    project = _text(command.get("project"), "command.project", limit=160)
    actor = _text(command.get("actor"), "command.actor", limit=160)
    body = command.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("command.body must be an object")
    state = view.get("expertise", {}) if isinstance(view, Mapping) else {}
    if isinstance(state, Mapping) and state.get("project") not in (None, project):
        raise PermissionError("expertise state belongs to another project")

    if kind == "expertise.record_lesson":
        agent_id = _text(body.get("agent_id"), "agent_id", limit=160)
        lesson_id = _text(body.get("lesson_id"), "lesson_id", limit=160)
        lesson_kind = _text(body.get("lesson_kind"), "lesson_kind", limit=60)
        if lesson_kind not in _LESSON_KINDS:
            raise ValueError(f"lesson_kind must be one of {sorted(_LESSON_KINDS)}")
        title = _text(body.get("title"), "title", limit=240)
        guidance = _text(body.get("guidance"), "guidance", limit=1200)
        conditions = _text(body.get("conditions", "general"), "conditions", limit=600)
        evidence_refs = body.get("evidence_refs", [])
        if not isinstance(evidence_refs, list) or not evidence_refs or any(
            not item or (isinstance(item, str) and not item.strip()) for item in evidence_refs
        ):
            raise ValueError("expertise lessons must cite at least one non-empty verified evidence reference")
        # Enforce independent verification for proven_method lessons (no self-certifying).
        verified_by = _text(body.get("verified_by", actor), "verified_by", limit=160)
        if lesson_kind == "proven_method" and (verified_by == agent_id or actor == agent_id):
            raise PermissionError("proven_method lessons require an independent verifier, not the agent itself")
        task_family = _text(body.get("task_family", "general"), "task_family", limit=120)
        keywords = _string_list(body.get("keywords"), "keywords", limit=16)
        existing_lessons = (state.get("dossiers", {}).get(agent_id, {}) or {}).get("lessons", {})
        if lesson_id in existing_lessons:
            return []
        return [{
            "kind": "expertise.lesson_recorded",
            "body": {
                "project": project,
                "agent_id": agent_id,
                "lesson": {
                    "lesson_id": lesson_id,
                    "lesson_kind": lesson_kind,
                    "task_family": task_family,
                    "title": title,
                    "guidance": guidance,
                    "conditions": conditions,
                    "keywords": keywords,
                    "evidence_refs": deepcopy(evidence_refs),
                    "verified_by": verified_by,
                    "source_project": str(body.get("source_project", project)),
                    "recorded_at": command.get("at"),
                    "applications": 0,
                    "successful_transfers": 0,
                },
            },
        }]

    if kind == "expertise.record_transfer":
        agent_id = _text(body.get("agent_id"), "agent_id", limit=160)
        lesson_id = _text(body.get("lesson_id"), "lesson_id", limit=160)
        target_task_id = _text(body.get("target_task_id"), "target_task_id", limit=160)
        outcome = _text(body.get("outcome"), "outcome", limit=60)
        if outcome not in {"improved", "replicated", "ineffective", "counterexample"}:
            raise ValueError("transfer outcome must be improved, replicated, ineffective, or counterexample")
        dossier = (state.get("dossiers", {}) or {}).get(agent_id)
        if not dossier or lesson_id not in (dossier.get("lessons") or {}):
            raise KeyError(f"unknown lesson {lesson_id} for agent {agent_id}")
        return [{
            "kind": "expertise.transfer_recorded",
            "body": {
                "project": project,
                "transfer_id": _text(body.get("transfer_id", command.get("id", lesson_id)), "transfer_id", limit=160),
                "agent_id": agent_id,
                "lesson_id": lesson_id,
                "target_task_id": target_task_id,
                "outcome": outcome,
                "note": _text(body.get("note", outcome), "note", limit=800),
                "verified_by": _text(body.get("verified_by", actor), "verified_by", limit=160),
                "recorded_at": command.get("at"),
            },
        }]

    raise ValueError(f"unsupported expertise command: {kind!r}")


def reduce(state: Mapping[str, Any] | None, event: Mapping[str, Any]) -> dict[str, Any]:
    next_state = deepcopy(dict(state or initial_state()))
    for key, val in initial_state().items():
        next_state.setdefault(key, deepcopy(val))
    kind = event.get("kind")
    if not isinstance(kind, str) or not kind.startswith("expertise."):
        return next_state
    project = event.get("project")
    if project:
        if next_state["project"] not in (None, project):
            raise PermissionError("expertise event crosses project boundary")
        next_state["project"] = project
    body = event.get("body") or {}
    if kind == "expertise.lesson_recorded":
        agent_id = body["agent_id"]
        lesson = deepcopy(body["lesson"])
        lesson["seq"] = event.get("seq", 0)
        dossier = next_state["dossiers"].setdefault(agent_id, {
            "agent_id": agent_id,
            "lessons": {},
            "proven_count": 0,
            "pitfall_count": 0,
            "transfer_success_count": 0,
        })
        if lesson["lesson_id"] not in dossier["lessons"]:
            dossier["lessons"][lesson["lesson_id"]] = lesson
            if lesson["lesson_kind"] == "proven_method":
                dossier["proven_count"] += 1
            elif lesson["lesson_kind"] == "verified_pitfall":
                dossier["pitfall_count"] += 1
    elif kind == "expertise.transfer_recorded":
        transfer = deepcopy(body)
        transfer["seq"] = event.get("seq", 0)
        next_state["transfers"].append(transfer)
        dossier = next_state["dossiers"].get(body["agent_id"])
        if dossier and body["lesson_id"] in dossier.get("lessons", {}):
            lesson = dossier["lessons"][body["lesson_id"]]
            lesson["applications"] = int(lesson.get("applications", 0)) + 1
            if body["outcome"] in {"improved", "replicated"}:
                lesson["successful_transfers"] = int(lesson.get("successful_transfers", 0)) + 1
                dossier["transfer_success_count"] = int(dossier.get("transfer_success_count", 0)) + 1
    return next_state


def render_agent_dossier(
    state: Mapping[str, Any] | None,
    agent_id: str,
    *,
    task_keywords: list[str] | None = None,
    max_chars: int = 1800,
) -> str:
    """Render an agent's verified expertise dossier as compact actionable English guidance."""
    if not isinstance(state, Mapping):
        return ""
    dossier = (state.get("dossiers") or {}).get(agent_id)
    if not isinstance(dossier, Mapping):
        return ""
    lessons = list((dossier.get("lessons") or {}).values())
    if not lessons:
        return ""
    kw_set = {w.casefold() for w in (task_keywords or []) if isinstance(w, str) and w.strip()}

    def _rank(item: Mapping[str, Any]) -> tuple[int, float, int, int, str]:
        hay = " ".join([
            str(item.get("task_family", "")),
            str(item.get("title", "")),
            str(item.get("guidance", "")),
            " ".join(item.get("keywords") or []),
        ]).casefold()
        overlap = sum(1 for kw in kw_set if kw in hay)
        apps = int(item.get("applications", 0))
        succ = int(item.get("successful_transfers", 0))
        failures = max(0, apps - succ)
        # Demote lessons that accumulated counterexamples/ineffective transfers.
        net_score = succ - 1.5 * failures
        kind_prio = {"proven_method": 3, "verified_pitfall": 3, "calibration_note": 2, "domain_heuristic": 1}.get(
            str(item.get("lesson_kind")), 0
        )
        return (-overlap, -net_score, -succ, -kind_prio, str(item.get("lesson_id", "")))

    ranked = sorted(lessons, key=_rank)
    lines = [f"## Verified Personal Expertise Dossier (`{agent_id}`)"]
    lines.append(
        f"- Verified methods: {dossier.get('proven_count', 0)} | Verified pitfalls: {dossier.get('pitfall_count', 0)} "
        f"| Confirmed transfers: {dossier.get('transfer_success_count', 0)}"
    )
    for item in ranked:
        tag = {
            "proven_method": "PROVEN METHOD",
            "verified_pitfall": "AVOID PITFALL",
            "calibration_note": "CALIBRATION",
            "domain_heuristic": "HEURISTIC",
        }.get(item["lesson_kind"], "LESSON")
        apps = int(item.get("applications", 0))
        succ = int(item.get("successful_transfers", 0))
        failures = max(0, apps - succ)
        caution = f" [CAUTION: {failures}/{apps} failed transfers]" if failures > 0 else ""
        entry = (
            f"- [{tag}] ({item['lesson_id']} | family={item.get('task_family', 'general')}): "
            f"{item['title']} — {item['guidance']} (conditions: {item.get('conditions', 'general')}){caution}"
        )
        candidate = "\n".join([*lines, entry])
        if len(candidate) > max_chars:
            break
        lines.append(entry)

    # Also surface relevant cross-agent verified_pitfall lessons (organizational learning across peers).
    peer_pitfalls: list[tuple[int, str, Mapping[str, Any]]] = []
    for other_id, other_dossier in sorted((state.get("dossiers") or {}).items()):
        if other_id == agent_id or not isinstance(other_dossier, Mapping):
            continue
        for lesson in (other_dossier.get("lessons") or {}).values():
            if not isinstance(lesson, Mapping) or lesson.get("lesson_kind") != "verified_pitfall":
                continue
            hay = f"{lesson.get('task_family', '')} {lesson.get('title', '')} {lesson.get('guidance', '')}".casefold()
            ov = sum(1 for kw in kw_set if kw in hay)
            if ov > 0 or not kw_set:
                peer_pitfalls.append((-ov, str(lesson.get("lesson_id", "")), {**lesson, "_from": other_id}))
    if peer_pitfalls:
        peer_pitfalls.sort(key=lambda x: (x[0], x[1]))
        header_added = False
        for _neg_ov, _lid, pl in peer_pitfalls[:3]:
            entry = f"- [PEER PITFALL from {pl['_from']}] ({pl['lesson_id']}): {pl['title']} — {pl['guidance']}"
            extra = (["### Shared Organizational Pitfalls", entry] if not header_added else [entry])
            candidate = "\n".join([*lines, *extra])
            if len(candidate) > max_chars:
                break
            lines.extend(extra)
            header_added = True
    return "\n".join(lines)


__all__ = ["decide", "initial_state", "reduce", "render_agent_dossier"]
