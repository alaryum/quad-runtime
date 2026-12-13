"""Organization intelligence helpers: multi-agent local execution, multi-surface improvement, reformulation, INSPECT (WS-9)."""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping, Sequence

from . import agents as _agents

_INSPECT_RE = re.compile(
    r"^\s*INSPECT\s*:\s*(?P<agent>[A-Za-z0-9_.-]{1,80})(?:\s+\[turns\s+(?P<turns>\d+)\])?\s*::\s*(?P<why>.+?)\s*$",
    re.IGNORECASE,
)

IMPROVEMENT_SURFACES = frozenset({
    "PROMPT_AMENDMENT",
    "POLICY_KNOB",
    "PROTOCOL_PROCEDURE",
    "ORG_STRUCTURE",
    "SOURCE_CODE",
})


def select_local_executor(
    snapshot: Mapping[str, Any],
    rank_fn: Callable[..., list[dict[str, Any]]],
    *,
    now: datetime,
) -> dict[str, Any] | None:
    """Select the best verified `local_exec` agent across ALL suitable local providers (Codex, Claude, Neon)."""
    ranked = rank_fn(snapshot, "executor", now=now, required_capabilities=["local_exec"])
    for cand in ranked:
        if str(cand.get("transport") or "") != "local":
            continue
        prov = _agents.provider_of(cand)
        if prov == "codex":
            isolation = "codex-sandbox workspace-write"
            exec_opts = {**(cand.get("cli_options") or {}), "sandbox": "workspace-write"}
        elif prov == "claude":
            isolation = "claude-allowed-tools workspace"
            exec_opts = dict(cand.get("cli_options") or {})
        elif prov == "neon":
            isolation = "agy-sandbox workspace"
            exec_opts = {**(cand.get("cli_options") or {}), "sandbox": True, "mode": "accept-edits"}
        else:
            continue
        return {
            "agent_id": str(cand["id"]),
            "provider": prov,
            "isolation": isolation,
            "cli_options": exec_opts,
            "selection": cand.get("selection"),
        }
    return None


def validate_inspect_op(raw_line: str, *, in_incident: bool) -> dict[str, Any]:
    """Validate `INSPECT: <agent> [turns N<=4] :: why` (allowed only inside active incidents)."""
    if not in_incident:
        raise PermissionError("INSPECT is only permitted inside an active incident")
    m = _INSPECT_RE.match(str(raw_line or ""))
    if not m:
        raise ValueError("INSPECT must follow 'INSPECT: <agent> [turns N<=4] :: <why>'")
    turns = int(m.group("turns")) if m.group("turns") else 2
    if not (1 <= turns <= 4):
        raise ValueError("INSPECT turns must be between 1 and 4")
    return {"op": "INSPECT", "agent_id": m.group("agent"), "turns": turns, "why": m.group("why").strip()[:400]}


def detect_weakness_candidates(snapshot: Mapping[str, Any], *, now: datetime) -> list[dict[str, Any]]:
    """Deterministically extract systemic weakness candidates from incidents, metrics, and audits."""
    candidates: list[dict[str, Any]] = []
    cutoff = now - timedelta(days=7)

    # 1. Recurring incidents (>=2 of same issue_kind in 7 days or escalated)
    incidents = ((snapshot.get("control") or {}).get("incidents") or {})
    by_kind: dict[str, list[str]] = {}
    for iid, inc in sorted(incidents.items()):
        if not isinstance(inc, Mapping):
            continue
        kind = str(inc.get("issue_kind") or "unknown")
        opened = str(inc.get("opened_at") or inc.get("created_at") or "")
        recent = True
        if opened:
            try:
                dt = datetime.fromisoformat(opened.replace("Z", "+00:00"))
                recent = dt >= cutoff
            except ValueError:
                pass
        if recent or inc.get("status") == "escalated":
            by_kind.setdefault(kind, []).append(str(iid))
    for kind, ids in sorted(by_kind.items()):
        if len(ids) >= 2:
            candidates.append({
                "kind": f"recurring_incident:{kind}",
                "count": len(ids),
                "evidence_refs": [f"incident:{x}" for x in ids[:10]],
                "category": "incident",
            })

    # 2. Upheld audit interventions >=2 per issue_kind
    audits = ((snapshot.get("supervision") or {}).get("audits") or {})
    aud_by_kind: dict[str, list[str]] = {}
    for aid, aud in sorted(audits.items()):
        if isinstance(aud, Mapping) and aud.get("status") in {"intervened", "upheld"}:
            ak = str(aud.get("issue_kind") or "audit")
            aud_by_kind.setdefault(ak, []).append(str(aid))
    for ak, ids in sorted(aud_by_kind.items()):
        if len(ids) >= 2:
            candidates.append({
                "kind": f"upheld_audit:{ak}",
                "count": len(ids),
                "evidence_refs": [f"audit:{x}" for x in ids[:10]],
                "category": "audit",
            })

    # 3. High contract/repair failure rate in dispatches
    disps = ((snapshot.get("dispatch") or {}).get("dispatches") or {})
    by_dkind: dict[str, list[str]] = {}
    for did, rec in sorted(disps.items()):
        if isinstance(rec, Mapping) and rec.get("status") in {"rejected", "timed_out"}:
            dk = str(rec.get("dispatch_kind") or "task")
            by_dkind.setdefault(dk, []).append(str(did))
    for dk, ids in sorted(by_dkind.items()):
        if len(ids) >= 3:
            candidates.append({
                "kind": f"dispatch_failure:{dk}",
                "count": len(ids),
                "evidence_refs": [f"dispatch:{x}" for x in ids[:10]],
                "category": "dispatch_contract",
                "dispatch_kind": dk,
            })
    return candidates


def map_weakness_to_surface(candidate: Mapping[str, Any]) -> dict[str, str]:
    """Map a weakness candidate across ALL supported improvement surfaces (ADR-16)."""
    kind = str(candidate.get("kind") or "")
    cat = str(candidate.get("category") or "")
    if cat == "dispatch_contract" or "instruction_drift" in kind or "unsupported_completion" in kind:
        return {"surface": "PROMPT_AMENDMENT", "target": f"kind:{candidate.get('dispatch_kind', 'task')}"}
    if "stale_progress" in kind or "timeout" in kind or "attempt" in kind:
        return {"surface": "POLICY_KNOB", "target": "dispatch_deadline_s"}
    if "circular_wait" in kind or "stagnation" in kind or "repeated_work" in kind:
        return {"surface": "ORG_STRUCTURE", "target": "team_routing"}
    if "carrier" in kind or "transport" in kind or "memory" in kind or "drive" in kind:
        return {"surface": "PROTOCOL_PROCEDURE", "target": "communication_protocol"}
    if "code_defect" in kind or "crash" in kind or "parser_bug" in kind:
        return {"surface": "SOURCE_CODE", "target": "quad_brain"}
    return {"surface": "needs_human", "target": kind}


def evaluate_improvement_canary(
    before: Mapping[str, float],
    after: Mapping[str, float],
    *,
    metric: str,
    direction: str,  # "up" | "down"
    min_delta: float = 0.02,
) -> dict[str, Any]:
    """Evaluate canary metrics deterministically -> keep | rollback | inconclusive."""
    if metric not in before or metric not in after:
        return {"decision": "inconclusive", "reason": f"metric {metric!r} missing"}
    b, a = float(before[metric]), float(after[metric])
    delta = a - b
    improved = (delta >= min_delta) if direction == "up" else (delta <= -min_delta)
    regressed = (delta <= -min_delta) if direction == "up" else (delta >= min_delta)
    if improved:
        return {"decision": "keep", "before": b, "after": a, "delta": round(delta, 4)}
    if regressed:
        return {"decision": "rollback", "before": b, "after": a, "delta": round(delta, 4)}
    return {"decision": "inconclusive", "before": b, "after": a, "delta": round(delta, 4)}


def plan_reformulation(partials: Sequence[Mapping[str, Any]], *, already_reformulated: bool = False) -> dict[str, Any]:
    """Detect two identical consecutive partials (`no_progress`); reformulate ONCE, then escalate to reassessment."""
    if len(partials) < 2:
        return {"action": "continue"}
    last_two = [str(p.get("summary") or "").strip().lower() for p in partials[-2:]]
    if last_two[0] and last_two[0] == last_two[1]:
        if not already_reformulated:
            return {
                "action": "reformulate",
                "instruction": "Name the smallest next measurable step and do only that.",
            }
        return {"action": "reassess", "reason": "no_progress_after_reformulation"}
    return {"action": "continue"}
