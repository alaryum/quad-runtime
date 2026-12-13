"""Live Harmony metrics: how well the organization and its models work together.

Every metric is computed from records the organization already keeps (the dispatch ledger),
so measuring adds no bookkeeping and cannot drift from what happened. Each metric reports
its value, the sample size it rests on, its target, whether it meets the target, and its
trend (recent half of the window minus the older half). The window is the retained ledger
(the most recent closed dispatches per kind); older history is folded into counts.

Targets are the owner's stated direction made checkable: simple interaction (short
contracts, usable first replies) and honest structure (little ambiguity, nothing guessed).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from statistics import median
from typing import Any

from . import adaptive, plain

# Kinds whose replies carry a decision (the ones the plain language and repair turn cover).
DECISION_KINDS = ("task", "review", "strategy", "help", "audit", "synthesis", "incident_recovery",
                  "incident_recovery_review")
TERMINAL_REPLY = frozenset({"replied", "rejected", "late"})
# Outcomes where a dispatch was handed off to the transport/model (timeouts count against first-pass usability).
TERMINAL_HANDED_OFF = frozenset({"replied", "rejected", "late", "timed_out", "uncertain"})

TARGETS: dict[str, tuple[str, float]] = {
    # name: (direction, threshold)  "max" = value must stay at or below, "min" = at or above
    "contract_chars_max": ("max", 420),
    "first_pass_rate": ("min", 0.90),
    "repair_rate": ("max", 0.10),
    "repair_success_rate": ("min", 0.80),
    "ambiguity_rate": ("max", 0.05),
    "inferred_field_rate": ("max", 0.25),
    "unresolved_citation_rate": ("max", 0.05),
    # Progress watchdog (step 3)
    "stall_ratio": ("max", 1.0),
    "watchdog_detect_lag_s": ("max", 600),
    "watchdog_false_alarm_rate": ("max", 0.3),
    # Composable recovery (step 4) & reflexes/priority (step 5)
    "recovery_success_rate": ("min", 0.60),
    "program_failed": ("max", 0),
    "mttr_s": ("max", 7200),
    "preemptions": ("max", 0),
    # Common ground (step 6)
    "stale_context_rate": ("max", 0.05),
    # Reliable transports (step 7)
    "timeout_rate": ("max", 0.10),
    "session_resume_rate": ("min", 0.80),
}

# Minimum observations required before declaring target attainment (ok=True/False) on rate metrics.
# Structural/point metrics (contract_chars_max, stall_ratio, watchdog_detect_lag_s, program_failed)
# report immediately at n>=1; rate metrics require >=5 observations to avoid noise verdicts.
MIN_SAMPLES: dict[str, int] = {
    "first_pass_rate": 5,
    "repair_rate": 5,
    "repair_success_rate": 5,
    "ambiguity_rate": 5,
    "inferred_field_rate": 5,
    "unresolved_citation_rate": 5,
    "watchdog_false_alarm_rate": 5,
    "recovery_success_rate": 5,
    "stale_context_rate": 5,
    "timeout_rate": 5,
    "session_resume_rate": 5,
}
WATCHDOG_KINDS = frozenset({"stagnation", "repeated_unsuccessful_work", "capability_unavailable"})

# Plain-language issues as the parser words them (see plain._task/_review/...).
AMBIGUITY_MARKERS = ("contradictory", "end with one", "say which option", "name the bottleneck",
                     "give the strategy", "state the combined idea", "propose one bounded recovery",
                     "add one line:", "the answer is empty")


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 4) if n else None


def _metric(name: str, value: float | None, n: int, trend: float | None = None, **extra: Any) -> dict[str, Any]:
    direction, threshold = TARGETS[name]
    min_n = MIN_SAMPLES.get(name, 1)
    sufficient = value is not None and n >= min_n
    if value is None or not sufficient:
        ok = None
    else:
        ok = value <= threshold if direction == "max" else value >= threshold
    out = {"value": value, "n": n, "target": f"{'<=' if direction == 'max' else '>='} {threshold}", "ok": ok}
    if min_n > 1:
        out["min_n"] = min_n
        out["sufficient_samples"] = sufficient
    if trend is not None:
        out["trend"] = trend
    out.update(extra)
    return out


def _closed(records: Sequence[Mapping[str, Any]], *, outcomes: frozenset[str] = TERMINAL_REPLY) -> list[Mapping[str, Any]]:
    return sorted((r for r in records if r.get("status") in outcomes), key=lambda r: str(r.get("closed_at") or ""))


def _trend(rows: list[Mapping[str, Any]], hit: Callable[[Mapping[str, Any]], bool]) -> float | None:
    """Recent half minus older half of the rate (positive = rising). Needs 8+ samples."""
    if len(rows) < 8:
        return None
    half = len(rows) // 2
    old, new = rows[:half], rows[half:]
    return round(sum(map(hit, new)) / len(new) - sum(map(hit, old)) / len(old), 4)


def _is_ambiguous(record: Mapping[str, Any]) -> bool:
    err = str(record.get("error") or "").lower()
    return record.get("status") == "rejected" and any(m in err for m in AMBIGUITY_MARKERS)


def interaction(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Instruction burden, first-pass usability, repair, ambiguity and honesty of structure."""
    dispatches = [r for r in (((snapshot.get("dispatch") or {}).get("dispatches")) or {}).values() if isinstance(r, Mapping)]
    decision = [r for r in dispatches if r.get("dispatch_kind") in DECISION_KINDS]
    # Handed-off originals include timeouts/uncertain deliveries so transport loss is never hidden
    # behind a 1.0 first_pass_rate; reply-content rates (ambiguity) use received replies.
    originals = _closed([r for r in decision if not (r.get("context") or {}).get("repair_of")],
                        outcomes=TERMINAL_HANDED_OFF)
    received_originals = [r for r in originals if r.get("status") in TERMINAL_REPLY]
    repairs = _closed([r for r in decision if (r.get("context") or {}).get("repair_of")],
                      outcomes=TERMINAL_HANDED_OFF)
    replied = [r for r in originals + repairs if r.get("status") == "replied"]

    contract_chars = {k: len(plain.contract(k)) for k in sorted(plain.CONTRACTS)}
    prompts: dict[str, list[int]] = {}
    for r in dispatches:
        if isinstance(r.get("prompt_chars"), int):
            prompts.setdefault(str(r.get("dispatch_kind")), []).append(int(r["prompt_chars"]))
    prompt_chars = {k: {"median": int(median(v)), "max": max(v), "n": len(v)} for k, v in sorted(prompts.items())}

    first = lambda r: r.get("status") == "replied"  # noqa: E731
    repaired_ids = {str((r.get("context") or {}).get("repair_of")) for r in repairs}
    per_kind: dict[str, dict[str, Any]] = {}
    for kind in DECISION_KINDS:
        rows = [r for r in originals if r.get("dispatch_kind") == kind]
        if rows:
            per_kind[kind] = {"first_pass_rate": _rate(sum(map(first, rows)), len(rows)), "n": len(rows),
                              "repairs": sum(1 for r in rows if str(r.get("dispatch_id")) in repaired_ids)}
    ambiguity_types: dict[str, int] = {}
    for r in received_originals + [x for x in repairs if x.get("status") in TERMINAL_REPLY]:
        if _is_ambiguous(r):
            key = next(m for m in AMBIGUITY_MARKERS if m in str(r.get("error") or "").lower())
            ambiguity_types[key] = ambiguity_types.get(key, 0) + 1
    inferred = lambda r: "inferred:" in str(r.get("note") or "")  # noqa: E731
    unresolved = lambda r: "unresolved citation" in str(r.get("note") or "")  # noqa: E731
    biggest = max(contract_chars.values()) if contract_chars else 0
    return {
        "instruction_burden": {
            "contract_chars": contract_chars,
            "contract_chars_max": _metric("contract_chars_max", biggest, len(contract_chars)),
            "prompt_chars": prompt_chars,
        },
        "first_pass_rate": _metric("first_pass_rate", _rate(sum(map(first, originals)), len(originals)), len(originals),
                                   _trend(originals, first), by_kind=per_kind),
        "repair_rate": _metric("repair_rate", _rate(len(repairs), len(originals)), len(originals)),
        "repair_success_rate": _metric("repair_success_rate", _rate(sum(map(first, repairs)), len(repairs)), len(repairs)),
        "ambiguity_rate": _metric("ambiguity_rate", _rate(sum(map(_is_ambiguous, received_originals)), len(received_originals)),
                                  len(received_originals), _trend(received_originals, _is_ambiguous), by_issue=ambiguity_types),
        "inferred_field_rate": _metric("inferred_field_rate", _rate(sum(map(inferred, replied)), len(replied)), len(replied)),
        "unresolved_citation_rate": _metric("unresolved_citation_rate", _rate(sum(map(unresolved, replied)), len(replied)),
                                            len(replied)),
        "window": "retained dispatch ledger (older history is folded into counts)",
    }


def progress(snapshot: Mapping[str, Any], *, now: datetime) -> dict[str, Any]:
    """The watchdog's view: time since verified progress against the learned window, and how
    well the watchdog itself performs (detection lag beyond the window, false alarms)."""
    events = adaptive.progress_events(snapshot)
    window = adaptive.progress_window(snapshot)
    age = adaptive.running_elapsed(snapshot, events[-1][0], now) if events else None
    ratio = round(age / float(window["value"]), 4) if age is not None and window["value"] else None
    incidents = [i for i in (((snapshot.get("control") or {}).get("incidents")) or {}).values()
                 if isinstance(i, Mapping) and i.get("issue_kind") in WATCHDOG_KINDS]
    lags = [float(i["measurements"]["elapsed_s"]) - float(i["measurements"]["window_s"]) for i in incidents
            if isinstance(i.get("measurements"), Mapping) and {"elapsed_s", "window_s"} <= set(i["measurements"])]
    resolved = [i for i in incidents if i.get("status") == "resolved"]
    # A false alarm cleared by itself: resolved without any recovery having been executed.
    false_alarms = [i for i in resolved
                    if not any(isinstance(h, Mapping) and h.get("status") == "recovering" for h in i.get("history") or [])]
    by_kind: dict[str, int] = {}
    for i in incidents:
        by_kind[str(i["issue_kind"])] = by_kind.get(str(i["issue_kind"]), 0) + 1
    return {
        "last_progress": {"at": events[-1][0], "what": events[-1][1]} if events else None,
        "window": {k: window.get(k) for k in ("value", "source", "n", "basis")},
        "stall_ratio": _metric("stall_ratio", ratio, len(events), age_s=None if age is None else round(age)),
        "watchdog_detect_lag_s": _metric("watchdog_detect_lag_s", round(median(lags), 1) if lags else None, len(lags)),
        "watchdog_false_alarm_rate": _metric("watchdog_false_alarm_rate", _rate(len(false_alarms), len(resolved)),
                                             len(resolved)),
        "incidents_by_kind": by_kind,
    }


def _parse_action_doc(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            doc = json.loads(raw)
            return doc if isinstance(doc, dict) else {}
        except ValueError:
            return {}
    return {}


def recovery(snapshot: Mapping[str, Any], *, now: datetime | None = None,
             breaker_metrics: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Composable recovery and autonomic-reflex metrics derived from the ledger."""
    del now
    incidents = [i for i in (((snapshot.get("control") or {}).get("incidents")) or {}).values()
                 if isinstance(i, Mapping)]
    reached_recovering: list[Mapping[str, Any]] = []
    step_counts: list[int] = []
    compositions: set[str] = set()
    program_failed = 0
    mttr_samples: list[float] = []
    reflex_escalations = 0
    reviewed_reassign_incidents: set[str] = set()
    for inc in incidents:
        inc_id = str(inc.get("id") or "")
        history = [h for h in (inc.get("history") or []) if isinstance(h, Mapping)]
        if any(h.get("status") == "recovering" for h in history):
            reached_recovering.append(inc)
        if inc.get("status") == "resolved" and inc.get("created_at"):
            resolved_at = next((h.get("at") for h in reversed(history) if h.get("status") == "resolved" and h.get("at")), None)
            if resolved_at:
                dt_end = adaptive._utc(resolved_at)  # noqa: SLF001 - same package helper
                if dt_end is not None:
                    mttr_samples.append(adaptive.running_elapsed(snapshot, str(inc["created_at"]), dt_end))
        for h in history:
            doc = _parse_action_doc(h.get("action"))
            if h.get("status") == "recovering" and isinstance(doc.get("steps"), list) and doc["steps"]:
                ops = [str(op) for op in doc["steps"] if str(op)]
                if ops:
                    step_counts.append(len(ops))
                    compositions.add("+".join(ops))
                    if "reassign" in ops and inc_id:
                        reviewed_reassign_incidents.add(inc_id)
            elif doc.get("execution_state") == "failed":
                program_failed += 1
            if h.get("status") == "escalated" and doc.get("reflex") is True:
                reflex_escalations += 1
    recovered = [i for i in reached_recovering if i.get("status") == "resolved"]

    # Reflex recoveries without a model: expired leases reclaimed, expired holds released,
    # unconditional deadline escalations, and half-open circuit breaker recoveries.
    assignments = ((snapshot.get("research") or {}).get("assignments") or {})
    expired_leases = sum(1 for a in assignments.values() if isinstance(a, Mapping) and a.get("status") == "expired")
    reflex_holds = int(((snapshot.get("sessions") or {}).get("reflex_hold_releases")) or 0)
    breaker_recov = int((breaker_metrics or {}).get("recoveries") or 0)
    reflex_count = expired_leases + reflex_holds + reflex_escalations + breaker_recov

    # Preemption invariant (P4): recovery must never cancel a live assignment without a reviewed REASSIGN.
    preemptions = 0
    for a in assignments.values():
        if not isinstance(a, Mapping) or a.get("status") != "cancelled":
            continue
        reason = str(a.get("cancelled_reason") or "")
        if reason.startswith("incident "):
            inc_ref = reason.split(":", 1)[0].removeprefix("incident ").strip()
            if inc_ref not in reviewed_reassign_incidents:
                preemptions += 1
        elif "preempt" in reason.lower():
            preemptions += 1

    return {
        "recovery_success_rate": _metric("recovery_success_rate", _rate(len(recovered), len(reached_recovering)),
                                         len(reached_recovering)),
        "steps_per_program": {"value": round(float(median(step_counts)), 2) if step_counts else None, "n": len(step_counts)},
        "compositions": {"count": len(compositions), "sequences": sorted(compositions)},
        "program_failed": _metric("program_failed", float(program_failed), len(reached_recovering) + program_failed),
        "mttr_s": _metric("mttr_s", round(float(median(mttr_samples)), 1) if mttr_samples else None, len(mttr_samples)),
        "reflex_count": {
            "value": reflex_count,
            "breakdown": {"expired_leases": expired_leases, "expired_holds": reflex_holds,
                          "deadline_escalations": reflex_escalations, "breaker_recoveries": breaker_recov},
        },
        "preemptions": _metric("preemptions", float(preemptions), max(1, len(assignments))),
    }


def common_ground(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Three-level Common Ground metrics: delta size, stale-context rejections, comprehension lag."""
    dstate = snapshot.get("dispatch") or {}
    dispatches = [r for r in (dstate.get("dispatches") or {}).values() if isinstance(r, Mapping)]
    decision = [r for r in dispatches if r.get("dispatch_kind") in DECISION_KINDS]
    received = _closed(decision, outcomes=TERMINAL_REPLY)
    stale_rejects = [
        r for r in received
        if r.get("status") == "late" and str(r.get("error") or "").startswith("stale_context")
    ]
    stale_pre_send = sum(
        1 for r in decision
        if r.get("status") == "not_handed_off" and str(r.get("error") or "").startswith("stale_context")
    )
    delta_sizes = [
        int((r.get("parameters") or {})["delta_chars"])
        for r in dispatches
        if isinstance((r.get("parameters") or {}).get("delta_chars"), int)
        and int((r.get("parameters") or {})["delta_chars"]) > 0
    ]
    total_measured = sum(
        1 for r in dispatches
        if isinstance((r.get("parameters") or {}).get("delta_chars"), int)
    )
    cg_all = dstate.get("common_ground") or {}
    all_lags: list[float] = []
    by_agent: dict[str, dict[str, Any]] = {}
    if isinstance(cg_all, Mapping):
        for aid, row in sorted(cg_all.items()):
            if not isinstance(row, Mapping):
                continue
            lags = [float(x) for x in (row.get("comprehension_lags_s") or []) if isinstance(x, (int, float))]
            all_lags.extend(lags)
            by_agent[str(aid)] = {
                "accepted_dispatch_id": (row.get("accepted") or {}).get("dispatch_id") if isinstance(row.get("accepted"), Mapping) else None,
                "incorporated_dispatch_id": (row.get("incorporated") or {}).get("dispatch_id") if isinstance(row.get("incorporated"), Mapping) else None,
                "comprehended_count": len(row.get("comprehended") or {}),
                "pending_critical_count": len(row.get("pending_critical") or {}),
                "lag_median_s": round(float(median(lags)), 1) if lags else None,
                "lag_n": len(lags),
            }
    return {
        "delta_chars_median": {
            "value": round(float(median(delta_sizes)), 1) if delta_sizes else None,
            "max": max(delta_sizes) if delta_sizes else None,
            "n": len(delta_sizes),
            "total_measured": total_measured,
        },
        "stale_context_rate": _metric(
            "stale_context_rate", _rate(len(stale_rejects), len(received)), len(received),
            stale_rejections=len(stale_rejects), stale_pre_send=stale_pre_send,
        ),
        "comprehension_lag_s": {
            "value": round(float(median(all_lags)), 1) if all_lags else None,
            "n": len(all_lags),
            "by_agent": by_agent,
        },
    }


def transport(snapshot: Mapping[str, Any], *, breaker_metrics: Mapping[str, Any] | None = None,
              session_metrics: Mapping[str, Any] | None = None,
              carrier_latency: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Transport reliability metrics: circuit breaker trips/recoveries, timeouts, session-resume rate."""
    dstate = snapshot.get("dispatch") or {}
    dispatches = [r for r in (dstate.get("dispatches") or {}).values() if isinstance(r, Mapping)]
    handed = _closed(dispatches, outcomes=TERMINAL_HANDED_OFF)
    timed_out = sum(1 for r in handed if r.get("status") == "timed_out")
    bm = breaker_metrics or {}
    sm = session_metrics or {}
    resume_attempts = int(sm.get("resume_attempts") or 0)
    resume_hits = int(sm.get("resume_hits") or 0)
    out: dict[str, Any] = {
        "breaker_trips": int(bm.get("trips") or 0),
        "breaker_recoveries": int(bm.get("recoveries") or 0),
        "breaker_open": int(bm.get("open_count") or 0),
        "breaker_half_open": int(bm.get("half_open_count") or 0),
        "breaker_half_open_probes": int(bm.get("half_open_probes") or 0),
        "timeout_rate": _metric("timeout_rate", _rate(timed_out, len(handed)), len(handed), timed_out=timed_out),
        "session_resume_rate": _metric(
            "session_resume_rate", _rate(resume_hits, resume_attempts), resume_attempts,
            hits=resume_hits, stored_sessions=int(sm.get("stored_sessions") or 0),
        ),
    }
    if carrier_latency is not None:
        out["carrier_latency"] = dict(carrier_latency)
    return out


def live(snapshot: Mapping[str, Any], *, now: datetime | None = None,
         breaker_metrics: Mapping[str, Any] | None = None,
         session_metrics: Mapping[str, Any] | None = None,
         carrier_latency: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """All live Harmony metrics, grouped by concern. Later concerns register here."""
    now_dt = now or datetime.now(timezone.utc)
    groups: dict[str, Any] = {
        "interaction": interaction(snapshot),
        "progress": progress(snapshot, now=now_dt),
        "recovery": recovery(snapshot, now=now_dt, breaker_metrics=breaker_metrics),
        "common_ground": common_ground(snapshot),
        "transport": transport(snapshot, breaker_metrics=breaker_metrics, session_metrics=session_metrics,
                               carrier_latency=carrier_latency),
    }
    groups["off_target"] = sorted(_off_target(groups))
    return groups


def _off_target(tree: Mapping[str, Any], prefix: str = "") -> list[str]:
    misses: list[str] = []
    for name, value in tree.items():
        if not isinstance(value, Mapping):
            continue
        if "ok" in value and "target" in value:
            if value.get("ok") is False:
                misses.append(f"{prefix}{name}")
        else:
            misses.extend(_off_target(value, f"{prefix}{name}."))
    return misses


__all__ = ["MIN_SAMPLES", "TARGETS", "common_ground", "interaction", "live", "progress", "recovery", "transport"]
