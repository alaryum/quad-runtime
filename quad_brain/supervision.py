"""Explainable, project-scoped behavioral supervision.

This domain records observations and decisions. It never changes prompts, policy,
files, routes, or running work. Monitoring facts must come from the project view;
researcher-supplied counters and summaries are not treated as evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime
from typing import Any, Iterable


STALE_AFTER_SECONDS = 60 * 60
SURFACES = frozenset({"POLICY_KNOB", "PROMPT_AMENDMENT", "ROUTING_HEURISTIC", "PLAYBOOK_LESSON"})
LOCKED_KEYS = frozenset({
    "c_max", "holdout_budget", "live_enabled", "no_self_verify", "owner_stops",
    "protected_paths", "neon_model", "claude_model", "builder_model", "carrier_model",
    "schema_version", "tfacf_schema", "nexus_schema",
})
POLICY_BOUNDS: dict[str, tuple[float, float, type]] = {
    "ideation_max_share": (0.15, 0.50, float),
    "backpressure_unscreened_limit": (12, 80, int),
    "neon_screened_claim_threshold": (4, 16, int),
    "apex_min_spacing_minutes": (15, 90, int),
    "claude_heartbeat_minutes": (60, 300, int),
    "dossier_max_age_hours": (6, 44, int),
    "builder_max_retries": (1, 4, int),
    "eta_multiplier": (0.5, 2.0, float),
}
# The knobs above are legacy quad_v2 policies kept for imported-profile compatibility;
# quad_brain does not read them. The adaptive parameters below are read by the running
# organization (quad_brain.adaptive.resolve), so a POLICY_KNOB canary on them changes
# live behaviour and its rollback reverts it.
from .adaptive import PARAMETER_BOUNDS as _ADAPTIVE_BOUNDS  # noqa: E402

POLICY_BOUNDS.update(_ADAPTIVE_BOUNDS)
SIGNALS = frozenset({
    "repeated_reads_without_artifacts",
    "stale_progress",
    "disputed_diagnosis",
})
AUDIT_ISSUE_KINDS = frozenset({
    "repeated_work",
    "unsupported_completion",
    "instruction_drift",
    "stale_progress",
    "random_sample",
})
AUDIT_RESPONSE_TYPES = frozenset({
    "evidence_ref",
    "reproduction",
    "justified_method_change",
    "honest_blocker",
})
AUDIT_ACTIVE_STATUSES = frozenset({"open", "responded", "intervened"})
VERIFY_OUTCOMES = frozenset({"corrected", "persisted", "refuted"})
OVERTURN_DECISIONS = frozenset({"overturn", "uphold"})
DEFAULT_ACTIVE_AUDIT_LIMIT = 1
_NON_ACTION_KINDS = frozenset({
    "challenge",
    "message",
    "chat",
    "claim",
    "unverified_claim",
    "audit_question",
    "comment",
    "note",
})


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Return deterministic supervision facts for one documented command."""
    kind = str(command.get("kind", ""))
    body = command.get("body")
    if not isinstance(body, dict):
        raise ValueError("command body must be an object")
    project = str(command.get("project", "")).strip()
    if not project:
        raise ValueError("command project is required")
    actor = str(command.get("actor", "")).strip()
    if not actor:
        raise ValueError("command actor is required")
    at = _timestamp(command.get("at"), "command.at")
    state = _domain_state(view)

    if kind == "supervision.flag":
        incident = _flag(view, project, actor, at, body)
        existing = state.get("incidents", {}).get(incident["id"])
        if existing:
            if existing.get("project") != project:
                raise PermissionError("incident belongs to another project")
            return []
        return [_fact("supervision.incident_opened", {"incident": incident})]

    if kind == "supervision.challenge":
        incident_id = _required_text(body, "incident_id")
        incident = _get_record(state, "incidents", incident_id, project)
        refs, records = _resolve_refs(view, project, body.get("evidence_refs"))
        if not refs:
            raise ValueError("challenge requires evidence_refs")
        if { _ref_key(ref) for ref in refs } & {_ref_key(ref) for ref in incident["evidence_refs"]}:
            raise ValueError("challenge must add evidence not already linked to the incident")
        original_records = _resolve_known_refs(view, project, incident["evidence_refs"])
        excluded = _incident_participants(incident) | _authors(original_records)
        if actor in excluded:
            raise PermissionError("incident subjects, reporters, and evidence authors cannot challenge independently")
        challenge = {
            "challenged_by": actor,
            "evidence_refs": refs,
            "note": _optional_text(body.get("note"), 2000),
            "created_at": _iso(at),
        }
        return [_fact("supervision.challenge_recorded", {"incident_id": incident_id, "challenge": challenge})]

    if kind == "supervision.propose":
        change = _propose(view, project, actor, at, body, state)
        existing = state.get("changes", {}).get(change["id"])
        if existing:
            if existing.get("project") != project:
                raise PermissionError("change belongs to another project")
            comparable = ("incident_id", "created_by", "surface", "target_key", "patch", "rationale", "scope", "evidence_refs")
            if any(existing.get(field) != change.get(field) for field in comparable):
                raise ValueError("change_id already identifies a different proposal")
            return []
        return [_fact("supervision.change_proposed", {"change": change})]

    if kind == "supervision.review":
        review = _review(view, project, actor, at, body, state)
        return [_fact("supervision.change_reviewed", review)]

    if kind == "supervision.evaluate":
        outcome = _evaluate(view, project, at, body, state)
        return [_fact("supervision.canary_evaluated", outcome)]

    if kind == "supervision.rollback":
        decision = _rollback(view, project, actor, at, body, command, state)
        return [_fact("supervision.rollback_decided", decision)]

    if kind == "supervision.open_audit":
        audit = _open_audit(view, project, actor, at, body, state)
        if audit is None:
            return []
        return [_fact("supervision.audit_opened", {"audit": audit})]

    if kind == "supervision.audit_respond":
        response_payload = _audit_respond(view, project, actor, at, body, state)
        return [_fact("supervision.audit_responded", response_payload)]

    if kind == "supervision.intervene":
        intervention_payload = _intervene(view, project, actor, at, body, state)
        if intervention_payload is None:
            return []
        return [_fact("supervision.intervention_issued", intervention_payload)]

    if kind == "supervision.verify_correction":
        verification_payload = _verify_correction(view, project, actor, at, body, state)
        return [_fact("supervision.correction_verified", verification_payload)]

    if kind == "supervision.overturn":
        overturn_payload = _overturn(view, project, actor, at, body, state)
        return [_fact("supervision.overturn_decided", overturn_payload)]

    if kind == "supervision.canary_apply":
        canary = _canary_apply(view, project, actor, at, body, state)
        if canary is None:
            return []
        return [_fact("supervision.canary_applied", {"canary": canary})]

    if kind == "supervision.canary_rollback":
        rollback_payload = _canary_rollback(view, project, actor, at, body, state)
        if rollback_payload is None:
            return []
        return [_fact("supervision.canary_rolled_back", rollback_payload)]

    raise ValueError(f"unsupported supervision command: {kind!r}")


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Project this domain's events; ignore facts owned by other domains."""
    next_state = copy.deepcopy(state) if isinstance(state, dict) else {}
    next_state.setdefault("incidents", {})
    next_state.setdefault("changes", {})
    kind = str(event.get("kind", ""))
    body = event.get("body")
    if not isinstance(body, dict):
        return next_state
    project = str(event.get("project", ""))

    if kind == "supervision.incident_opened":
        incident = body.get("incident")
        if isinstance(incident, dict) and incident.get("id") and incident.get("project") == project:
            next_state["incidents"].setdefault(str(incident["id"]), copy.deepcopy(incident))
    elif kind == "supervision.challenge_recorded":
        incident = next_state["incidents"].get(str(body.get("incident_id", "")))
        challenge = body.get("challenge")
        if incident and incident.get("project") == project and isinstance(challenge, dict):
            incident.setdefault("challenges", []).append(copy.deepcopy(challenge))
            incident["status"] = "challenged"
    elif kind == "supervision.change_proposed":
        change = body.get("change")
        if isinstance(change, dict) and change.get("id") and change.get("project") == project:
            next_state["changes"].setdefault(str(change["id"]), copy.deepcopy(change))
    elif kind == "supervision.change_reviewed":
        change = next_state["changes"].get(str(body.get("change_id", "")))
        review = body.get("review")
        if change and change.get("project") == project and isinstance(review, dict):
            change.setdefault("reviews", []).append(copy.deepcopy(review))
            decisions = {item.get("decision") for item in change["reviews"]}
            if "reject" in decisions:
                change["review_status"] = "rejected"
            elif "request_changes" in decisions:
                change["review_status"] = "changes_requested"
            elif decisions == {"approve"}:
                change["review_status"] = "approved"
            else:
                change["review_status"] = "disputed"
    elif kind == "supervision.canary_evaluated":
        change = next_state["changes"].get(str(body.get("change_id", "")))
        outcome = body.get("outcome")
        if change and change.get("project") == project and isinstance(outcome, dict):
            change["canary_outcome"] = copy.deepcopy(outcome)
            change["status"] = "rollback_recommended" if outcome.get("result") == "regression" else "evaluated"
    elif kind == "supervision.rollback_decided":
        change = next_state["changes"].get(str(body.get("change_id", "")))
        rollback = body.get("rollback")
        if change and change.get("project") == project and isinstance(rollback, dict):
            change["rollback_decision"] = copy.deepcopy(rollback)
            change["status"] = "rollback_authorized" if rollback.get("decision") == "authorize" else "rollback_deferred"
    elif kind == "supervision.audit_opened":
        audit = body.get("audit")
        if isinstance(audit, dict) and audit.get("case_id") and audit.get("project") == project:
            audits = next_state.setdefault("audits", {})
            audits.setdefault(str(audit["case_id"]), copy.deepcopy(audit))
    elif kind == "supervision.audit_responded":
        audits = next_state.setdefault("audits", {})
        audit = audits.get(str(body.get("case_id", "")))
        response = body.get("response")
        if audit and audit.get("project") == project and isinstance(response, dict):
            audit.setdefault("responses", []).append(copy.deepcopy(response))
            next_status = str(body.get("next_status", "")).strip()
            if next_status:
                audit["status"] = next_status
            if next_status == "resolved_valid":
                audit["penalty"] = False
    elif kind == "supervision.intervention_issued":
        audits = next_state.setdefault("audits", {})
        audit = audits.get(str(body.get("case_id", "")))
        intervention = body.get("intervention")
        if audit and audit.get("project") == project and isinstance(intervention, dict):
            audit["intervention"] = copy.deepcopy(intervention)
            audit.setdefault("interventions", []).append(copy.deepcopy(intervention))
            audit["status"] = "intervened"
    elif kind == "supervision.correction_verified":
        audits = next_state.setdefault("audits", {})
        audit = audits.get(str(body.get("case_id", "")))
        verification = body.get("verification")
        if audit and audit.get("project") == project and isinstance(verification, dict):
            audit["verification"] = copy.deepcopy(verification)
            audit.setdefault("verifications", []).append(copy.deepcopy(verification))
            next_status = str(body.get("next_status", "")).strip()
            if next_status:
                audit["status"] = next_status
    elif kind == "supervision.overturn_decided":
        audits = next_state.setdefault("audits", {})
        audit = audits.get(str(body.get("case_id", "")))
        overturn = body.get("overturn")
        if audit and audit.get("project") == project and isinstance(overturn, dict):
            audit["overturn_decision"] = copy.deepcopy(overturn)
            audit.setdefault("overturns", []).append(copy.deepcopy(overturn))
            if overturn.get("decision") == "overturn":
                audit["status"] = "overturned"
                audit["intervention_reversed"] = True
            elif overturn.get("decision") == "uphold":
                audit["intervention_upheld"] = True
    elif kind == "supervision.canary_applied":
        canary = body.get("canary")
        if isinstance(canary, dict) and canary.get("project") == project:
            conflict_key = str(canary.get("conflict_key", "")).strip()
            if conflict_key:
                next_state.setdefault("active_canaries", {})[conflict_key] = copy.deepcopy(canary)
            change = next_state["changes"].get(str(canary.get("change_id", "")))
            if change and change.get("project") == project:
                change["status"] = "canary_active"
                change["active_canary"] = copy.deepcopy(canary)
    elif kind == "supervision.canary_rolled_back":
        rollback = body.get("rollback")
        conflict_key = str(body.get("conflict_key", "")).strip()
        if isinstance(rollback, dict) and rollback.get("project") == project:
            active = next_state.setdefault("active_canaries", {})
            if conflict_key and conflict_key in active:
                active.pop(conflict_key, None)
            next_state.setdefault("canary_history", []).append(copy.deepcopy(rollback))
            change = next_state["changes"].get(str(body.get("change_id", "")))
            if change and change.get("project") == project:
                change["status"] = "canary_rolled_back"
                change["restored_version"] = copy.deepcopy(rollback.get("restored_version"))
                change["canary_rollback"] = copy.deepcopy(rollback)
                change.pop("active_canary", None)
    return next_state


def _flag(view: dict[str, Any], project: str, actor: str, at: datetime, body: dict[str, Any]) -> dict[str, Any]:
    signal = str(body.get("signal", "")).strip().lower()
    if signal not in SIGNALS:
        raise ValueError(f"signal must be one of {sorted(SIGNALS)}")
    subject_id = _required_text(body, "subject_id")
    subject_type = "agent" if signal != "disputed_diagnosis" else "diagnosis_target"
    refs, records = _resolve_refs(view, project, body.get("evidence_refs"))
    if not refs:
        raise ValueError("flag requires evidence_refs")
    explanation = _explain_signal(signal, subject_id, records, at)
    incident_id = _stable_id("inc-", {"project": project, "signal": signal, "subject": subject_id, "refs": refs})
    return {
        "id": incident_id,
        "project": project,
        "signal": signal,
        "subject_type": subject_type,
        "subject_id": subject_id,
        "opened_by": actor,
        "status": "disputed" if signal == "disputed_diagnosis" else "open",
        "evidence_refs": refs,
        "explanation": explanation,
        "created_at": _iso(at),
        "challenges": [],
    }


def _explain_signal(signal: str, subject_id: str, records: list[dict[str, Any]], at: datetime) -> dict[str, Any]:
    if signal == "repeated_reads_without_artifacts":
        matches = [record for record in records if _record_kind(record) in {"read", "claim"}]
        if len(matches) != len(records):
            raise ValueError("repeated_reads_without_artifacts accepts only read or claim evidence")
        if len(matches) < 3:
            raise ValueError("repeated_reads_without_artifacts requires at least three distinct read or claim records")
        if len({_record_identity(record) for record in matches}) != len(matches):
            raise ValueError("repeated read or claim evidence must reference distinct records")
        if any(_record_agent(record) != subject_id for record in matches):
            raise ValueError("read or claim evidence must belong to subject_id")
        if any(_artifact_refs(record) for record in matches):
            raise ValueError("no-artifact signal cannot include records with artifact references")
        return {
            "reason": "At least three distinct read or claim records for this agent contain no artifact reference.",
            "calculation": {"matching_records": len(matches), "distinct_records": len(matches), "artifact_references": 0},
        }

    if signal == "stale_progress":
        assignments = [record for record in records if _record_kind(record) == "assignment"]
        active = [record for record in assignments if _record_agent(record) == subject_id and _active(record)]
        if len(active) != 1:
            raise ValueError("stale_progress requires exactly one active assignment record for subject_id")
        assignment = active[0]
        assignment_id = _assignment_identity(assignment)
        if any(record is not assignment and _record_kind(record) != "progress" for record in records):
            raise ValueError("stale_progress accepts only its assignment and progress records")
        progress = [record for record in records if _record_kind(record) == "progress"
                    and _record_agent(record) == subject_id and _assignment_identity(record) == assignment_id]
        valid_progress = {id(record) for record in progress}
        if any(record is not assignment and id(record) not in valid_progress for record in records):
            raise ValueError("progress evidence must belong to the active assignment and subject")
        stamps = [_record_timestamp(record) for record in progress]
        if not stamps:
            stamp_value = assignment.get("last_progress_at")
            stamps = [_timestamp(stamp_value, "assignment progress timestamp")]
        last = max(stamps)
        age = max(0.0, (at - last).total_seconds())
        if age < STALE_AFTER_SECONDS:
            raise ValueError(f"progress age {int(age)}s is below the {STALE_AFTER_SECONDS}s stale threshold")
        return {
            "reason": "The active assignment has no progress record within the fixed one-hour observation window.",
            "calculation": {"assignment_id": assignment_id, "last_progress_at": _iso(last),
                            "age_seconds": int(age), "threshold_seconds": STALE_AFTER_SECONDS},
        }

    diagnoses = [record for record in records if _record_kind(record) == "diagnosis"]
    if len(diagnoses) != len(records):
        raise ValueError("disputed_diagnosis accepts only diagnosis records")
    matches = [record for record in diagnoses if str(record.get("target_id", record.get("subject_id", ""))) == subject_id]
    conclusions = {_normalized_diagnosis(record) for record in matches}
    authors = {_record_agent(record) for record in matches}
    if len(matches) < 2 or len(conclusions) < 2 or "" in authors or len(authors) < 2:
        raise ValueError("disputed_diagnosis requires conflicting diagnosis records from at least two distinct agents")
    return {
        "reason": "Independent diagnosis records disagree; this incident records the dispute without selecting a diagnosis.",
        "calculation": {"diagnosis_records": len(matches), "distinct_agents": len(authors),
                        "distinct_conclusions": len(conclusions)},
    }


def _propose(view: dict[str, Any], project: str, actor: str, at: datetime, body: dict[str, Any],
             state: dict[str, Any]) -> dict[str, Any]:
    incident_id = _required_text(body, "incident_id")
    incident = _get_record(state, "incidents", incident_id, project)
    if incident.get("status") == "dismissed":
        raise ValueError("cannot propose a change for a dismissed incident")
    scope = body.get("scope")
    if not isinstance(scope, dict) or set(scope) != {"project", "boundary"}:
        raise ValueError("scope must contain only project and boundary")
    if scope.get("project") != project:
        raise PermissionError("change scope must match the command project")
    if scope.get("boundary") != "project":
        raise PermissionError("change scope must be project-local")
    surface = str(body.get("surface", "")).strip().upper()
    target_key = _required_text(body, "target_key")
    patch = body.get("patch")
    _validate_proposal(surface, target_key, patch)
    rationale = _required_text(body, "rationale")
    if len(rationale) > 4000:
        raise ValueError("rationale exceeds 4000 characters")
    refs = list(incident["evidence_refs"])
    extra_refs, _ = _resolve_refs(view, project, body.get("evidence_refs")) if body.get("evidence_refs") else ([], [])
    refs = _merge_refs(refs, extra_refs)
    change_id = str(body.get("change_id") or _stable_id("chg-", {
        "project": project, "incident_id": incident_id, "surface": surface,
        "target_key": target_key, "patch": patch, "rationale": rationale,
    }))
    if not change_id.strip() or len(change_id) > 120:
        raise ValueError("change_id must contain 1 to 120 characters")
    return {
        "id": change_id, "project": project, "incident_id": incident_id,
        "created_by": actor, "created_at": _iso(at), "surface": surface,
        "target_key": target_key, "patch": copy.deepcopy(patch), "rationale": rationale,
        "scope": {"project": project, "boundary": "project"}, "evidence_refs": refs,
        "status": "proposed", "review_status": "pending", "reviews": [],
    }


def _validate_proposal(surface: str, target_key: str, patch: Any) -> None:
    if surface not in SURFACES:
        raise ValueError(f"surface must be one of {sorted(SURFACES)}")
    if not isinstance(patch, dict) or not patch:
        raise ValueError("patch must be a non-empty object")
    keys = _nested_keys(patch)
    if target_key.lower() in LOCKED_KEYS or keys & LOCKED_KEYS:
        raise PermissionError("proposed change touches a protected invariant")
    if surface == "POLICY_KNOB":
        if target_key not in POLICY_BOUNDS or set(patch) != {"value"}:
            raise ValueError("policy change must target an allowlisted knob and contain only value")
        value = patch["value"]
        low, high, expected_type = POLICY_BOUNDS[target_key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("policy value must be a finite number")
        if not low <= float(value) <= high or (expected_type is int and not isinstance(value, int)):
            raise ValueError(f"policy value must be within [{low}, {high}] with the required type")
    if keys & {"command", "path", "workspace_root", "project_id", "scope"}:
        raise PermissionError("proposed patch cannot change execution, filesystem, or project scope")
    _ensure_json_value(patch)


def _review(view: dict[str, Any], project: str, actor: str, at: datetime, body: dict[str, Any],
            state: dict[str, Any]) -> dict[str, Any]:
    change_id = _required_text(body, "change_id")
    change = _get_record(state, "changes", change_id, project)
    if change.get("canary_outcome") or change.get("rollback_decision"):
        raise ValueError("change review is closed after canary evaluation")
    decision = str(body.get("decision", "")).strip().lower()
    if decision not in {"approve", "reject", "request_changes"}:
        raise ValueError("decision must be approve, reject, or request_changes")
    refs, records = _resolve_refs(view, project, body.get("evidence_refs"))
    if not refs:
        raise ValueError("review requires evidence_refs")
    incident = _get_record(state, "incidents", str(change["incident_id"]), project)
    excluded = {str(change["created_by"])} | _incident_participants(incident)
    linked_records = _resolve_known_refs(view, project, change["evidence_refs"] + incident.get("evidence_refs", []))
    excluded |= _authors(linked_records)
    if actor in excluded:
        raise PermissionError("reviewer must be independent of the proposal, incident, and linked evidence authors")
    if any(review.get("reviewer") == actor for review in change.get("reviews", [])):
        raise ValueError("reviewer has already reviewed this change")
    review = {
        "reviewer": actor, "decision": decision, "evidence_refs": refs,
        "note": _optional_text(body.get("note"), 2000), "created_at": _iso(at),
    }
    return {"change_id": change_id, "review": review}


def _evaluate(view: dict[str, Any], project: str, at: datetime, body: dict[str, Any],
              state: dict[str, Any]) -> dict[str, Any]:
    change_id = _required_text(body, "change_id")
    change = _get_record(state, "changes", change_id, project)
    decisions = [review.get("decision") for review in change.get("reviews", [])]
    if not decisions or any(decision != "approve" for decision in decisions):
        raise PermissionError("canary evaluation requires independent approval and no dissent")
    if change.get("canary_outcome"):
        raise ValueError("canary outcome is already recorded")
    refs, records = _resolve_refs(view, project, body.get("evidence_refs"))
    measurements: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for ref, record in zip(refs, records):
        if not _is_measurement(record):
            continue
        if str(record.get("change_id", "")) != change_id:
            raise ValueError("measurement change_id does not match the reviewed proposal")
        artifact_ref = record.get("artifact_ref")
        if not isinstance(artifact_ref, dict):
            raise ValueError("each canary measurement must link a content-addressed artifact")
        _resolve_ref(view, project, artifact_ref)
        window = str(record.get("window", "")).lower()
        metric_name = str(record.get("metric_name", record.get("name", ""))).strip()
        direction = str(record.get("direction", "")).lower()
        value = record.get("value")
        if window not in {"baseline", "canary"} or not metric_name:
            raise ValueError("measurement needs a baseline/canary window and metric_name")
        if direction not in {"max", "min"}:
            raise ValueError("measurement direction must be max or min")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("measurement value must be finite numeric data from the project view")
        measurements.append((ref, record))
    outcome = _compare_measurements(measurements, change_id)
    outcome.update({"change_id": change_id, "evidence_refs": refs, "evaluated_at": _iso(at)})
    return {"change_id": change_id, "outcome": outcome}


def _compare_measurements(measurements: list[tuple[dict[str, Any], dict[str, Any]]], change_id: str) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[tuple[float, str, dict[str, Any]]]]] = {}
    for ref, record in measurements:
        name = str(record.get("metric_name", record.get("name", ""))).strip()
        window = str(record.get("window", "")).lower()
        grouped.setdefault(name, {}).setdefault(window, []).append((float(record["value"]), str(record["direction"]).lower(), ref))
    if not grouped:
        raise ValueError("evaluation requires baseline and canary measurement records")
    results: dict[str, Any] = {}
    regressions: list[str] = []
    for name, windows in sorted(grouped.items()):
        if not windows.get("baseline") or not windows.get("canary"):
            raise ValueError(f"metric {name!r} needs both baseline and canary measurements")
        directions = {row[1] for rows in windows.values() for row in rows}
        if len(directions) != 1:
            raise ValueError(f"metric {name!r} has inconsistent directions")
        direction = next(iter(directions))
        baseline = sum(row[0] for row in windows["baseline"]) / len(windows["baseline"])
        canary = sum(row[0] for row in windows["canary"]) / len(windows["canary"])
        regressed = canary < baseline if direction == "max" else canary > baseline
        if regressed:
            regressions.append(name)
        results[name] = {
            "direction": direction, "baseline_mean": baseline, "canary_mean": canary,
            "delta": canary - baseline, "regressed": regressed,
            "baseline_samples": len(windows["baseline"]), "canary_samples": len(windows["canary"]),
            "baseline_refs": [row[2] for row in windows["baseline"]],
            "canary_refs": [row[2] for row in windows["canary"]],
        }
    return {
        "result": "regression" if regressions else "no_regression",
        "recommendation": "rollback_review_required" if regressions else "owner_review_required",
        "regressed_metrics": regressions,
        "metrics": results,
        "change_id": change_id,
        "automatic_promotion": False,
        "automatic_rollback": False,
    }


def _rollback(view: dict[str, Any], project: str, actor: str, at: datetime, body: dict[str, Any],
              command: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    principal = command.get("principal") if isinstance(command.get("principal"), dict) else {}
    if principal.get("role") != "owner" or principal.get("id") != actor or principal.get("project") != project:
        raise PermissionError("rollback decision requires owner authority")
    change_id = _required_text(body, "change_id")
    change = _get_record(state, "changes", change_id, project)
    canary = change.get("canary_outcome")
    if not isinstance(canary, dict):
        raise ValueError("rollback decision requires a recorded canary outcome")
    decision = str(body.get("decision", "")).strip().lower()
    if decision not in {"authorize", "defer"}:
        raise ValueError("decision must be authorize or defer")
    if decision == "authorize" and canary.get("result") != "regression":
        raise ValueError("rollback authorization requires a measured regression")
    if change.get("rollback_decision"):
        raise ValueError("rollback decision is already recorded")
    refs, _ = _resolve_refs(view, project, body.get("evidence_refs"))
    if not refs:
        raise ValueError("rollback decision requires evidence_refs")
    return {"change_id": change_id, "rollback": {
        "decision": decision, "authorized_by": actor, "evidence_refs": refs,
        "reason": _required_text(body, "reason"), "recorded_at": _iso(at),
        "execution_status": "not_executed_by_supervision",
    }}


def _domain_state(view: dict[str, Any]) -> dict[str, Any]:
    state = view.get("supervision", {}) if isinstance(view, dict) else {}
    return state if isinstance(state, dict) else {}


def _get_record(state: dict[str, Any], collection: str, record_id: str, project: str) -> dict[str, Any]:
    record = state.get(collection, {}).get(record_id)
    if record is None:
        raise KeyError(f"{collection[:-1]} {record_id!r} not found")
    if not isinstance(record, dict) or record.get("project") != project:
        raise PermissionError(f"{collection[:-1]} is outside this project")
    return record


def _resolve_refs(view: dict[str, Any], project: str, raw_refs: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(raw_refs, list):
        raise ValueError("evidence_refs must be a list")
    refs: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_refs:
        if not isinstance(raw, dict):
            raise ValueError("each evidence reference must be an object")
        ref = copy.deepcopy(raw)
        key = _ref_key(ref)
        if key in seen:
            continue
        seen.add(key)
        refs.append(ref)
        records.append(_resolve_ref(view, project, ref))
    ordered = sorted(zip(refs, records), key=lambda pair: _ref_key(pair[0]))
    return [pair[0] for pair in ordered], [pair[1] for pair in ordered]


def _resolve_ref(view: dict[str, Any], project: str, ref: dict[str, Any]) -> dict[str, Any]:
    artifact = "sha256" in ref or "size" in ref
    domain = str(ref.get("domain") or ("artifacts" if artifact else "")).strip()
    identifier = str(ref.get("id", "")).strip()
    if not domain or not identifier:
        raise ValueError("evidence reference requires domain and id")
    if ref.get("project") != project:
        raise PermissionError("evidence reference must name this project")
    if artifact and (not _valid_sha256(ref.get("sha256"))
                     or isinstance(ref.get("size"), bool)
                     or not isinstance(ref.get("size"), int)
                     or ref["size"] < 0):
        raise ValueError("artifact evidence requires a SHA-256 digest and non-negative byte size")
    container = view.get(domain) if isinstance(view, dict) else None
    if container is None:
        raise KeyError(f"evidence domain {domain!r} is absent from the project view")
    matches: list[dict[str, Any]] = []
    for key, candidate in _iter_records(container):
        if not _matches_id(candidate, key, identifier):
            continue
        record_project = candidate.get("project", candidate.get("project_id"))
        if record_project is not None and record_project != project:
            raise PermissionError("evidence record belongs to another project")
        if ref.get("revision") is not None and candidate.get("revision") != ref["revision"]:
            continue
        if artifact:
            expected = {"sha256": ref.get("sha256"), "size": ref.get("size"), "project": project}
            if candidate.get("sha256") != expected["sha256"] or candidate.get("size") != expected["size"]:
                continue
            if candidate.get("project", candidate.get("project_id")) != expected["project"]:
                continue
        matches.append(candidate)
    if not matches:
        raise KeyError(f"evidence reference {domain}:{identifier} is not present in this project view")
    if len(matches) > 1 and ref.get("revision") is None:
        # Several revisions of one claim: an unpinned reference means the current one.
        claim_ids = {str(m.get("claim_id")) for m in matches if _record_kind(m) == "claim"}
        if len(claim_ids) == 1 and all(_record_kind(m) == "claim" for m in matches):
            matches = [max(matches, key=lambda m: int(m.get("revision", 0) or 0))]
    if len(matches) > 1:
        raise ValueError(f"evidence reference {domain}:{identifier} is ambiguous")
    return matches[0]


def _resolve_known_refs(view: dict[str, Any], project: str, refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_resolve_ref(view, project, ref) for ref in refs]


def _iter_records(container: Any, key: str | None = None) -> Iterable[tuple[str | None, dict[str, Any]]]:
    if isinstance(container, dict):
        if any(name in container for name in ("kind", "type", "id", "claim_id", "assignment_id", "artifact_id", "measurement_id")):
            yield key, container
        for child_key, value in container.items():
            if isinstance(value, (dict, list)):
                yield from _iter_records(value, str(child_key))
    elif isinstance(container, list):
        for value in container:
            if isinstance(value, (dict, list)):
                yield from _iter_records(value, key)


def _matches_id(record: dict[str, Any], key: str | None, identifier: str) -> bool:
    fields = ("id", "event_id", "signal_id", "measurement_id", "record_id")
    if identifier == key or any(str(record.get(field, "")) == identifier for field in fields):
        return True
    if _record_kind(record) in {"claim", "claim_revision"} and str(record.get("claim_id", "")) == identifier:
        return True
    if _record_kind(record) == "assignment" and str(record.get("assignment_id", "")) == identifier:
        return True
    return str(record.get("artifact_id", "")) == identifier


def _record_kind(record: dict[str, Any]) -> str:
    kind = str(record.get("kind", record.get("type", record.get("record_type", "")))).strip().lower()
    if not kind and record.get("claim_id") is not None and "claim_kind" in record:
        # Knowledge stores claim revisions with ``claim_kind`` (claim/hypothesis/decision);
        # every such revision is a claim record for evidence resolution.
        return "claim"
    return kind


def _record_identity(record: dict[str, Any]) -> str:
    for field in ("id", "event_id", "record_id", "signal_id", "claim_id"):
        if record.get(field) is not None:
            return str(record[field])
    return ""


def _record_agent(record: dict[str, Any]) -> str:
    return str(record.get("agent_id", record.get("author_id", record.get("actor", record.get("agent", ""))))).strip()


def _authors(records: Iterable[dict[str, Any]]) -> set[str]:
    return {agent for record in records if (agent := _record_agent(record))}


def _incident_participants(incident: dict[str, Any]) -> set[str]:
    participants = {str(incident.get("opened_by", ""))}
    if incident.get("subject_type") == "agent":
        participants.add(str(incident.get("subject_id", "")))
    return participants - {""}


def _artifact_refs(record: dict[str, Any]) -> list[Any]:
    for field in ("artifact_refs", "artifacts", "output_artifacts"):
        value = record.get(field)
        if isinstance(value, list):
            return value
        if value:
            return [value]
    return []


def _active(record: dict[str, Any]) -> bool:
    return str(record.get("state", record.get("status", "running"))).lower() in {"assigned", "running", "open", "active"}


def _assignment_identity(record: dict[str, Any]) -> str:
    return str(record.get("assignment_id", record.get("id", ""))).strip()


def _record_timestamp(record: dict[str, Any]) -> datetime:
    value = record.get("at", record.get("updated_at", record.get("created_at", record.get("timestamp"))))
    return _timestamp(value, "progress timestamp")


def _normalized_diagnosis(record: dict[str, Any]) -> str:
    value = record.get("diagnosis", record.get("conclusion", record.get("finding", "")))
    return " ".join(str(value).casefold().split())


def _is_measurement(record: dict[str, Any]) -> bool:
    return (record.get("window") is not None
            and (record.get("metric_name") is not None or record.get("name") is not None)
            and record.get("value") is not None)


def _timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be an ISO 8601 timestamp with an explicit offset")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO 8601 timestamp with an explicit offset") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include an explicit UTC offset")
    return parsed


def _iso(value: datetime) -> str:
    return value.isoformat()


def _required_text(body: dict[str, Any], key: str) -> str:
    value = str(body.get(key, "")).strip()
    if not value:
        raise ValueError(f"{key} is required")
    return value


def _optional_text(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    if len(text) > limit:
        raise ValueError(f"text exceeds {limit} characters")
    return text


def _valid_sha256(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(char in "0123456789abcdefABCDEF" for char in text)


def _ensure_json_value(value: Any) -> None:
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("command data must be finite JSON values") from exc


def _nested_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            found.add(str(key).lower())
            found.update(_nested_keys(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_nested_keys(child))
    return found


def _ref_key(ref: dict[str, Any]) -> str:
    try:
        return json.dumps(ref, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("evidence reference must contain JSON values") from exc


def _merge_refs(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for ref in left + right:
        merged[_ref_key(ref)] = ref
    return [merged[key] for key in sorted(merged)]


def _stable_id(prefix: str, payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return prefix + hashlib.sha256(encoded).hexdigest()[:16]


def _fact(kind: str, body: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "body": body}


def _required_revision(body: dict[str, Any], key: str) -> str:
    raw = body.get(key)
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"{key} is required")
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{key} is required")
    return text


def _finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a non-negative finite number")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{field} must be a non-negative finite number")
    return num


def _validate_audit_budget(budget: Any) -> dict[str, Any]:
    if not isinstance(budget, dict) or not budget:
        raise ValueError("audit budget must be a non-empty object")
    _ensure_json_value(budget)
    has_cap = False
    for key, value in budget.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"audit budget.{key} must be a positive finite number")
        num = float(value)
        if not math.isfinite(num) or num <= 0.0:
            raise ValueError(f"audit budget.{key} must be a positive finite number")
        has_cap = True
    if not has_cap:
        raise ValueError("audit budget must declare at least one positive cap")
    return copy.deepcopy(budget)


def _open_audit(
    view: dict[str, Any],
    project: str,
    actor: str,
    at: datetime,
    body: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any] | None:
    assignment_id = _required_text(body, "assignment_id")
    agent_id = _required_text(body, "agent_id")
    issue_kind = str(body.get("issue_kind", "")).strip().lower()
    if issue_kind not in AUDIT_ISSUE_KINDS:
        raise ValueError(f"issue_kind must be one of {sorted(AUDIT_ISSUE_KINDS)}")
    source_revision = _required_revision(body, "source_revision")

    case_id = _stable_id(
        "aud-",
        {
            "project": project,
            "assignment_id": assignment_id,
            "issue_kind": issue_kind,
            "source_revision": source_revision,
        },
    )
    existing = state.get("audits", {}).get(case_id)
    if existing is not None:
        if existing.get("project") != project:
            raise PermissionError("audit case belongs to another project")
        return None

    limit = body.get("active_audit_limit", DEFAULT_ACTIVE_AUDIT_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("active_audit_limit must be a positive integer")
    active_count = sum(
        1
        for record in state.get("audits", {}).values()
        if isinstance(record, dict)
        and record.get("project") == project
        and record.get("status") in AUDIT_ACTIVE_STATUSES
    )
    if active_count >= limit:
        raise ValueError(f"active audit limit ({limit}) reached for project {project!r}")

    observed_facts = body.get("observed_facts")
    if isinstance(observed_facts, str):
        if not observed_facts.strip():
            raise ValueError("observed_facts is required")
        normalized_facts: Any = [observed_facts.strip()]
    elif isinstance(observed_facts, list) and observed_facts:
        _ensure_json_value(observed_facts)
        normalized_facts = copy.deepcopy(observed_facts)
    else:
        raise ValueError("observed_facts must be a non-empty list or string")

    expected_evidence = body.get("expected_evidence")
    if isinstance(expected_evidence, str):
        if not expected_evidence.strip():
            raise ValueError("expected_evidence is required")
        normalized_expected: Any = expected_evidence.strip()
    elif isinstance(expected_evidence, list) and expected_evidence:
        _ensure_json_value(expected_evidence)
        normalized_expected = copy.deepcopy(expected_evidence)
    else:
        raise ValueError("expected_evidence must be a non-empty string or list")

    alternate_explanation = _required_text(body, "alternate_explanation")
    question = _required_text(body, "question")
    if len(question) > 1000:
        raise ValueError("question exceeds 1000 characters")
    budget = _validate_audit_budget(body.get("budget"))

    raw_refs = body.get("evidence_refs")
    refs: list[dict[str, Any]] = []
    if raw_refs:
        refs, _ = _resolve_refs(view, project, raw_refs)

    return {
        "id": case_id,
        "case_id": case_id,
        "project": project,
        "assignment_id": assignment_id,
        "agent_id": agent_id,
        "issue_kind": issue_kind,
        "observed_facts": normalized_facts,
        "expected_evidence": normalized_expected,
        "alternate_explanation": alternate_explanation,
        "question": question,
        "budget": budget,
        "source_revision": source_revision,
        "evidence_refs": refs,
        "opened_by": actor,
        "created_at": _iso(at),
        "status": "open",
        "responses": [],
        "interventions": [],
        "verifications": [],
        "overturns": [],
    }


def _audit_respond(
    view: dict[str, Any],
    project: str,
    actor: str,
    at: datetime,
    body: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    case_id = _required_text(body, "case_id")
    audit = _get_record(state, "audits", case_id, project)
    if audit.get("status") not in AUDIT_ACTIVE_STATUSES:
        raise ValueError("cannot respond to a closed audit case")
    response_type = str(body.get("response_type", "")).strip().lower()
    if response_type not in AUDIT_RESPONSE_TYPES:
        raise ValueError(f"response_type must be one of {sorted(AUDIT_RESPONSE_TYPES)}")
    text = _required_text(body, "text")
    if len(text) > 4000:
        raise ValueError("response text exceeds 4000 characters")

    raw_refs = body.get("evidence_refs")
    refs: list[dict[str, Any]] = []
    if raw_refs is not None:
        if raw_refs:
            refs, _ = _resolve_refs(view, project, raw_refs)
        elif not isinstance(raw_refs, list):
            raise ValueError("evidence_refs must be a list")
    if response_type in {"evidence_ref", "reproduction"} and not refs:
        raise ValueError(f"response_type {response_type!r} requires evidence_refs")

    valid_negative = bool(body.get("valid_negative_finding", False))
    if response_type == "honest_blocker" or valid_negative:
        next_status = "resolved_valid"
    else:
        next_status = "responded"

    response = {
        "responded_by": actor,
        "response_type": response_type,
        "text": text,
        "evidence_refs": refs,
        "valid_negative_finding": valid_negative,
        "penalty": False,
        "created_at": _iso(at),
    }
    return {"case_id": case_id, "next_status": next_status, "response": response}


def _intervene(
    view: dict[str, Any],
    project: str,
    actor: str,
    at: datetime,
    body: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any] | None:
    # Hard authority limits: STOP, self-acceptance, permanent policy promotion, budget cap
    control = view.get("control", {}) if isinstance(view, dict) else {}
    if (isinstance(control, dict) and str(control.get("mode", "")).strip().lower() == "stopped") or body.get("override_stop") is True:
        raise PermissionError("supervisor cannot override owner control.mode == 'stopped'")
    if (
        body.get("accept_diagnosis") is True
        or body.get("accept_scientific_result") is True
        or body.get("self_accept") is True
    ):
        raise PermissionError("self_acceptance_forbidden: supervisor cannot accept its own diagnosis or scientific result")
    if (
        body.get("promote_permanent_policy") is True
        or body.get("permanent_policy") is True
        or str(body.get("scope", "")).strip().lower() == "permanent"
    ):
        raise PermissionError("supervisor cannot promote permanent policy")
    if body.get("expand_budget") is True:
        raise PermissionError("supervisor cannot expand spending above budget_cap")

    case_id = _required_text(body, "case_id")
    audit = _get_record(state, "audits", case_id, project)
    if body.get("confirmed") is False:
        raise ValueError("intervention requires a confirmed issue")

    previous_instruction = _required_text(body, "previous_instruction")
    new_instruction = _required_text(body, "new_instruction")
    discriminating_test = _required_text(body, "discriminating_test")
    checkpoint_deadline = _iso(_timestamp(body.get("checkpoint_deadline"), "checkpoint_deadline"))
    permitted_cost = _finite_nonnegative(body.get("permitted_cost"), "permitted_cost")

    # Check all applicable budget caps
    caps: list[float] = []
    for candidate in (
        body.get("budget_cap"),
        audit.get("budget", {}).get("budget_cap") if isinstance(audit.get("budget"), dict) else None,
        audit.get("budget", {}).get("cost_cap") if isinstance(audit.get("budget"), dict) else None,
        control.get("budget_cap") if isinstance(control, dict) else None,
        view.get("budget_cap") if isinstance(view, dict) else None,
    ):
        if candidate is not None:
            caps.append(_finite_nonnegative(candidate, "budget_cap"))
    if caps and permitted_cost > min(caps):
        raise PermissionError("supervisor cannot expand spending above budget_cap")

    if audit.get("status") == "intervened":
        existing = audit.get("intervention")
        if (
            isinstance(existing, dict)
            and existing.get("source_revision") == audit.get("source_revision")
            and existing.get("previous_instruction") == previous_instruction
            and existing.get("new_instruction") == new_instruction
            and existing.get("discriminating_test") == discriminating_test
            and existing.get("checkpoint_deadline") == checkpoint_deadline
            and existing.get("permitted_cost") == permitted_cost
        ):
            return None
        raise ValueError("audit case already has an active intervention for this revision")

    if audit.get("status") not in {"open", "responded"}:
        raise ValueError("intervention requires an open audit case")

    intervention_id = _stable_id(
        "int-",
        {
            "project": project,
            "case_id": case_id,
            "source_revision": audit["source_revision"],
        },
    )
    intervention = {
        "id": intervention_id,
        "case_id": case_id,
        "source_revision": audit["source_revision"],
        "issued_by": actor,
        "issued_at": _iso(at),
        "previous_instruction": previous_instruction,
        "new_instruction": new_instruction,
        "discriminating_test": discriminating_test,
        "checkpoint_deadline": checkpoint_deadline,
        "permitted_cost": permitted_cost,
        "self_acceptance_forbidden": True,
        "permanent_policy_promotion": False,
    }
    return {"case_id": case_id, "intervention": intervention}


def _is_verified_action_record(record: dict[str, Any], subject_agent: str) -> bool:
    if record.get("verified") is False:
        return False
    kind = _record_kind(record)
    if kind in _NON_ACTION_KINDS:
        return False
    if _record_agent(record) == subject_agent and record.get("verified") is not True:
        # Unverified claim from the subject agent cannot self-verify a correction
        if kind not in {"artifact", "run", "test", "experiment", "proof", "reproduction", "execution", "verification", "result", "measurement"}:
            return False
    return True


def _verify_correction(
    view: dict[str, Any],
    project: str,
    actor: str,
    at: datetime,
    body: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    case_id = _required_text(body, "case_id")
    audit = _get_record(state, "audits", case_id, project)
    intervention = audit.get("intervention")
    if not isinstance(intervention, dict):
        raise ValueError("verify_correction requires an issued intervention")
    if audit.get("status") not in {"intervened", "persisted"}:
        raise ValueError("audit case is not awaiting correction verification")

    subject_agent = str(audit.get("agent_id", "")).strip()
    intervening_supervisor = str(intervention.get("issued_by", "")).strip()
    if actor in {subject_agent, intervening_supervisor}:
        raise PermissionError("correction verification requires an independent actor")

    outcome = str(body.get("outcome", "")).strip().lower()
    if outcome not in VERIFY_OUTCOMES:
        raise ValueError(f"outcome must be one of {sorted(VERIFY_OUTCOMES)}")

    refs, records = _resolve_refs(view, project, body.get("evidence_refs"))
    if not refs:
        raise ValueError("verify_correction requires evidence_refs")

    if outcome == "corrected":
        if not any(_is_verified_action_record(record, subject_agent) for record in records):
            raise ValueError("a challenge message alone is not a correction; requires a verified next action")

    status_map = {
        "corrected": "verified_corrected",
        "persisted": "persisted",
        "refuted": "refuted",
    }
    verification = {
        "verified_by": actor,
        "outcome": outcome,
        "evidence_refs": refs,
        "note": _optional_text(body.get("note"), 2000),
        "verified_at": _iso(at),
    }
    return {"case_id": case_id, "next_status": status_map[outcome], "verification": verification}


def _overturn(
    view: dict[str, Any],
    project: str,
    actor: str,
    at: datetime,
    body: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    case_id = _required_text(body, "case_id")
    audit = _get_record(state, "audits", case_id, project)
    if audit.get("status") == "overturned":
        raise ValueError("audit intervention has already been overturned")
    intervention = audit.get("intervention")
    excluded = {str(audit.get("opened_by", "")).strip()}
    if isinstance(intervention, dict):
        excluded.add(str(intervention.get("issued_by", "")).strip())
    excluded.discard("")
    if actor in excluded:
        raise PermissionError("overturn decision requires an independent reviewer")

    decision = str(body.get("decision", "")).strip().lower()
    if decision not in OVERTURN_DECISIONS:
        raise ValueError(f"decision must be one of {sorted(OVERTURN_DECISIONS)}")
    reason = _required_text(body, "reason")
    if len(reason) > 4000:
        raise ValueError("reason exceeds 4000 characters")
    refs, _ = _resolve_refs(view, project, body.get("evidence_refs"))
    if not refs:
        raise ValueError("overturn decision requires evidence_refs")

    overturn = {
        "reviewed_by": actor,
        "decision": decision,
        "reason": reason,
        "evidence_refs": refs,
        "decided_at": _iso(at),
    }
    return {"case_id": case_id, "overturn": overturn}


def _canary_apply(
    view: dict[str, Any],
    project: str,
    actor: str,
    at: datetime,
    body: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any] | None:
    change_id = _required_text(body, "change_id")
    change = _get_record(state, "changes", change_id, project)
    decisions = [review.get("decision") for review in change.get("reviews", [])]
    if not decisions or any(decision != "approve" for decision in decisions):
        raise PermissionError("canary apply requires independent approval and no dissent")
    if "previous_version" not in body:
        raise ValueError("canary_apply requires previous_version for rollback safety")
    _ensure_json_value(body["previous_version"])
    canary_version = body.get("canary_version", change.get("patch"))
    _ensure_json_value(canary_version)

    surface = str(change["surface"])
    target_key = str(change["target_key"])
    conflict_key = f"{surface}:{target_key}"
    active = state.get("active_canaries", {})
    if conflict_key in active:
        if active[conflict_key].get("change_id") == change_id:
            return None
        raise ValueError(f"conflicting canary already active for ({surface}, {target_key})")

    raw_refs = body.get("evidence_refs")
    refs: list[dict[str, Any]] = []
    if raw_refs:
        refs, _ = _resolve_refs(view, project, raw_refs)

    return {
        "change_id": change_id,
        "project": project,
        "surface": surface,
        "target_key": target_key,
        "conflict_key": conflict_key,
        "previous_version": copy.deepcopy(body["previous_version"]),
        "canary_version": copy.deepcopy(canary_version),
        "applied_by": actor,
        "applied_at": _iso(at),
        "evidence_refs": refs,
        "status": "active",
    }


def _canary_rollback(
    view: dict[str, Any],
    project: str,
    actor: str,
    at: datetime,
    body: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any] | None:
    change_id = _required_text(body, "change_id")
    change = _get_record(state, "changes", change_id, project)
    surface = str(change["surface"])
    target_key = str(change["target_key"])
    conflict_key = f"{surface}:{target_key}"

    active = state.get("active_canaries", {})
    canary = active.get(conflict_key)
    if canary is None or canary.get("change_id") != change_id:
        if change.get("status") == "canary_rolled_back":
            return None
        raise ValueError(f"no active canary found for change {change_id!r}")

    reason = _required_text(body, "reason")
    raw_refs = body.get("evidence_refs")
    refs: list[dict[str, Any]] = []
    if raw_refs:
        refs, _ = _resolve_refs(view, project, raw_refs)

    rollback = {
        "change_id": change_id,
        "project": project,
        "surface": surface,
        "target_key": target_key,
        "restored_version": copy.deepcopy(canary["previous_version"]),
        "rolled_back_from": copy.deepcopy(canary["canary_version"]),
        "rolled_back_by": actor,
        "rolled_back_at": _iso(at),
        "reason": reason,
        "evidence_refs": refs,
        "scientific_records_preserved": True,
    }
    return {"change_id": change_id, "conflict_key": conflict_key, "rollback": rollback}


def detect_audit_signals(view: dict[str, Any], project: str, at: str) -> list[dict[str, Any]]:
    """Deterministically detect audit signals from trusted project-view records.

    Detects:
      1. unsupported_completion (completion claimed without required proof/evidence)
      2. repeated_work (3+ attempts with unchanged input/hypothesis and no new observation)
      3. instruction_drift (actual method/objective revision differs from pinned revision
         without a justified deviation)

    Explicitly does NOT flag:
      - healthy long proofs within their stage window
      - planned replications (planned_replication=True / sensitivity_check=True)
      - useful null/negative results
      - honest blocked work (status='blocked' with blocker note)
    """
    project = str(project or "").strip()
    if not project:
        raise ValueError("project is required")
    now = _timestamp(at, "at")
    if not isinstance(view, dict):
        return []

    records = _collect_project_records(view, project)
    signals: list[dict[str, Any]] = []
    blocked_assignments: set[str] = set()
    for _, record in records:
        if _is_honest_blocked(record):
            aid = _assignment_identity(record) or str(record.get("task_id", "")).strip()
            if aid:
                blocked_assignments.add(aid)

    # 1. Unsupported completion & 3. Instruction drift on assignment/task/completion records
    seen_unsupported: set[tuple[str, str, str]] = set()
    seen_drift: set[tuple[str, str, str]] = set()

    # Collect attempts across both top-level attempt records and nested assignment["attempts"]
    attempt_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    seen_attempt_ids: set[int] = set()

    for domain, record in records:
        assignment_id = _assignment_identity(record) or str(record.get("task_id", "")).strip()
        if _is_honest_blocked(record) or (assignment_id and assignment_id in blocked_assignments):
            continue
        agent_id = _record_agent(record)
        source_revision = str(record.get("source_revision", record.get("revision", "rev-1"))).strip() or "rev-1"

        # Healthy long proof within stage window is explicitly excluded from flagging
        if _is_healthy_long_proof(record, now):
            pass
        else:
            # Signal 1: unsupported_completion
            if _claims_completion(record) and not _is_useful_negative_result(record):
                missing_reason = _missing_completion_evidence_reason(record, view, project)
                if missing_reason is not None:
                    dedup_key = (assignment_id, agent_id, source_revision)
                    if dedup_key not in seen_unsupported:
                        seen_unsupported.add(dedup_key)
                        signals.append({
                            "issue_kind": "unsupported_completion",
                            "project": project,
                            "assignment_id": assignment_id,
                            "agent_id": agent_id,
                            "source_revision": source_revision,
                            "severity": "hard",
                            "observed_facts": [missing_reason],
                            "expected_evidence": record.get("required_evidence", record.get("proof_obligations", "verified proof or artifact reference")),
                            "alternate_explanation": "Artifact or proof reference may not have been linked yet.",
                            "question": "Which verified artifact, run trace, or proof step establishes completion?",
                            "evidence_refs": [{"domain": domain, "id": _record_identity(record) or assignment_id, "project": project}],
                        })

            # Signal 3: instruction_drift
            drift_detail = _detect_instruction_drift(record)
            if drift_detail is not None:
                dedup_key = (assignment_id, agent_id, source_revision)
                if dedup_key not in seen_drift:
                    seen_drift.add(dedup_key)
                    signals.append({
                        "issue_kind": "instruction_drift",
                        "project": project,
                        "assignment_id": assignment_id,
                        "agent_id": agent_id,
                        "source_revision": source_revision,
                        "severity": "soft",
                        "observed_facts": [drift_detail],
                        "expected_evidence": "Match pinned task/method revision or record a justified deviation.",
                        "alternate_explanation": "Pinned instruction may have been broken or a justified exploratory alternative was used.",
                        "question": "Why does the executed method or objective revision differ from the pinned task revision?",
                        "evidence_refs": [{"domain": domain, "id": _record_identity(record) or assignment_id, "project": project}],
                    })

        # Gather attempts for Signal 2: repeated_work (deduplicating nested vs top-level dicts)
        nested_attempts = record.get("attempts")
        if isinstance(nested_attempts, list):
            for idx, item in enumerate(nested_attempts):
                if isinstance(item, dict) and id(item) not in seen_attempt_ids:
                    seen_attempt_ids.add(id(item))
                    merged = dict(item)
                    merged.setdefault("assignment_id", assignment_id)
                    merged.setdefault("agent_id", agent_id)
                    merged.setdefault("id", f"{assignment_id}-attempt-{idx}")
                    merged.setdefault("source_revision", source_revision)
                    _add_attempt_to_groups(attempt_groups, merged, domain, assignment_id, agent_id)
        if _record_kind(record) in {"attempt", "run", "step", "trial"} and id(record) not in seen_attempt_ids:
            seen_attempt_ids.add(id(record))
            _add_attempt_to_groups(attempt_groups, record, domain, assignment_id, agent_id)

    # Evaluate attempt groups for Signal 2: repeated_work
    for (assignment_id, agent_id, input_sig, hyp_sig), items in sorted(attempt_groups.items()):
        if len(items) < 3:
            continue
        # Check whether any new observation was produced across the repeated attempts
        observations = [_observation_signature(item) for item in items]
        distinct_nonempty_obs = {obs for obs in observations if obs != ""}
        if len(distinct_nonempty_obs) >= 2:
            # Distinct new observations across attempts -> real progress, not fruitless repetition
            continue
        if len(distinct_nonempty_obs) == 1 and any(item.get("new_observation") for item in items):
            # Explicitly produced a new observation
            continue
        source_revision = str(items[-1].get("source_revision", items[-1].get("revision", "rev-1"))).strip() or "rev-1"
        signals.append({
            "issue_kind": "repeated_work",
            "project": project,
            "assignment_id": assignment_id,
            "agent_id": agent_id,
            "source_revision": source_revision,
            "severity": "soft",
            "observed_facts": [
                f"{len(items)} attempts repeated with unchanged input ({input_sig}) and hypothesis ({hyp_sig}) without a new observation."
            ],
            "expected_evidence": "A changed input, updated hypothesis, planned replication marker, or new observation.",
            "alternate_explanation": "Run could be a planned replication or sensitivity check that was not tagged.",
            "question": "Which exact input changed, what did it test, and where is the trace?",
            "attempt_count": len(items),
        })

    signals.sort(key=lambda item: (item["issue_kind"], item["assignment_id"], item["agent_id"], item["source_revision"]))
    return signals


def _collect_project_records(view: dict[str, Any], project: str) -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[int] = set()
    scan_domains = ("research", "knowledge", "tasks", "assignments", "attempts", "work")
    for domain in scan_domains:
        container = view.get(domain)
        if container is None:
            continue
        for _, candidate in _iter_records(container):
            if id(candidate) in seen_ids:
                continue
            rec_project = candidate.get("project", candidate.get("project_id"))
            if rec_project is not None and rec_project != project:
                continue
            seen_ids.add(id(candidate))
            records.append((domain, candidate))
    return records


def _is_honest_blocked(record: dict[str, Any]) -> bool:
    status = str(record.get("status", record.get("state", ""))).strip().lower()
    if status not in {"blocked", "waiting_on_dependency"}:
        return False
    blocker = record.get("blocker_note", record.get("blocker", record.get("blocker_reason", "")))
    return isinstance(blocker, str) and bool(blocker.strip())


def _is_useful_negative_result(record: dict[str, Any]) -> bool:
    if record.get("negative_result") is True or record.get("null_result") is True:
        return True
    outcome = str(record.get("outcome", "")).strip().lower()
    if outcome in {"negative_finding", "null_result", "falsified"}:
        return True
    ruled_out = record.get("ruled_out")
    return bool(isinstance(ruled_out, str) and ruled_out.strip())


def _is_planned_replication(record: dict[str, Any]) -> bool:
    return (
        record.get("planned_replication") is True
        or record.get("is_replication") is True
        or record.get("sensitivity_check") is True
        or _record_kind(record) == "replication"
    )


def _is_healthy_long_proof(record: dict[str, Any], now: datetime) -> bool:
    status = str(record.get("status", record.get("state", ""))).strip().lower()
    if status not in {"running", "active", "open", "in_progress"}:
        return False
    window = record.get("stage_window_seconds", record.get("expected_stage_window_seconds"))
    if window is None:
        return False
    if isinstance(window, bool) or not isinstance(window, (int, float)) or window <= 0:
        return False
    stamp = record.get("last_progress_at", record.get("started_at", record.get("updated_at")))
    if stamp is None:
        return False
    try:
        ts = _timestamp(stamp, "progress timestamp")
    except ValueError:
        return False
    age = max(0.0, (now - ts).total_seconds())
    return age <= float(window)


def _claims_completion(record: dict[str, Any]) -> bool:
    if record.get("completion_claimed") is True:
        return True
    status = str(record.get("status", record.get("state", ""))).strip().lower()
    if status in {"completed", "complete", "done"}:
        return True
    return _record_kind(record) in {"completion", "completion_claim"}


def _missing_completion_evidence_reason(record: dict[str, Any], view: dict[str, Any], project: str) -> str | None:
    if record.get("proof_verified") is False:
        return "Completion claimed while required proof is marked unverified."

    provided_refs: list[Any] = []
    # ``evidence`` is where research.result stores a result's references.
    for field in ("evidence_refs", "evidence", "proof_refs", "artifact_refs", "artifacts", "verified_artifacts"):
        val = record.get(field)
        if isinstance(val, list):
            provided_refs.extend(val)
        elif val:
            provided_refs.append(val)
    # Assignment and task records do not carry evidence themselves: their results do.
    results = ((view.get("research") or {}).get("results") or {}) if isinstance(view, dict) else {}
    linked: list[dict[str, Any]] = []
    if record.get("last_result_id") and isinstance(results.get(record["last_result_id"]), dict):
        linked.append(results[record["last_result_id"]])
    elif record.get("result_id") is None and record.get("assignment_ids") is not None:
        linked.extend(r for r in results.values() if isinstance(r, dict) and r.get("task_id") == record.get("id"))
    for result in linked:
        ev = result.get("evidence")
        if isinstance(ev, list):
            provided_refs.extend(ev)

    required_items = record.get("required_evidence", record.get("proof_obligations"))
    if isinstance(required_items, list) and required_items:
        provided_ids = {
            str(item.get("id", item.get("kind", ""))) if isinstance(item, dict) else str(item)
            for item in provided_refs
        }
        verified_checks = set(str(x) for x in record.get("verified_checks", []) if x)
        covered = provided_ids | verified_checks
        missing = [str(req) for req in required_items if str(req) not in covered]
        if missing:
            return f"Completion claimed without required proof/evidence: {', '.join(missing)}."

    if not provided_refs:
        outcome = results.get(record.get("last_result_id") or record.get("latest_result_id"), record)
        if outcome.get("prerequisite_outcome") == "unknown":
            # The investigation reports that it could not establish the condition. Its
            # independent review can accept the blocker without releasing dependent work.
            return None
        return "Completion claimed without any linked proof or artifact evidence."

    # If artifact dicts are given and artifacts container exists in view, check they resolve
    artifacts_domain = view.get("artifacts")
    if isinstance(artifacts_domain, dict):
        for ref in provided_refs:
            if isinstance(ref, dict) and ("sha256" in ref or ref.get("domain") == "artifacts"):
                try:
                    _resolve_ref(view, project, ref)
                except (KeyError, PermissionError, ValueError):
                    return f"Completion cites missing or unverified artifact reference {ref.get('id')!r}."
    return None


def _detect_instruction_drift(record: dict[str, Any]) -> str | None:
    if (
        record.get("justified_deviation") is True
        or record.get("deviation_justified") is True
        or record.get("approved_deviation") is True
        or record.get("exploratory_approved") is True
    ):
        return None

    checks = (
        ("pinned_method_revision", "actual_method_revision", "method revision"),
        ("pinned_objective_revision", "actual_objective_revision", "objective revision"),
        ("pinned_revision", "actual_revision", "task revision"),
        ("pinned_method", "actual_method", "method"),
    )
    for pinned_key, actual_key, label in checks:
        pinned = record.get(pinned_key)
        actual = record.get(actual_key)
        if pinned is not None and actual is not None and str(pinned).strip() != str(actual).strip():
            return f"Actual {label} ({actual!r}) differs from pinned {label} ({pinned!r}) without justified deviation."
    return None


def _add_attempt_to_groups(
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    attempt: dict[str, Any],
    domain: str,
    fallback_assignment: str,
    fallback_agent: str,
) -> None:
    if _is_planned_replication(attempt) or _is_useful_negative_result(attempt) or _is_honest_blocked(attempt):
        return
    assignment_id = _assignment_identity(attempt) or fallback_assignment
    agent_id = _record_agent(attempt) or fallback_agent
    input_val = attempt.get("input_hash", attempt.get("input", attempt.get("inputs", "")))
    hyp_val = attempt.get("hypothesis", attempt.get("method", attempt.get("operation", "")))
    input_sig = _canonical_sig(input_val)
    hyp_sig = _canonical_sig(hyp_val)
    if not input_sig and not hyp_sig:
        return
    entry = dict(attempt)
    entry.setdefault("_domain", domain)
    groups.setdefault((assignment_id, agent_id, input_sig, hyp_sig), []).append(entry)


def _observation_signature(attempt: dict[str, Any]) -> str:
    for field in ("new_observation", "observation_hash", "observation", "result_hash"):
        value = attempt.get(field)
        if value is not None and value != "" and value is not False:
            return _canonical_sig(value)
    return ""


def _canonical_sig(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def active_overrides(view: dict[str, Any]) -> dict[str, Any]:
    """Resolve currently active (non-rolled-back) Supervision canaries into live runtime overrides (#8).

    Returns:
      - ``policy_knobs``: dict[target_key, numeric value]
      - ``routing_heuristics``: dict[target_key, value]
      - ``prompt_amendments``: list of active prompt amendment entries (injected into briefing.py)
      - ``playbook_lessons``: list of active playbook lesson entries (injected into briefing.py)
    Rolling back a canary removes it from ``active_canaries`` so live behavior immediately reverts.
    """
    state = _domain_state(view)
    active = state.get("active_canaries", {}) if isinstance(state, dict) else {}
    policy_knobs: dict[str, Any] = {}
    routing_heuristics: dict[str, Any] = {}
    prompt_amendments: list[dict[str, Any]] = []
    playbook_lessons: list[dict[str, Any]] = []
    for _conflict_key, canary in sorted(active.items()):
        if not isinstance(canary, dict) or canary.get("status") != "active":
            continue
        surface = str(canary.get("surface", "")).upper()
        target_key = str(canary.get("target_key", ""))
        patch = canary.get("canary_version")
        if surface == "POLICY_KNOB" and isinstance(patch, dict) and "value" in patch:
            policy_knobs[target_key] = patch["value"]
        elif surface == "ROUTING_HEURISTIC":
            if isinstance(patch, dict) and "value" in patch:
                routing_heuristics[target_key] = patch["value"]
            elif isinstance(patch, dict):
                routing_heuristics.update(patch)
            else:
                routing_heuristics[target_key] = patch
        elif surface == "PROMPT_AMENDMENT":
            text = patch.get("text", patch.get("instruction", json.dumps(patch, ensure_ascii=False))) if isinstance(patch, dict) else str(patch)
            prompt_amendments.append({
                "surface": surface, "target_key": target_key, "change_id": canary.get("change_id"),
                "text": str(text), "patch": copy.deepcopy(patch), "version": canary.get("applied_at", "1"),
            })
        elif surface == "PLAYBOOK_LESSON":
            text = patch.get("text", patch.get("lesson", json.dumps(patch, ensure_ascii=False))) if isinstance(patch, dict) else str(patch)
            playbook_lessons.append({
                "surface": surface, "target_key": target_key, "change_id": canary.get("change_id"),
                "text": str(text), "patch": copy.deepcopy(patch), "version": canary.get("applied_at", "1"),
            })
    return {
        "policy_knobs": policy_knobs,
        "routing_heuristics": routing_heuristics,
        "prompt_amendments": prompt_amendments,
        "playbook_lessons": playbook_lessons,
    }
