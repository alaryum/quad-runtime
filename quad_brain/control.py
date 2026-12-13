"""Owner-controlled project state for the QUAD collective runtime."""

from __future__ import annotations

import json
from hashlib import sha256
from datetime import datetime

from typing import Any, Mapping


def initial_state() -> dict[str, Any]:
    return {
        "mode": "paused",
        "epoch": 0,
        "objective": "",
        "objective_revision": 0,
        "grants": {},
    }


def _owner(command: Mapping[str, Any]) -> None:
    if command["principal"]["role"] != "owner":
        raise PermissionError("control commands require owner authority")


def _launch_participants(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    participants = body.get("participants")
    if not isinstance(participants, list) or not participants:
        raise ValueError("launch intent requires participants")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for participant in participants:
        if not isinstance(participant, Mapping):
            raise ValueError("launch participants must be objects")
        agent_id = participant.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id.strip() or agent_id in seen:
            raise ValueError("launch participants require unique agent ids")
        seen.add(agent_id)
        generation = participant.get("generation")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("launch participant generation must be positive")
        provider, transport = participant.get("provider"), participant.get("transport")
        endpoint_ref = participant.get("endpoint_ref")
        if provider not in {"codex", "chatgpt"} or transport not in {"local", "chat"}:
            raise ValueError("unsupported launch participant route")
        if not isinstance(endpoint_ref, str) or not endpoint_ref.strip():
            raise ValueError("launch participant endpoint is required")
        cli_options = participant.get("cli_options", {})
        if not isinstance(cli_options, Mapping):
            raise ValueError("launch participant cli_options must be an object")
        token_sha256 = participant.get("registration_token_sha256", "")
        if not isinstance(token_sha256, str):
            raise ValueError("launch registration token identity must be text")
        normalized.append({
            "agent_id": agent_id.strip(), "generation": generation,
            "provider": provider, "transport": transport, "endpoint_ref": endpoint_ref,
            "cli_options": dict(cli_options), "registration_token_sha256": token_sha256,
            **({"model_key": participant["model_key"]} if isinstance(participant.get("model_key"), str) else {}),
        })
    return normalized


def _intent_same_request(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    return all(old.get(key) == new.get(key) for key in (
        "objective", "objective_revision", "epoch", "counts", "planned_participants", "auto_verify_local",
    ))


def _parse_time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else None


def decide(view: Mapping[str, Any], command: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Turn owner control commands into deterministic control facts."""
    action = command["kind"]
    if action == "control.record_org_role_decision":
        from .org_roles import TEAM_EVENT, reviewed_role_decision

        strategy_id = command["body"].get("strategy_id")
        if not isinstance(strategy_id, str) or not strategy_id:
            raise ValueError("an independently reviewed strategy id is required")
        changes = reviewed_role_decision(view, strategy_id, command["principal"])
        if strategy_id in (view.get("control") or {}).get("recorded_org_role_strategies", []):
            return []
        return [{"kind": TEAM_EVENT, "body": {**changes, "strategy_id": strategy_id}}]
    _owner(command)
    state = view.get("control", initial_state())
    if action == "control.set_org_role_preferences":
        from .org_roles import EVENT, validate_update

        return [{"kind": EVENT, "body": validate_update(command["body"])}]
    if action in {"control.pause", "control.resume", "control.stop"}:
        mode = {
            "control.pause": "paused",
            "control.resume": "running",
            "control.stop": "stopped",
        }[action]
        if state["mode"] == mode:
            raise ValueError(f"project is already {mode}")
        events = []
        intent = state.get("launch_intent")
        if isinstance(intent, Mapping) and intent.get("status") in {"preparing", "pending"}:
            events.append({"kind": "control.launch_intent_changed", "body": {
                "intent": {**dict(intent), "status": "cancelled",
                           "cancel_reason": f"project_{mode}"},
            }})
        events.append({
            "kind": "control.mode_changed",
            "body": {"mode": mode, "epoch": state["epoch"] + 1, "previous": state["mode"]},
        })
        return events

    if action == "control.set_objective":
        objective = command["body"].get("objective")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be a non-empty string")
        objective = objective.strip()
        if objective == state["objective"]:
            raise ValueError("objective is unchanged")
        from .sessions import is_eligible
        requested_at = datetime.fromisoformat(command["at"])
        grants = state.get("grants") or {}
        agents = (view.get("sessions") or {}).get("agents") or {}
        eligible_quadron = sorted(aid for aid, agent in agents.items()
                                  if agent.get("transport") == "chat" and agent.get("provider") == "chatgpt"
                                  and "research" in (agent.get("capabilities") or [])
                                  and (grants.get(aid) or {}).get("generation") == agent.get("generation")
                                  and is_eligible(agent, now=requested_at, require_endpoint=True)[0])
        events = [{
            "kind": "control.objective_set",
            "body": {"objective": objective, "revision": state["objective_revision"] + 1,
                     "eligible_quadron_at_intake": eligible_quadron},
        }]
        intent = state.get("launch_intent")
        if isinstance(intent, Mapping) and intent.get("status") in {"preparing", "pending"}:
            events.append({"kind": "control.launch_intent_changed", "body": {
                "intent": {**dict(intent), "status": "cancelled", "cancel_reason": "objective_changed"},
            }})
        return events

    if action == "control.launch_intent_set":
        body = command["body"]
        request = body.get("intent")
        if not isinstance(request, Mapping):
            raise ValueError("launch intent must be an object")
        intent_id = request.get("id")
        objective = request.get("objective")
        counts = request.get("counts")
        planned = request.get("planned_participants")
        auto_verify_local = request.get("auto_verify_local", False)
        preparer_id = body.get("preparer_id")
        lease_until = _parse_time(body.get("lease_until"))
        now = _parse_time(command.get("at"))
        if not isinstance(intent_id, str) or not intent_id.strip():
            raise ValueError("launch intent id is required")
        if not isinstance(objective, str) or not objective.strip() or objective.strip() != state.get("objective"):
            raise ValueError("launch intent objective does not match the saved objective")
        if request.get("objective_revision") != state.get("objective_revision"):
            raise ValueError("launch intent objective revision is stale")
        if request.get("epoch") != state.get("epoch") or state.get("mode") != "paused":
            raise ValueError("launch preparation requires the current paused epoch")
        if not isinstance(counts, Mapping) or not counts or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts.values()):
            raise ValueError("launch intent counts are invalid")
        if not isinstance(planned, list) or not planned:
            raise ValueError("launch intent planned participants are required")
        if not isinstance(auto_verify_local, bool):
            raise ValueError("auto_verify_local must be a boolean")
        for item in planned:
            if not isinstance(item, Mapping) or not isinstance(item.get("agent_id"), str):
                raise ValueError("planned launch participant identity is invalid")
        if not isinstance(preparer_id, str) or not preparer_id.strip() or now is None or lease_until is None:
            raise ValueError("launch preparation lease is invalid")
        prior = state.get("launch_intent")
        candidate = {
            "id": intent_id.strip(), "status": "preparing", "epoch": request["epoch"],
            "objective": objective.strip(), "objective_revision": request["objective_revision"],
            "counts": dict(counts), "planned_participants": [dict(item) for item in planned],
            "auto_verify_local": auto_verify_local,
            "participants": [], "participants_finalized": False,
            "preparer_id": preparer_id.strip(), "lease_until": lease_until.isoformat(),
            "created_at": str(command.get("at") or ""),
        }
        if isinstance(prior, Mapping) and prior.get("status") in {"preparing", "pending"}:
            if prior.get("id") != candidate["id"] or not _intent_same_request(prior, candidate):
                raise ValueError("another launch intent is already active")
            if prior.get("status") == "pending" and prior.get("participants_finalized") is True:
                return []
            old_lease = _parse_time(prior.get("lease_until"))
            if old_lease is not None and old_lease > now:
                raise ValueError("launch preparation is already in progress")
        return [{"kind": "control.launch_intent_changed", "body": {"intent": candidate}}]

    if action == "control.launch_intent_finalize":
        body = command["body"]
        prior = state.get("launch_intent")
        if not isinstance(prior, Mapping) or prior.get("id") != body.get("intent_id"):
            raise ValueError("launch intent changed before participants were finalized")
        if prior.get("status") != "preparing" or prior.get("preparer_id") != body.get("preparer_id"):
            raise ValueError("launch preparation lease was lost")
        if state.get("mode") != "paused" or state.get("epoch") != prior.get("epoch"):
            raise ValueError("launch was cancelled by a mode change")
        if state.get("objective_revision") != prior.get("objective_revision") or state.get("objective") != prior.get("objective"):
            raise ValueError("launch was cancelled by an objective change")
        participants = _launch_participants(body)
        planned = {str(item["agent_id"]): item for item in prior.get("planned_participants", [])}
        if set(planned) != {item["agent_id"] for item in participants}:
            raise ValueError("final launch participants differ from the reserved cohort")
        for item in participants:
            reservation = planned[item["agent_id"]]
            for key in ("generation", "provider", "transport", "cli_options"):
                if reservation.get(key) != item.get(key):
                    raise ValueError("launch participant identity changed during preparation")
        local_checks: dict[str, Any] = {}
        if prior.get("auto_verify_local") is True:
            from . import sessions as session_rules
            sessions = view.get("sessions") or {}
            agents = sessions.get("agents") or {}
            at = _parse_time(command.get("at"))
            for participant in participants:
                if participant.get("provider") != "codex" or participant.get("transport") != "local":
                    continue
                aid = participant["agent_id"]
                actual = agents.get(aid)
                ready = bool(isinstance(actual, Mapping) and at is not None
                             and session_rules.is_eligible(dict(actual), now=at, require_endpoint=True)[0])
                local_checks[aid] = {
                    "agent_id": aid, "generation": participant["generation"],
                    "status": "skipped_verified" if ready else "pending",
                    "started_at": "", "finished_at": "", "attempt_id": "", "error": "",
                }
        updated = {**dict(prior), "participants": participants,
                   "participants_finalized": True, "status": "pending", "lease_until": "",
                   "local_checks": local_checks}
        return [{"kind": "control.launch_intent_changed", "body": {"intent": updated}}]

    if action == "control.launch_local_check_start":
        body = command["body"]
        intent = state.get("launch_intent")
        if (not isinstance(intent, Mapping) or intent.get("id") != body.get("intent_id")
                or intent.get("status") != "pending" or intent.get("participants_finalized") is not True
                or intent.get("auto_verify_local") is not True):
            raise ValueError("launch local verification is not authorized by an active intent")
        if (state.get("mode") != "paused" or state.get("epoch") != intent.get("epoch")
                or state.get("objective_revision") != intent.get("objective_revision")
                or state.get("objective") != intent.get("objective")):
            raise ValueError("launch local verification was cancelled by a state change")
        aid = body.get("agent_id")
        check = (intent.get("local_checks") or {}).get(aid)
        participant = next((p for p in intent.get("participants", [])
                            if isinstance(p, Mapping) and p.get("agent_id") == aid), None)
        if not isinstance(check, Mapping) or check.get("status") != "pending":
            raise ValueError("local verification already started or has a recorded outcome")
        if (not isinstance(participant, Mapping) or participant.get("provider") != "codex"
                or participant.get("transport") != "local"
                or participant.get("generation") != check.get("generation")):
            raise ValueError("local verification participant identity is invalid")
        actual = ((view.get("sessions") or {}).get("agents") or {}).get(aid)
        if (not isinstance(actual, Mapping) or actual.get("generation") != participant.get("generation")
                or actual.get("endpoint_ref") != participant.get("endpoint_ref")
                or dict(actual.get("cli_options") or {}) != dict(participant.get("cli_options") or {})):
            raise ValueError("local verification participant changed")
        from . import sessions as session_rules
        at = _parse_time(command.get("at"))
        ready = bool(at is not None and session_rules.is_eligible(dict(actual), now=at, require_endpoint=True)[0])
        check_id = "lc-" + sha256(f"{intent['id']}|{aid}|{check['generation']}".encode("utf-8")).hexdigest()[:24]
        updated_check = {**dict(check), "status": "skipped_verified" if ready else "running",
                         "started_at": "" if ready else str(command.get("at") or ""),
                         "attempt_id": "" if ready else check_id, "error": ""}
        updated = {**dict(intent), "local_checks": {**dict(intent.get("local_checks") or {}), aid: updated_check}}
        return [{"kind": "control.launch_intent_changed", "body": {"intent": updated}}]

    if action == "control.launch_local_check_finish":
        body = command["body"]
        intent = state.get("launch_intent")
        aid = body.get("agent_id")
        if not isinstance(intent, Mapping) or intent.get("id") != body.get("intent_id"):
            raise ValueError("local verification intent is no longer available")
        check = (intent.get("local_checks") or {}).get(aid)
        if (not isinstance(check, Mapping) or check.get("status") != "running"
                or check.get("attempt_id") != body.get("attempt_id")):
            raise ValueError("local verification attempt is stale")
        outcome = body.get("outcome")
        if outcome not in {"verified", "failed", "cancelled"}:
            raise ValueError("unsupported local verification outcome")
        error = body.get("error", "")
        if not isinstance(error, str):
            raise ValueError("local verification error must be text")
        updated_check = {**dict(check), "status": outcome, "finished_at": str(command.get("at") or ""),
                         "error": error[:500]}
        updated = {**dict(intent), "local_checks": {**dict(intent.get("local_checks") or {}), aid: updated_check}}
        return [{"kind": "control.launch_intent_changed", "body": {"intent": updated}}]

    if action == "control.launch_intent_cancel":
        intent = state.get("launch_intent")
        if not isinstance(intent, Mapping) or intent.get("id") != command["body"].get("intent_id"):
            raise ValueError("launch intent is no longer active")
        if intent.get("status") not in {"preparing", "pending"}:
            return []
        reason = str(command["body"].get("reason") or "cancelled_by_owner")[:120]
        return [{"kind": "control.launch_intent_changed", "body": {
            "intent": {**dict(intent), "status": "cancelled", "cancel_reason": reason},
        }}]

    if action == "control.launch_intent_activate":
        body = command["body"]
        intent = state.get("launch_intent")
        if not isinstance(intent, Mapping) or intent.get("id") != body.get("intent_id"):
            raise ValueError("launch intent is no longer active")
        if intent.get("status") != "pending" or intent.get("participants_finalized") is not True:
            raise ValueError("launch participants are not finalized")
        if (state.get("mode") != "paused" or state.get("epoch") != intent.get("epoch")
                or body.get("epoch") != intent.get("epoch")
                or state.get("objective_revision") != intent.get("objective_revision")
                or body.get("objective_revision") != intent.get("objective_revision")
                or state.get("objective") != intent.get("objective")):
            raise ValueError("launch intent is stale")
        sessions = view.get("sessions") or {}
        agents = sessions.get("agents") or {}
        at = _parse_time(command.get("at"))
        if at is None:
            raise ValueError("launch activation timestamp is invalid")
        from . import agents as agent_catalog, sessions as session_rules
        for expected in intent.get("participants") or []:
            aid = str(expected.get("agent_id") or "")
            actual = agents.get(aid)
            if not isinstance(actual, Mapping):
                raise ValueError(f"launch participant {aid} is no longer registered")
            token_sha = str(expected.get("registration_token_sha256") or "")
            actual_endpoint = str(actual.get("endpoint_ref") or "")
            expected_endpoint = str(expected.get("endpoint_ref") or "")
            endpoint_matches = actual_endpoint == expected_endpoint
            if (expected.get("transport") == "chat" and token_sha
                    and expected_endpoint == f"pending:{token_sha[:12]}"
                    and actual_endpoint and not actual_endpoint.startswith("pending:")):
                endpoint_matches = True  # provider thread binding for this exact registration token
            if (actual.get("generation") != expected.get("generation")
                    or actual.get("transport") != expected.get("transport")
                    or agent_catalog.provider_of(actual) != expected.get("provider")
                    or not endpoint_matches
                    or dict(actual.get("cli_options") or {}) != dict(expected.get("cli_options") or {})):
                raise ValueError(f"launch participant {aid} identity changed")
            if token_sha and (actual.get("registration") or {}).get("token_sha256") != token_sha:
                raise ValueError(f"launch participant {aid} registration changed")
            grant = (state.get("grants") or {}).get(aid)
            if not isinstance(grant, Mapping) or grant.get("generation") != expected.get("generation"):
                raise ValueError(f"launch participant {aid} grant changed")
            eligible, reason = session_rules.is_eligible(dict(actual), now=at, require_endpoint=True)
            if not eligible:
                raise ValueError(f"launch participant {aid} is not ready: {reason}")
        completed = {**dict(intent), "status": "completed", "completed_at": str(command.get("at") or "")}
        return [
            {"kind": "control.launch_intent_changed", "body": {"intent": completed}},
            {"kind": "control.mode_changed", "body": {
                "mode": "running", "epoch": state["epoch"] + 1, "previous": state["mode"],
            }},
        ]

    if action == "control.grant":
        body = command["body"]
        principal_id, role, generation = body.get("id"), body.get("role"), body.get("generation")
        if not isinstance(principal_id, str) or not principal_id.strip():
            raise ValueError("grant requires a principal id")
        if not isinstance(role, str) or not role.strip() or role.strip() == "owner":
            raise ValueError("grant requires a non-owner role")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("grant generation must be a positive integer")
        grant = {"id": principal_id.strip(), "role": role.strip(), "generation": generation}
        if state["grants"].get(grant["id"]) == {"role": grant["role"], "generation": generation}:
            raise ValueError("grant is unchanged")
        return [{"kind": "control.granted", "body": grant}]

    if action == "control.revoke":
        body = command["body"]
        principal_id = body.get("id")
        if not isinstance(principal_id, str) or not principal_id.strip():
            raise ValueError("revoke requires a principal id")
        pid = principal_id.strip()
        if pid not in state["grants"]:
            raise KeyError(f"no active grant for principal {pid}")
        reason = str(body.get("reason") or "revoked by owner").strip()[:500]
        return [{"kind": "control.revoked", "body": {"id": pid, "reason": reason}}]

    if action == "control.incident_upsert":
        incident = command["body"].get("incident")
        if not isinstance(incident, Mapping):
            raise ValueError("incident_upsert requires an incident object")
        required = ("id", "issue_kind", "severity", "subject_type", "subject_id", "summary")
        if any(not isinstance(incident.get(k), str) or not incident[k].strip() for k in required):
            raise ValueError("incident requires stable id, kind, severity, subject, and summary")
        if incident["severity"] not in {"low", "medium", "high", "critical"}:
            raise ValueError("incident severity must be low, medium, high, or critical")
        if incident["subject_type"] not in {"task", "dispatch", "agent", "project", "assignment", "unknown"}:
            raise ValueError("unsupported incident subject_type")
        refs = incident.get("evidence_refs", [])
        if not isinstance(refs, list) or any(not isinstance(ref, (str, Mapping)) for ref in refs):
            raise ValueError("incident evidence_refs must be a list of references")
        budget = incident.get("recovery_budget", 3)
        if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= 20:
            raise ValueError("recovery_budget must be an integer from 1 to 20")
        old = (state.get("incidents") or {}).get(incident["id"])
        if old:
            immutable = ("issue_kind", "subject_type", "subject_id")
            if any(old.get(k) != incident.get(k) for k in immutable):
                raise ValueError("incident id already identifies a different condition")
            if old.get("status") in {"resolved", "escalated"}:
                return []
            severity_rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
            merged = {**old, **dict(incident)}
            if severity_rank[str(old.get("severity", "medium"))] > severity_rank[str(incident["severity"])]:
                merged["severity"] = old["severity"]
            merged["status"] = old.get("status", "open")
            merged["owner"] = old.get("owner") or incident.get("owner", "")
            merged["recovery_budget"] = min(int(old.get("recovery_budget", budget)), budget)
            merged["attempts"] = int(old.get("attempts", 0))
            merged["history"] = list(old.get("history") or [])
            merged["evidence_refs"] = list(dict.fromkeys([*(old.get("evidence_refs") or []), *refs]))
            return [{"kind": "control.incident_upserted", "body": {"incident": merged}}]
        record = {**dict(incident), "status": str(incident.get("status") or "open"),
                  "owner": str(incident.get("owner") or ""), "recovery_budget": budget,
                  "attempts": 0, "evidence_refs": list(refs), "history": []}
        if record["status"] != "open":
            raise ValueError("new incidents must start open")
        return [{"kind": "control.incident_upserted", "body": {"incident": record}}]

    if action == "control.incident_transition":
        body = command["body"]
        incident_id, target = body.get("incident_id"), body.get("status")
        old = (state.get("incidents") or {}).get(incident_id)
        if not isinstance(old, Mapping):
            raise KeyError(f"unknown incident {incident_id}")
        transitions = {
            "open": {"diagnosing", "recovering", "waiting", "escalated", "resolved"},
            "diagnosing": {"verifying", "recovering", "waiting", "escalated", "resolved"},
            "recovering": {"verifying", "waiting", "escalated", "resolved"},
            "verifying": {"resolved", "recovering", "waiting", "diagnosing", "escalated"},
            "waiting": {"diagnosing", "recovering", "escalated", "resolved"},
            "escalated": {"diagnosing", "resolved"},
            "resolved": set(),
        }
        if target not in transitions.get(str(old.get("status")), set()):
            raise ValueError(f"illegal incident transition {old.get('status')} -> {target}")
        attempts = int(old.get("attempts", 0)) + int(target == "recovering")
        budget = int(old.get("recovery_budget", 3))
        if attempts > budget:
            if target != "escalated":
                raise ValueError("recovery budget exhausted; incident must be escalated")
            attempts = budget
        refs = body.get("evidence_refs", [])
        if not isinstance(refs, list) or any(not isinstance(ref, (str, Mapping)) for ref in refs):
            raise ValueError("incident evidence_refs must be a list of references")
        change = {"status": target, "action": str(body.get("action") or ""),
                  "at": str(command.get("at") or ""), "actor": command["principal"]["id"],
                  "evidence_refs": list(refs)}
        return [{"kind": "control.incident_transitioned", "body": {
            "incident_id": incident_id, "transition": change, "attempts": attempts,
        }}]

    if action == "control.common_ground_transition":
        body = command["body"]
        agent_id, message_id, target = body.get("agent_id"), body.get("message_id"), body.get("stage")
        if not all(isinstance(v, str) and v.strip() for v in (agent_id, message_id)):
            raise ValueError("common-ground transition requires agent_id and message_id")
        allowed = {"sent", "received", "verified", "incorporated", "invalidated"}
        if target not in allowed:
            raise ValueError("unsupported common-ground stage")
        key = f"{agent_id}:{message_id}"
        old = (state.get("common_ground") or {}).get(key)
        previous = str((old or {}).get("stage") or "")
        legal = {"": {"sent"}, "sent": {"received", "invalidated"},
                 "received": {"verified", "invalidated"}, "verified": {"incorporated", "invalidated"},
                 "incorporated": {"invalidated"}, "invalidated": set()}
        if target not in legal.get(previous, set()):
            raise ValueError(f"illegal common-ground transition {previous or 'new'} -> {target}")
        proof = body.get("evidence_ref")
        if target in {"verified", "incorporated"} and not isinstance(proof, (str, Mapping)):
            raise ValueError(f"{target} requires an evidence_ref")
        if target == "incorporated" and not (old and old.get("stage") == "verified"):
            raise ValueError("information must be verified before incorporation")
        record = {"agent_id": agent_id, "message_id": message_id, "stage": target,
                  "critical": bool(body.get("critical", (old or {}).get("critical", False))),
                  "evidence_ref": proof, "at": str(command.get("at") or ""),
                  "history": [*((old or {}).get("history") or []), {"stage": target, "at": str(command.get("at") or ""), "evidence_ref": proof}]}
        return [{"kind": "control.common_ground_transitioned", "body": {"key": key, "record": record}}]

    raise KeyError(f"unknown control command: {action}")


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Apply control facts without I/O. Unknown facts leave the projection unchanged."""
    next_state = {**initial_state(), **state}
    body = event["body"]
    if event["kind"] == "control.mode_changed":
        next_state["mode"] = body["mode"]
        next_state["epoch"] = body["epoch"]
        if body["mode"] == "stopped":
            next_state["last_stop_epoch"] = body["epoch"]
        if event.get("at"):
            # When the project ran: deadlines and observed durations count running time only,
            # so an owner pause is never mistaken for a slow or absent agent.
            next_state["mode_history"] = [*state.get("mode_history", []), {"mode": body["mode"], "at": event["at"]}]
    elif event["kind"] == "control.objective_set":
        next_state["objective"] = body["objective"]
        next_state["objective_revision"] = body["revision"]
        if roster := body.get("eligible_quadron_at_intake"):
            next_state["objective_dispatch_baseline"] = {"at": event.get("at"), "eligible_quadron": roster}
        else:
            next_state.pop("objective_dispatch_baseline", None)
        if event.get("at"):
            # A new objective is the baseline for "time since verified progress" (watchdog).
            next_state["objective_set_at"] = event["at"]
    elif event["kind"] == "control.launch_intent_changed":
        next_state["launch_intent"] = dict(body["intent"])
    elif event["kind"] == "control.org_role_decision_recorded":
        next_state["recorded_org_role_strategies"] = [*next_state.get("recorded_org_role_strategies", []), body["strategy_id"]]
    elif event["kind"] == "control.granted":
        grants = dict(next_state["grants"])
        grants[body["id"]] = {"role": body["role"], "generation": body["generation"]}
        next_state["grants"] = grants
    elif event["kind"] == "control.revoked":
        grants = dict(next_state["grants"])
        grants.pop(body["id"], None)
        next_state["grants"] = grants
    elif event["kind"] == "control.incident_upserted":
        incidents = dict(next_state.get("incidents") or {})
        incidents[body["incident"]["id"]] = dict(body["incident"])
        next_state["incidents"] = incidents
    elif event["kind"] == "control.incident_transitioned":
        incidents = dict(next_state.get("incidents") or {})
        incident_id = body["incident_id"]
        incident = dict(incidents[incident_id])
        transition = dict(body["transition"])
        incident["status"] = transition["status"]
        incident["attempts"] = body["attempts"]
        incident["history"] = [*incident.get("history", []), transition]
        merged_refs: dict[str, Any] = {}
        for ref in [*incident.get("evidence_refs", []), *transition.get("evidence_refs", [])]:
            # References may be strings or objects; dedupe on a canonical encoding.
            merged_refs.setdefault(json.dumps(ref, sort_keys=True, ensure_ascii=False), ref)
        incident["evidence_refs"] = list(merged_refs.values())
        incidents[incident_id] = incident
        next_state["incidents"] = incidents
    elif event["kind"] == "control.common_ground_transitioned":
        ledger = dict(next_state.get("common_ground") or {})
        ledger[body["key"]] = dict(body["record"])
        next_state["common_ground"] = ledger
    return next_state


def running_seconds(state: Mapping[str, Any] | None, start: str, end: str) -> float:
    """Seconds in [start, end] during which the project was running.

    Uses the recorded mode history; without history (legacy profiles) wall time is used.
    """
    from datetime import datetime

    def _t(value: Any) -> datetime | None:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
        return parsed if parsed.tzinfo else None

    t0, t1 = _t(start), _t(end)
    if t0 is None or t1 is None or t1 <= t0:
        return 0.0
    history = list((state or {}).get("mode_history") or [])
    if not history:
        return (t1 - t0).total_seconds()
    total = 0.0
    mode, since = "paused", None
    segments: list[tuple[datetime, datetime | None]] = []
    for entry in history:
        at = _t(entry.get("at"))
        if at is None:
            continue
        if mode == "running" and since is not None:
            segments.append((since, at))
        mode, since = str(entry.get("mode")), at
    if mode == "running" and since is not None:
        segments.append((since, None))
    for seg_start, seg_end in segments:
        lo = max(seg_start, t0)
        hi = min(seg_end or t1, t1)
        if hi > lo:
            total += (hi - lo).total_seconds()
    return total
