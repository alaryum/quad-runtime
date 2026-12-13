"""Durable dispatch ledger: what the organization asked of whom, and what came back.

Every engine dispatch (strategy, task, review, help, synthesis, audit) is opened here
before any outbound effect and closed when a reply, a refusal or a timeout is observed.
The ledger is the engine's memory across restarts (late replies keep their kind and
context) and the observation stream that adaptive parameters are estimated from
(measured reply latency per route, kind and task family; timeouts; reply sizes).

Only the owner/runtime principal writes here: agents cannot forge their own
observations. ``decide`` is a pure function of (view, command); times come from the
trusted ``runtime_at`` stamped by Runtime.submit.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any, Mapping

from .control import running_seconds

# ``context``: one part of staged material for a later request whose required content does
# not fit the route's message limit (see the engine's staged delivery). Nothing required is
# ever cut; it is delivered in parts and the request follows.
# ``incident_recovery`` / ``incident_recovery_review``: bounded cognitive diagnosis of an
# organizational incident and its independent review. ``owner_message``: an owner-panel
# message handed to one agent; at most one live dispatch per source delivery.
KINDS = frozenset({"strategy", "task", "review", "help", "synthesis", "audit", "context", "workspace",
                   "incident_recovery", "incident_recovery_review", "owner_message",
                   "handshake", "message", "experiment_exec", "appeal_ruling", "improvement_proposal"})
OPEN = "open"
# Terminal outcomes. ``replied``: reply applied in time. ``late``: reply arrived after the
# work lease ended; preserved with provenance but not applied to the current task.
# ``not_handed_off``: the route refused before delivery. ``timed_out``: no reply within the
# adaptive dispatch deadline (censored observation). ``rejected``: reply received but its
# decisions could not be applied (malformed/invalid); preserved for audit.
OUTCOMES = frozenset({"replied", "late", "not_handed_off", "uncertain", "timed_out", "rejected", "stale_generation",
                      "material_unavailable"})
# Decision-carrying dispatch kinds whose applied replies advance an agent's incorporated baseline.
QUEUE_DEADLINE_ERROR = "queue deadline before handoff"

INCORPORATING_KINDS = frozenset({"strategy", "task", "review", "help", "synthesis", "audit",
                                 "incident_recovery", "incident_recovery_review"})
_CONTEXT_KEYS_KEPT_AFTER_CLOSE = ("task_id", "assignment_id", "result_id", "help_id", "case_id", "author_id", "task_family", "card_ids", "objective_revision", "final_check_id", "continues", "repair_of", "final_basis", "synthesis_round", "stage_id", "stage_kind", "part", "parts", "strategy_round", "strategy_id", "strategy_basis", "strategy_ids", "current_strategy_id", "cluster", "incident_id", "source_delivery_id", "diagnosis_dispatch_id", "source_improvement_replay", "source_improvement_epoch", "source_improvement_objective_revision", "source_improvement_strategy", "source_improvement_criteria", "improvement_binding", "inbox_delivery_ids", "registration_token", "nonce", "appeal_id", "proposal_id", "job_id")
_CONTEXT_KEYS_KEPT_AFTER_CLOSE += ("workspace_key", "claim_options", "offered_peer_results")
_CONTEXT_KEYS_KEPT_AFTER_CLOSE += ("memory_work", "memory_source", "memory_path", "memory_generation",
                                   "memory_through", "memory_input_bytes")


def initial_state() -> dict[str, Any]:
    return {"dispatches": {}, "cards": {}, "synthesized_links": {}, "stages": {}, "source_index": {},
            "last_workspace_offer": None, "workspace_offers": {}}


def workspace_offers(state: Mapping[str, Any]) -> dict[str, str]:
    offers = dict(state.get("workspace_offers") or {})
    last = state.get("last_workspace_offer") or {}
    legacy = (state.get("dispatches") or {}).get(last.get("dispatch_id")) or {}
    if legacy.get("agent_id") and last.get("workspace_key"):
        offers.setdefault(str(legacy["agent_id"]), str(last["workspace_key"]))
    return offers


def _strong_comprehension(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    basis = str(item.get("basis") or "")
    return basis == "semantic_commitment" or (basis.startswith("reviewer_confirmed:") and bool(basis.split(":", 1)[1].strip()))


# A source delivery may be re-dispatched only if its previous dispatch provably never left.
_SOURCE_RETRYABLE = frozenset({"not_handed_off", "material_unavailable"})


def _text(value: Any, name: str, *, limit: int = 400) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required")
    value = value.strip()
    if len(value) > limit:
        raise ValueError(f"{name} is too long")
    return value


def _time(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must carry a timezone")
    return parsed.astimezone(timezone.utc)


def _state(view: Mapping[str, Any]) -> dict[str, Any]:
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    return state if isinstance(state, dict) else initial_state()


def _require_live_task_assignment(view: Mapping[str, Any], context: Mapping[str, Any],
                                  agent_id: Any, generation: Any) -> None:
    if not isinstance(context, Mapping) or not context.get("assignment_id"):
        return
    assignment = ((view.get("research") or {}).get("assignments") or {}).get(context["assignment_id"])
    if isinstance(assignment, Mapping) and (assignment.get("status") != "active"
            or assignment.get("agent_id") != agent_id or assignment.get("generation") != generation
            or (context.get("task_id") and context["task_id"] != assignment.get("task_id"))):
        raise PermissionError("task dispatch no longer has the assigned researcher and an active assignment")


def _check_group_source(view: Mapping[str, Any], source_id: Any) -> None:
    if not isinstance(source_id, str) or not source_id.startswith("quad-result-"):
        return
    index = ((view.get("dispatch") or {}).get("source_index") or {}).get(source_id) or {}
    outbound = ((view.get("signals") or {}).get("outbound") or {}).get(source_id) or {}
    if index.get("queue_deadline") or outbound.get("status") == "invalid_recipient":
        raise PermissionError("group review source permanently closed before handoff")


def decide(view: Mapping[str, Any], command: Mapping[str, Any]) -> list[dict[str, Any]]:
    principal = command.get("principal") or {}
    if principal.get("role") != "owner":
        raise PermissionError("dispatch ledger entries are written by the runtime principal only")
    kind = str(command.get("kind", ""))
    body = command.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("command.body must be an object")
    at = str(command.get("runtime_at") or command.get("at"))
    state = _state(view)

    if kind == "dispatch.open":
        dispatch_id = _text(body.get("dispatch_id"), "dispatch_id")
        if dispatch_id in state["dispatches"]:
            raise ValueError(f"dispatch {dispatch_id} already exists")
        dkind = _text(body.get("dispatch_kind"), "dispatch_kind")
        if dkind not in KINDS:
            raise ValueError(f"unknown dispatch kind {dkind!r}")
        context = body.get("context") or {}
        if not isinstance(context, Mapping):
            raise ValueError("context must be an object")
        deadline_s = body.get("deadline_s")
        if isinstance(deadline_s, bool) or not isinstance(deadline_s, (int, float)) or deadline_s <= 0:
            raise ValueError("deadline_s must be a positive number")
        if dkind == "task":
            _require_live_task_assignment(view, context, body.get("agent_id"), body.get("generation"))
        if dkind == "review" and (result_id := context.get("result_id")):
            if any(row.get("status") == OPEN and row.get("dispatch_kind") == "review"
                   and (row.get("context") or {}).get("result_id") == result_id for row in state["dispatches"].values()):
                raise ValueError("an independent review is already open for this result")
            if any(row.get("result_id") == result_id for row in (view.get("research") or {}).get("reviews", {}).values()):
                raise ValueError("an independent verdict already exists for this result")
        if dkind == "workspace":
            workspace_key = _text(context.get("workspace_key"), "context.workspace_key")
            agent_id = _text(body.get("agent_id"), "agent_id")
            if workspace_offers(state).get(agent_id) == workspace_key:
                raise ValueError("workspace change was already offered to this agent")
            if any(item.get("dispatch_kind") == "workspace" and item.get("status") == OPEN
                   and item.get("agent_id") == agent_id
                   for item in state["dispatches"].values()):
                raise ValueError("a workspace offer is already active for this agent")
        retained_canary = state.get("canary_policy")
        canary = body.get("canary")
        if retained_canary is not None and canary != retained_canary:
            raise PermissionError("canary policy is pinned to this project")
        if canary is not None:
            if not isinstance(canary, Mapping):
                raise ValueError("canary limits must be an object")
            turn_limit = canary.get("turn_limit")
            if type(turn_limit) is not int or turn_limit < 1:
                raise ValueError("canary turn limit must be positive")
            if _time(at) >= _time(canary.get("until")) or int(state.get("canary_turns") or 0) >= turn_limit:
                raise PermissionError("canary dispatch budget exhausted")
        source_id = context.get("source_delivery_id")
        if source_id is not None:
            source_id = _text(source_id, "context.source_delivery_id")
            _check_group_source(view, source_id)
            prior = (state.get("source_index") or {}).get(source_id)
            if isinstance(prior, Mapping) and (str(prior.get("status")) not in _SOURCE_RETRYABLE or prior.get("queue_deadline")):
                # Durable dedupe: survives restarts and dispatch compaction (the index is never folded).
                raise ValueError(f"source delivery {source_id} already has dispatch {prior.get('dispatch_id')} ({prior.get('status')})")
        parameters = copy.deepcopy(dict(body.get("parameters") or {}))
        quota = parameters.get("quota")
        if body.get("route") == "carrier_queue" and isinstance(quota, dict) and quota.get("effect_id"):
            scheduling = view.get("scheduling") or {}
            effect_id = quota["effect_id"]
            if effect_id in (scheduling.get("reservations") or {}):
                quota.update(metered=True, reason="quota reserved in the Carrier outbox transaction")
            else:
                decision = next((item for item in reversed(scheduling.get("decisions") or [])
                                 if item.get("effect_id") == effect_id), None)
                reason = decision.get("reason") if decision else None
                if reason == "pool_telemetry_absent":
                    quota["reason"] = "no quota telemetry for this pool"
                elif reason == "pool_telemetry_stale":
                    quota["reason"] = "quota telemetry for this pool is stale"
        record = {
            "dispatch_id": dispatch_id,
            "dispatch_kind": dkind,
            "agent_id": _text(body.get("agent_id"), "agent_id"),
            "generation": int(body.get("generation", 1)),
            "role": str(body.get("role", "")),
            "route": _text(body.get("route"), "route"),
            "endpoint_ref": str(body.get("endpoint_ref", "")),
            "transport_identity": str(body.get("transport_identity") or body.get("endpoint_ref") or ""),
            "family": str(body.get("family") or "general"),
            "marker": str(body.get("marker", "")),
            "effect_id": str(body.get("effect_id", "")),
            "prompt_chars": int(body.get("prompt_chars", 0)),
            "context": copy.deepcopy(dict(context)),
            "parameters": parameters,
            **({"trace_id": str(body["trace_id"])} if body.get("trace_id") else {}),
            **({"causation_id": str(body["causation_id"])} if body.get("causation_id") else {}),
            **({"context_manifest": copy.deepcopy(dict(body["context_manifest"]))} if isinstance(body.get("context_manifest"), Mapping) else {}),
            "sent_at": at,
            "deadline_s": float(deadline_s),
            "status": OPEN,
            **({"canary": dict(canary)} if canary is not None else {}),
        }
        return [{"kind": "dispatch.opened", "body": {"dispatch": record}}]

    if kind == "dispatch.close":
        dispatch_id = _text(body.get("dispatch_id"), "dispatch_id")
        current = state["dispatches"].get(dispatch_id)
        if not isinstance(current, dict):
            raise KeyError(f"unknown dispatch {dispatch_id}")
        outcome = _text(body.get("outcome"), "outcome")
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown dispatch outcome {outcome!r}")
        if current.get("status") != OPEN and not (current.get("status") == "timed_out" and outcome == "late"):
            # Closed dispatches stay closed. The one exception: a reply arriving after a
            # timeout turns a censored observation into an exact one (and is preserved).
            return []
        # Observed reply time (e.g. when the Carrier saw the reply), bounded by send and now.
        ended = at
        replied_at = body.get("replied_at")
        if replied_at:
            r = _time(replied_at)
            if _time(current["sent_at"]) <= r <= _time(at):
                ended = r.isoformat()
        reply_bytes = body.get("reply_bytes", 0)
        if isinstance(reply_bytes, bool) or not isinstance(reply_bytes, int) or reply_bytes < 0:
            raise ValueError("reply_bytes must be a non-negative integer")
        # Count running time only: an owner pause is not agent latency.
        control = view.get("control") if isinstance(view, Mapping) else None
        duration = running_seconds(control, current["sent_at"], ended)
        raw_well_formed = body.get("reply_well_formed")
        well_formed = (
            bool(raw_well_formed) if isinstance(raw_well_formed, bool)
            else (outcome == "replied" or (outcome == "late" and int(body.get("reply_chars", 0) or 0) > 0))
        )
        cg_agent = ((state.get("common_ground") or {}).get(str(current.get("agent_id") or "")) or {})
        pending_crit = cg_agent.get("pending_critical") if isinstance(cg_agent, Mapping) else {}
        already_comp = cg_agent.get("comprehended") if isinstance(cg_agent, Mapping) else {}
        comp_items: list[dict[str, Any]] = []
        if outcome == "replied":
            seen_keys: set[str] = set()
            for item in (body.get("comprehended") or [])[:64]:
                if isinstance(item, Mapping):
                    ckey = str(item.get("key") or "").strip()[:200]
                    basis = str(item.get("basis") or "").strip()[:160]
                elif isinstance(item, str):
                    ckey = item.strip()[:200]
                    basis = ""
                else:
                    continue
                if not ckey or ckey in seen_keys or _strong_comprehension((already_comp or {}).get(ckey)):
                    continue
                if not _strong_comprehension({"basis": basis}):
                    continue
                seen_keys.add(ckey)
                pinfo = (pending_crit or {}).get(ckey)
                since = str(pinfo.get("first_sent_at")) if isinstance(pinfo, Mapping) and pinfo.get("first_sent_at") else str(current["sent_at"])
                lag_s = round(running_seconds(control, since, ended), 3) if isinstance(pinfo, Mapping) else None
                comp_items.append({"key": ckey, "basis": basis, "at": ended, **({"lag_s": lag_s} if lag_s is not None else {})})
        closure = {
            "dispatch_id": dispatch_id,
            "outcome": outcome,
            "closed_at": at,
            "duration_s": round(duration, 3),
            "reply_chars": int(body.get("reply_chars", 0) or 0),
            "reply_bytes": reply_bytes,
            "reply_sha256": str(body.get("reply_sha256", "")),
            "summary": str(body.get("summary", ""))[:1000],
            "actions": [str(a) for a in (body.get("actions") or [])][:40],
            "error": str(body.get("error", ""))[:500],
            "reply_well_formed": well_formed,
            **({"comprehended": comp_items} if comp_items else {}),
            **({"reply_artifact_sha256": str(body["reply_artifact_sha256"])} if body.get("reply_artifact_sha256") else {}),
            **({"reply_artifact_uri": str(body["reply_artifact_uri"])} if body.get("reply_artifact_uri") else {}),
            # Scientific content later decisions read whole (review critiques, strategy concerns).
            **({"note": str(body["note"])} if body.get("note") else {}),
        }
        return [{"kind": "dispatch.closed", "body": {"closure": closure}}]

    if kind == "dispatch.record_comprehension":
        agent_id = _text(body.get("agent_id"), "agent_id")
        raw_keys = body.get("keys")
        if not isinstance(raw_keys, list) or not raw_keys:
            raise ValueError("keys must be a non-empty list")
        default_basis = str(body.get("basis") or "").strip()[:160]
        dispatch_id = str(body.get("dispatch_id") or "").strip()[:200]
        control = view.get("control") if isinstance(view, Mapping) else None
        cg_agent = ((state.get("common_ground") or {}).get(agent_id) or {})
        pending_crit = cg_agent.get("pending_critical") if isinstance(cg_agent, Mapping) else {}
        already_comp = cg_agent.get("comprehended") if isinstance(cg_agent, Mapping) else {}
        ref_disp = state["dispatches"].get(dispatch_id) if dispatch_id else None
        disp_sent_at = str(ref_disp.get("sent_at")) if isinstance(ref_disp, Mapping) and ref_disp.get("sent_at") else None
        entries: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for item in raw_keys[:64]:
            if isinstance(item, Mapping):
                ckey = str(item.get("key") or "").strip()[:200]
                basis = str(item.get("basis") or default_basis).strip()[:160]
            elif isinstance(item, str):
                ckey = item.strip()[:200]
                basis = default_basis
            else:
                continue
            if not ckey or ckey in seen_keys or _strong_comprehension((already_comp or {}).get(ckey)):
                continue
            if not _strong_comprehension({"basis": basis}):
                continue
            seen_keys.add(ckey)
            pinfo = (pending_crit or {}).get(ckey)
            since = (str(pinfo.get("first_sent_at")) if isinstance(pinfo, Mapping) and pinfo.get("first_sent_at")
                     else disp_sent_at)
            lag_s = round(running_seconds(control, since, at), 3) if since else None
            entries.append({"key": ckey, "basis": basis, "at": at,
                            **({"lag_s": lag_s} if lag_s is not None else {})})
        if not entries:
            return []
        return [{"kind": "dispatch.comprehension_recorded", "body": {
            "agent_id": agent_id, "dispatch_id": dispatch_id, "entries": entries, "at": at,
        }}]

    if kind == "dispatch.record_usage":
        dispatch_id = _text(body.get("dispatch_id"), "dispatch_id")
        record = state["dispatches"].get(dispatch_id)
        if not isinstance(record, Mapping):
            raise KeyError(f"unknown dispatch {dispatch_id}")
        raw_usage = body.get("usage")
        if raw_usage is not None and not isinstance(raw_usage, Mapping):
            raise ValueError("usage must be an object or null")
        usage: dict[str, Any] = {"provider": str(body.get("provider") or "")[:80], "measured_at": at}
        measured = 0
        for field in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
            value = raw_usage.get(field) if isinstance(raw_usage, Mapping) else None
            if value is None:
                usage[field] = None
            elif isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"usage.{field} must be a non-negative integer or null")
            else:
                usage[field] = value
                measured += 1
        usage.update({"n_measured": measured, "coverage": measured / 3.0, "status": "measured" if measured else "unavailable"})
        return [{"kind": "dispatch.usage_recorded", "body": {"dispatch_id": dispatch_id, "usage": usage}}]

    if kind == "dispatch.record_card":
        card = body.get("card")
        if not isinstance(card, Mapping) or not card.get("card_id"):
            raise ValueError("card with card_id is required")
        if str(card["card_id"]) in state["cards"]:
            return []
        return [{"kind": "dispatch.card_recorded", "body": {"card": copy.deepcopy(dict(card)), "at": at}}]

    if kind == "dispatch.record_synthesis":
        keys = [str(k) for k in (body.get("link_keys") or []) if str(k)]
        fresh = sorted(set(keys) - set(state["synthesized_links"]))
        if not fresh:
            return []
        return [{"kind": "dispatch.synthesis_recorded", "body": {"link_keys": fresh, "dispatch_id": str(body.get("dispatch_id", "")), "at": at}}]

    if kind == "dispatch.open_stage":
        stage_id = _text(body.get("stage_id"), "stage_id")
        if stage_id in (state.get("stages") or {}):
            raise ValueError(f"stage {stage_id} already exists")
        parts = body.get("parts")
        if not isinstance(parts, list) or len(parts) < 1 or any(not isinstance(p, str) or not p for p in parts):
            raise ValueError("a stage needs at least one non-empty part")
        final = body.get("final")
        if not isinstance(final, Mapping) or str(final.get("dispatch_kind")) not in KINDS - {"context"}:
            raise ValueError("a stage needs the final request it prepares")
        _check_group_source(view, (final.get("context_meta") or {}).get("source_delivery_id"))
        if final["dispatch_kind"] == "task":
            _require_live_task_assignment(view, final.get("context_meta") or {}, body.get("agent_id"), body.get("generation"))
        record = {
            "stage_id": stage_id, "agent_id": _text(body.get("agent_id"), "agent_id"),
            "generation": int(body.get("generation", 1)),
            "kind": str(final["dispatch_kind"]), "context": copy.deepcopy(dict(final.get("context_meta") or {})),
            "final": copy.deepcopy(dict(final)), "parts": list(parts), "digests": {},
            "digest_chars": int(body.get("digest_chars", 0) or 0),
            "status": OPEN, "opened_at": at, "material_chars": sum(len(p) for p in parts),
        }
        return [{"kind": "dispatch.stage_opened", "body": {"stage": record}}]

    if kind == "dispatch.stage_digest":
        stage = (state.get("stages") or {}).get(_text(body.get("stage_id"), "stage_id"))
        if not isinstance(stage, dict) or stage.get("status") != OPEN:
            return []
        part = body.get("part")
        if isinstance(part, bool) or not isinstance(part, int) or not 1 <= part <= len(stage["parts"]):
            raise ValueError("part out of range")
        if str(part) in stage["digests"]:
            return []
        digest = body.get("digest")
        if not isinstance(digest, str) or not digest.strip():
            raise ValueError("digest is required")
        return [{"kind": "dispatch.stage_digested", "body": {"stage_id": stage["stage_id"], "part": part, "digest": digest.strip(), "at": at}}]

    if kind == "dispatch.close_stage":
        stage = (state.get("stages") or {}).get(_text(body.get("stage_id"), "stage_id"))
        if not isinstance(stage, dict) or stage.get("status") != OPEN:
            return []
        status = str(body.get("status"))
        if status not in {"completed", "failed"}:
            raise ValueError("stage status must be completed or failed")
        return [{"kind": "dispatch.stage_closed", "body": {"stage_id": stage["stage_id"], "status": status,
                                                           "final_dispatch_id": str(body.get("final_dispatch_id", "")),
                                                           "error": str(body.get("error", ""))[:500], "at": at}}]

    raise ValueError(f"unsupported dispatch command {kind!r}")


# Closed records retained per dispatch kind. It must exceed the largest observation window
# (adaptive.PARAMETERS["observation_window"].high = 1000); older closed records are folded
# into per-kind/outcome counts so the projection stops growing with history.
RETAINED_CLOSED_PER_KIND = 1500


def reduce(state: dict[str, Any] | None, event: Mapping[str, Any]) -> dict[str, Any]:
    # Copy only the containers this event can touch (projection states are decoded fresh
    # from storage; a whole deep copy per event made cost grow with history).
    next_state = dict(state) if isinstance(state, dict) else initial_state()
    for key, value in initial_state().items():
        next_state.setdefault(key, copy.deepcopy(value))
    for key in ("dispatches", "cards", "synthesized_links", "last_sent", "archived", "stages", "source_index", "common_ground"):
        if isinstance(next_state.get(key), dict):
            next_state[key] = dict(next_state[key])
    kind = event.get("kind")
    body = event.get("body") or {}
    if kind == "dispatch.opened":
        record = body["dispatch"]
        next_state["dispatches"][record["dispatch_id"]] = copy.deepcopy(record)
        if isinstance(record.get("canary"), Mapping):
            next_state["canary_turns"] = int(next_state.get("canary_turns") or 0) + 1
            next_state.setdefault("canary_policy", copy.deepcopy(record["canary"]))
        next_state.setdefault("last_sent", {})[record["agent_id"]] = record["sent_at"]
        source_id = (record.get("context") or {}).get("source_delivery_id")
        if source_id:
            next_state["source_index"][str(source_id)] = {"dispatch_id": record["dispatch_id"], "status": OPEN}
        if record.get("dispatch_kind") == "workspace":
            workspace_key = str((record.get("context") or {}).get("workspace_key") or "")
            if workspace_key:
                offers = workspace_offers(next_state)
                offers[record["agent_id"]] = workspace_key
                next_state["workspace_offers"] = offers
                next_state["last_workspace_offer"] = {"workspace_key": workspace_key, "dispatch_id": record["dispatch_id"]}
        crit_keys = (record.get("parameters") or {}).get("delta_critical_keys")
        if isinstance(crit_keys, list) and crit_keys:
            cg_map = next_state.setdefault("common_ground", {})
            agent_id = str(record["agent_id"])
            cg = copy.deepcopy(cg_map.get(agent_id) or {})
            comp = cg.setdefault("comprehended", {})
            pending = cg.setdefault("pending_critical", {})
            for raw_k in crit_keys:
                ckey = str(raw_k or "").strip()
                if ckey and not _strong_comprehension(comp.get(ckey)) and ckey not in pending:
                    pending[ckey] = {"first_sent_at": record["sent_at"], "dispatch_id": record["dispatch_id"]}
            cg_map[agent_id] = cg
    elif kind == "dispatch.closed":
        closure = body["closure"]
        record = next_state["dispatches"].get(closure["dispatch_id"])
        if isinstance(record, dict):
            record = dict(record)
            next_state["dispatches"][closure["dispatch_id"]] = record
            record.update({k: v for k, v in closure.items() if k != "dispatch_id"})
            record["status"] = closure["outcome"]
            source_id = (record.get("context") or {}).get("source_delivery_id")
            indexed = next_state["source_index"].get(str(source_id)) if source_id else None
            if isinstance(indexed, dict) and indexed.get("dispatch_id") == closure["dispatch_id"]:
                queue_deadline = (closure["outcome"] == "not_handed_off"
                                  and str(closure.get("error") or "").startswith(QUEUE_DEADLINE_ERROR + ":"))
                next_state["source_index"][str(source_id)] = {**indexed, "status": closure["outcome"],
                                                              **({"queue_deadline": True} if queue_deadline else {})}
            _update_common_ground_on_close(next_state, record, closure)
            # Keep closed records compact: only the identifiers later decisions use.
            record["context"] = {k: record["context"][k] for k in _CONTEXT_KEYS_KEPT_AFTER_CLOSE if k in record.get("context", {})}
            _fold_old_closed(next_state, record.get("dispatch_kind"))
    elif kind == "dispatch.comprehension_recorded":
        agent_id = str(body.get("agent_id") or "")
        entries = body.get("entries") or []
        if agent_id and isinstance(entries, list):
            cg_map = next_state.setdefault("common_ground", {})
            cg = copy.deepcopy(cg_map.get(agent_id) or {})
            _apply_comprehension_entries(cg, entries, dispatch_id=str(body.get("dispatch_id") or ""))
            cg_map[agent_id] = cg
    elif kind == "dispatch.usage_recorded":
        record = next_state["dispatches"].get(str(body.get("dispatch_id") or ""))
        if isinstance(record, dict):
            record = dict(record)
            record["usage"] = copy.deepcopy(body.get("usage") or {})
            next_state["dispatches"][str(body["dispatch_id"])] = record
    elif kind == "dispatch.card_recorded":
        card = body["card"]
        next_state["cards"][str(card["card_id"])] = copy.deepcopy(card)
    elif kind == "dispatch.stage_opened":
        next_state["stages"][body["stage"]["stage_id"]] = copy.deepcopy(body["stage"])
    elif kind == "dispatch.stage_digested":
        stage = dict(next_state["stages"][body["stage_id"]])
        stage["digests"] = {**stage.get("digests", {}), str(body["part"]): body["digest"]}
        next_state["stages"][body["stage_id"]] = stage
    elif kind == "dispatch.stage_closed":
        stage = dict(next_state["stages"][body["stage_id"]])
        # Closed stages keep only what later decisions use; the material itself was delivered.
        stage.update({"status": body["status"], "closed_at": body["at"], "final_dispatch_id": body["final_dispatch_id"],
                      "error": body["error"], "parts": len(stage.get("parts") or []), "digests": len(stage.get("digests") or {})})
        stage.pop("final", None)
        next_state["stages"][body["stage_id"]] = stage
    elif kind == "dispatch.synthesis_recorded":
        for key in body.get("link_keys", []):
            next_state["synthesized_links"][key] = {"at": body.get("at"), "dispatch_id": body.get("dispatch_id", "")}
    return next_state


def _compact_manifest(manifest: Mapping[str, Any], previous: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compact non-folded incorporated baseline manifest (merges claims/evidence within one objective rev)."""
    same_obj = (
        isinstance(previous, Mapping)
        and previous.get("objective_revision") == manifest.get("objective_revision")
    )
    claims: dict[str, int] = dict(previous.get("included_claims") or {}) if same_obj else {}
    for cid, rev in (manifest.get("included_claims") or {}).items():
        try:
            r = int(rev)
        except (TypeError, ValueError):
            r = 1
        claims[str(cid)] = max(int(claims.get(str(cid), 0)), r)
    evidence_set = set(previous.get("included_evidence") or []) if same_obj else set()
    evidence_set.update(str(e) for e in (manifest.get("included_evidence") or []) if e)
    artifacts: dict[str, str] = dict(previous.get("included_artifacts") or {}) if same_obj else {}
    for aid, h in (manifest.get("included_artifacts") or {}).items():
        artifacts[str(aid)] = str(h)
    retraction_ids = set(previous.get("retraction_ids") or []) if same_obj else set()
    retraction_ids.update(str(r) for r in (manifest.get("retraction_ids") or []) if r)
    contradiction_ids = set(previous.get("contradiction_ids") or []) if same_obj else set()
    contradiction_ids.update(str(c) for c in (manifest.get("contradiction_ids") or []) if c)
    return {
        "manifest_version": int(manifest.get("manifest_version", 2)),
        "agent_id": str(manifest.get("agent_id") or ""),
        "agent_generation": int(manifest.get("agent_generation", 1)),
        "dispatch_kind": str(manifest.get("dispatch_kind") or ""),
        "control_epoch": int(manifest.get("control_epoch", 0)),
        "objective_revision": int(manifest.get("objective_revision", 0)),
        "active_strategy_id": manifest.get("active_strategy_id"),
        "criteria_revision": int(manifest.get("criteria_revision", 0)),
        "assumptions_hash": str(manifest.get("assumptions_hash") or ""),
        "included_claims": claims,
        "included_evidence": sorted(evidence_set)[-250:],
        "included_artifacts": artifacts,
        "retraction_count": int(manifest.get("retraction_count", 0)),
        "retraction_ids": sorted(retraction_ids)[-200:],
        "contradiction_ids": sorted(contradiction_ids)[-200:],
        "task_id": manifest.get("task_id"),
        "manifest_hash": str(manifest.get("manifest_hash") or ""),
    }


def _apply_comprehension_entries(cg: dict[str, Any], entries: list[Mapping[str, Any]], *, dispatch_id: str) -> None:
    comp = cg.setdefault("comprehended", {})
    pending = cg.setdefault("pending_critical", {})
    lags = cg.setdefault("comprehension_lags_s", [])
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        ckey = str(item.get("key") or "").strip()
        basis = str(item.get("basis") or "")
        if not ckey or (_strong_comprehension(comp.get(ckey)) and _strong_comprehension({"basis": basis})):
            continue
        if not _strong_comprehension({"basis": basis}):
            continue
        comp[ckey] = {
            "at": str(item.get("at") or ""),
            "dispatch_id": dispatch_id,
            "basis": basis,
            "evidence_version": 2,
        }
        pending.pop(ckey, None)
        if isinstance(item.get("lag_s"), (int, float)):
            lags.append(round(float(item["lag_s"]), 3))
    if len(lags) > 64:
        cg["comprehension_lags_s"] = lags[-64:]


def _update_common_ground_on_close(state: dict[str, Any], record: Mapping[str, Any], closure: Mapping[str, Any]) -> None:
    """Advance per-agent Common Ground levels honestly (never folded with old dispatches)."""
    agent_id = str(record.get("agent_id") or "")
    manifest = record.get("context_manifest")
    if not agent_id or not isinstance(manifest, Mapping):
        return
    outcome = str(closure.get("outcome") or "")
    well_formed = bool(closure.get("reply_well_formed", False))
    accepted_hit = outcome == "replied" or (outcome == "late" and well_formed and int(closure.get("reply_chars", 0) or 0) > 0)
    if not accepted_hit:
        return
    cg_map = state.setdefault("common_ground", {})
    cg = copy.deepcopy(cg_map.get(agent_id) or {})
    did = str(record.get("dispatch_id") or "")
    mh = str(manifest.get("manifest_hash") or "")
    closed_at = str(closure.get("closed_at") or "")
    # Level 1: accepted (transport delivered and reply was well formed).
    cg["accepted"] = {"dispatch_id": did, "manifest_hash": mh, "at": closed_at}
    # Level 2: incorporated (passed freshness fence and was applied). Never updated by late/rejected/timed_out.
    dkind = str(record.get("dispatch_kind") or "")
    if outcome == "replied" and (dkind in INCORPORATING_KINDS or "incorporated" not in cg):
        prev_manifest = (cg.get("incorporated") or {}).get("manifest") if isinstance(cg.get("incorporated"), Mapping) else None
        cg["incorporated"] = {
            "dispatch_id": did,
            "manifest_hash": mh,
            "at": closed_at,
            "dispatch_kind": dkind,
            "manifest": _compact_manifest(manifest, prev_manifest),
        }
    # Level 3: comprehended (only when real evidence/commitment/review confirmed it).
    if outcome == "replied" and closure.get("comprehended"):
        _apply_comprehension_entries(cg, list(closure["comprehended"]), dispatch_id=did)
    cg_map[agent_id] = cg


def common_ground(view: Mapping[str, Any], agent_id: str | None = None) -> dict[str, Any]:
    """Read-only view of durable per-agent Common Ground state."""
    cg = _state(view).get("common_ground") or {}
    if not isinstance(cg, Mapping):
        return {}
    if agent_id is not None:
        row = cg.get(agent_id)
        return dict(row) if isinstance(row, Mapping) else {}
    return {str(k): dict(v) for k, v in cg.items() if isinstance(v, Mapping)}


def _fold_old_closed(state: dict[str, Any], kind: Any) -> None:
    closed = [(str(r.get("closed_at", "")), k) for k, r in state["dispatches"].items()
              if isinstance(r, dict) and r.get("dispatch_kind") == kind and r.get("status") != OPEN]
    excess = len(closed) - RETAINED_CLOSED_PER_KIND
    if excess <= 0:
        return
    archived = state.setdefault("archived", {})
    for _, key in sorted(closed)[:excess]:
        rec = state["dispatches"].pop(key)
        bucket = f"{kind}|{rec.get('status')}"
        archived[bucket] = int(archived.get(bucket, 0)) + 1


def open_dispatches(view: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {k: v for k, v in _state(view)["dispatches"].items() if isinstance(v, dict) and v.get("status") == OPEN}


def open_stages(view: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {k: v for k, v in (_state(view).get("stages") or {}).items() if isinstance(v, dict) and v.get("status") == OPEN}


def find_open(view: Mapping[str, Any], *, kind: str, key: str, value: Any) -> dict[str, Any] | None:
    """An open dispatch of ``kind`` for this context, or an open stage preparing one."""
    for record in open_dispatches(view).values():
        if record.get("dispatch_kind") == kind and record.get("context", {}).get(key) == value:
            return record
    for stage in open_stages(view).values():
        if stage.get("kind") == kind and (stage.get("context") or {}).get(key) == value:
            return stage
    return None


__all__ = ["KINDS", "OUTCOMES", "decide", "reduce", "initial_state", "open_dispatches", "open_stages", "find_open"]
