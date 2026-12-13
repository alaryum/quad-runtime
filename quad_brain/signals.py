"""Project-scoped messages and their independent recipient delivery state.

The module is a deterministic event-domain adapter. It stores message content once
and creates one delivery record per recipient; it performs no I/O.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
from typing import Any

MAX_INLINE_BYTES = 64 * 1024
MAX_SUMMARY_CHARS = 4096
MAX_RECIPIENTS = 256
MAX_LEASE_SECONDS = 24 * 60 * 60
MAX_ATTEMPTS = 5
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_PRIORITY = {
    "progress": 90,
    "urgent": 100,
    "background": 10,
    "say": 50,
    "ask": 65,
    "reply": 70,
    "result": 75,
}


def _time(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO 8601 timestamp with an offset")
    try:
        result = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO 8601 timestamp with an offset") from exc
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError(f"{name} must include a UTC offset")
    return result.astimezone(timezone.utc)


def _envelope(command: dict[str, Any]) -> tuple[str, str, int, str, dict[str, Any]]:
    project = command.get("project")
    actor = command.get("actor")
    if not isinstance(project, str) or not project.strip():
        raise ValueError("command.project is required")
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("command.actor is required")
    generation = command.get("generation")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 1:
        raise ValueError("command.generation must be a positive integer")
    command_id = command.get("id")
    if not isinstance(command_id, str) or not command_id.strip():
        raise ValueError("command.id is required")
    _time(command.get("at"), "command.at")
    body = command.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("command.body must be an object")
    return project, actor, generation, command_id, body


def _reference(value: Any, project: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("content references must be objects")
    ref_id = value.get("id")
    sha256 = value.get("sha256")
    size = value.get("size")
    ref_project = value.get("project")
    if not isinstance(ref_id, str) or not ref_id.strip():
        raise ValueError("content reference id is required")
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ValueError("content reference sha256 must be 64 lowercase hex characters")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("content reference size must be a non-negative integer")
    if ref_project != project:
        raise PermissionError("content reference belongs to a different project")
    return {"id": ref_id, "sha256": sha256, "size": size, "project": project}


def _content(body: dict[str, Any], project: str) -> dict[str, Any]:
    content = body.get("content")
    if content is None:
        text = body.get("body", body.get("text", ""))
        refs = body.get("refs", [])
    elif isinstance(content, dict):
        text = content.get("text", "")
        refs = content.get("refs", [])
    else:
        raise ValueError("content must be an object")
    if not isinstance(text, str):
        raise ValueError("content.text must be a string")
    if not isinstance(refs, list):
        raise ValueError("content.refs must be a list")
    normalized_refs = [_reference(ref, project) for ref in refs]
    if not text and not normalized_refs:
        raise ValueError("message content must contain text or at least one reference")
    if len(text.encode("utf-8")) > MAX_INLINE_BYTES:
        raise ValueError("inline message text exceeds 64 KiB; store the bytes and send a project-scoped reference")
    digest = hashlib.sha256(
        json.dumps({"text": text, "refs": normalized_refs}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"text": text, "refs": normalized_refs, "sha256": digest}


def _delivery_id(message_id: str, recipient: str) -> str:
    return f"{message_id}:{recipient}"


def _state(view: dict[str, Any]) -> dict[str, Any]:
    state = view.get("signals", {})
    return state if isinstance(state, dict) else {}


def _delivery(state: dict[str, Any], delivery_id: str) -> dict[str, Any]:
    delivery = state.get("deliveries", {}).get(delivery_id)
    if delivery is None:
        raise KeyError(f"unknown delivery {delivery_id}")
    return delivery


def _owned_delivery(command: dict[str, Any], state: dict[str, Any], body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    delivery_id = body.get("delivery_id")
    if not isinstance(delivery_id, str) or not delivery_id:
        raise ValueError("delivery_id is required")
    delivery = _delivery(state, delivery_id)
    if delivery.get("project") != command["project"]:
        raise PermissionError("delivery belongs to a different project")
    if delivery.get("recipient") != command["actor"]:
        raise PermissionError("only the assigned recipient may update this delivery")
    message_id = body.get("message_id")
    if message_id is not None and message_id != delivery.get("message_id"):
        raise ValueError("message_id does not match delivery")
    return delivery_id, delivery


def _check_generation(view: dict[str, Any], actor: str, generation: int) -> None:
    sessions = view.get("sessions", {})
    agents = sessions.get("agents", {}) if isinstance(sessions, dict) else {}
    agent = agents.get(actor) if isinstance(agents, dict) else None
    if agent is None:
        return
    current = agent.get("generation")
    if current != generation:
        raise PermissionError("receipt comes from a stale agent generation")


def _seconds(value: Any, name: str, maximum: int = MAX_LEASE_SECONDS) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    return value


def _evidence(value: Any, project: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("evidence must be an object")
    source = value.get("source")
    outcome = value.get("outcome")
    ref = _reference(value.get("reference"), project)
    if source not in {"recipient", "provider"}:
        raise ValueError("evidence.source must be recipient or provider")
    if not isinstance(outcome, str) or not outcome:
        raise ValueError("evidence.outcome is required")
    return {"source": source, "outcome": outcome, "reference": ref}


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn one persisted command into domain facts for the command's project."""
    project, actor, generation, command_id, body = _envelope(command)
    kind = command.get("kind")
    state = _state(view)
    messages = state.get("messages", {})
    deliveries = state.get("deliveries", {})
    now = _time(command["at"], "command.at")

    if kind == "signals.publish":
        message_id = body.get("message_id", command_id)
        if not isinstance(message_id, str) or not message_id.strip():
            raise ValueError("message_id must be a non-empty string")
        if message_id in messages:
            existing = messages[message_id]
            if existing.get("project") != project:
                raise PermissionError("message id already belongs to a different project")
            return []
        category = body.get("kind", "say")
        if category not in _DEFAULT_PRIORITY:
            raise ValueError(f"unsupported message kind {category!r}")
        priority = body.get("priority", _DEFAULT_PRIORITY[category])
        if not isinstance(priority, int) or isinstance(priority, bool) or not 0 <= priority <= 100:
            raise ValueError("priority must be an integer from 0 to 100")
        subject = body.get("subject", "")
        if not isinstance(subject, str) or len(subject) > 512:
            raise ValueError("subject must be a string of at most 512 characters")
        raw_recipients = body.get("recipients", body.get("to"))
        if not isinstance(raw_recipients, list) or not raw_recipients:
            raise ValueError("recipients must be a non-empty list of agent ids")
        if len(raw_recipients) > MAX_RECIPIENTS:
            raise ValueError(f"at most {MAX_RECIPIENTS} recipients may be addressed at once")
        recipients: list[str] = []
        for recipient in raw_recipients:
            if not isinstance(recipient, str) or not recipient.strip():
                raise ValueError("recipient ids must be non-empty strings")
            if recipient in recipients:
                raise ValueError("recipient ids must be unique")
            recipients.append(recipient)
        content = _content(body, project)
        logical_id = body.get("logical_id")
        if logical_id is not None:
            if not isinstance(logical_id, str) or not logical_id.strip():
                raise ValueError("logical_id must be a non-empty string")
            logical_id = logical_id.strip()
            prior_logical = state.get("logical_index", {}).get(logical_id)
            if prior_logical is not None:
                if prior_logical.get("content_sha256") == content["sha256"]:
                    return []
                return [{
                    "kind": "signals.conflict_recorded",
                    "body": {
                        "project": project,
                        "logical_id": logical_id,
                        "existing_message_id": prior_logical["message_id"],
                        "existing_sha256": prior_logical["content_sha256"],
                        "incoming_message_id": message_id,
                        "incoming_sha256": content["sha256"],
                        "source_route": str(body.get("source_route", "chat")),
                        "sender": actor,
                        "recorded_at": command["at"],
                    },
                }]
        control_view = view.get("control", {}) if isinstance(view, dict) else {}
        objective_revision = body.get(
            "objective_revision",
            control_view.get("objective_revision", 0) if isinstance(control_view, dict) else 0,
        )
        reference = body.get("in_reply_to")
        resolution = body.get("resolution")
        reply_events: list[dict[str, Any]] = []
        if reference is not None:
            if category != "reply":
                raise ValueError("only a reply can link to a delivery")
            delivery_id, original = _owned_delivery(command, state, {"delivery_id": reference})
            _check_generation(view, actor, generation)
            request = messages.get(original["message_id"]) or {}
            if recipients != [request.get("sender")]:
                raise PermissionError("reply recipient must be the original sender")
            if resolution is not None and resolution != "resolved":
                raise ValueError("unsupported reply resolution")
            transition = {"delivery_id": delivery_id}
            transition_kind = "signals.receipt"
            if resolution == "resolved":
                if not content["text"].strip():
                    raise ValueError("a resolved reply must include its result")
                transition_kind = "signals.complete"
                transition.update(ack_with_result=True, summary=content["text"][:MAX_SUMMARY_CHARS])
                if original.get("state") == "processing":
                    if original.get("generation") != generation:
                        raise PermissionError("only the active processing generation can resolve a delivery")
                    transition["lease_token"] = original.get("lease_token")
            reply_events = decide(view, {**command, "kind": transition_kind, "body": transition})
            for fact in reply_events:
                if fact["kind"] == "signals.completed":
                    fact["body"]["resolution_message_id"] = message_id
        elif resolution is not None:
            raise ValueError("message resolution requires the original delivery id")
        events = [{
            "kind": "signals.published",
            "body": {
                "message_id": message_id,
                "logical_id": logical_id,
                "project": project,
                "objective_revision": objective_revision,
                "sender": actor,
                "sender_generation": generation,
                "source_route": str(body.get("source_route", "chat")),
                "origin": str(body.get("origin", "")),
                "kind": category,
                "priority": priority,
                "subject": subject,
                "content": content,
                "content_sha256": content["sha256"],
                "created_at": command["at"],
                **({"in_reply_to": reference} if reference is not None else {}),
                **({"resolution": resolution} if resolution is not None else {}),
            },
        }]
        for recipient in recipients:
            delivery_id = _delivery_id(message_id, recipient)
            if delivery_id in deliveries:
                raise ValueError(f"delivery {delivery_id} already exists")
            events.append({
                "kind": "signals.delivery_queued",
                "body": {
                    "project": project,
                    "message_id": message_id,
                    "delivery_id": delivery_id,
                    "recipient": recipient,
                    "state": "pending",
                    "attempt": 0,
                },
            })
        return events + reply_events

    if kind == "signals.outbound_record":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("owner role is required to record owner outbound status")
        delivery_id = body.get("source_delivery_id")
        if not isinstance(delivery_id, str) or not delivery_id:
            raise ValueError("source_delivery_id is required")
        delivery = _delivery(state, delivery_id)
        if delivery.get("project") != project:
            raise PermissionError("source delivery belongs to a different project")
        status = body.get("status")
        if status not in {"waiting", "dispatching", "queued", "handoff", "receipt", "uncertain", "invalid_recipient", "route_missing", "undelivered"}:
            raise ValueError("unsupported owner outbound status")
        if (delivery_id.startswith("quad-result-")
                and (state.get("outbound", {}).get(delivery_id) or {}).get("status") == "invalid_recipient"):
            return []  # A stale drain cannot reopen a group that may already have a replacement.
        dispatch_id = body.get("dispatch_id")
        if dispatch_id is not None and (not isinstance(dispatch_id, str) or not dispatch_id):
            raise ValueError("dispatch_id must be non-empty text")
        return [{"kind": "signals.outbound_recorded", "body": {
            "project": project, "source_delivery_id": delivery_id, "status": status,
            "dispatch_id": dispatch_id, "detail": str(body.get("detail", ""))[:500],
        }}]

    if kind == "signals.receipt":
        delivery_id, delivery = _owned_delivery(command, state, body)
        _check_generation(view, actor, generation)
        receipt_state = body.get("state", "received")
        if receipt_state not in {"received", "processing"}:
            raise ValueError("receipt state must be received or processing")
        current_state = delivery.get("state")
        if receipt_state == "received":
            if current_state in {"received", "processing", "completed"}:
                return []
            if current_state != "pending":
                raise ValueError(f"delivery in state {current_state!r} cannot be received")
            return [{
                "kind": "signals.received",
                "body": {
                    "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                    "recipient": actor, "generation": generation, "receipt_id": command_id,
                    "received_at": command["at"], "attempt": max(1, int(delivery.get("attempt", 0))),
                },
            }]
        lease_seconds = _seconds(body.get("lease_seconds", 900), "lease_seconds")
        lease_token = body.get("lease_token") or f"signals:{command_id}"
        if not isinstance(lease_token, str) or not lease_token:
            raise ValueError("lease_token must be a non-empty string")
        lease_until = (now + timedelta(seconds=lease_seconds)).isoformat()
        if current_state == "processing":
            old_until = _time(delivery.get("lease_until"), "delivery.lease_until")
            if old_until > now and delivery.get("lease_token") != lease_token:
                raise ValueError("delivery already has an active processing lease")
            if old_until > now:
                return []
        elif current_state != "received":
            raise ValueError(f"delivery in state {current_state!r} cannot begin processing")
        return [{
            "kind": "signals.processing",
            "body": {
                "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                "recipient": actor, "generation": generation, "lease_token": lease_token,
                "lease_until": lease_until, "attempt": max(1, int(delivery.get("attempt", 0))),
            },
        }]

    if kind == "signals.renew":
        delivery_id, delivery = _owned_delivery(command, state, body)
        _check_generation(view, actor, generation)
        if delivery.get("state") != "processing":
            raise ValueError("only a processing delivery can renew its lease")
        lease_token = body.get("lease_token")
        if not lease_token or lease_token != delivery.get("lease_token"):
            raise PermissionError("lease token does not own this delivery")
        old_until = _time(delivery.get("lease_until"), "delivery.lease_until")
        if old_until <= now:
            raise ValueError("delivery lease expired; acquire a new processing lease")
        lease_seconds = _seconds(body.get("lease_seconds", 900), "lease_seconds")
        return [{
            "kind": "signals.lease_renewed",
            "body": {
                "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                "recipient": actor, "generation": generation, "lease_token": lease_token,
                "lease_until": (now + timedelta(seconds=lease_seconds)).isoformat(),
            },
        }]

    if kind == "signals.complete":
        delivery_id, delivery = _owned_delivery(command, state, body)
        _check_generation(view, actor, generation)
        if delivery.get("state") == "completed":
            return []
        ack_with_result = bool(body.get("ack_with_result", False))
        summary = body.get("summary", "")
        if not isinstance(summary, str) or len(summary) > MAX_SUMMARY_CHARS:
            raise ValueError(f"summary must be a string of at most {MAX_SUMMARY_CHARS} characters")
        evidence = _evidence(body["evidence"], project) if "evidence" in body else None
        if ack_with_result and delivery.get("state") in {"pending", "received"}:
            lease_token = body.get("lease_token") or f"signals-batch:{command_id}"
            batch_events: list[dict[str, Any]] = []
            if delivery.get("state") == "pending":
                batch_events.append({
                    "kind": "signals.received",
                    "body": {
                        "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                        "recipient": actor, "generation": generation, "receipt_id": command_id,
                        "received_at": command["at"], "attempt": max(1, int(delivery.get("attempt", 0))),
                    },
                })
            batch_events.append({
                "kind": "signals.processing",
                "body": {
                    "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                    "recipient": actor, "generation": generation, "lease_token": lease_token,
                    "lease_until": (now + timedelta(seconds=60)).isoformat(),
                    "attempt": max(1, int(delivery.get("attempt", 0))),
                },
            })
            batch_events.append({
                "kind": "signals.completed",
                "body": {
                    "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                    "recipient": actor, "generation": generation, "lease_token": lease_token,
                    "completed_at": command["at"], "summary": summary, "evidence": evidence,
                },
            })
            return batch_events
        if delivery.get("state") != "processing":
            raise ValueError("delivery must be processing before it can be completed")
        if not body.get("lease_token") or body.get("lease_token") != delivery.get("lease_token"):
            raise PermissionError("lease token does not own this delivery")
        if _time(delivery.get("lease_until"), "delivery.lease_until") <= now:
            raise ValueError("delivery lease expired before completion")
        return [{
            "kind": "signals.completed",
            "body": {
                "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                "recipient": actor, "generation": generation, "lease_token": body["lease_token"],
                "completed_at": command["at"], "summary": summary, "evidence": evidence,
            },
        }]

    if kind == "signals.fail":
        delivery_id, delivery = _owned_delivery(command, state, body)
        _check_generation(view, actor, generation)
        if delivery.get("state") not in {"received", "processing"}:
            raise ValueError("only a received or processing delivery can be failed")
        if delivery.get("state") == "processing":
            if body.get("lease_token") != delivery.get("lease_token"):
                raise PermissionError("lease token does not own this delivery")
            if _time(delivery.get("lease_until"), "delivery.lease_until") <= now:
                raise ValueError("processing lease expired; use signals.retry after reconciliation")
        reason = body.get("reason", "")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 4096:
            raise ValueError("failure reason must be a non-empty string of at most 4096 characters")
        return [{
            "kind": "signals.failed",
            "body": {
                "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                "recipient": actor, "generation": generation, "failed_at": command["at"], "reason": reason,
            },
        }]

    if kind == "signals.retry":
        delivery_id = body.get("delivery_id")
        if not isinstance(delivery_id, str) or not delivery_id:
            raise ValueError("delivery_id is required")
        delivery = _delivery(state, delivery_id)
        if delivery.get("project") != command["project"]:
            raise PermissionError("delivery belongs to a different project")
        message = messages.get(delivery.get("message_id")) or {}
        principal = command.get("principal") or {}
        role = principal.get("role") if isinstance(principal, dict) else None
        is_recipient = delivery.get("recipient") == actor
        is_authorized_retrier = is_recipient or message.get("sender") == actor or role in {"owner", "carrier", "supervisor"}
        if not is_authorized_retrier:
            raise PermissionError("only the recipient, message sender, owner, carrier, or supervisor may schedule a retry")
        if is_recipient:
            _check_generation(view, actor, generation)
        if delivery.get("state") != "failed":
            raise ValueError("delivery must be failed before it can be retried")
        old_attempt = int(delivery.get("attempt", 0))
        if old_attempt >= MAX_ATTEMPTS:
            raise ValueError("delivery retry limit reached")
        proof = _evidence(body.get("evidence"), project)
        if proof["outcome"] != "not_received":
            raise ValueError("retry requires recipient/provider evidence with outcome not_received")
        return [{
            "kind": "signals.retry_scheduled",
            "body": {
                "project": project, "message_id": delivery["message_id"], "delivery_id": delivery_id,
                "recipient": delivery.get("recipient"), "generation": generation, "attempt": old_attempt + 1,
                "scheduled_at": command["at"], "evidence": proof,
            },
        }]

    raise ValueError(f"unsupported signals command {kind!r}")


def _empty_state() -> dict[str, Any]:
    return {
        "project": None,
        "messages": {},
        "deliveries": {},
        "message_order": [],
        "delivery_order": [],
        "logical_index": {},
        "outbound": {},
        "conflicts": [],
    }


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Apply one fact to a project-local signals projection."""
    next_state = deepcopy(state) if state else _empty_state()
    kind = event.get("kind")
    if not isinstance(kind, str) or not kind.startswith("signals."):
        return next_state
    body = event.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("event.body must be an object")
    project = event.get("project", body.get("project"))
    if not isinstance(project, str) or not project:
        raise ValueError("signals event project is required")
    if body.get("project", project) != project:
        raise PermissionError("event body project does not match event scope")
    if next_state["project"] is None:
        next_state["project"] = project
    elif next_state["project"] != project:
        raise PermissionError("cannot reduce events from different projects into one signals state")
    seq = event.get("seq", 0)

    if kind == "signals.published":
        message_id = body.get("message_id")
        if not message_id:
            raise ValueError("published event requires message_id")
        if message_id not in next_state["messages"]:
            message = deepcopy(body)
            message["seq"] = seq
            next_state["messages"][message_id] = message
            next_state["message_order"].append(message_id)
            logical_id = body.get("logical_id")
            if logical_id:
                next_state.setdefault("logical_index", {})[logical_id] = {
                    "message_id": message_id,
                    "content_sha256": body.get("content_sha256"),
                }
        return next_state

    if kind == "signals.conflict_recorded":
        next_state.setdefault("conflicts", []).append({**deepcopy(body), "seq": seq})
        return next_state

    if kind == "signals.outbound_recorded":
        delivery_id = body.get("source_delivery_id")
        delivery = next_state["deliveries"].get(delivery_id)
        if delivery is None or delivery.get("project") != project:
            raise KeyError(f"unknown outbound source delivery {delivery_id}")
        next_state.setdefault("outbound", {})[delivery_id] = {**deepcopy(body), "seq": seq}
        return next_state

    if kind == "signals.delivery_queued":
        delivery_id = body.get("delivery_id")
        message_id = body.get("message_id")
        if message_id not in next_state["messages"]:
            raise KeyError(f"delivery references unknown message {message_id}")
        if not delivery_id:
            raise ValueError("delivery_queued event requires delivery_id")
        if delivery_id not in next_state["deliveries"]:
            delivery = deepcopy(body)
            delivery["seq"] = seq
            next_state["deliveries"][delivery_id] = delivery
            next_state["delivery_order"].append(delivery_id)
        return next_state

    if kind in {
        "signals.received", "signals.processing", "signals.lease_renewed",
        "signals.completed", "signals.failed", "signals.retry_scheduled",
    }:
        delivery_id = body.get("delivery_id")
        delivery = next_state["deliveries"].get(delivery_id)
        if delivery is None:
            raise KeyError(f"unknown delivery {delivery_id}")
        if delivery.get("project") != project:
            raise PermissionError("delivery event crosses project scope")
        if body.get("message_id") != delivery.get("message_id"):
            raise ValueError("delivery event message_id mismatch")
        if kind == "signals.received":
            delivery.update(state="received", recipient=body["recipient"], generation=body["generation"],
                            attempt=body["attempt"], receipt_id=body["receipt_id"], received_at=body["received_at"])
        elif kind == "signals.processing":
            delivery.update(state="processing", recipient=body["recipient"], generation=body["generation"],
                            attempt=body["attempt"], lease_token=body["lease_token"], lease_until=body["lease_until"])
        elif kind == "signals.lease_renewed":
            if delivery.get("state") != "processing" or delivery.get("lease_token") != body.get("lease_token"):
                raise ValueError("lease renewal does not match active processing lease")
            delivery["lease_until"] = body["lease_until"]
        elif kind == "signals.completed":
            if delivery.get("state") != "processing" or delivery.get("lease_token") != body.get("lease_token"):
                raise ValueError("completion does not match active processing lease")
            delivery.update(state="completed", completed_at=body["completed_at"], summary=body["summary"],
                            evidence=deepcopy(body.get("evidence")))
            if body.get("resolution_message_id"):
                delivery["resolution_message_id"] = body["resolution_message_id"]
            delivery.pop("lease_until", None)
            delivery.pop("lease_token", None)
            # F8 bound: fold completed engine-origin deliveries beyond the newest 2,000 into counters
            # (never folding pending/received/processing or agent/owner-origin messages).
            _fold_completed_engine_deliveries(next_state, keep=2000)
        elif kind == "signals.failed":
            delivery.update(state="failed", failed_at=body["failed_at"], failure=body["reason"],
                            recipient=body["recipient"], generation=body["generation"])
            delivery.pop("lease_until", None)
            delivery.pop("lease_token", None)
        else:
            delivery.update(state="pending", attempt=body["attempt"], retry_scheduled_at=body["scheduled_at"],
                            retry_evidence=deepcopy(body["evidence"]))
            delivery.pop("lease_until", None)
            delivery.pop("lease_token", None)
        return next_state

    return next_state


def _fold_completed_engine_deliveries(state: dict[str, Any], *, keep: int = 2000) -> None:
    """Keep signals projection bounded by folding old completed engine-origin dispatch deliveries."""
    deliveries = state.get("deliveries")
    messages = state.get("messages")
    order = state.get("delivery_order")
    if not isinstance(deliveries, dict) or not isinstance(messages, dict) or not isinstance(order, list):
        return
    if len(order) <= keep:
        return
    engine_done: list[str] = []
    for did in order:
        d = deliveries.get(did)
        if not isinstance(d, dict) or d.get("state") != "completed":
            continue
        mid = d.get("message_id")
        msg = messages.get(mid) if isinstance(mid, str) else None
        if isinstance(msg, dict) and msg.get("origin") == "engine":
            engine_done.append(did)
    excess = len(engine_done) - keep
    if excess <= 0:
        return
    to_fold = set(engine_done[:excess])
    folded_mids: set[str] = set()
    for did in to_fold:
        d = deliveries.pop(did, None)
        if isinstance(d, dict) and isinstance(d.get("message_id"), str):
            folded_mids.add(d["message_id"])
    state["delivery_order"] = [did for did in order if did not in to_fold]
    # Remove messages that have no remaining live deliveries
    referenced_mids = {d.get("message_id") for d in deliveries.values() if isinstance(d, dict)}
    drop_mids = folded_mids - referenced_mids
    for mid in drop_mids:
        messages.pop(mid, None)
    if drop_mids and isinstance(state.get("message_order"), list):
        state["message_order"] = [mid for mid in state["message_order"] if mid not in drop_mids]
    state["folded_engine_deliveries"] = int(state.get("folded_engine_deliveries", 0)) + len(to_fold)


def page(state: dict[str, Any], *, after: int = 0, limit: int = 100) -> dict[str, Any]:
    """Return an immutable-sequence page of messages; cursor is the last event seq."""
    return _page(state, "messages", "message_order", after=after, limit=limit)


def page_deliveries(
    state: dict[str, Any], *, after: int = 0, limit: int = 100, recipient: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Return a chronological page of per-recipient delivery attempts."""
    _check_page_bounds(after, limit)
    records = state.get("deliveries", {})
    rows = [
        deepcopy(records[item]) for item in state.get("delivery_order", [])
        if item in records and records[item].get("seq", 0) > after
        and (recipient is None or records[item].get("recipient") == recipient)
        and (status is None or records[item].get("state") == status)
    ]
    rows.sort(key=lambda item: item.get("seq", 0))
    selected = rows[:limit]
    next_cursor = selected[-1].get("seq", after) if selected else after
    return {"items": selected, "next_cursor": next_cursor, "has_more": len(rows) > limit}


def backlog(state: dict[str, Any], *, recipient: str | None = None) -> list[dict[str, Any]]:
    """Return pending deliveries by priority, with progress ahead of background work."""
    messages = state.get("messages", {})
    rows = []
    for delivery_id in state.get("delivery_order", []):
        delivery = state.get("deliveries", {}).get(delivery_id)
        if not delivery or delivery.get("state") != "pending":
            continue
        if recipient is not None and delivery.get("recipient") != recipient:
            continue
        message = messages.get(delivery.get("message_id"), {})
        rows.append({
            "delivery": deepcopy(delivery),
            "message": deepcopy(message),
        })
    rows.sort(key=lambda item: (-int(item["message"].get("priority", 0)), item["delivery"].get("seq", 0)))
    return rows


def _page(state: dict[str, Any], key: str, order_key: str, *, after: int, limit: int) -> dict[str, Any]:
    _check_page_bounds(after, limit)
    records = state.get(key, {})
    rows = [deepcopy(records[item]) for item in state.get(order_key, []) if item in records and records[item].get("seq", 0) > after]
    rows.sort(key=lambda item: item.get("seq", 0))
    selected = rows[:limit]
    next_cursor = selected[-1].get("seq", after) if selected else after
    return {"items": selected, "next_cursor": next_cursor, "has_more": len(rows) > limit}


def _check_page_bounds(after: int, limit: int) -> None:
    if not isinstance(after, int) or isinstance(after, bool) or after < 0:
        raise ValueError("after cursor must be a non-negative integer")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
        raise ValueError("limit must be an integer from 1 to 500")


__all__ = ["backlog", "decide", "page", "page_deliveries", "reduce"]
