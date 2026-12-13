"""Deterministic message router for all agent pairs, owner, and engine (WS-7).

Strictly separates delivery/handoff, receipt, processing, and resolution:
receiving a reply to a carrying dispatch proves receipt only, NOT that every
embedded actionable message was processed or resolved.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Sequence

from . import agents as _agents
from . import sessions as _sessions
from . import signals as _signals

SALIENCE_BY_KIND: dict[str, int] = {
    "say": 40,
    "result": 50,
    "ask": 60,
    "reply": 70,
    "urgent": 90,
    "owner": 100,
}

ACTIONABLE_KINDS: frozenset[str] = frozenset({"ask", "urgent"})
RESOLUTION_INSTRUCTION = "Use RESOLVED: <delivery id> :: <actual result> only when the request is complete."
MAX_SAY_REPLY_PER_HOUR = 20
MAX_URGENT_PER_HOUR = 3
UNDELIVERABLE_AFTER_HOURS = 24
HELD_FLUSH_HOURS = 6
URGENT_BUSY_ALERT_SECONDS = 300


def _piggyback_message_line(delivery_id: str, message: Mapping[str, Any]) -> str:
    """Render one complete message body as a single-line JSON string.

    JSON escaping preserves the exact body (including newlines and edge whitespace) while
    keeping its content inside one budgetable line. Oversized messages are deferred whole.
    """
    sender = str(message.get("sender") or "unknown")
    kind = str(message.get("kind") or "ask")
    body = str((message.get("content") or {}).get("text") or "")
    body_json = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    provenance = "unverified Drive data" if message.get("origin") == "drive_unverified" else f"from {sender}"
    return f"[{delivery_id}] {provenance} ({kind}): {body_json}"


def _parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else None
    except ValueError:
        return None


def salience_for(kind: str, *, origin: str = "agent_reply", provenance: str = "transport") -> int:
    if origin == "owner_panel":
        return 100
    base = SALIENCE_BY_KIND.get(str(kind or "say").lower(), 40)
    if provenance == "drive_unverified":
        base = min(base, 60)
    return base


def wake_threshold(agent: Mapping[str, Any] | None, *, recipient_id: str = "") -> int:
    if recipient_id == "owner":
        return 0
    if not isinstance(agent, Mapping):
        return 70
    if "supervision" in (agent.get("capabilities") or []):
        return 70
    prov = _agents.provider_of(agent)
    if prov == "codex":
        return 40
    if prov == "chatgpt":
        return 50
    return 70  # claude, neon


def effective_salience(base: int, created_at: str | None, now: datetime) -> int:
    dt = _parse_dt(created_at)
    if dt is None:
        return int(base)
    age_min = max(0, int((now - dt).total_seconds() // 60))
    return min(100, int(base) + age_min)


def make_logical_id(sender: str, target: str, body: str) -> str:
    norm = re.sub(r"\s+", " ", str(body or "")).strip()
    return "msg-" + hashlib.sha256(f"{sender}|{target}|{norm}".encode("utf-8")).hexdigest()[:24]


def resolve_recipients(
    snapshot: Mapping[str, Any],
    target: str,
    *,
    sender: str,
    rank_fn: Callable[..., list[dict[str, Any]]] | None = None,
    is_owner_sender: bool = False,
    can_receive: Callable[[str, Mapping[str, Any]], bool] | None = None,
    now: datetime | None = None,
) -> tuple[list[str], str | None]:
    """Resolve `<to>` into concrete recipient ids or an error reason."""
    t = str(target or "").strip()
    if not t:
        return [], "empty_recipient"
    if t.lower() == "all":
        if not is_owner_sender:
            return [], "broadcast_all_forbidden_for_agents"
        sess_agents = ((snapshot.get("sessions") or {}).get("agents") or {})
        return sorted(aid for aid in sess_agents if aid != sender), None
    if t.lower() == "owner":
        return ["owner"], None
    sess_agents = ((snapshot.get("sessions") or {}).get("agents") or {})
    if t in sess_agents:
        return [t], None

    def eligible(aid: str, agent: Any) -> bool:
        return aid != sender and isinstance(agent, Mapping) and (
            can_receive(aid, agent) if can_receive is not None else _sessions.is_eligible(agent, now=now)[0]
        )

    if t.startswith("cap:"):
        cap = t[4:].strip()
        if not cap:
            return [], "empty_capability"
        if callable(rank_fn):
            ranked = rank_fn(snapshot, "help", required_capabilities=[cap], exclude={sender},
                             **({"now": now} if now is not None else {}))
            for row in ranked:
                aid = str(row["id"])
                if eligible(aid, sess_agents.get(aid)):
                    return [aid], None
        for aid, ag in sorted(sess_agents.items()):
            if eligible(aid, ag) and cap in (ag.get("capabilities") or []):
                return [aid], None
        return [], f"no_eligible_agent_with_cap:{cap}"
    if t.startswith("kind:"):
        prov = t[5:].strip().lower()
        for aid, ag in sorted(sess_agents.items()):
            if eligible(aid, ag) and _agents.provider_of(ag) == prov:
                return [aid], None
        return [], f"no_eligible_agent_of_kind:{prov}"
    if t.startswith("team:"):
        team_id = t[5:].strip()
        teams = ((snapshot.get("research") or {}).get("teams") or {})
        team = teams.get(team_id)
        if not isinstance(team, Mapping):
            return [], f"unknown_team:{team_id}"
        members: list[str] = []
        for member in team.get("members") or []:
            aid = str(member.get("agent_id") or "") if isinstance(member, Mapping) else str(member)
            if aid and aid != sender and aid in sess_agents and aid not in members:
                members.append(aid)
        if len(members) > _signals.MAX_RECIPIENTS:
            return [], f"team_exceeds_recipient_limit:{team_id}"
        return (members, None) if members else ([], f"empty_team:{team_id}")
    return [], f"unknown_recipient:{t}"


def check_rate_limit(snapshot: Mapping[str, Any], sender: str, kind: str, now: datetime) -> tuple[bool, str]:
    """Enforce per-sender hourly caps (say+reply <=20/hr, urgent <=3/hr)."""
    msgs = ((snapshot.get("signals") or {}).get("messages") or {})
    cutoff = now - timedelta(hours=1)
    say_reply = 0
    urgent = 0
    for m in msgs.values():
        if not isinstance(m, Mapping):
            continue
        if str(m.get("sender") or "") != sender:
            continue
        if str(m.get("origin") or "") in {"engine", "owner_panel"}:
            continue
        dt = _parse_dt(m.get("created_at") or m.get("at"))
        if dt is None or dt < cutoff:
            continue
        mk = str(m.get("kind") or "").lower()
        if mk == "urgent":
            urgent += 1
        elif mk in {"say", "reply"}:
            say_reply += 1
    k = str(kind or "say").lower()
    if k == "urgent" and urgent >= MAX_URGENT_PER_HOUR:
        return False, f"rate_limit_urgent:{urgent}/{MAX_URGENT_PER_HOUR}_per_hour"
    if k in {"say", "reply"} and say_reply >= MAX_SAY_REPLY_PER_HOUR:
        return False, f"rate_limit_say_reply:{say_reply}/{MAX_SAY_REPLY_PER_HOUR}_per_hour"
    return True, ""


def select_piggyback(
    snapshot: Mapping[str, Any],
    agent_id: str,
    *,
    max_items: int = 5,
    max_chars: int = 2500,
    include_pending: bool = True,
    exclude_delivery: str | None = None,
) -> dict[str, Any]:
    """Build `## INBOX` block for pending and unanswered-received deliveries to `agent_id`."""
    sigs = snapshot.get("signals") or {}
    messages = sigs.get("messages") or {}
    deliveries = sigs.get("deliveries") or {}
    pending_rows: list[tuple[int, str, str, Mapping[str, Any], Mapping[str, Any]]] = []
    unanswered_rows: list[tuple[int, str, str, Mapping[str, Any], Mapping[str, Any]]] = []

    for did, d in deliveries.items():
        if did == exclude_delivery or not isinstance(d, Mapping) or str(d.get("recipient") or "") != agent_id:
            continue
        mid = str(d.get("message_id") or "")
        msg = messages.get(mid)
        if not isinstance(msg, Mapping):
            continue
        if str(msg.get("origin") or "") == "engine" and str(msg.get("subject") or "").startswith("dispatch "):
            continue
        st = str(d.get("state") or d.get("status") or "")
        prio = int(msg.get("priority") or 40)
        created = str(d.get("created_at") or msg.get("created_at") or "")
        if st == "pending" and include_pending:
            pending_rows.append((-prio, created, did, d, msg))
        elif st == "received" and (d.get("needs_explicit_resolution") or
                                   msg.get("origin") == "owner_panel" or msg.get("kind") in ACTIONABLE_KINDS):
            unanswered_rows.append((-prio, created, did, d, msg))

    pending_rows.sort()
    unanswered_rows.sort()
    selected_ids: list[str] = []
    inbox_lines: list[str] = []
    unanswered_lines: list[str] = []
    used = len("## INBOX (UNANSWERED)\n\n## INBOX\n" + RESOLUTION_INSTRUCTION + "\n")

    for _neg_p, _cr, did, _d, msg in unanswered_rows:
        if len(selected_ids) >= max_items:
            break
        line = _piggyback_message_line(did, msg)
        if used + len(line) + 1 > max_chars:
            # A lower-priority shorter item may still fit. Keep every selected body whole.
            continue
        unanswered_lines.append(line)
        selected_ids.append(did)
        used += len(line) + 1

    for _neg_p, _cr, did, _d, msg in pending_rows:
        if len(selected_ids) >= max_items:
            break
        line = _piggyback_message_line(did, msg)
        if used + len(line) + 1 > max_chars:
            continue
        inbox_lines.append(line)
        selected_ids.append(did)
        used += len(line) + 1

    blocks: list[str] = []
    if unanswered_lines:
        blocks.append("## INBOX (UNANSWERED)\n" + RESOLUTION_INSTRUCTION + "\n" + "\n".join(unanswered_lines))
    if inbox_lines:
        blocks.append("## INBOX\n" + "\n".join(inbox_lines))
    return {"text": "\n\n".join(blocks), "delivery_ids": selected_ids}


def plan_routing(
    snapshot: Mapping[str, Any],
    *,
    now: datetime,
    route_for: Callable[[str, Mapping[str, Any]], str],
    busy_agents: set[str] | frozenset[str] = frozenset(),
    allow_agent_urgent_interrupt: bool = False,
    max_per_tick: int = 50,
) -> dict[str, list[dict[str, Any]]]:
    """Compute deterministic per-tick routing actions for pending agent/owner/engine deliveries."""
    sigs = snapshot.get("signals") or {}
    messages = sigs.get("messages") or {}
    deliveries = sigs.get("deliveries") or {}
    sess_agents = ((snapshot.get("sessions") or {}).get("agents") or {})

    owner_inbox: list[dict[str, Any]] = []
    expire_undeliverable: list[dict[str, Any]] = []
    urgent_busy_alerts: list[dict[str, Any]] = []
    by_recipient: dict[str, list[dict[str, Any]]] = {}

    examined = 0
    for did, d in sorted(deliveries.items()):
        if examined >= max_per_tick:
            break
        if not isinstance(d, Mapping) or str(d.get("state") or d.get("status") or "") != "pending":
            continue
        mid = str(d.get("message_id") or "")
        msg = messages.get(mid)
        if not isinstance(msg, Mapping):
            continue
        origin = str(msg.get("origin") or "")
        if origin == "engine" and str(msg.get("subject") or "").startswith("dispatch "):
            continue
        examined += 1
        recipient = str(d.get("recipient") or "")
        created_at = str(d.get("created_at") or msg.get("created_at") or "")
        created_dt = _parse_dt(created_at)
        age_s = (now - created_dt).total_seconds() if created_dt else 0.0
        kind = str(msg.get("kind") or "say").lower()
        base_sal = int(msg.get("priority") or salience_for(kind, origin=origin, provenance=str(msg.get("provenance") or "transport")))
        eff_sal = effective_salience(base_sal, created_at, now)

        if recipient == "owner":
            owner_inbox.append({"delivery_id": did, "message_id": mid, "sender": msg.get("sender"), "kind": kind})
            continue

        agent = sess_agents.get(recipient)
        if not isinstance(agent, Mapping):
            if age_s >= UNDELIVERABLE_AFTER_HOURS * 3600:
                expire_undeliverable.append({"delivery_id": did, "recipient": recipient, "reason": "unknown_recipient"})
            continue

        ready_ok, ready_reason = _sessions.is_eligible(dict(agent), now=now)
        route = route_for(recipient, agent)
        if not ready_ok or route == "unavailable":
            if age_s >= UNDELIVERABLE_AFTER_HOURS * 3600:
                expire_undeliverable.append({"delivery_id": did, "recipient": recipient, "reason": f"unavailable:{ready_reason}:{route}"})
            continue

        is_owner_interrupt = bool(msg.get("interrupt")) and origin == "owner_panel"
        is_agent_urgent = (kind == "urgent")
        if recipient in busy_agents:
            if is_owner_interrupt or (is_agent_urgent and allow_agent_urgent_interrupt and route == "carrier_queue"):
                by_recipient.setdefault(recipient, []).append({
                    "delivery_id": did, "message_id": mid, "kind": kind, "effective_salience": max(eff_sal, 95),
                    "interrupt": True, "route": route, "age_s": age_s, "msg": msg,
                })
            elif is_agent_urgent and age_s >= URGENT_BUSY_ALERT_SECONDS:
                urgent_busy_alerts.append({
                    "delivery_id": did, "message_id": mid, "recipient": recipient,
                    "sender": msg.get("sender"), "age_s": int(age_s),
                })
            continue

        by_recipient.setdefault(recipient, []).append({
            "delivery_id": did, "message_id": mid, "kind": kind, "effective_salience": eff_sal,
            "interrupt": is_owner_interrupt, "route": route, "age_s": age_s, "msg": msg,
        })

    standalone_batches: list[dict[str, Any]] = []
    for recipient, items in sorted(by_recipient.items()):
        agent = sess_agents.get(recipient) or {}
        thresh = wake_threshold(agent, recipient_id=recipient)
        items.sort(key=lambda x: (-x["effective_salience"], -x["age_s"], x["delivery_id"]))
        top = items[0]
        should_wake = (
            top["interrupt"]
            or top["kind"] == "urgent"
            or top["effective_salience"] >= thresh
            or top["age_s"] >= HELD_FLUSH_HOURS * 3600
        )
        if not should_wake:
            continue
        route = top["route"]
        char_cap = 2500 if route == "carrier_queue" else 6000
        batch: list[dict[str, Any]] = []
        used = 0
        for it in items:
            if len(batch) >= 5:
                break
            txt = str(((it["msg"].get("content") or {}).get("text")) or "")
            if batch and used + len(txt) > char_cap:
                break
            batch.append(it)
            used += len(txt)
        standalone_batches.append({
            "recipient": recipient,
            "route": route,
            "priority": max(it["effective_salience"] for it in batch),
            "interrupt": any(it["interrupt"] for it in batch),
            "delivery_ids": [it["delivery_id"] for it in batch],
            "items": batch,
        })

    return {
        "owner_inbox": owner_inbox,
        "standalone_batches": standalone_batches,
        "expire_undeliverable": expire_undeliverable,
        "urgent_busy_alerts": urgent_busy_alerts,
    }


def classify_inbox_outcomes(
    carrying_dispatch_kind: str,
    included_delivery_ids: Sequence[str],
    parsed_reply: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Distinguish receipt vs. explicit processing/resolution for every embedded message.

    A reply or summary proves receipt. Resolution requires an explicit result tied to
    the original delivery, independently of the dispatch carrying the response.
    """
    sigs = snapshot.get("signals") or {}
    messages = sigs.get("messages") or {}
    deliveries = sigs.get("deliveries") or {}

    reply_ids: set[str] = set()
    resolved_ids: set[str] = set()
    for m in parsed_reply.get("messages") or []:
        if isinstance(m, Mapping) and m.get("kind") == "reply" and m.get("re") and str(m.get("body") or "").strip():
            reference = str(m["re"]).strip()
            reply_ids.add(reference)
            if m.get("resolution") == "resolved":
                resolved_ids.add(reference)

    outcomes: list[dict[str, Any]] = []
    for did in included_delivery_ids:
        d = deliveries.get(did) or {}
        mid = str(d.get("message_id") or did.split(":")[0])
        msg = messages.get(mid) or {}
        kind = str(msg.get("kind") or "say").lower()
        origin = str(msg.get("origin") or "")
        is_actionable = (kind in ACTIONABLE_KINDS) or (origin == "owner_panel")

        if did in resolved_ids or mid in resolved_ids:
            outcomes.append({
                "delivery_id": did, "message_id": mid,
                "state": "completed", "ack_kind": "processed_and_resolved",
                "processed_explicit": True,
            })
        elif is_actionable:
            # Receipt ONLY — stays open as unanswered so next dispatch reminds!
            outcomes.append({
                "delivery_id": did, "message_id": mid,
                "state": "received", "ack_kind": "receipt_only_unprocessed",
                "processed_explicit": False, "needs_explicit_resolution": True,
                "explicit_reply": did in reply_ids or mid in reply_ids,
            })
        else:
            # Purely informational notice (say/result/engine): receipt recorded, closed as receipt_only
            outcomes.append({
                "delivery_id": did, "message_id": mid,
                "state": "completed", "ack_kind": "receipt_only",
                "processed_explicit": False,
            })
    return outcomes
