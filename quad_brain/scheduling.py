"""Project-scoped resource reservations and selective delivery wake decisions.

This domain coordinates shared pool headroom without performing transport I/O.
Every decision uses the trusted command timestamp supplied by the runtime.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import math
from typing import Any, Mapping

from . import sessions as _sessions

POOL_TTL_SECONDS = 300
AGENT_HEALTH_TTL_SECONDS = 300
DEFAULT_RESERVATION_LEASE_SECONDS = 300
MAX_RESERVATION_LEASE_SECONDS = 3600
DEFAULT_WAKE_COOLDOWN_SECONDS = 300
PRIORITY_AGING_SECONDS = 60


class NoReadyWork(Exception):
    """A conditional planning request has no inputs to record."""


def _time(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO 8601 timestamp with an offset")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO 8601 timestamp with an offset") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _envelope(command: dict[str, Any]) -> tuple[str, str, int, str, dict[str, Any], datetime]:
    project = command.get("project")
    actor = command.get("actor")
    command_id = command.get("id")
    generation = command.get("generation")
    if not isinstance(project, str) or not project.strip():
        raise ValueError("command.project is required")
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("command.actor is required")
    if not isinstance(command_id, str) or not command_id.strip():
        raise ValueError("command.id is required")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 1:
        raise ValueError("command.generation must be a positive integer")
    body = command.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("command.body must be an object")
    return project, actor, generation, command_id, body, _time(command.get("at"), "command.at")


def _state(view: dict[str, Any]) -> dict[str, Any]:
    state = view.get("scheduling", {})
    return state if isinstance(state, dict) else {}


def _number(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{name} must be a finite number greater than or equal to {minimum}")
    return number


def _seconds(value: Any, name: str, *, default: int, maximum: int) -> int:
    if value is None:
        value = default
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    return value


def _agents(view: dict[str, Any]) -> list[dict[str, Any]]:
    sessions = view.get("sessions", {})
    raw = sessions.get("agents", {}) if isinstance(sessions, dict) else {}
    if isinstance(raw, dict):
        return [dict(agent, id=agent.get("id", agent_id)) for agent_id, agent in raw.items() if isinstance(agent, dict)]
    if isinstance(raw, list):
        return [dict(agent) for agent in raw if isinstance(agent, dict)]
    return []


def _agent_by_id(view: dict[str, Any], agent_id: str) -> dict[str, Any] | None:
    return next((agent for agent in _agents(view) if agent.get("id", agent.get("agent_id")) == agent_id), None)


def _healthy(agent: dict[str, Any] | None, now: datetime, *, allow_listening: bool = True) -> tuple[bool, str]:
    """Delegate agent eligibility to the single authoritative Sessions rule (E3)."""
    return _sessions.is_eligible(
        agent,
        now=now,
        max_heartbeat_age=AGENT_HEALTH_TTL_SECONDS,
        require_endpoint=True,
        allow_listening=allow_listening,
    )


def _fresh_windows(sample: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    return {name: window for name, window in (sample.get("windows") or {}).items()
            if 0 <= (now - _time(window["observed_at"], "window.observed_at")).total_seconds() <= window["ttl_seconds"]
            and (not window.get("reset_at") or now < _time(window["reset_at"], "window.reset_at"))}


def _pool_status(state: dict[str, Any], pool: str, now: datetime) -> dict[str, Any]:
    sample = state.get("pools", {}).get(pool)
    if sample is None or sample.get("state") == "absent":
        return {"state": "absent", "remaining_units": None, "sampled_at": None}
    if sample.get("windows"):
        fresh = _fresh_windows(sample, now)
        for name, window in sample["windows"].items():
            observed_at = window["observed_at"]
            reset_at = window.get("reset_at")
            if (name not in fresh and reset_at
                    and _time(observed_at, "window.observed_at") <= now < _time(reset_at, "window.reset_at")
                    and float(window["remaining_units"]) <= _pool_charged_units(state, pool, now, observed_at=observed_at)):
                return {"state": "exhausted", "remaining_units": 0.0, "sampled_at": observed_at,
                        "binding_window": name}
        if not fresh:
            return {"state": "stale", "remaining_units": None, "sampled_at": sample["observed_at"]}
        binding = min(fresh, key=lambda name: fresh[name]["remaining_units"])
        return {"state": "fresh", "remaining_units": fresh[binding]["remaining_units"],
                "sampled_at": fresh[binding]["observed_at"], "binding_window": binding}
    observed = _time(sample["observed_at"], "pool.observed_at")
    age = (now - observed).total_seconds()
    ttl = int(sample.get("ttl_seconds", POOL_TTL_SECONDS))
    if age < 0:
        return {"state": "stale", "remaining_units": sample.get("remaining_units"), "sampled_at": sample["observed_at"]}
    if age > ttl:
        return {"state": "stale", "remaining_units": sample.get("remaining_units"), "sampled_at": sample["observed_at"]}
    return {
        "state": "fresh",
        "remaining_units": float(sample["remaining_units"]),
        "sampled_at": sample["observed_at"],
    }


def _active_reservation(reservation: dict[str, Any], now: datetime) -> bool:
    status = reservation.get("state")
    if status in {"handoff_claimed", "handed_off", "ambiguous", "received"}:
        return True
    if status != "reserved":
        return False
    try:
        return _time(reservation.get("lease_until"), "reservation.lease_until") > now
    except ValueError:
        return False


def _pool_charged_units(state: dict[str, Any], pool: str, now: datetime, *, observed_at: str | None = None) -> float:
    """Count live holds and confirmed handoffs since the last telemetry sample."""
    sample = state.get("pools", {}).get(pool, {})
    sample_seq = int(sample.get("seq", 0))
    versions = state.get("profile_pool_sample_versions", {})
    profile_version = versions.get(pool, state.get("profile_pool_sample_version"))
    reservations = state.get("profile_reservations") if isinstance(profile_version, int) else None
    if not isinstance(reservations, dict):
        reservations = state.get("reservations", {})
    charged = 0.0
    for reservation in reservations.values():
        if reservation.get("pool") != pool:
            continue
        status = reservation.get("state")
        if status in {"reserved", "handoff_claimed", "ambiguous"}:
            if _active_reservation(reservation, now):
                charged += float(reservation.get("units", 0))
        elif status in {"handed_off", "received", "completed"}:
            if observed_at is not None:
                charged_at = reservation.get("consumed_at") or reservation.get("reported_at")
                if charged_at is None or _time(charged_at, "reservation.consumed_at") >= _time(observed_at, "window.observed_at"):
                    charged += float(reservation.get("units", 0))
            elif isinstance(profile_version, int):
                if int(reservation.get("pool_sample_version", profile_version)) >= profile_version:
                    charged += float(reservation.get("units", 0))
            elif int(reservation.get("last_report_seq", reservation.get("seq", 0))) > sample_seq:
                charged += float(reservation.get("units", 0))
    return charged


def pool_headroom(view: Mapping[str, Any], pool: str, now: datetime) -> float | None:
    """Uncommitted units of a provider pool: fresh remaining quota minus live reservations
    and handoffs since the sample. None when the quota is unknown (no fresh sample)."""
    state = _state(view)  # type: ignore[arg-type]
    telemetry = _pool_status(state, pool, now)
    return _pool_headroom(state, pool, now, telemetry)


def _pool_headroom(state: dict[str, Any], pool: str, now: datetime, telemetry: Mapping[str, Any]) -> float | None:
    if telemetry["state"] == "exhausted":
        return 0.0
    if telemetry["state"] != "fresh":
        return None
    fresh = _fresh_windows(state.get("pools", {}).get(pool, {}), now)
    if fresh:
        return min(float(window["remaining_units"]) - _pool_charged_units(
            state, pool, now, observed_at=window["observed_at"],
        ) for window in fresh.values())
    return float(telemetry["remaining_units"]) - _pool_charged_units(state, pool, now)


def _active_for_agent(state: dict[str, Any], agent_id: str, now: datetime) -> list[dict[str, Any]]:
    return [
        reservation for reservation in state.get("reservations", {}).values()
        if reservation.get("agent_id") == agent_id and _active_reservation(reservation, now)
    ]


def _signal_data(view: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    signals = view.get("signals", {})
    if not isinstance(signals, dict):
        return {}, {}
    return signals.get("messages", {}), signals.get("deliveries", {})


def _eligible_deliveries(
    view: dict[str, Any], *, now: datetime, delivery_id: str | None = None,
    agent_id: str | None = None, capability: str | None = None, allow_listening: bool = True,
) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    messages, deliveries = _signal_data(view)
    pairs = []
    for delivery in deliveries.values():
        if delivery_id is not None and delivery.get("delivery_id") != delivery_id:
            continue
        if delivery.get("state") != "pending":
            continue
        if agent_id is not None and delivery.get("recipient") != agent_id:
            continue
        message = messages.get(delivery.get("message_id"))
        if not message:
            continue
        agent = _agent_by_id(view, delivery.get("recipient", ""))
        healthy, _ = _healthy(agent, now, allow_listening=allow_listening)
        if not healthy:
            continue
        caps = agent.get("capabilities", [])
        if capability and capability not in caps:
            continue
        pairs.append((delivery, message, agent))
    pairs.sort(key=lambda row: (
        -_effective_priority(row[1], now),
        row[0].get("seq", 0),
        row[0].get("recipient", ""),
    ))
    return pairs


def _effective_priority(message: dict[str, Any], now: datetime) -> int:
    """Age pending messages by one priority point per minute to prevent starvation."""
    base = int(message.get("priority", 0))
    created = message.get("created_at")
    if not created:
        return base
    try:
        age_seconds = max(0.0, (now - _time(created, "message.created_at")).total_seconds())
    except ValueError:
        return base
    return min(100, base + int(age_seconds // PRIORITY_AGING_SECONDS))


def _event(kind: str, body: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "body": body}


def _deferred(project: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    return [_event("scheduling.reservation_deferred", {
        "project": project, "effect_id": body["effect_id"], "pool": body["pool"],
        "delivery_id": body.get("delivery_id"), "reason": body["reason"],
        "telemetry_state": body["telemetry_state"],
    })]


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Return deterministic scheduling facts for one project-scoped command."""
    project, actor, generation, command_id, body, now = _envelope(command)
    state = _state(view)
    kind = command.get("kind")

    if kind == "scheduling.sample":
        pools = body.get("pools", {})
        known = body.get("known_pools", [])
        if not isinstance(pools, dict) or not isinstance(known, list):
            raise ValueError("pools must be an object and known_pools must be a list")
        names = [*known, *pools.keys()]
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("pool ids must be non-empty strings")
        names = list(dict.fromkeys(names))
        events = []
        for pool in names:
            raw = pools.get(pool)
            if raw is None:
                events.append(_event("scheduling.pool_sampled", {
                    "project": project, "pool": pool, "state": "absent",
                    "observed_at": command["at"], "remaining_units": None, "ttl_seconds": POOL_TTL_SECONDS,
                }))
                continue
            if not isinstance(raw, dict):
                raise ValueError(f"pool sample for {pool} must be an object")
            remaining = raw.get("remaining_units")
            if remaining is None:
                events.append(_event("scheduling.pool_sampled", {
                    "project": project, "pool": pool, "state": "absent",
                    "observed_at": command["at"], "remaining_units": None, "ttl_seconds": POOL_TTL_SECONDS,
                }))
                continue
            remaining = _number(remaining, f"{pool}.remaining_units")
            observed_at = raw.get("observed_at", command["at"])
            observed = _time(observed_at, f"{pool}.observed_at")
            if observed > now:
                raise ValueError(f"{pool}.observed_at cannot be in the future")
            ttl = _seconds(raw.get("ttl_seconds"), f"{pool}.ttl_seconds", default=POOL_TTL_SECONDS, maximum=24 * 60 * 60)
            state_name = "fresh" if (now - observed).total_seconds() <= ttl else "stale"
            sample = {"project": project, "pool": pool, "state": state_name,
                      "observed_at": observed.isoformat(), "remaining_units": remaining, "ttl_seconds": ttl}
            if raw.get("window") is not None:
                window = raw["window"]
                if window not in {"5h", "weekly", "credits"} or remaining > 100:
                    raise ValueError("Invalid quota window or percentage")
                replace_windows = raw.get("replace_windows", False)
                if not isinstance(replace_windows, bool) or (replace_windows and window != "weekly"):
                    raise ValueError("Only a confirmed weekly reading can replace previous quota windows")
                reset = _time(raw["reset_at"], f"{pool}.reset_at").isoformat() if raw.get("reset_at") else None
                previous = (state.get("pools", {}).get(pool) or {}).get("windows") or {}
                prior = previous.get(window)
                # A delayed observation must not roll this quota window back.
                if prior is not None and observed < _time(prior["observed_at"], f"{pool}.{window}.observed_at"):
                    continue
                if replace_windows:
                    previous = {name: reading for name, reading in previous.items()
                                if _time(reading["observed_at"], f"{pool}.{name}.observed_at") > observed}
                    sample["replace_windows"] = True
                sample["windows"] = {**previous, window: {
                    "remaining_units": remaining, "observed_at": observed.isoformat(),
                    "ttl_seconds": ttl, "reset_at": reset, "source": str(raw.get("source") or "owner"),
                }}
            else:
                previous = state.get("pools", {}).get(pool)
                if previous and previous.get("observed_at") and observed < _time(previous["observed_at"], f"{pool}.observed_at"):
                    continue
            events.append(_event("scheduling.pool_sampled", sample))
        return events

    if kind == "scheduling.reserve":
        effect_id = body.get("effect_id", command_id)
        pool = body.get("pool")
        if not isinstance(effect_id, str) or not effect_id:
            raise ValueError("effect_id must be a non-empty string")
        if not isinstance(pool, str) or not pool.strip():
            raise ValueError("pool is required")
        units = _number(body.get("units", 1), "units", minimum=0.000000001)
        lease_seconds = _seconds(body.get("lease_seconds"), "lease_seconds",
                                 default=DEFAULT_RESERVATION_LEASE_SECONDS, maximum=MAX_RESERVATION_LEASE_SECONDS)
        delivery_id = body.get("delivery_id")
        if delivery_id is not None and (not isinstance(delivery_id, str) or not delivery_id):
            raise ValueError("delivery_id must be a non-empty string")
        requested_agent = body.get("agent_id")
        if requested_agent is not None and (not isinstance(requested_agent, str) or not requested_agent):
            raise ValueError("agent_id must be a non-empty string")
        capability = body.get("capability")
        if capability is not None and not isinstance(capability, str):
            raise ValueError("capability must be a string")
        existing = state.get("reservations", {}).get(effect_id)
        if existing is not None:
            if existing.get("project") != project:
                raise PermissionError("effect id already belongs to another project")
            return []

        telemetry = _pool_status(state, pool, now)
        if telemetry["state"] != "fresh":
            return _deferred(project, {
                "effect_id": effect_id, "pool": pool, "delivery_id": delivery_id,
                "reason": f"pool_telemetry_{telemetry['state']}", "telemetry_state": telemetry["state"],
            })

        control = view.get("control", {})
        current_epoch = control.get("epoch", 0) if isinstance(control, dict) else 0
        epoch = body.get("epoch", current_epoch)
        if not isinstance(current_epoch, int) or isinstance(current_epoch, bool) or current_epoch < 0:
            raise ValueError("control epoch must be a non-negative integer")
        if epoch != current_epoch:
            raise ValueError("reservation epoch must match the current project control epoch")

        candidates: list[tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]] = []
        if delivery_id is not None:
            pairs = _eligible_deliveries(
                view, now=now, delivery_id=delivery_id, agent_id=requested_agent, capability=capability,
            )
            candidates.extend((delivery, message, agent) for delivery, message, agent in pairs)
            if not candidates:
                _, deliveries = _signal_data(view)
                known = deliveries.get(delivery_id)
                if known is None:
                    raise KeyError(f"unknown delivery {delivery_id}")
                if known.get("project") != project:
                    raise PermissionError("delivery belongs to a different project")
                return _deferred(project, {
                    "effect_id": effect_id, "pool": pool, "delivery_id": delivery_id,
                    "reason": "delivery_not_pending_or_recipient_not_healthy", "telemetry_state": "fresh",
                })
        elif requested_agent is not None:
            agent = _agent_by_id(view, requested_agent)
            healthy, reason = _healthy(agent, now)
            if healthy and (not capability or capability in agent.get("capabilities", [])):
                candidates.append((None, None, agent))
            else:
                return _deferred(project, {
                    "effect_id": effect_id, "pool": pool, "delivery_id": None,
                    "reason": reason if not healthy else "agent_capability_mismatch", "telemetry_state": "fresh",
                })
        else:
            pairs = _eligible_deliveries(view, now=now, capability=capability)
            candidates.extend((delivery, message, agent) for delivery, message, agent in pairs)
            if not candidates and capability:
                for agent in _agents(view):
                    healthy, _ = _healthy(agent, now)
                    if healthy and capability in agent.get("capabilities", []):
                        candidates.append((None, None, agent))
        candidates = [
            row for row in candidates
            if row[2].get("pool", row[2].get("provider_pool", pool)) == pool
        ]
        caller_capacity = body.get("capacity_managed_by_caller") is True
        available_candidates = []
        for row in candidates:
            candidate_agent_id = row[2].get("id", row[2].get("agent_id", ""))
            max_concurrent = row[2].get("max_concurrent", 1)
            if not isinstance(max_concurrent, int) or isinstance(max_concurrent, bool) or max_concurrent < 1:
                max_concurrent = 1
            if caller_capacity or len(_active_for_agent(state, candidate_agent_id, now)) < max_concurrent:
                available_candidates.append(row)
        candidates = available_candidates
        if not candidates:
            return _deferred(project, {
                "effect_id": effect_id, "pool": pool, "delivery_id": delivery_id,
                "reason": "agent_capacity_reserved" if requested_agent else "no_healthy_agent_for_pool",
                "telemetry_state": "fresh",
            })
        reservations = state.get("reservations", {})
        candidates.sort(key=lambda row: (
            len(_active_for_agent(state, row[2].get("id", row[2].get("agent_id", "")), now)),
            -_effective_priority(row[1], now) if row[1] else 0,
            row[0].get("seq", 0) if row[0] else 0,
            row[2].get("id", row[2].get("agent_id", "")),
        ))
        selected_delivery, message, agent = candidates[0]
        selected_agent_id = agent.get("id", agent.get("agent_id"))
        selected_delivery_id = selected_delivery.get("delivery_id") if selected_delivery else None

        for old in reservations.values():
            if selected_delivery_id and old.get("delivery_id") == selected_delivery_id and _active_reservation(old, now):
                return _deferred(project, {
                    "effect_id": effect_id, "pool": pool, "delivery_id": selected_delivery_id,
                    "reason": "delivery_already_reserved", "telemetry_state": "fresh",
                })
        headroom = _pool_headroom(state, pool, now, telemetry)
        remaining = float(telemetry["remaining_units"])
        if headroom is None or units > headroom:
            return _deferred(project, {
                "effect_id": effect_id, "pool": pool, "delivery_id": selected_delivery_id,
                "reason": "shared_pool_headroom_reserved", "telemetry_state": "fresh",
            })
        active_agent_work = len(_active_for_agent(state, selected_agent_id, now))
        max_concurrent = agent.get("max_concurrent", 1)
        if not isinstance(max_concurrent, int) or isinstance(max_concurrent, bool) or max_concurrent < 1:
            max_concurrent = 1
        if active_agent_work >= max_concurrent and not caller_capacity:
            return _deferred(project, {
                "effect_id": effect_id, "pool": pool, "delivery_id": selected_delivery_id,
                "reason": "agent_capacity_reserved", "telemetry_state": "fresh",
            })
        lease_until = (now + timedelta(seconds=lease_seconds)).isoformat()
        claimant_generation = generation
        is_listener = agent.get("listening") is True or str(agent.get("activity", "")).casefold() == "listening"
        return [_event("scheduling.reserved", {
            "project": project,
            "effect_id": effect_id,
            "pool": pool,
            "units": units,
            "remaining_units_at_reserve": remaining,
            "delivery_id": selected_delivery_id,
            "message_id": message.get("message_id") if message else None,
            "message_priority": message.get("priority") if message else None,
            "effective_priority": _effective_priority(message, now) if message else None,
            "agent_id": selected_agent_id,
            "agent_generation": agent["generation"],
            "needs_wake": not is_listener,
            "claimant": actor,
            "claimant_generation": claimant_generation,
            "epoch": epoch,
            "lease_token": f"reservation:{effect_id}:{claimant_generation}",
            "lease_until": lease_until,
            "reserved_at": command["at"],
            "telemetry_state": telemetry["state"],
            **({"pool_sample_version": body["_profile_pool_sample_version"]}
               if isinstance(body.get("_profile_pool_sample_version"), int)
               and not isinstance(body.get("_profile_pool_sample_version"), bool) else {}),
        })]

    if kind == "scheduling.renew":
        effect_id = body.get("effect_id")
        if not isinstance(effect_id, str) or not effect_id:
            raise ValueError("effect_id is required")
        reservation = state.get("reservations", {}).get(effect_id)
        if reservation is None:
            raise KeyError(f"unknown effect {effect_id}")
        if reservation.get("project") != project:
            raise PermissionError("effect belongs to a different project")
        if reservation.get("claimant") != actor or reservation.get("claimant_generation") != generation:
            raise PermissionError("only the current reservation claimant generation can renew")
        if reservation.get("state") != "reserved":
            raise ValueError("only an unhanded reserved effect can be renewed")
        if _time(reservation.get("lease_until"), "reservation.lease_until") <= now:
            raise ValueError("reservation lease expired")
        if body.get("lease_token") != reservation.get("lease_token"):
            raise PermissionError("reservation lease token does not match")
        lease_seconds = _seconds(body.get("lease_seconds"), "lease_seconds",
                                 default=DEFAULT_RESERVATION_LEASE_SECONDS, maximum=MAX_RESERVATION_LEASE_SECONDS)
        return [_event("scheduling.reservation_renewed", {
            "project": project, "effect_id": effect_id, "claimant": actor,
            "claimant_generation": generation, "lease_token": reservation["lease_token"],
            "lease_until": (now + timedelta(seconds=lease_seconds)).isoformat(), "renewed_at": command["at"],
        })]

    if kind == "scheduling.report":
        effect_id = body.get("effect_id")
        outcome = body.get("outcome")
        if not isinstance(effect_id, str) or not effect_id:
            raise ValueError("effect_id is required")
        if outcome not in {
            "handoff_claimed", "handed_off", "ambiguous", "received", "completed",
            "failed_before_handoff", "not_received",
        }:
            raise ValueError("unsupported effect report outcome")
        reservation = state.get("reservations", {}).get(effect_id)
        if reservation is None:
            raise KeyError(f"unknown effect {effect_id}")
        if reservation.get("project") != project:
            raise PermissionError("effect belongs to a different project")
        if reservation.get("claimant") != actor or reservation.get("claimant_generation") != generation:
            raise PermissionError("only the current reservation claimant generation can report")
        current = reservation.get("state")
        evidence = body.get("evidence")

        if outcome == "failed_before_handoff":
            if current != "reserved":
                raise ValueError("failed_before_handoff is valid only before the handoff claim")
        elif outcome == "handoff_claimed":
            claim = body.get("claim")
            if current != "reserved":
                raise ValueError("handoff claim requires a reserved effect")
            if _time(reservation.get("lease_until"), "reservation.lease_until") <= now:
                raise ValueError("reservation lease expired before handoff claim")
            expected = {
                "effect_id": effect_id, "epoch": reservation["epoch"],
                "claimant_generation": generation, "agent_id": reservation["agent_id"],
                "agent_generation": reservation["agent_generation"],
            }
            if not isinstance(claim, dict) or any(claim.get(key) != value for key, value in expected.items()):
                raise PermissionError("claim must match the reserved effect, epoch and generations")
        elif outcome == "handed_off":
            if current != "handoff_claimed":
                raise ValueError("handed_off requires a committed handoff claim")
            evidence = _validate_evidence(evidence, project, {"handoff_accepted", "accepted", "sent"})
        elif outcome == "ambiguous":
            if current not in {"handoff_claimed", "handed_off", "received"}:
                raise ValueError("ambiguous report requires a committed or possibly handed-off effect")
        elif outcome == "not_received":
            if current not in {"ambiguous", "handoff_claimed", "handed_off"}:
                raise ValueError("not_received report requires an ambiguous handoff")
            evidence = _validate_evidence(evidence, project, {"not_received"})
        elif outcome == "received":
            if current not in {"handoff_claimed", "handed_off", "ambiguous"}:
                raise ValueError("received report requires a possibly handed-off effect")
            evidence = _validate_evidence(evidence, project, {"received", "accepted", "intake_taken"})
        elif outcome == "completed":
            if current not in {"handoff_claimed", "handed_off", "ambiguous", "received"}:
                raise ValueError("completed report requires a possibly handed-off effect")
            evidence = _validate_evidence(evidence, project, {"completed", "succeeded", "result_ready"})
        return [_event("scheduling.effect_reported", {
            "project": project, "effect_id": effect_id, "outcome": outcome,
            "reported_by": actor, "generation": generation, "reported_at": command["at"],
            "evidence": evidence, "claim": deepcopy(body.get("claim")) if outcome == "handoff_claimed" else None,
            "detail": str(body.get("detail", ""))[:2000],
        })]

    if kind == "scheduling.wake":
        minimum = body.get("min_priority", 80)
        if not isinstance(minimum, int) or isinstance(minimum, bool) or not 0 <= minimum <= 100:
            raise ValueError("min_priority must be an integer from 0 to 100")
        explicit_delivery = body.get("delivery_id")
        explicit_agent = body.get("agent_id")
        if explicit_delivery is not None and not isinstance(explicit_delivery, str):
            raise ValueError("delivery_id must be a string")
        if explicit_agent is not None and not isinstance(explicit_agent, str):
            raise ValueError("agent_id must be a string")
        pairs = _eligible_deliveries(view, now=now, delivery_id=explicit_delivery, agent_id=explicit_agent,
                                     capability=body.get("capability"), allow_listening=False)
        pairs = [pair for pair in pairs if _effective_priority(pair[1], now) >= minimum]
        wakes = state.get("wakes", {})
        candidates = []
        cooldown = _seconds(body.get("cooldown_seconds"), "cooldown_seconds",
                            default=DEFAULT_WAKE_COOLDOWN_SECONDS, maximum=24 * 60 * 60)
        for delivery, message, agent in pairs:
            agent_id = agent.get("id", agent.get("agent_id"))
            last = wakes.get(agent_id)
            priority = _effective_priority(message, now)
            if last is not None and (now - _time(last, "wake.last_at")).total_seconds() < cooldown and priority < 100:
                continue
            candidates.append((delivery, message, agent))
        if not candidates:
            return [_event("scheduling.wake_deferred", {
                "project": project, "wake_id": command_id, "reason": "no_healthy_eligible_recipient",
                "min_priority": minimum,
            })]
        delivery, message, agent = candidates[0]
        agent_id = agent.get("id", agent.get("agent_id"))
        pool = agent.get("pool", agent.get("provider_pool"))
        pool_status = _pool_status(state, pool, now) if pool else {"state": "absent"}
        return [_event("scheduling.wake_selected", {
            "project": project, "wake_id": command_id, "message_id": message["message_id"],
            "delivery_id": delivery["delivery_id"], "sender": message["sender"],
            "target": agent_id, "generation": agent["generation"], "endpoint_ref": agent["endpoint_ref"],
            "priority": message["priority"], "effective_priority": _effective_priority(message, now),
            "pool": pool, "pool_telemetry_state": pool_status["state"],
            "selected_at": command["at"],
        })]

    if kind == "scheduling.plan":
        decision = evaluate_plan_decision(view, body, now=now, project=project, state=state)
        return [_event("scheduling.plan_decided", {
            "project": project,
            "plan_id": body.get("plan_id", command_id),
            "decided_at": command["at"],
            "decided_by": actor,
            **decision,
        })]

    raise ValueError(f"unsupported scheduling command {kind!r}")


def score_plan(
    *,
    value: float,
    p_low: float,
    resource_cost: float,
    delay_cost: float = 0.0,
    handoff_cost: float = 0.0,
) -> float:
    """Compute U = V * p_low - resource_cost - delay_cost - handoff_cost."""
    if not 0.0 <= p_low <= 1.0:
        raise ValueError("p_low must be in [0, 1]")
    return round(float(value) * float(p_low) - float(resource_cost) - float(delay_cost) - float(handoff_cost), 6)


def select_team_plan(
    *,
    task_value: float,
    candidates: list[dict[str, Any]],
    min_marginal_gain: float = 0.0,
) -> dict[str, Any]:
    """Select the smallest team plan whose incremental net utility is worthwhile.

    Each candidate dict has ``members`` (list of agent ids), ``p_low``, ``resource_cost``,
    optional ``delay_cost``, optional ``handoff_cost``, and optional ``paired_gain_confirmed`` (bool).
    When two plans tie or marginal gain is uncertain, prefer the smaller team.
    """
    if not candidates:
        return {"chosen": None, "rejected": [], "reason": "no_feasible_candidates"}
    scored: list[dict[str, Any]] = []
    for item in candidates:
        members = list(item.get("members") or [])
        u = score_plan(
            value=task_value,
            p_low=float(item["p_low"]),
            resource_cost=float(item.get("resource_cost", 0.0)),
            delay_cost=float(item.get("delay_cost", 0.0)),
            handoff_cost=float(item.get("handoff_cost", 0.0)),
        )
        scored.append({**deepcopy(item), "members": members, "team_size": len(members), "utility": u})
    # Group by team_size ascending; only expand team size when marginal gain exceeds min_marginal_gain
    # and paired/common-scenario evidence is not marked uncertain.
    by_size: dict[int, list[dict[str, Any]]] = {}
    for plan in scored:
        by_size.setdefault(plan["team_size"], []).append(plan)

    def preference(plan: dict[str, Any]) -> tuple[float, float, int, int]:
        basis = plan.get("basis")
        shortfall = basis.get("team_hint_shortfall") if isinstance(basis, Mapping) else 0
        advisory = shortfall if type(shortfall) is int and shortfall >= 0 else 0
        return plan.get("explore", plan["utility"]), plan["utility"], -advisory, -plan.get("order", 0)

    best: dict[str, Any] | None = None
    for size in sorted(by_size):
        # Within a team size, an ``explore`` value (posterior sample) chooses who fills the
        # seats so uncertain/new agents get work in proportion to their chance of being best;
        # utility (conservative p_low) still decides whether a larger team is worth it.
        # Advisory team requests break exact scores before the builder's order.
        best_at_size = max(by_size[size], key=preference)
        if best is None:
            best = best_at_size
        else:
            gain = best_at_size["utility"] - best["utility"]
            confirmed = best_at_size.get("paired_gain_confirmed", True)
            if confirmed and gain > min_marginal_gain:
                best = best_at_size
    rejected = [p for p in scored if p is not best]
    return {
        "chosen": best,
        "rejected": rejected,
        "reason": "max_marginal_utility_smallest_team",
    }


def select_structure_experiment(
    alternatives: list[dict[str, Any]],
    *,
    experiment_id: str,
    shadow: bool = True,
    canary_enabled: bool = False,
    outcome_history: list[dict[str, Any]] | None = None,
    minimum_pairs: int = 3,
    baseline_id: str | None = None,
) -> dict[str, Any]:
    """Select among already-feasible solo/team/topology alternatives before outcomes.

    The returned ``selection_record`` is designed to be persisted as a domain event.
    Shadow is the safe default: it records the proposal while keeping the best feasible
    solo alternative as the operational choice. Teams need paired historical support in
    canary mode; sparse evidence falls back to solo when possible.
    """
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id is required")
    if not isinstance(alternatives, list):
        raise ValueError("alternatives must be a list")
    if not isinstance(minimum_pairs, int) or isinstance(minimum_pairs, bool) or minimum_pairs < 1:
        raise ValueError("minimum_pairs must be a positive integer")
    history = outcome_history if isinstance(outcome_history, list) else []
    class_key = next((row.get("experiment_class") for row in alternatives if isinstance(row, dict) and row.get("experiment_class")), None)
    relevant_history = [row for row in history if isinstance(row, dict) and row.get("verified") is True
                        and (class_key is None or row.get("experiment_class") == class_key)]
    paired_count = sum(int(row.get("paired_count", 1)) for row in relevant_history
                       if isinstance(row.get("paired_count", 1), int) and not isinstance(row.get("paired_count", 1), bool))
    historical_delta = [row for row in relevant_history if isinstance(row.get("mean_net_delta"), (int, float))]
    mean_net_delta = (sum(float(row["mean_net_delta"]) * int(row.get("paired_count", 1)) for row in historical_delta)
                      / sum(int(row.get("paired_count", 1)) for row in historical_delta)) if historical_delta else None
    feasible: list[dict[str, Any]] = []
    for index, raw in enumerate(alternatives):
        if not isinstance(raw, dict) or raw.get("feasible", True) is not True:
            continue
        aid = raw.get("id")
        kind = raw.get("kind")
        if not isinstance(aid, str) or not aid.strip() or kind not in {"solo", "team", "topology"}:
            raise ValueError("each feasible alternative needs an id and solo/team/topology kind")
        value = _number(raw.get("value"), "alternative.value")
        estimate = _number(raw.get("p_low"), "alternative.p_low")
        if estimate > 1:
            raise ValueError("alternative.p_low must be in [0, 1]")
        cost = _number(raw.get("resource_cost"), "alternative.resource_cost")
        actual_cost_basis = raw.get("cost_basis")
        if not isinstance(actual_cost_basis, str) or not actual_cost_basis.strip():
            raise ValueError("alternative.cost_basis must identify measured resource cost")
        feasible.append({**deepcopy(raw), "order": index, "utility": round(value * estimate - cost, 6)})
    if not feasible:
        return {"chosen": None, "proposed": None, "mode": "shadow", "reason": "no_feasible_alternatives"}
    solo = [row for row in feasible if row["kind"] == "solo"]
    team = [row for row in feasible if row["kind"] in {"team", "topology"}]
    solo_best = max(solo, key=lambda x: (x["utility"], -x["order"]), default=None)
    best = max(feasible, key=lambda x: (x["utility"], -x["order"]))
    sparse_team_fallback = bool(team and (paired_count < minimum_pairs or (mean_net_delta is not None and mean_net_delta <= 0)) and solo_best is not None)
    proposed = best
    supported_choice = solo_best if sparse_team_fallback else proposed
    canary = bool(canary_enabled and not shadow)
    baseline = next((row for row in feasible if row["id"] == baseline_id), None)
    chosen = supported_choice if canary else baseline or solo_best or supported_choice
    return {
        "chosen": deepcopy(chosen), "proposed": deepcopy(proposed),
        "mode": "canary" if canary else "shadow",
        "reason": "sparse_evidence_solo_fallback" if sparse_team_fallback else (
            "canary_enabled" if canary else "shadow_default"),
        "paired_support": paired_count, "mean_verified_net_delta": mean_net_delta, "minimum_pairs": minimum_pairs,
        "selection_record": {
            "experiment_id": experiment_id,
            "alternatives": deepcopy(feasible),
            "proposed_id": proposed["id"], "operational_id": chosen["id"],
            "selected_before_outcome": True, "mode": "canary" if canary else "shadow",
            "paired_support": paired_count, "mean_verified_net_delta": mean_net_delta,
            "experiment_class": class_key, "sparse_team_fallback": sparse_team_fallback,
        },
    }


def build_plan_inputs_from_view(
    view: dict[str, Any],
    *,
    pool: str = "default",
    now: datetime,
    default_value: float = 100.0,
    max_candidates_per_seat: int = 3,
    exclude_tasks: Any = (),
    exclude_agents: Any = (),
    exclude_task_agents: Mapping[str, list[str]] | None = None,
    prefer_distinct_work: bool = False,
    pilot_role_preferences: bool = False,
) -> list[dict[str, Any]]:
    """Automatically build Scheduler task plans, candidate teams, and calibrated p_low from live state (#2 & #4).

    Reads open ready tasks from ``view["research"]``, verified eligible agents from ``view["sessions"]``,
    calibrated success estimates from ``view["learning"]``, and active routing/policy overrides from
    ``view["supervision"]``.
    """
    from . import adaptive as _adaptive
    from . import org_roles
    from . import research as _research
    from . import supervision as _supervision

    preferred_research = org_roles.effective_policy(view, pilot=pilot_role_preferences)["preferences"].get("deep_research")

    research_state = view.get("research", {}) if isinstance(view, dict) else {}
    tasks_map = research_state.get("tasks", {}) if isinstance(research_state, dict) else {}
    assignments_map = research_state.get("assignments", {}) if isinstance(research_state, dict) else {}
    help_map = research_state.get("help_requests", {}) if isinstance(research_state, dict) else {}
    side_frozen = bool(research_state.get("side_work_frozen", False))
    exp_frozen = bool(research_state.get("exploration_frozen", False))

    overrides = _supervision.active_overrides(view) if isinstance(view, dict) else {}
    routing_knobs = overrides.get("routing_heuristics", {})
    skill_weight = float(routing_knobs.get("skill_weight", 1.0))
    min_marginal_gain = float(routing_knobs.get("min_marginal_gain", 0.0))

    # Build eligible agent pool with live load (assignments, claimed help and open
    # non-task dispatches such as reviews) and available capacity.
    excluded_agent_ids = {str(x) for x in (exclude_agents or ())}
    eligible_agents: list[dict[str, Any]] = []
    headroom: dict[str, float | None] = {}
    for agent in _agents(view):
        ok, _reason = _healthy(agent, now, allow_listening=True)
        if not ok:
            continue
        aid = str(agent.get("id", agent.get("agent_id", "")))
        if not aid or aid in excluded_agent_ids:
            continue
        agent_pool = agent.get("pool", agent.get("provider_pool"))
        if pool != "default" and agent_pool and agent_pool != pool:
            continue
        # The shared quota budget binds planning too: an agent whose pool has no uncommitted
        # units left is not offered work (its send would be refused after assignment).
        pool_name = str(agent_pool or "default")
        if pool_name not in headroom:
            headroom[pool_name] = pool_headroom(view, pool_name, now)
        room = headroom[pool_name]
        if room is not None and room < 1:
            continue
        active_load = _adaptive.agent_load(view, aid, now)
        cap = _adaptive.capacity(agent)
        if active_load >= cap:
            continue
        eligible_agents.append({**agent, "id": aid, "active_load": active_load, "capacity": cap})

    if not eligible_agents:
        return []

    dead = _adaptive.unresponsive_agents(view)
    dispatch_state = view.get("dispatch", {}) if isinstance(view, dict) else {}

    def _failed_on(task_id: str) -> set[str]:
        # Agents whose attempt at this task timed out, broke its contract, or was not accepted
        # by an independent review go last: rework goes to a fresh perspective first.
        reviewed_out = {
            str(rv.get("author_id")) for rv in (research_state.get("reviews") or {}).values()
            if isinstance(rv, dict) and rv.get("task_id") == task_id and rv.get("decision") != "accept"
        }
        return reviewed_out | {
            str(rec.get("agent_id")) for rec in (dispatch_state.get("dispatches") or {}).values()
            if isinstance(rec, dict) and rec.get("dispatch_kind") == "task"
            and (rec.get("status") == "rejected" or _adaptive.transport_failure(rec))
            and (rec.get("context") or {}).get("task_id") == task_id
        }

    def _branch_conflict(task: dict[str, Any], aid: str) -> bool:
        opp = task.get("opportunity_id")
        br = task.get("branch_id")
        if not opp or not br:
            return False
        peer_task_ids = {
            tid for tid, other in tasks_map.items()
            if isinstance(other, dict) and other.get("opportunity_id") == opp
            and other.get("branch_id") and tid != task.get("id")
        }
        return any(
            isinstance(a, dict) and a.get("task_id") in peer_task_ids and a.get("agent_id") == aid
            for a in assignments_map.values()
        )

    # ---- ready tasks and who could serve them
    excluded_tasks = {str(t) for t in (exclude_tasks or ())}
    tasks_with_new_help = {req.get("task_id") for req in help_map.values()
                           if isinstance(req, dict) and req.get("status") == "awaiting_requester"}
    ready: list[tuple[str, dict[str, Any], set[str], list[dict[str, Any]]]] = []
    for task_id in sorted(tasks_map):
        if task_id in excluded_tasks:
            continue
        task = tasks_map[task_id]
        if not isinstance(task, dict) or task.get("status") != "open":
            continue
        if task.get("is_side_work") and side_frozen:
            continue
        if task.get("is_exploration") and exp_frozen:
            continue
        if _research.unmet_dependencies(research_state, task):
            continue
        # A task that has used its evidence-derived attempt budget waits for reassessment.
        if _adaptive.task_attempts(view, task_id, task)["exhausted"]:
            continue
        has_live = any(
            isinstance(a, dict) and a.get("task_id") == task_id and a.get("status") == "active"
            and (a.get("lease_until") is None or _time(a["lease_until"], "lease_until") > now)
            for a in assignments_map.values()
        )
        if has_live:
            continue
        req_caps = set(task.get("required_capabilities") or [])
        stalled = {a.get("agent_id") for a in assignments_map.values() if isinstance(a, dict)
                   and a.get("task_id") == task_id and a.get("cancelled_reason") in {"no_progress", "blocked_without_help"}
                   and task_id not in tasks_with_new_help}
        stalled.update((exclude_task_agents or {}).get(task_id, ()))
        usable = [a for a in eligible_agents if a["id"] not in stalled and not _branch_conflict(task, a["id"])]
        if not usable:
            continue
        if not req_caps and any("research" in (a.get("capabilities") or []) for a in usable):
            # An untyped task is research work: research-capable agents first; anyone only
            # when no such agent exists (reviewers stay free for independent review).
            req_caps = {"research"}
        # Every member must bring a required capability (Research validates the same rule).
        qualified = [a for a in usable if set(a.get("capabilities") or []) & req_caps] if req_caps else list(usable)
        delegate = task.get("delegate_to")
        if qualified and (not delegate or any(a["id"] == delegate for a in qualified)):
            ready.append((task_id, {**task, "id": task.get("id", task_id)}, req_caps, qualified))
    if not ready:
        return []

    values = _adaptive.task_values(view, [tid for tid, *_ in ready])
    complementarity = _adaptive.team_complementarity(view)
    model = _adaptive.team_model(view)  # which team formula the outcomes support
    formulas = _adaptive.proposed_formulas(view)

    # Outcomes and dispatch history are fixed within this one planning snapshot.
    last_dispatch = {a["id"]: _adaptive.last_dispatch_at(view, a["id"]) for a in eligible_agents}
    family_of = {tid: _adaptive.task_family(task) for tid, task, _, _ in ready}
    posteriors = {}
    p_of, p_mean_of = {}, {}
    w = max(0.0, min(1.0, skill_weight))
    for tid, _, _, qualified in ready:
        family = family_of[tid]
        for agent in qualified:
            aid = agent["id"]
            if (aid, family) not in posteriors:
                posteriors[aid, family] = _adaptive.competence(view, agent_id=aid, family=family)
            est = posteriors[aid, family]
            p_of[tid, aid] = est["baseline"] * (1.0 - w) + float(est["p_low"]) * w
            p_mean_of[tid, aid] = est["baseline"] * (1.0 - w) + float(est["mean"]) * w
    # ---- seat costs in task-value units (measured, not assumed)
    # Opportunity: when ready tasks outnumber free seats, an agent placed here is an agent
    # missing elsewhere; its cost is the most value it would add to another ready task.
    free_seats = sum(max(0, a["capacity"] - a["active_load"]) for a in eligible_agents)
    scarce = len(ready) >= free_seats
    # Turn cost: every seat is a paid model turn. Its price in value units is what a turn
    # currently buys the organization (mean open-task value x its measured acceptance rate),
    # scaled by quota pressure when a fresh provider-pool sample says how much remains
    # (unknown quota is treated as scarce, never as free).
    # Each agent draws on its own provider pool (Quadron, Luna, Claude, Neon quotas differ):
    # pressure is that pool's demand over what remains of it.
    mean_value = sum(float(v["value"]) for v in values.values()) / max(1, len(values))
    org_rate = float(_adaptive.family_baseline(view, "general")["org_rate"])
    agent_pool = {a["id"]: str(a.get("pool") or a.get("provider_pool") or pool) for a in eligible_agents}
    pool_demand: dict[str, int] = {}
    for _tid, _task, _caps, qualified in ready:
        for p_name in {agent_pool[a["id"]] for a in qualified}:
            pool_demand[p_name] = pool_demand.get(p_name, 0) + 1
    pressure_of: dict[str, float] = {}
    for p_name in set(agent_pool.values()):
        scheduler_state = _state(view)
        sample = _pool_status(scheduler_state, p_name, now)
        remaining = sample.get("remaining_units") if sample.get("state") == "fresh" else None
        pressure = 1.0 if remaining is None else min(1.0, pool_demand.get(p_name, 1) / max(1e-9, float(remaining)))
        windows = _fresh_windows(scheduler_state.get("pools", {}).get(p_name, {}), now)
        weekly = windows.get("weekly") or {}
        pace = weekly.get("pace") or {}
        pressure_of[p_name] = max(pressure, float(pace.get("pressure_ratio", 0.0)) - 1.0)
    pressure = max(pressure_of.values()) if pressure_of else 1.0
    quota_cost = mean_value * org_rate * pressure  # reported; per-seat cost uses the seat's own pool

    def _seat_cost(aid: str, task_id: str) -> float:
        opportunity = 0.0
        if scarce:
            opportunity = max((float(values[t]["value"]) * p_of[(t, aid)] for t, *_ in ready if t != task_id and (t, aid) in p_of),
                              default=0.0)
        return opportunity + _turn_cost(aid)

    def _turn_cost(aid: str) -> float:
        return mean_value * org_rate * pressure_of.get(agent_pool.get(aid, pool), 1.0)

    # Time and coordination, measured: a team reports when its slowest member does, so its
    # delay is the extra wait over the fastest qualified agent, priced at what the
    # organization produces per second of a turn (mean value x acceptance rate / median turn).
    # Handoff is the measured extra rounds per team seat, priced as turns.
    latency = _adaptive.pool_latency(view)
    handoff = _adaptive.handoff_rounds(view)
    value_per_second = (mean_value * org_rate / latency["overall"]) if latency.get("overall") else 0.0

    def _fits(members: list[str]) -> bool:
        """A team may not hold more seats in a pool than that pool has uncommitted units."""
        used: dict[str, int] = {}
        for m in members:
            used[agent_pool.get(m, pool)] = used.get(agent_pool.get(m, pool), 0) + 1
        return all(headroom.get(p_name) is None or n <= headroom[p_name] for p_name, n in used.items())

    def _latency(aid: str) -> float | None:
        return latency["pools"].get(agent_pool.get(aid, pool), latency.get("overall"))

    built_tasks: list[dict[str, Any]] = []
    for task_id, task, req_caps, qualified in ready:
        value_t = float(values[task_id]["value"])
        failed = _failed_on(task_id)
        family = family_of[task_id]
        explore = {
            a["id"]: _adaptive.thompson(view, agent_id=a["id"], family=family,
                seed_key=f"task|{task['id']}|{last_dispatch[a['id']]}",
                posterior=posteriors[a["id"], family]) / (1.0 + a["active_load"]) for a in qualified
        }
        # Agents that already failed this task or stopped answering go last (fresh perspectives first).
        minutes = task.get("expected_minutes")
        substantial = not (task.get("prerequisite") or task.get("rework") or task.get("is_side_work")) and (
            minutes is None or (type(minutes) is int and minutes >= 10))
        prefer = preferred_research if substantial else None
        ranked = sorted(qualified, key=lambda a: (a["id"] in failed, a["id"] in dead,
                                                  bool(prefer) and org_roles.agent_class(a) != prefer, -explore[a["id"]],
                                                  last_dispatch[a["id"]], a["id"]))
        caps_of = {a["id"]: set(a.get("capabilities") or []) for a in ranked}

        def _cs(members: list[str]) -> list[float]:
            # Each member's complementarity with the team's best member, per expertise pair,
            # unless the record supports another team formula (see adaptive.team_model).
            best = max(members, key=lambda m: p_of[(task_id, m)])
            if model["value"] == "best_only":  # (a proposed formula keeps pairwise c as its input)
                return [1.0 if m == best else 0.0 for m in members]
            if model["value"] == "independent":
                return [1.0 for _m in members]
            return [1.0 if m == best else _adaptive.pair_complementarity(complementarity, caps_of[best], caps_of[m]) for m in members]

        fastest = min((x for x in (_latency(a["id"]) for a in ranked) if x is not None), default=None)

        def _delay(members: list[str]) -> float:
            lat = [_latency(m) for m in members]
            if fastest is None or any(x is None for x in lat):
                return 0.0
            return max(0.0, max(lat) - fastest) * value_per_second  # type: ignore[type-var]

        def _handoff(members: list[str]) -> float:
            return float(handoff["value"]) * sum(_turn_cost(m) for m in members) if len(members) > 1 else 0.0

        def _p_team(members: list[str]) -> float:
            if model["value"].startswith("formula:") and model["value"] in formulas:
                best = max(members, key=lambda m: p_of[(task_id, m)])
                cs = {m: (1.0 if m == best else _adaptive.pair_complementarity(complementarity, caps_of[best], caps_of[m]))
                      for m in members}
                q = _adaptive.formula_member_q(formulas[model["value"]], {m: p_of[(task_id, m)] for m in members}, cs, best)
                if q is not None:
                    fail = 1.0
                    for v in q.values():
                        fail *= 1.0 - v
                    return 1.0 - fail
            return _adaptive.team_success([p_of[(task_id, m)] for m in members], _cs(members))

        def _team_entry(members: list[str], order: int) -> dict[str, Any]:
            ps = [p_of[(task_id, m)] for m in members]
            p_team = _p_team(members)
            penalty = 1.0 if (set(members) & (failed | dead)) else 0.0
            costs = [_seat_cost(m, task_id) for m in members]
            # Seat-2+ exploration averages top + incremental explore so pairs don't tie purely on seat 1.
            exp_vals = sorted((explore[m] for m in members), reverse=True)
            explore_score = (exp_vals[0] + 0.1 * sum(exp_vals[1:]) / max(1, len(exp_vals) - 1)) if len(exp_vals) > 1 else exp_vals[0]
            return {
                "members": sorted(members), "order": order,
                "explore": round(explore_score - penalty, 6),
                "p_low": round(p_team, 6), "resource_cost": round(sum(costs), 6),
                "delay_cost": round(_delay(members), 6), "handoff_cost": round(_handoff(members), 6),
                "basis": {"value": values[task_id], "member_p": dict(zip(members, [round(p, 4) for p in ps])),
                          "member_mean_p": dict(zip(members, [round(p_mean_of[(task_id, m)], 4) for m in members])),
                          "team_model": model["value"], "latency": latency["basis"], "handoff": handoff["basis"],
                          "seat_costs": dict(zip(members, [round(x, 4) for x in costs])),
                          "complementarity": {m: round(c, 4) for m, c in zip(members, _cs(members))},
                          "best_member": max(members, key=lambda m: p_of[(task_id, m)]), "scarce_seats": scarce, "turn_cost": round(quota_cost, 4),
                          "quota_pressure": round(pressure, 4)},
            }

        # Task-structure & capability-saturation topology guard (Harmony Phase 5).
        from . import harmony as _harmony
        singles = [a["id"] for a in ranked if req_caps.issubset(caps_of[a["id"]])]
        best_solo_p = max((p_mean_of[(task_id, aid)] for aid in singles), default=0.0)
        topo = _harmony.recommend_topology(
            task,
            p_solo=best_solo_p,
            required_capabilities=sorted(req_caps),
            solo_can_cover=bool(singles),
        )
        max_team_size = int(topo["max_team_size"])
        if prefer_distinct_work and singles and not task.get("team_hint"):
            max_team_size = 1

        # Seeds: each agent that alone covers the requirements (best first); otherwise a greedy
        # capability cover. Each seed grows while one more member's expected contribution
        # exceeds what that member costs; every prefix is a candidate, so the Scheduler picks
        # the smallest team whose extra members are worth their seats.
        delegate = task.get("delegate_to")
        solo_seeds = singles[:max_candidates_per_seat]
        if delegate:
            solo_seeds = [delegate] if delegate in singles else []
        seeds: list[list[str]] = [[aid] for aid in solo_seeds]
        if not seeds and req_caps:
            cover: list[str] = [delegate] if delegate else []
            missing = req_caps - caps_of[delegate] if delegate else set(req_caps)
            while missing:
                best = max((a for a in ranked if a["id"] not in cover), default=None,
                           key=lambda a: (len(caps_of[a["id"]] & missing), explore[a["id"]]))
                if best is None or not (caps_of[best["id"]] & missing):
                    break
                cover.append(best["id"])
                missing -= caps_of[best["id"]]
            if not missing:
                seeds.append(cover)
        candidates: list[dict[str, Any]] = []
        seen: set[tuple[str, ...]] = set()
        for seed in seeds:
            if not _fits(seed):
                continue
            team = list(seed)
            while True:
                key = tuple(sorted(team))
                if key not in seen:
                    seen.add(key)
                    entry = _team_entry(team, len(candidates))
                    entry["basis"]["topology"] = topo
                    if hint := task.get("team_hint"):
                        coverage = {cap: sum(cap in caps_of[member] for member in team) for cap in hint}
                        entry["basis"].update(
                            team_hint=dict(hint), team_hint_coverage=coverage,
                            team_hint_shortfall=sum(max(0, seats - coverage[cap]) for cap, seats in hint.items()),
                        )
                    candidates.append(entry)
                if len(team) >= max_team_size and req_caps.issubset(set().union(*(caps_of[m] for m in team))):
                    break
                current = _p_team(team)
                gains = [(value_t * (_p_team(team + [a["id"]]) - current) - _seat_cost(a["id"], task_id)
                          - (_delay(team + [a["id"]]) - _delay(team)) - (_handoff(team + [a["id"]]) - _handoff(team)), a["id"])
                         for a in ranked if a["id"] not in team and _fits(team + [a["id"]])]
                if not gains:
                    break
                gain, aid = max(gains)
                if gain > min_marginal_gain:
                    team.append(aid)
                    continue
                # No single addition pays: a pair may (two members who are worth little alone
                # can be worth their seats together, e.g. one becomes the team's best member
                # and changes everyone's complementarity). Two-step lookahead over pairs.
                others = [a["id"] for a in ranked if a["id"] not in team and _fits(team + [a["id"]])]
                pair_gains = []
                for x in range(len(others)):
                    for y in range(x + 1, len(others)):
                        grown = team + [others[x], others[y]]
                        if not _fits(grown):
                            continue
                        pair_gains.append((value_t * (_p_team(grown) - current)
                                           - _seat_cost(others[x], task_id) - _seat_cost(others[y], task_id)
                                           - (_delay(grown) - _delay(team)) - (_handoff(grown) - _handoff(team)),
                                           others[x], others[y]))
                if not pair_gains:
                    break
                gain2, ax, ay = max(pair_gains)
                if gain2 <= min_marginal_gain:
                    break
                team += [ax, ay]
        if not candidates:
            continue
        created_at = str(task.get("created_at", now.isoformat()))
        try:
            age_minutes = max(0.0, (now - _time(created_at, "task.created_at")).total_seconds() / 60.0)
        except ValueError:
            age_minutes = 0.0
        built_tasks.append({
            "task_id": task_id,
            "task_family": _adaptive.task_family(task),
            "value": value_t,
            "value_basis": values[task_id]["basis"],
            "deadline_risk": int(task.get("deadline_risk", 1 if not task.get("is_side_work") else 0)),
            "age_class": int(age_minutes // 30),
            "ready_at": created_at,
            "low_risk_calibration": bool(task.get("low_risk_calibration", False)),
            "min_marginal_gain": min_marginal_gain,
            "candidates": candidates,
        })
    return built_tasks


def evaluate_plan_decision(
    view: dict[str, Any],
    body: dict[str, Any],
    *,
    now: datetime,
    project: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic, event-replayable Scheduler decision engine (K18).

    If ``body["tasks"]`` is omitted or ``auto_from_view=True``, builds tasks, candidate teams,
    and calibrated ``p_low`` directly from live Research, Sessions, Learning, and Supervision state (#2).
    """
    pool = str(body.get("pool", "default"))
    if body.get("auto_from_view") or "tasks" not in body:
        tasks = build_plan_inputs_from_view(
            view, pool=pool, now=now,
            exclude_tasks=body.get("exclude_tasks") or (),
            exclude_agents=body.get("exclude_agents") or (),
            exclude_task_agents=body.get("exclude_task_agents"),
            prefer_distinct_work=body.get("prefer_distinct_work") is True,
            pilot_role_preferences=body.get("pilot_role_preferences") is True,
        )
    else:
        tasks = list(body.get("tasks") or [])
    if not tasks:
        if body.get("require_ready") is True:
            raise NoReadyWork()
        return {
            "pool": pool, "inputs": {"tasks": [], "pool": pool},
            "chosen": None, "rejected": [], "fairness_rule": "none",
            "reassessment_trigger": "new_ready_task",
        }
    pool_starts = int(state.get("pool_starts", {}).get(pool, 0))
    reserve_oldest_slot = (pool_starts % 5 == 4)
    allow_calibration = bool(body.get("calibration_slot_available", False))

    # Filter feasible tasks and score candidate plans for each task.
    evaluated: list[dict[str, Any]] = []
    for task in tasks:
        task_id = str(task["task_id"])
        value = float(task.get("value", 100.0))
        deadline_risk = int(task.get("deadline_risk", 0))  # higher = more urgent
        age_class = int(task.get("age_class", 0))
        ready_at = str(task.get("ready_at", now.isoformat()))
        is_calibration = bool(task.get("low_risk_calibration", False))
        candidates = list(task.get("candidates") or [])
        selection = select_team_plan(
            task_value=value,
            candidates=candidates,
            min_marginal_gain=float(task.get("min_marginal_gain", 0.0)),
        )
        if selection["chosen"] is None:
            continue
        structure_note = None
        experiment = body.get("structure_experiment")
        if isinstance(experiment, dict) and experiment.get("enabled") is True:
            experiment_id = experiment.get("experiment_id", f"{body.get('plan_id', 'plan')}:{task_id}")
            alternatives = [{
                "id": str(index), "kind": "solo" if len(row.get("members", [])) == 1 else "team",
                "value": value, "p_low": row["p_low"],
                "resource_cost": row["resource_cost"] + float(row.get("delay_cost") or 0) + float(row.get("handoff_cost") or 0),
                "cost_basis": "scheduler_resource_delay_and_handoff_estimate", "feasible": True,
                "experiment_class": str(task.get("task_family") or "general"),
                "candidate": deepcopy(row),
            } for index, row in enumerate(selection["rejected"] + [selection["chosen"]])]
            baseline_id = next((row["id"] for row in alternatives if row["candidate"] == selection["chosen"]), None)
            history = (view.get("learning", {}).get("structure_experiments", [])
                       if isinstance(view.get("learning"), dict) else [])
            structure = select_structure_experiment(
                alternatives, experiment_id=str(experiment_id),
                shadow=bool(experiment.get("shadow", True)),
                canary_enabled=bool(experiment.get("canary_enabled", False)),
                outcome_history=history, baseline_id=baseline_id,
            )
            structure_note = structure.get("selection_record")
            if structure.get("mode") == "canary" and structure.get("chosen") is not None:
                selection["chosen"] = deepcopy(structure["chosen"]["candidate"])
        evaluated.append({
            "task_id": task_id,
            "value": value,
            "deadline_risk": deadline_risk,
            "age_class": age_class,
            "ready_at": ready_at,
            "low_risk_calibration": is_calibration,
            "chosen_team": selection["chosen"],
            "rejected_teams": selection["rejected"],
            "utility": selection["chosen"]["utility"],
            **({"structure_experiment": structure_note} if structure_note else {}),
        })
    if not evaluated:
        return {
            "pool": pool, "inputs": deepcopy(body), "chosen": None, "rejected": [],
            "fairness_rule": "no_feasible_plans", "reassessment_trigger": "capacity_or_readiness_change",
        }

    fairness_rule = "utility_priority"
    if reserve_oldest_slot:
        fairness_rule = "every_fifth_oldest_feasible"
        ordered = sorted(evaluated, key=lambda t: (t["ready_at"], -t["utility"], t["task_id"]))
    elif allow_calibration and any(t["low_risk_calibration"] for t in evaluated):
        fairness_rule = "low_risk_new_agent_calibration"
        ordered = sorted(evaluated, key=lambda t: (0 if t["low_risk_calibration"] else 1, -t["utility"], t["ready_at"], t["task_id"]))
    else:
        ordered = sorted(
            evaluated,
            key=lambda t: (-t["deadline_risk"], -t["age_class"], -t["utility"], t["ready_at"], t["task_id"]),
        )
    chosen = ordered[0]
    rejected = ordered[1:]
    return {
        "pool": pool,
        "pool_start_index": pool_starts,
        "fairness_rule": fairness_rule,
        "inputs": deepcopy(body),
        "chosen": chosen,
        "rejected": rejected,
        "reassessment_trigger": str(body.get("reassessment_trigger", "checkpoint_or_quota_change")),
    }


def _validate_evidence(value: Any, project: str, allowed_outcomes: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("evidence object is required for this report")
    source = value.get("source")
    outcome = value.get("outcome")
    reference = value.get("reference")
    if source not in {"provider", "recipient"}:
        raise ValueError("evidence.source must be provider or recipient")
    if outcome not in allowed_outcomes:
        raise ValueError(f"evidence.outcome must be one of {sorted(allowed_outcomes)}")
    if not isinstance(reference, dict):
        raise ValueError("evidence.reference is required")
    if reference.get("project") != project:
        raise PermissionError("evidence reference belongs to a different project")
    ref_id = reference.get("id")
    digest = reference.get("sha256")
    size = reference.get("size")
    if not isinstance(ref_id, str) or not ref_id:
        raise ValueError("evidence reference id is required")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("evidence reference sha256 must be 64 lowercase hex characters")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("evidence reference size must be a non-negative integer")
    return {
        "source": source, "outcome": outcome,
        "reference": {"id": ref_id, "sha256": digest, "size": size, "project": project},
    }


def _empty_state() -> dict[str, Any]:
    return {
        "project": None,
        "pools": {},
        "reservations": {},
        "decisions": [],
        "wake_requests": [],
        "wakes": {},
        "plan_decisions": [],
        "pool_starts": {},
    }


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Apply one scheduling fact to a project-local projection."""
    next_state = deepcopy(state) if state else _empty_state()
    kind = event.get("kind")
    if not isinstance(kind, str) or not kind.startswith("scheduling."):
        return next_state
    body = event.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("event.body must be an object")
    project = event.get("project", body.get("project"))
    if not isinstance(project, str) or not project:
        raise ValueError("scheduling event project is required")
    if body.get("project", project) != project:
        raise PermissionError("event body project does not match event scope")
    if next_state["project"] is None:
        next_state["project"] = project
    elif next_state["project"] != project:
        raise PermissionError("cannot reduce events from different projects into one scheduling state")

    if kind == "scheduling.pool_sampled":
        pool = body.get("pool")
        if not isinstance(pool, str) or not pool:
            raise ValueError("pool_sampled event requires pool")
        sample = deepcopy(body)
        sample["seq"] = event.get("seq", 0)
        next_state["pools"][pool] = sample
    elif kind == "scheduling.reserved":
        effect_id = body.get("effect_id")
        if not effect_id:
            raise ValueError("reserved event requires effect_id")
        old = next_state["reservations"].get(effect_id)
        if old is not None and old != body:
            raise ValueError("effect id cannot be reused for a different reservation")
        if old is None:
            reservation = deepcopy(body)
            reservation["state"] = "reserved"
            reservation["attempt"] = 1 + sum(
                1 for item in next_state["reservations"].values()
                if item.get("delivery_id") and item.get("delivery_id") == body.get("delivery_id")
            )
            reservation["seq"] = event.get("seq", 0)
            next_state["reservations"][effect_id] = reservation
    elif kind == "scheduling.reservation_renewed":
        reservation = next_state["reservations"].get(body.get("effect_id"))
        if reservation is None:
            raise KeyError(f"unknown effect {body.get('effect_id')}")
        if reservation.get("lease_token") != body.get("lease_token"):
            raise ValueError("renewal token does not match reservation")
        reservation["lease_until"] = body["lease_until"]
        reservation["renewed_at"] = body["renewed_at"]
    elif kind == "scheduling.reservation_deferred":
        next_state["decisions"].append(deepcopy(body))
    elif kind == "scheduling.effect_reported":
        reservation = next_state["reservations"].get(body.get("effect_id"))
        if reservation is None:
            raise KeyError(f"unknown effect {body.get('effect_id')}")
        outcome = body.get("outcome")
        state_by_outcome = {
            "handoff_claimed": "handoff_claimed",
            "handed_off": "handed_off",
            "ambiguous": "ambiguous",
            "received": "received",
            "completed": "completed",
            "failed_before_handoff": "retryable",
            "not_received": "retryable",
        }
        reservation.update(state=state_by_outcome[outcome], last_report=deepcopy(body))
        if outcome in {"handed_off", "received", "completed"}:
            reservation.setdefault("consumed_at", event.get("at") or body.get("reported_at"))
        reservation["reported_at"] = body.get("reported_at")
        reservation["last_report_seq"] = event.get("seq", 0)
    elif kind == "scheduling.wake_selected":
        next_state["wake_requests"].append(deepcopy(body))
        next_state["wakes"][body["target"]] = body["selected_at"]
    elif kind == "scheduling.wake_deferred":
        next_state["decisions"].append(deepcopy(body))
    elif kind == "scheduling.plan_decided":
        next_state.setdefault("plan_decisions", []).append({**deepcopy(body), "seq": event.get("seq", 0)})
        pool = body.get("pool")
        if pool and body.get("chosen") is not None:
            starts = next_state.setdefault("pool_starts", {})
            starts[pool] = int(starts.get(pool, 0)) + 1
    return next_state


def reservations_page(state: dict[str, Any], *, after: int = 0, limit: int = 100) -> dict[str, Any]:
    """Return a stable sequence page of reservation attempts."""
    if not isinstance(after, int) or isinstance(after, bool) or after < 0:
        raise ValueError("after cursor must be a non-negative integer")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
        raise ValueError("limit must be an integer from 1 to 500")
    rows = [deepcopy(row) for row in state.get("reservations", {}).values() if row.get("seq", 0) > after]
    rows.sort(key=lambda row: row.get("seq", 0))
    selected = rows[:limit]
    return {
        "items": selected,
        "next_cursor": selected[-1].get("seq", after) if selected else after,
        "has_more": len(rows) > limit,
    }


__all__ = [
    "decide",
    "evaluate_plan_decision",
    "reduce",
    "reservations_page",
    "score_plan",
    "select_team_plan",
]
