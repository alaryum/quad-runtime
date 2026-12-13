"""Project-scoped session lifecycle decisions and projection.

This module has no transport, clock, filesystem, or process dependencies. The
runtime supplies trusted command timestamps, actors, and project-scoped state.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Any, Mapping

from . import agents as _agents

BACKOFF_BASE_SECONDS = 5
BACKOFF_CAP_SECONDS = 300
RECOVERY_LEASE_SECONDS = 60
_OBSERVATIONS = {"idle", "listening", "busy", "working", "disconnected"}
# A hold stops NEW work for an agent; it never touches current assignments or the session.
# It always expires by itself (bounded), so a forgotten hold cannot strand an agent.
MAX_HOLD_SECONDS = 24 * 3600


def _body(command: dict[str, Any]) -> dict[str, Any]:
    body = command.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("command body must be an object")
    return body


def _text(value: Any, name: str, *, limit: int = 300) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be non-empty text of at most {limit} characters")
    return value.strip()


def _generation(value: Any, name: str = "generation") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _timestamp(value: Any, name: str = "at") -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO 8601 timestamp with an offset")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO 8601 timestamp with an offset") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include a UTC offset")
    return parsed


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _state(view: dict[str, Any]) -> dict[str, Any]:
    """Accept both the runtime's domain map and a direct sessions snapshot."""
    nested = view.get("sessions")
    if isinstance(nested, dict):
        return nested
    return view


def _agent(state: dict[str, Any], agent_id: str) -> dict[str, Any]:
    try:
        agent = state.get("agents", {})[agent_id]
    except (KeyError, TypeError) as exc:
        raise KeyError(agent_id) from exc
    if not isinstance(agent, dict):
        raise ValueError("agent state must be an object")
    return agent


def _check_project(state: dict[str, Any], project: Any) -> None:
    if project is not None and state.get("project") not in (None, project):
        raise PermissionError("session state belongs to another project")


def _require_owner(command: dict[str, Any]) -> None:
    principal = command.get("principal")
    role = principal.get("role") if isinstance(principal, dict) else command.get("role")
    if role != "owner":
        raise PermissionError("session registration and replacement require owner authority")


def _list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must be a list of non-empty strings")
    return sorted(set(item.strip() for item in value))


def _challenge(body: dict[str, Any]) -> tuple[str, str]:
    challenge_id = _text(body.get("challenge_id"), "challenge_id", limit=120)
    challenge = _text(body.get("challenge"), "challenge", limit=500)
    return challenge_id, hashlib.sha256(challenge.encode("utf-8")).hexdigest()


def _initial_record(body: dict[str, Any]) -> dict[str, Any]:
    agent_id = _text(body.get("agent_id"), "agent_id", limit=120)
    generation = _generation(body.get("generation", 1))
    if generation != 1:
        raise ValueError("a new session identity must start at generation 1")
    transport = body.get("transport", "chat")
    if not isinstance(transport, str) or transport not in {"chat", "local"}:
        raise ValueError("transport must be 'chat' or 'local'")
    persistent = body.get("persistent", transport == "local")
    if not isinstance(persistent, bool):
        raise ValueError("persistent must be a boolean")
    if transport == "local" and not persistent:
        raise ValueError("local Claude/Neon sessions must use persistent sessions")
    if body.get("headless"):
        raise ValueError("headless duplicate session registration is not supported")
    challenge_id, challenge_hash = _challenge(body)
    raw_caps = _list(body.get("capabilities"), "capabilities")
    provider_raw = body.get("provider")
    rec: dict[str, Any] = {
        "agent_id": agent_id,
        "generation": 1,
        "transport": transport,
        "persistent": persistent,
        "endpoint_ref": _text(body.get("endpoint_ref"), "endpoint_ref", limit=500),
        "roles": _list(body.get("roles"), "roles"),
        "capabilities": raw_caps,
        "pool": body.get("pool"),
        "challenge_id": challenge_id,
        "challenge_sha256": challenge_hash,
    }
    if provider_raw is not None:
        provider = str(provider_raw).strip().lower()
        if provider not in _agents.PROVIDERS:
            raise ValueError(f"unknown provider: {provider_raw!r}")
        rec["provider"] = provider
        raw_ev = body.get("capability_evidence")
        ev_map: dict[str, dict[str, Any]] = {}
        if isinstance(raw_ev, Mapping):
            for cap_k, cap_v in raw_ev.items():
                ev_map[str(cap_k)] = _agents.validate_evidence(str(cap_k), cap_v)
        # Filter capabilities to known vocabulary; drop evidence caps unless evidence is supplied.
        filtered_caps = []
        for cap in raw_caps:
            if cap not in _agents.CAPABILITIES:
                continue
            if cap in _agents.EVIDENCE_CAPS and cap not in ev_map:
                continue
            filtered_caps.append(cap)
        rec["capabilities"] = sorted(set(filtered_caps))
        rec["capability_evidence"] = ev_map
        default_level = "bound" if transport == "local" else "registered"
        level = str(body.get("readiness_level") or default_level)
        if level not in _agents.READINESS:
            raise ValueError(f"invalid readiness_level: {level!r}")
        rec["readiness_level"] = level
        if isinstance(body.get("registration"), Mapping):
            rec["registration"] = dict(body["registration"])
        if isinstance(body.get("cli_options"), Mapping):
            rec["cli_options"] = dict(body["cli_options"])
        if not rec["pool"]:
            rec["pool"] = _agents.PROVIDERS[provider]["pool"]
    return rec


def _proof(agent: dict[str, Any], body: dict[str, Any], generation: int) -> dict[str, Any]:
    challenge_id = _text(body.get("challenge_id"), "challenge_id", limit=120)
    response = _text(body.get("response"), "response", limit=500)
    identity = _text(body.get("identity"), "identity", limit=120)
    has_level = "readiness_level" in agent
    if has_level:
        raw_understood = body.get("understood")
        understood = str(raw_understood).strip()[:1000] if raw_understood is not None else ""
        raw_memory = body.get("memory")
        memory = str(raw_memory).strip()[:1000] if raw_memory is not None else ""
        if agent.get("readiness_level") != "transport_verified":
            raise ValueError(f"sessions.prove requires readiness_level 'transport_verified', got {agent.get('readiness_level')!r}")
        ev = body.get("evidence")
        has_transport_ev = (
            (isinstance(ev, Mapping) and bool(ev.get("transport")))
            or bool(agent.get("transport_evidence"))
        )
        if not has_transport_ev:
            raise ValueError("sessions.prove requires transport evidence when readiness_level is tracked")
    else:
        understood = _text(body.get("understood"), "understood", limit=1000)
        memory = _text(body.get("memory"), "memory", limit=1000)
    challenge = agent.get("challenge") or {}
    generation = _generation(generation)
    if generation != agent.get("generation"):
        raise ValueError("proof generation does not match the pending session")
    if challenge_id != challenge.get("id"):
        raise ValueError("proof challenge_id does not match the active challenge")
    if identity != agent.get("agent_id"):
        raise ValueError("proof identity does not match the registered agent")
    if hashlib.sha256(response.encode("utf-8")).hexdigest() != challenge.get("sha256"):
        raise ValueError("challenge response did not match")
    tools_verified = _list(body.get("tools_verified"), "tools_verified") if body.get("tools_verified") is not None else []
    workspace_proof = body.get("workspace_proof")
    if workspace_proof is not None:
        if not isinstance(workspace_proof, dict) or not workspace_proof.get("read_sha256") or not workspace_proof.get("write_sha256"):
            raise ValueError("workspace_proof must include read_sha256 and write_sha256 evidence")
    caps = set(agent.get("capabilities") or [])
    if not has_level and (caps & {"workspace", "local_exec", "code_exec"}) and workspace_proof is None:
        raise ValueError("workspace capability requires workspace_proof read/write evidence")
    out = {
        "identity": identity,
        "understood": understood,
        "memory": memory,
        "tools_verified": tools_verified,
        "workspace_proof": dict(workspace_proof) if isinstance(workspace_proof, dict) else None,
    }
    if isinstance(body.get("evidence"), Mapping):
        out["evidence"] = dict(body["evidence"])
    return out


def _fallback(agent: dict[str, Any]) -> dict[str, Any]:
    return {
        "generation": agent["generation"],
        "state": agent["state"],
        "readiness": agent["readiness"],
        "reachability": agent["reachability"],
        "activity": agent["activity"],
        "endpoint_ref": agent["endpoint_ref"],
        "persistent": agent["persistent"],
    }


def _retry(agent: dict[str, Any], now: datetime) -> tuple[int, str]:
    count = int(agent.get("retry_count", 0)) + 1
    delay = min(BACKOFF_BASE_SECONDS * (2 ** (count - 1)), BACKOFF_CAP_SECONDS)
    return count, _iso(now + timedelta(seconds=delay))


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Return fully-qualified session facts for one command."""
    state = _state(view)
    _check_project(state, command.get("project"))
    body = _body(command)
    kind = command.get("kind")

    if kind == "sessions.register":
        _require_owner(command)
        record = _initial_record(body)
        if record["agent_id"] in state.get("agents", {}):
            raise ValueError("agent is already registered; use sessions.replace")
        fields = {key: value for key, value in record.items() if key not in {"challenge_id", "challenge_sha256"}}
        return [
            {"kind": "sessions.registered", "body": {**fields, "state": "registered"}},
            {"kind": "sessions.challenge_issued", "body": {
                "agent_id": record["agent_id"], "generation": 1,
                "challenge_id": record["challenge_id"], "challenge_sha256": record["challenge_sha256"],
            }},
        ]

    agent_id = _text(body.get("agent_id"), "agent_id", limit=120)
    agent = _agent(state, agent_id)

    if kind == "sessions.rechallenge":
        _require_owner(command)
        if agent.get("state") != "challenging" or body.get("generation") != agent.get("generation"):
            raise ValueError("only the current unverified session may receive a new challenge")
        challenge_id, challenge_hash = _challenge(body)
        return [{"kind": "sessions.challenge_issued", "body": {
            "agent_id": agent_id, "generation": agent["generation"],
            "challenge_id": challenge_id, "challenge_sha256": challenge_hash,
        }}]

    if kind == "sessions.prove":
        generation = _generation(body.get("generation", agent.get("generation")))
        replacement = agent.get("replacement")
        target = replacement if replacement and generation == replacement.get("generation") else agent
        registration = target.get("registration") or {}
        if target is replacement and registration.get("purpose") == "replace" and body.get("memory") != "1":
            raise ValueError("QUADREG replacement requires verified memory before activation")
        proof = _proof(target, body, generation)
        if replacement and target is replacement:
            rep_next = {**replacement, "state": "ready", "readiness": "verified", "verified": True,
                        "reachability": "reachable", "activity": "idle", "challenge": None}
            if "readiness_level" in replacement:
                rep_next["readiness_level"] = "ready"
            return [{"kind": "sessions.replaced", "body": {
                "agent_id": agent_id,
                "previous": _fallback(agent),
                "replacement": rep_next,
                "proof": proof,
            }}]
        if generation != agent.get("generation") or agent.get("state") != "challenging":
            raise ValueError("session is not awaiting a first proof")
        return [{"kind": "sessions.ready", "body": {
            "agent_id": agent_id, "generation": generation, "proof": proof,
        }}]

    if kind == "sessions.replace":
        _require_owner(command)
        if agent.get("replacement") is not None:
            raise ValueError("a replacement challenge is already in progress")
        if agent.get("recovery_claim") is not None:
            raise ValueError("cannot replace a session with an active recovery claim")
        generation = _generation(body.get("generation"))
        if generation != agent.get("generation", 0) + 1:
            raise ValueError("replacement generation must be the active generation plus one")
        if body.get("headless"):
            raise ValueError("headless duplicate session replacement is not supported")
        challenge_id, challenge_hash = _challenge(body)
        endpoint_ref = body.get("endpoint_ref", agent["endpoint_ref"])
        transport = body.get("transport", agent["transport"])
        persistent = body.get("persistent", agent["persistent"])
        if transport != agent["transport"]:
            raise ValueError("replacement must preserve the registered transport")
        if transport == "local" and persistent is not True:
            raise ValueError("local Claude/Neon replacement must remain persistent")
        if persistent is not agent["persistent"]:
            raise ValueError("replacement must preserve persistent session setup")
        candidate = {
            "agent_id": agent_id, "generation": generation, "transport": transport,
            "persistent": persistent,
            "endpoint_ref": _text(endpoint_ref, "endpoint_ref", limit=500),
            "roles": _list(body.get("roles", agent["roles"]), "roles"),
            "capabilities": _list(body.get("capabilities", agent["capabilities"]), "capabilities"),
            "pool": body.get("pool", agent["pool"]),
            "state": "challenging", "readiness": "unverified", "reachability": "unknown",
            "activity": "unknown", "challenge": {"id": challenge_id, "sha256": challenge_hash},
        }
        if "provider" in agent or body.get("provider"):
            candidate["provider"] = body.get("provider", agent.get("provider"))
        if "readiness_level" in agent or body.get("readiness_level"):
            candidate["readiness_level"] = str(body.get("readiness_level") or ("bound" if transport == "local" else "registered"))
        if body.get("fresh_capability_proofs"):
            candidate["capabilities"] = [cap for cap in candidate["capabilities"] if cap not in _agents.EVIDENCE_CAPS]
            candidate["capability_evidence"] = {}
            candidate["registration"] = dict(body.get("registration") or {})
        elif isinstance(agent.get("capability_evidence"), Mapping):
            candidate["capability_evidence"] = dict(agent["capability_evidence"])
        if isinstance(agent.get("cli_options"), Mapping):
            candidate["cli_options"] = dict(agent["cli_options"])
        return [{"kind": "sessions.replacement_started", "body": {
            "agent_id": agent_id, "generation": generation, "replacement": candidate,
        }}]

    if kind == "sessions.cancel_replacement":
        _require_owner(command)
        if agent.get("replacement") is None:
            raise ValueError("no replacement challenge is in progress")
        return [{"kind": "sessions.replacement_cancelled", "body": {
            "agent_id": agent_id,
            "cancelled_generation": agent["replacement"].get("generation"),
            "reason": str(body.get("reason") or "cancelled by owner").strip()[:500],
        }}]

    if kind == "sessions.observe":
        principal = command.get("principal")
        role = principal.get("role") if isinstance(principal, dict) else command.get("role")
        actor_id = (principal.get("id") if isinstance(principal, dict) else None) or command.get("actor")
        if role is not None and role not in {"owner", "carrier", "supervisor", "luna"} and actor_id != agent_id:
            raise PermissionError("sessions.observe requires owner, carrier, supervisor, or self authority")
        generation = body.get("generation", agent.get("generation"))
        observation = body.get("observation")
        if not isinstance(observation, str) or observation not in _OBSERVATIONS:
            raise ValueError(f"observation must be one of {sorted(_OBSERVATIONS)}")
        now = _timestamp(command.get("at"))
        replacement = agent.get("replacement")
        generation = _generation(generation)
        if generation != agent.get("generation"):
            if replacement is None or generation != replacement.get("generation"):
                raise ValueError("observation generation is stale or unknown")
            return [{"kind": "sessions.replacement_observed", "body": {
                "agent_id": agent_id, "generation": generation,
                "observation": observation,
            }}]
        if agent.get("state") == "challenging" and observation != "disconnected":
            raise ValueError("challenging session cannot become ready via observe; submit sessions.prove")
        reachability = "disconnected" if observation == "disconnected" else "reachable"
        activity = "unknown" if observation == "disconnected" else observation
        if observation == "disconnected":
            failed = agent.get("state") not in {"disconnected", "recovering"}
            count, retry_at = _retry(agent, now) if failed else (
                int(agent.get("retry_count", 0)), agent.get("next_retry_at"))
        else:
            count, retry_at = 0, None
        return [{"kind": "sessions.observed", "body": {
            "agent_id": agent_id, "generation": generation, "observation": observation,
            "reachability": reachability, "activity": activity,
            "retry_count": count, "next_retry_at": retry_at,
        }}]

    if kind == "sessions.claim_recovery":
        generation = _generation(body.get("generation", agent.get("generation")))
        if generation != agent.get("generation"):
            raise ValueError("recovery claims must target the active generation")
        if agent.get("state") not in {"disconnected", "recovering"}:
            raise ValueError("recovery claims require a disconnected session")
        now = _timestamp(command.get("at"))
        current_claim = agent.get("recovery_claim")
        if current_claim and _timestamp(current_claim["lease_until"], "lease_until") > now:
            raise ValueError("session already has an active recovery claim")
        if current_claim:
            count, retry_at = _retry(agent, now)
            return [{"kind": "sessions.recovery_expired", "body": {
                "agent_id": agent_id, "generation": generation,
                "claim_id": current_claim["claim_id"], "retry_count": count,
                "next_retry_at": retry_at,
            }}]
        retry_at = agent.get("next_retry_at")
        if retry_at is not None and _timestamp(retry_at, "next_retry_at") > now:
            raise ValueError("recovery backoff has not elapsed")
        actor = command.get("actor") or (command.get("principal") or {}).get("id")
        claimant = _text(actor, "trusted actor", limit=120)
        claim_id = _text(body.get("claim_id"), "claim_id", limit=120)
        return [{"kind": "sessions.recovery_claimed", "body": {
            "agent_id": agent_id, "generation": generation,
            "claim_id": claim_id, "claimant": claimant,
            "lease_until": _iso(now + timedelta(seconds=RECOVERY_LEASE_SECONDS)),
        }}]

    if kind == "sessions.release_recovery":
        claim = agent.get("recovery_claim")
        if claim is None:
            raise ValueError("session has no active recovery claim")
        claim_id = _text(body.get("claim_id"), "claim_id", limit=120)
        if claim_id != claim.get("claim_id"):
            raise ValueError("recovery claim_id does not match")
        actor = command.get("actor") or (command.get("principal") or {}).get("id")
        if actor != claim.get("claimant"):
            raise PermissionError("only the recovery claimant can release this claim")
        outcome = body.get("outcome", "cancelled")
        if not isinstance(outcome, str) or outcome not in {"failed", "cancelled"}:
            raise ValueError("outcome must be 'failed' or 'cancelled'; report reachability with sessions.observe")
        if outcome == "failed":
            count, retry_at = _retry(agent, _timestamp(command.get("at")))
        else:
            count, retry_at = int(agent.get("retry_count", 0)), agent.get("next_retry_at")
        return [{"kind": "sessions.recovery_released", "body": {
            "agent_id": agent_id, "generation": agent["generation"],
            "claim_id": claim_id, "outcome": outcome,
            "retry_count": count, "next_retry_at": retry_at,
        }}]

    if kind == "sessions.bind_endpoint":
        _require_owner(command)
        generation = _generation(body.get("generation", agent.get("generation")))
        endpoint_ref = _text(body.get("endpoint_ref"), "endpoint_ref", limit=500)
        evidence = body.get("evidence")
        if not isinstance(evidence, Mapping) or not evidence:
            raise ValueError("sessions.bind_endpoint requires non-empty evidence")
        replacement = agent.get("replacement")
        target = replacement if replacement and generation == replacement.get("generation") else agent
        if generation != target.get("generation"):
            raise ValueError("bind_endpoint generation does not match active or pending replacement")
        if target.get("transport") == "chat" and _agents.is_url_like(endpoint_ref):
            raise ValueError("chat endpoint_ref must be a verified provider thread id, not a conversation URL")
        # Reject duplicate endpoint already bound to another agent in the same project.
        for other_id, other in state.get("agents", {}).items():
            if other_id == agent_id or not isinstance(other, Mapping):
                continue
            if other.get("endpoint_ref") == endpoint_ref:
                raise ValueError(f"endpoint_ref already bound to agent {other_id}")
            other_rep = other.get("replacement")
            if isinstance(other_rep, Mapping) and other_rep.get("endpoint_ref") == endpoint_ref:
                raise ValueError(f"endpoint_ref already bound to replacement of {other_id}")
        return [{"kind": "sessions.endpoint_bound", "body": {
            "agent_id": agent_id,
            "generation": generation,
            "endpoint_ref": endpoint_ref,
            "evidence": dict(evidence),
            "is_replacement": bool(replacement and target is replacement),
        }}]

    if kind == "sessions.mark_transport_verified":
        _require_owner(command)
        generation = _generation(body.get("generation", agent.get("generation")))
        evidence = body.get("evidence")
        if not isinstance(evidence, Mapping) or not evidence:
            raise ValueError("sessions.mark_transport_verified requires non-empty evidence")
        replacement = agent.get("replacement")
        target = replacement if replacement and generation == replacement.get("generation") else agent
        if generation != target.get("generation"):
            raise ValueError("mark_transport_verified generation does not match active or pending replacement")
        cur_level = target.get("readiness_level")
        if cur_level is not None and cur_level not in {"bound", "transport_verified"}:
            raise ValueError(f"cannot verify transport from readiness_level {cur_level!r}; bind endpoint first")
        return [{"kind": "sessions.transport_verified", "body": {
            "agent_id": agent_id,
            "generation": generation,
            "evidence": dict(evidence),
            "is_replacement": bool(replacement and target is replacement),
        }}]

    if kind == "sessions.grant_capability":
        _require_owner(command)
        capability = _text(body.get("capability"), "capability", limit=80)
        if capability not in _agents.CAPABILITIES:
            raise ValueError(f"unknown capability: {capability!r}")
        evidence = body.get("evidence")
        validated_ev: dict[str, Any] | None = None
        if capability in _agents.EVIDENCE_CAPS or capability == "supervision":
            validated_ev = _agents.validate_evidence(capability, evidence)
        elif isinstance(evidence, Mapping) and evidence:
            validated_ev = dict(evidence)
        generation = _generation(body.get("generation", agent["generation"]))
        replacement = agent.get("replacement") or {}
        if generation not in {agent["generation"], replacement.get("generation")}:
            raise ValueError("capability evidence is for an unknown generation")
        event = {"agent_id": agent_id, "capability": capability, "evidence": validated_ev}
        if generation != agent["generation"]:
            event["replacement_generation"] = generation
        return [{"kind": "sessions.capability_granted", "body": event}]

    if kind == "sessions.revoke_capability":
        _require_owner(command)
        capability = _text(body.get("capability"), "capability", limit=80)
        reason = _text(body.get("reason"), "reason", limit=500)
        return [{"kind": "sessions.capability_revoked", "body": {
            "agent_id": agent_id,
            "capability": capability,
            "reason": reason,
        }}]

    if kind == "sessions.require_reregistration":
        _require_owner(command)
        reason = _text(body.get("reason"), "reason", limit=500)
        return [{"kind": "sessions.reregistration_required", "body": {
            "agent_id": agent_id,
            "reason": reason,
        }}]

    if kind == "sessions.hold":
        _require_owner(command)
        now = _timestamp(command.get("at"))
        seconds = body.get("seconds", 3600)
        if isinstance(seconds, bool) or not isinstance(seconds, int) or not 60 <= seconds <= MAX_HOLD_SECONDS:
            raise ValueError(f"hold seconds must be an integer from 60 to {MAX_HOLD_SECONDS}")
        return [{"kind": "sessions.held", "body": {
            "agent_id": agent_id, "until": _iso(now + timedelta(seconds=seconds)),
            "seconds": seconds,
            "reason": _text(body.get("reason"), "reason", limit=500), "by": str(command.get("actor") or "owner"),
        }}]

    if kind == "sessions.release_hold":
        _require_owner(command)
        if not agent.get("hold"):
            raise ValueError("agent has no hold to release")
        return [{"kind": "sessions.hold_released", "body": {
            "agent_id": agent_id,
            **({"reflex": True} if body.get("reflex") else {}),
        }}]

    raise ValueError(f"unsupported session command: {kind!r}")


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Apply one session fact. Unknown event kinds are ignored."""
    kind = event.get("kind")
    known = {
        "sessions.registered", "sessions.challenge_issued", "sessions.ready",
        "sessions.replacement_started", "sessions.replacement_observed", "sessions.replaced",
        "sessions.replacement_cancelled",
        "sessions.observed", "sessions.recovery_claimed", "sessions.recovery_expired",
        "sessions.recovery_released", "sessions.held", "sessions.hold_released",
        "sessions.endpoint_bound", "sessions.transport_verified",
        "sessions.capability_granted", "sessions.capability_revoked",
        "sessions.reregistration_required",
    }
    if kind not in known:
        return state
    next_state = {**state, "agents": {key: dict(value) for key, value in state.get("agents", {}).items()}}
    project = event.get("project")
    _check_project(next_state, project)
    if project is not None:
        next_state["project"] = project
    body = event.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("event body must be an object")
    agent_id = body.get("agent_id")
    if not isinstance(agent_id, str):
        raise ValueError("session event requires agent_id")
    agents = next_state["agents"]

    if kind == "sessions.registered":
        if agent_id in agents:
            raise ValueError("agent is already registered")
        rec = {
            **{key: body[key] for key in (
                "agent_id", "generation", "transport", "persistent", "endpoint_ref",
                "roles", "capabilities", "pool",
            )},
            "state": "challenging", "readiness": "unverified", "reachability": "unknown",
            "activity": "unknown", "challenge": None, "retry_count": 0,
            "next_retry_at": None, "recovery_claim": None, "replacement": None,
            "stale_fallback": None,
        }
        for opt_key in ("provider", "readiness_level", "capability_evidence", "registration", "cli_options"):
            if opt_key in body:
                rec[opt_key] = dict(body[opt_key]) if isinstance(body[opt_key], dict) else body[opt_key]
        agents[agent_id] = rec
    elif kind == "sessions.challenge_issued":
        agent = _agent(next_state, agent_id)
        if body.get("generation") == agent["generation"] and agent["state"] == "challenging":
            agent["challenge"] = {"id": body["challenge_id"], "sha256": body["challenge_sha256"]}
    elif kind == "sessions.ready":
        agent = _agent(next_state, agent_id)
        if body.get("generation") != agent["generation"] or agent["state"] != "challenging":
            raise ValueError("ready event does not match a challenged generation")
        agent.update(state="ready", readiness="verified", verified=True, reachability="reachable", activity="idle",
                     challenge=None, retry_count=0, next_retry_at=None, recovery_claim=None)
        if "readiness_level" in agent:
            agent["readiness_level"] = "ready"
        agent["proof"] = dict(body.get("proof") or {})
    elif kind == "sessions.replacement_started":
        agent = _agent(next_state, agent_id)
        if body.get("generation") != agent["generation"] + 1 or agent.get("replacement") is not None:
            raise ValueError("replacement event does not advance the active generation")
        agent["replacement"] = dict(body["replacement"])
    elif kind == "sessions.replacement_observed":
        agent = _agent(next_state, agent_id)
        candidate = agent.get("replacement")
        if candidate is None or body.get("generation") != candidate.get("generation"):
            raise ValueError("replacement observation is stale or unknown")
        observation = body["observation"]
        candidate["reachability"] = "disconnected" if observation == "disconnected" else "reachable"
        candidate["activity"] = "unknown" if observation == "disconnected" else observation
        candidate["state"] = "disconnected" if observation == "disconnected" else "challenging"
    elif kind == "sessions.replaced":
        agent = _agent(next_state, agent_id)
        candidate = body["replacement"]
        if agent.get("replacement") is None or candidate.get("generation") != agent["replacement"].get("generation"):
            raise ValueError("replacement proof does not match the pending generation")
        agent.update(candidate)
        agent["replacement"] = None
        agent["stale_fallback"] = {**dict(body["previous"]), "state": "stale"}
        agent["proof"] = dict(body.get("proof") or {})
        agent["retry_count"] = 0
        agent["next_retry_at"] = None
        agent["recovery_claim"] = None
    elif kind == "sessions.replacement_cancelled":
        agent = _agent(next_state, agent_id)
        agent["replacement"] = None
    elif kind == "sessions.observed":
        agent = _agent(next_state, agent_id)
        if body.get("generation") != agent["generation"]:
            raise ValueError("observation generation does not match the active generation")
        observation = body["observation"]
        next_agent_state = (
            "disconnected" if observation == "disconnected"
            else "challenging" if agent.get("state") == "challenging"
            else "busy" if observation in {"busy", "working"} else "ready"
        )
        agent.update(
            state=next_agent_state,
            reachability=body["reachability"], activity=body["activity"],
            listening=(observation == "listening"),
            retry_count=body["retry_count"], next_retry_at=body["next_retry_at"],
        )
        if event.get("at"):
            agent["last_seen_at"] = event["at"]
        if observation != "disconnected":
            agent["recovery_claim"] = None
    elif kind == "sessions.recovery_claimed":
        agent = _agent(next_state, agent_id)
        if body.get("generation") != agent["generation"] or agent["state"] != "disconnected":
            raise ValueError("recovery claim does not match a disconnected generation")
        agent["state"] = "recovering"
        agent["recovery_claim"] = {key: body[key] for key in ("claim_id", "claimant", "lease_until")}
    elif kind == "sessions.recovery_expired":
        agent = _agent(next_state, agent_id)
        claim = agent.get("recovery_claim")
        if claim is None or body.get("claim_id") != claim.get("claim_id"):
            raise ValueError("expired recovery claim does not match")
        agent.update(state="disconnected", recovery_claim=None,
                     retry_count=body["retry_count"], next_retry_at=body["next_retry_at"])
    elif kind == "sessions.recovery_released":
        agent = _agent(next_state, agent_id)
        claim = agent.get("recovery_claim")
        if claim is None or body.get("claim_id") != claim.get("claim_id"):
            raise ValueError("released recovery claim does not match")
        agent.update(state="disconnected", recovery_claim=None,
                     retry_count=body["retry_count"], next_retry_at=body["next_retry_at"])
    elif kind == "sessions.held":
        agent = _agent(next_state, agent_id)
        agent["hold"] = {"until": body["until"], "reason": body["reason"], "by": body.get("by")}
    elif kind == "sessions.hold_released":
        agent = _agent(next_state, agent_id)
        agent["hold"] = None
        if body.get("reflex"):
            next_state["reflex_hold_releases"] = int(next_state.get("reflex_hold_releases", 0)) + 1
    elif kind == "sessions.endpoint_bound":
        agent = _agent(next_state, agent_id)
        target = agent.get("replacement") if body.get("is_replacement") else agent
        if isinstance(target, dict) and body.get("generation") == target.get("generation"):
            target["endpoint_ref"] = body["endpoint_ref"]
            target["readiness_level"] = "bound"
            target["bind_evidence"] = dict(body.get("evidence") or {})
            if body.get("is_replacement"):
                agent["replacement"] = target
    elif kind == "sessions.transport_verified":
        agent = _agent(next_state, agent_id)
        target = agent.get("replacement") if body.get("is_replacement") else agent
        if isinstance(target, dict) and body.get("generation") == target.get("generation"):
            target["readiness_level"] = "transport_verified"
            target["transport_evidence"] = dict(body.get("evidence") or {})
            if body.get("is_replacement"):
                agent["replacement"] = target
    elif kind == "sessions.capability_granted":
        agent = _agent(next_state, agent_id)
        target = agent
        if body.get("replacement_generation") is not None:
            target = agent.get("replacement") or {}
            if target.get("generation") != body["replacement_generation"]:
                raise ValueError("capability evidence no longer matches the replacement")
        cap = body["capability"]
        target["capabilities"] = sorted(set(list(target.get("capabilities") or []) + [cap]))
        if body.get("evidence") is not None:
            ev_map = dict(target.get("capability_evidence") or {})
            ev_map[cap] = dict(body["evidence"])
            target["capability_evidence"] = ev_map
    elif kind == "sessions.capability_revoked":
        agent = _agent(next_state, agent_id)
        cap = body["capability"]
        agent["capabilities"] = [c for c in (agent.get("capabilities") or []) if c != cap]
        ev_map = dict(agent.get("capability_evidence") or {})
        ev_map.pop(cap, None)
        agent["capability_evidence"] = ev_map
        revoked = dict(agent.get("revoked_capabilities") or {})
        revoked[cap] = body.get("reason")
        agent["revoked_capabilities"] = revoked
    elif kind == "sessions.reregistration_required":
        agent = _agent(next_state, agent_id)
        agent.update(state="challenging", readiness="unverified", verified=False, readiness_level="registered",
                     reregistration_reason=body.get("reason"))
    return next_state


def on_hold(agent: Mapping[str, Any] | None, now: datetime | None) -> bool:
    """True while an agent's hold has not expired (no clock: a recorded hold counts)."""
    hold = (agent or {}).get("hold") if isinstance(agent, Mapping) else None
    if not isinstance(hold, Mapping) or not hold.get("until"):
        return False
    if now is None:
        return True
    try:
        return _timestamp(hold["until"], "hold.until") > now
    except ValueError:
        return False


def is_eligible(
    agent: dict[str, Any] | None,
    *,
    now: datetime | None = None,
    max_heartbeat_age: int = 300,
    require_endpoint: bool = True,
    allow_listening: bool = True,
) -> tuple[bool, str]:
    """Single authoritative Sessions eligibility rule shared by Scheduler and Research (E3).

    A verified idle or listening generation on a reachable endpoint is eligible.
    A verified local listener receives work directly without requiring a second wake.
    """
    if not isinstance(agent, dict):
        return False, "agent_missing"
    if (agent.get("replacement") or {}).get("registration"):
        return False, "quadron_replacement_pending"
    if "readiness_level" in agent and str(agent.get("readiness_level")) != "ready":
        return False, f"agent_not_ready:{agent.get('readiness_level')}"
    if str(agent.get("state", "")).casefold() != "ready":
        return False, "agent_not_verified_ready"
    verified = agent.get("readiness") == "verified" or agent.get("verified") is True
    if not verified:
        return False, "agent_not_verified_ready"
    generation = agent.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        return False, "agent_generation_missing"
    if require_endpoint and not agent.get("endpoint_ref"):
        return False, "agent_endpoint_missing"
    reachability = agent.get("reachability")
    if reachability is not None and str(reachability).casefold() == "disconnected":
        return False, "agent_disconnected"
    if on_hold(agent, now):
        return False, "agent_on_hold"
    activity = str(agent.get("activity", "idle")).casefold()
    if activity in {"busy", "working"}:
        return False, "agent_busy"
    health = agent.get("health")
    if health is not None and str(health).casefold() not in {"healthy", "ready", "ok"}:
        return False, "agent_health_unhealthy"
    if now is not None and agent.get("last_seen_at") is not None:
        try:
            last_seen = _timestamp(agent["last_seen_at"], "agent.last_seen_at")
        except ValueError:
            return False, "agent_heartbeat_invalid"
        age = (now - last_seen).total_seconds()
        if age < 0 or age > max_heartbeat_age:
            return False, "agent_heartbeat_stale"
    is_listener = agent.get("listening") is True or activity == "listening"
    if is_listener and not allow_listening:
        return False, "agent_already_listening"
    if is_listener:
        return True, "verified_listening_no_wake_needed"
    return True, "healthy_verified_ready"


def is_ready(agent: dict[str, Any]) -> bool:
    """Only verified and idle/listening generations can receive new work."""
    ok, _reason = is_eligible(agent, require_endpoint=False, allow_listening=True)
    return ok


def ready_agents(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ready session records in stable identity order."""
    return [state["agents"][agent_id] for agent_id in sorted(state.get("agents", {}))
            if is_ready(state["agents"][agent_id])]
