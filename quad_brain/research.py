"""Deterministic, project-local research collaboration state machine.

The runtime owns persistence and trusted command metadata. This module only
turns commands into facts and applies those facts to a plain dictionary.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any

from . import sessions as _sessions
from .intents import normalize_team_hint


HELP_LEASE_SECONDS = 300
MAX_TEAM_CAPABILITIES = 16


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def validate_expected_minutes(value: Any) -> int:
    from .adaptive import PARAMETER_BOUNDS

    maximum = int(PARAMETER_BOUNDS["assignment_lease_s"][1]) // 60
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"expected_minutes must be a whole number from 1 to {maximum}")
    return value


def _string_list(value: Any, name: str, *, required: bool = False) -> list[str]:
    if value is None and not required:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must be a list of non-empty strings")
    result = list(dict.fromkeys(item.strip() for item in value))
    if required and not result:
        raise ValueError(f"{name} must contain at least one value")
    return result


def _at(command: dict[str, Any]) -> datetime:
    value = command.get("at")
    if not isinstance(value, str):
        raise ValueError("command.at must be an ISO 8601 timestamp with an offset")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("command.at must be an ISO 8601 timestamp with an offset") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("command.at must include an explicit UTC offset")
    return parsed


def _context(view: dict[str, Any], command: dict[str, Any]) -> tuple[dict[str, Any], str, int, datetime]:
    if not isinstance(command, dict):
        raise ValueError("command must be a dictionary")
    project = _required_text(command.get("project"), "command.project")
    state = view.get("research", {}) if isinstance(view, dict) else {}
    if not isinstance(state, dict):
        raise ValueError("view.research must be a dictionary")
    state_project = state.get("_project")
    if state_project is not None and state_project != project:
        raise ValueError("research state belongs to a different project")
    principal = command.get("principal") or {}
    if not isinstance(principal, dict):
        raise ValueError("command.principal must be a dictionary")
    actor = _required_text(principal.get("id", command.get("actor")), "command.actor")
    generation = principal.get("generation", command.get("generation", 1))
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ValueError("command generation must be a positive integer")
    return state, actor, generation, _at(command)


def _new_state() -> dict[str, Any]:
    return {
        "opportunities": {},
        "tasks": {},
        "assignments": {},
        "results": {},
        "help_requests": {},
        "teams": {},
        "reviews": {},
        "strategies": {},
        "formulas": {},
        "active_strategy_id": None,
        "criteria_revision": 0,
        "progress_checks": {},
        "progress_history": [],
        "blind_probes": {},
        "novelty_checks": {},
        "appeals": {},
        "side_work_frozen": False,
        "exploration_frozen": False,
        "project_closure": None,
    }


def _mapping(state: dict[str, Any], name: str) -> dict[str, Any]:
    value = state.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"research state {name} must be a dictionary")
    return value


def _record(mapping: dict[str, Any], key: str, label: str) -> dict[str, Any]:
    item = mapping.get(key)
    if item is None:
        raise KeyError(f"unknown {label}: {key}")
    return item


def _session_agents(view: dict[str, Any]) -> dict[str, Any]:
    sessions = view.get("sessions", {}) if isinstance(view, dict) else {}
    agents = sessions.get("agents", {}) if isinstance(sessions, dict) else {}
    if not isinstance(agents, dict):
        raise ValueError("view.sessions.agents must be a dictionary")
    return agents


def _agent(view: dict[str, Any], agent_id: str, generation: int | None = None) -> dict[str, Any]:
    agents = _session_agents(view)
    item = agents.get(agent_id)
    if item is None:
        raise KeyError(f"unknown agent: {agent_id}")
    if not isinstance(item, dict):
        raise ValueError(f"agent is not Ready: {agent_id}")
    if "readiness" in item or "verified" in item:
        ok, reason = _sessions.is_eligible(item, require_endpoint=False, allow_listening=True)
        if not ok:
            raise ValueError(f"agent is not Ready ({reason}): {agent_id}")
    elif str(item.get("state", "")).casefold() != "ready":
        raise ValueError(f"agent is not Ready: {agent_id}")
    current_generation = item.get("generation")
    if isinstance(current_generation, bool) or not isinstance(current_generation, int) or current_generation < 1:
        raise ValueError(f"agent has no valid generation: {agent_id}")
    if generation is not None and generation != current_generation:
        raise ValueError(f"stale agent generation for {agent_id}")
    capabilities = item.get("capabilities", [])
    if not isinstance(capabilities, list) or any(not isinstance(cap, str) for cap in capabilities):
        raise ValueError(f"agent capabilities are invalid: {agent_id}")
    return {**item, "id": agent_id, "generation": current_generation,
            "capabilities": sorted(set(cap.strip() for cap in capabilities if cap.strip()))}


def _capacity(agent: dict[str, Any]) -> int:
    value = agent.get("capacity", agent.get("max_concurrent", 1))
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"agent capacity must be a positive integer: {agent['id']}")
    return value


def _available_agent(view: dict[str, Any], state: dict[str, Any], agent_id: str, required: list[str],
                     *, at: datetime, generation: int | None = None) -> dict[str, Any]:
    from .adaptive import agent_load

    agent = _agent(view, agent_id, generation)
    missing = sorted(set(required) - set(agent["capabilities"]))
    if missing:
        raise ValueError(f"agent {agent_id} lacks capabilities: {', '.join(missing)}")
    if agent_load({**view, "research": state}, agent_id, at, include_dispatches=False) >= _capacity(agent):
        raise ValueError(f"agent has no available capacity: {agent_id}")
    return agent


def _task(state: dict[str, Any], task_id: str) -> dict[str, Any]:
    return _record(_mapping(state, "tasks"), task_id, "task")


def _result(state: dict[str, Any], result_id: str) -> dict[str, Any]:
    return _record(_mapping(state, "results"), result_id, "result")


def _branch_peer(state: dict[str, Any], task: dict[str, Any]) -> list[dict[str, Any]]:
    opportunity_id, branch_id = task.get("opportunity_id"), task.get("branch_id")
    if not opportunity_id or not branch_id:
        return []
    return [other for other in _mapping(state, "tasks").values()
            if other.get("opportunity_id") == opportunity_id and other.get("branch_id")
            and other.get("id") != task.get("id")]


def _check_branch_independence(state: dict[str, Any], task: dict[str, Any], agent_ids: list[str]) -> None:
    peers = _branch_peer(state, task)
    for peer in peers:
        peer_agents = {item.get("agent_id") for item in _mapping(state, "assignments").values()
                       if item.get("task_id") == peer["id"]}
        overlap = peer_agents.intersection(agent_ids)
        if overlap:
            raise ValueError(f"independent branches must use different researchers: {sorted(overlap)[0]}")


def _has_path(state: dict[str, Any], start: str, target: str) -> bool:
    tasks = _mapping(state, "tasks")
    pending, seen = [start], set()
    while pending:
        current = pending.pop()
        if current == target:
            return True
        if current in seen:
            continue
        seen.add(current)
        node = tasks.get(current)
        if node:
            pending.extend(node.get("dependencies", []))
    return False


def _check_dependency(state: dict[str, Any], task_id: str, dependency_id: str) -> None:
    _task(state, task_id)
    dependency = _task(state, dependency_id)
    task = _task(state, task_id)
    if task_id == dependency_id or _has_path(state, dependency_id, task_id):
        raise ValueError("dependency would create a cycle")
    if (task.get("opportunity_id") and task.get("opportunity_id") == dependency.get("opportunity_id")
            and task.get("branch_id") and dependency.get("branch_id")):
        raise ValueError("independent branches cannot depend on each other")


def _influences(state: dict[str, Any], result_ids: Any, actor: str) -> list[str]:
    ids = _string_list(result_ids, "influenced_by")
    for result_id in ids:
        source = _result(state, result_id)
        if source.get("author_id") == actor:
            raise ValueError("peer-driven revision must cite another researcher")
    return ids


def _evidence(value: Any, project: str | None) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError("evidence must be a list")
    for reference in value:
        if not isinstance(reference, (str, dict)):
            raise ValueError("evidence entries must be strings or reference objects")
        if isinstance(reference, dict) and project and "project" in reference and reference["project"] != project:
            raise ValueError("evidence reference belongs to a different project")
    return deepcopy(value)


def _event(name: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"kind": f"research.{name}", "body": body}]


def _open(view: dict[str, Any], state: dict[str, Any], actor: str, at: datetime,
          body: dict[str, Any]) -> list[dict[str, Any]]:
    record_type = body.get("record_type", "task")
    if record_type == "opportunity":
        opportunity_id = _required_text(body.get("opportunity_id"), "opportunity_id")
        opportunities = _mapping(state, "opportunities")
        if opportunity_id in opportunities:
            raise ValueError(f"opportunity already exists: {opportunity_id}")
        record = {"id": opportunity_id, "title": _required_text(body.get("title"), "title"),
                  "objective": _required_text(body.get("objective"), "objective"), "status": "open",
                  "created_by": actor, "created_at": at.isoformat()}
        return _event("opportunity_opened", {"opportunity": record})
    if record_type != "task":
        raise ValueError("record_type must be 'task' or 'opportunity'")

    task_id = _required_text(body.get("task_id"), "task_id")
    tasks = _mapping(state, "tasks")
    if task_id in tasks:
        raise ValueError(f"task already exists: {task_id}")
    opportunity_id = body.get("opportunity_id")
    if opportunity_id is not None:
        opportunity_id = _required_text(opportunity_id, "opportunity_id")
        opportunity = _record(_mapping(state, "opportunities"), opportunity_id, "opportunity")
        if opportunity.get("status") != "open":
            raise ValueError("cannot add a task to a closed opportunity")
    branch_id = body.get("branch_id")
    approach = body.get("approach")
    if branch_id is not None:
        if not opportunity_id:
            raise ValueError("branch_id requires an opportunity_id")
        branch_id = _required_text(branch_id, "branch_id")
        approach = _required_text(approach, "approach")
        for existing in tasks.values():
            if existing.get("opportunity_id") != opportunity_id or not existing.get("branch_id"):
                continue
            if existing["branch_id"] == branch_id:
                raise ValueError(f"branch already exists: {branch_id}")
            if existing.get("approach", "").casefold() == approach.casefold():
                raise ValueError("independent branches need distinct approaches")
    dependencies = _string_list(body.get("dependencies"), "dependencies")
    for dependency_id in dependencies:
        _task(state, dependency_id)
        dependency = _task(state, dependency_id)
        if branch_id and dependency.get("opportunity_id") == opportunity_id and dependency.get("branch_id"):
            raise ValueError("independent branches cannot depend on each other")
    parent = body.get("parent_task_id")
    if parent:
        parent = _task(state, _required_text(parent, "parent_task_id"))["id"]
    delegate = body.get("delegate_to")
    if delegate:
        delegate = _required_text(delegate, "delegate_to")
        if delegate not in _session_agents(view):
            raise ValueError("delegation recipient must be registered in this project")
    team_hint = normalize_team_hint(body.get("team_hint", {}))
    required = _string_list(body.get("required_capabilities"), "required_capabilities")
    prerequisite = body.get("prerequisite")
    if prerequisite is not None:
        prerequisite = _required_text(prerequisite, "prerequisite condition")
    task = {
        "id": task_id,
        "opportunity_id": opportunity_id,
        "branch_id": branch_id,
        "approach": approach,
        **({"parent_task_id": parent} if parent else {}),
        **({"delegate_to": delegate} if delegate else {}),
        "title": _required_text(body.get("title"), "title"),
        "objective": _required_text(body.get("objective"), "objective"),
        **({"expected_minutes": validate_expected_minutes(body["expected_minutes"])} if "expected_minutes" in body else {}),
        "required_capabilities": list(dict.fromkeys([*required, *team_hint])),
        **({"team_hint": team_hint} if team_hint else {}),
        "dependencies": dependencies,
        **({"prerequisite": prerequisite} if prerequisite else {}),
        "require_independent_review": bool(prerequisite or body.get("require_independent_review", False)),
        "is_side_work": bool(body.get("is_side_work", False)),
        "is_exploration": bool(body.get("is_exploration", False)),
        # A proposal waits for a strategy decision before it is scheduled.
        "status": "proposed" if body.get("proposed") else "open",
        **({"proposed_by": _required_text(body["proposed_by"], "proposed_by")} if body.get("proposed_by") else {}),
        **({"check_id": _required_text(body["check_id"], "check_id")} if body.get("check_id") else {}),
        **({"rationale": str(body["rationale"])} if body.get("rationale") else {}),
        "created_by": actor,
        "created_at": at.isoformat(),
        "assignment_ids": [],
        "latest_result_id": None,
        "team_id": None,
    }
    return _event("opened", {"task": task})


def _close_opportunity(state: dict[str, Any], actor: str, at: datetime,
                       body: dict[str, Any]) -> list[dict[str, Any]]:
    opportunity_id = _required_text(body.get("opportunity_id"), "opportunity_id")
    opportunity = _record(_mapping(state, "opportunities"), opportunity_id, "opportunity")
    if opportunity.get("status") != "open":
        raise ValueError("opportunity is already closed")
    tasks = [item for item in _mapping(state, "tasks").values()
             if item.get("opportunity_id") == opportunity_id]
    if not tasks:
        raise ValueError("an opportunity needs at least one task before it can close")
    if any(item.get("status") != "completed" for item in tasks):
        raise ValueError("all opportunity tasks must be completed before it closes")
    return _event("opportunity_closed", {"opportunity_id": opportunity_id, "closed_by": actor,
                                         "closed_at": at.isoformat()})


def _check_not_closed(view: dict[str, Any], state: dict[str, Any]) -> None:
    closure = state.get("project_closure")
    if not isinstance(closure, dict):
        return
    control_rev = (view.get("control") or {}).get("objective_revision", 0) if isinstance(view, dict) else 0
    if closure.get("objective_revision") == control_rev:
        raise ValueError("project objective is already completed; an owner objective revision is required for new leases")


def _assign(view: dict[str, Any], state: dict[str, Any], actor: str, at: datetime,
            body: dict[str, Any]) -> list[dict[str, Any]]:
    _check_not_closed(view, state)
    task_id = _required_text(body.get("task_id"), "task_id")
    task = _task(state, task_id)
    if task.get("is_side_work") and state.get("side_work_frozen"):
        raise ValueError("side work leases are currently frozen")
    if task.get("is_exploration") and state.get("exploration_frozen"):
        raise ValueError("discretionary exploration leases are currently frozen")
    if task.get("status") not in {"open", "active"}:
        raise ValueError(f"task cannot be assigned in state {task.get('status')}")
    if pending := unmet_dependencies(state, task):
        raise ValueError(f"task dependencies are not complete with required evidence: {', '.join(pending)}")
    if task.get("team_id") or any(
        item.get("task_id") == task_id
        and item.get("status") == "active"
        and (
            item.get("lease_until") is None
            or datetime.fromisoformat(str(item["lease_until"]).replace("Z", "+00:00")) > at
        )
        for item in _mapping(state, "assignments").values()
    ):
        raise ValueError("task already has active assignments")
    agent_id = _required_text(body.get("agent_id"), "agent_id")
    _check_branch_independence(state, task, [agent_id])
    required = task.get("required_capabilities", [])
    agent = _available_agent(view, state, agent_id, required, at=at)
    assignment_id = _required_text(body.get("assignment_id"), "assignment_id")
    if assignment_id in _mapping(state, "assignments"):
        raise ValueError(f"assignment already exists: {assignment_id}")
    influenced_by = _influences(state, body.get("influenced_by", []), agent_id)
    lease_until = body.get("lease_until")
    if lease_until is not None:
        parsed_lease = datetime.fromisoformat(str(lease_until).replace("Z", "+00:00"))
        if parsed_lease <= at:
            raise ValueError("assignment lease_until must be in the future")
    assignment = {"assignment_id": assignment_id, "task_id": task_id, "agent_id": agent_id,
                  "generation": agent["generation"], "status": "active", "assigned_by": actor,
                  "assigned_at": at.isoformat(), "lease_until": lease_until,
                  "plan": body.get("plan"), "influenced_by": influenced_by,
                  **({"origin": "workspace"} if body.get("origin") == "workspace" and actor == agent_id else {}),
                  **({"prediction": _prediction(body["prediction"])} if body.get("prediction") is not None else {})}
    return _event("assigned", {"assignment": assignment})


def _result_command(view: dict[str, Any], state: dict[str, Any], actor: str, generation: int,
                    at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    assignment_id = _required_text(body.get("assignment_id"), "assignment_id")
    assignment = _record(_mapping(state, "assignments"), assignment_id, "assignment")
    if assignment.get("agent_id") != actor:
        raise PermissionError("only the assigned researcher can report this result")
    if assignment.get("generation") != generation:
        raise PermissionError("assignment belongs to a different agent generation")
    if assignment.get("lease_until") is not None:
        if at >= datetime.fromisoformat(str(assignment["lease_until"]).replace("Z", "+00:00")):
            raise PermissionError("assignment lease has expired; cannot close or report under an expired lease")
    agent = _agent(view, actor, generation)
    task = _task(state, assignment["task_id"])
    status = body.get("status", "complete")
    if not isinstance(status, str) or status not in {"complete", "partial", "failed", "blocked"}:
        raise ValueError("result status must be complete, partial, failed or blocked")
    result_id = _required_text(body.get("result_id"), "result_id")
    results = _mapping(state, "results")
    if result_id in results:
        raise ValueError(f"result already exists: {result_id}")
    revision_of = body.get("revision_of")
    if revision_of is not None:
        revision_of = _required_text(revision_of, "revision_of")
        previous = _result(state, revision_of)
        if previous.get("task_id") != task["id"] or previous.get("author_id") != actor:
            raise ValueError("a result revision must supersede this researcher's result for the same task")
        if task.get("latest_result_id") != revision_of:
            raise ValueError("result revision must supersede the latest result")
        if assignment.get("status") != "completed":
            raise ValueError("only a completed assignment can revise its result")
    elif assignment.get("status") != "active":
        raise ValueError("assignment is not active; a revision_of result is required")
    influenced_by = _influences(state, body.get("influenced_by", []), actor)
    if influenced_by and not _required_text(body.get("revision_reason"), "revision_reason"):
        raise ValueError("peer-driven results need a revision_reason")
    evidence = _evidence(body.get("evidence", []), state.get("_project"))
    record = {"result_id": result_id, "task_id": task["id"], "assignment_id": assignment_id,
              "agent_id": actor, "generation": agent["generation"], "author_id": actor,
              "status": status, "summary": _required_text(body.get("summary"), "summary"),
              "evidence": evidence, "influenced_by": influenced_by,
              "revision_reason": body.get("revision_reason"), "plan_revision": body.get("plan_revision"),
              "revision_of": revision_of, "recorded_at": at.isoformat()}
    if task.get("prerequisite"):
        outcome = validate_prerequisite_outcome(view, status, body.get("prerequisite_outcome"), evidence)
        if outcome:
            record["prerequisite_outcome"] = outcome
    if body.get("source_improvement") is not None:
        meta = body["source_improvement"]
        control = view.get("control") or {}
        if (not isinstance(meta, dict) or status != "complete" or meta.get("objective_revision") != control.get("objective_revision")
                or meta.get("epoch") != control.get("epoch") or control.get("mode") != "running"
                or meta.get("strategy_id") != state.get("active_strategy_id")
                or meta.get("criteria_revision") != state.get("criteria_revision")
                or not isinstance(meta.get("artifact"), dict) or meta["artifact"].get("project") != state.get("_project")
                or any(not isinstance(meta.get(k), str) or not meta[k] for k in ("base_revision", "snapshot_digest", "replay_id", "dispatch_id"))):
            raise PermissionError("source candidate requires a current authenticated complete research result")
        dispatch = ((view.get("dispatch") or {}).get("dispatches") or {}).get(meta["dispatch_id"], {})
        ctx = dispatch.get("context") or {}
        if (dispatch.get("dispatch_kind") != "task" or dispatch.get("agent_id") != actor
                or dispatch.get("generation") != agent["generation"] or ctx.get("assignment_id") != assignment_id
                or ctx.get("source_improvement_replay") != meta["replay_id"]
                or ctx.get("source_improvement_epoch") != meta["epoch"]
                or ctx.get("source_improvement_objective_revision") != meta["objective_revision"]
                or ctx.get("source_improvement_strategy") != meta.get("strategy_id")
                or ctx.get("source_improvement_criteria") != meta.get("criteria_revision")):
            raise PermissionError("source proposal must be bound to its authenticated task dispatch")
        record["source_improvement"] = deepcopy(meta)
    return _event("result_recorded", {"result": record})


def _request_help(state: dict[str, Any], actor: str, generation: int, at: datetime,
                  body: dict[str, Any]) -> list[dict[str, Any]]:
    raw_task_id = body.get("task_id")
    task_id: str | None = None
    if raw_task_id is not None and str(raw_task_id).strip():
        task_id = _required_text(raw_task_id, "task_id")
        task = _task(state, task_id)
        if task.get("status") not in {"open", "active"}:
            raise ValueError("help can only be requested for an open or active task")
    help_id = _required_text(body.get("help_id"), "help_id")
    requests = _mapping(state, "help_requests")
    if help_id in requests:
        raise ValueError(f"help request already exists: {help_id}")
    target_agent = body.get("target_agent")
    if target_agent is not None:
        target_agent = _required_text(target_agent, "target_agent")
        if len(target_agent) > 160 or target_agent == actor:
            raise ValueError("target_agent must name a different agent and fit in 160 characters")
    record = {"help_id": help_id, "task_id": task_id, "scope": "task" if task_id else "general",
              "target_agent": target_agent, "requester_id": actor,
              "requester_generation": generation,
              "capabilities": _string_list(body.get("capabilities", []), "capabilities"),
              "question": _required_text(body.get("question"), "question"), "status": "open",
              "requested_at": at.isoformat(), "claimant_id": None, "claimant_generation": None,
              "claimed_at": None, "expires_at": None, "claims": [], "replies": [], "resolution": None}
    record["resolutions"] = []
    return _event("help_requested", {"help_request": record})


def _claim_help(view: dict[str, Any], state: dict[str, Any], actor: str, generation: int,
                at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    help_id = _required_text(body.get("help_id"), "help_id")
    request = _record(_mapping(state, "help_requests"), help_id, "help request")
    if request.get("requester_id") == actor:
        raise PermissionError("requesters cannot claim their own help request")
    if request.get("target_agent") not in {None, actor}:
        raise PermissionError("only the addressed agent can claim this help request")
    if request.get("status") != "open":
        raise ValueError("help request is not available to claim")
    agent = _available_agent(view, state, actor, request.get("capabilities", []), at=at, generation=generation)
    # The claim lease may be set by the caller from observed help reply times (bounded);
    # HELP_LEASE_SECONDS is the default when no evidence is supplied.
    lease_seconds = body.get("lease_seconds", HELP_LEASE_SECONDS)
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)) or not 60 <= lease_seconds <= 7 * 86400:
        raise ValueError("lease_seconds must be a number between 60 and 604800")
    claim = {"agent_id": actor, "generation": agent["generation"], "claimed_at": at.isoformat(),
             "expires_at": (at + timedelta(seconds=float(lease_seconds))).isoformat()}
    return _event("help_claimed", {"help_id": help_id, "claim": claim})


def _expire_help(state: dict[str, Any], at: datetime, body: dict[str, Any], *, release: bool = False) -> list[dict[str, Any]]:
    help_id = _required_text(body.get("help_id"), "help_id")
    request = _record(_mapping(state, "help_requests"), help_id, "help request")
    if request.get("status") != "claimed":
        raise ValueError("only a claimed help request can expire")
    expires_at = datetime.fromisoformat(request["expires_at"])
    if release and request.get("claimed_at") != body.get("claimed_at"):
        raise ValueError("help claim changed before release")
    if at < expires_at and not release:
        raise ValueError("help claim has not expired")
    return _event("help_expired", {"help_id": help_id, "expired_at": at.isoformat(),
                                    "claimant_id": request.get("claimant_id"),
                                    "claimant_generation": request.get("claimant_generation"),
                                    **({"reason": _required_text(body.get("reason"), "reason")} if release else {})})


def _reply_help(view: dict[str, Any], state: dict[str, Any], actor: str, generation: int,
                at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    help_id = _required_text(body.get("help_id"), "help_id")
    request = _record(_mapping(state, "help_requests"), help_id, "help request")
    if request.get("status") != "claimed" or request.get("claimant_id") != actor:
        raise PermissionError("only the current claimant can reply to this help request")
    if request.get("claimant_generation") != generation:
        raise PermissionError("help claim belongs to a different agent generation")
    _agent(view, actor, generation)
    if at >= datetime.fromisoformat(request["expires_at"]):
        raise ValueError("help claim expired; expire it before another reply")
    outcome = body.get("outcome")
    if not isinstance(outcome, str) or outcome not in {"answered", "failed"}:
        raise ValueError("help reply outcome must be answered or failed")
    reply = {"agent_id": actor, "generation": generation, "outcome": outcome,
             "text": _required_text(body.get("text"), "text"), "replied_at": at.isoformat(),
             "evidence": _evidence(body.get("evidence", []), state.get("_project"))}
    return _event("help_reply_recorded", {"help_id": help_id, "reply": reply})


def _resolve_help(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    help_id = _required_text(body.get("help_id"), "help_id")
    request = _record(_mapping(state, "help_requests"), help_id, "help request")
    if request.get("requester_id") != actor:
        raise PermissionError("only the requester can resolve a help request")
    if request.get("status") != "awaiting_requester":
        raise ValueError("help request has no successful reply awaiting resolution")
    resolution = body.get("resolution")
    if not isinstance(resolution, str) or resolution not in {"resolved", "unresolved"}:
        raise ValueError("resolution must be resolved or unresolved")
    note = body.get("note")
    if note is not None:
        note = _required_text(note, "note")
    return _event("help_resolved", {"help_id": help_id, "requester_id": actor,
                                    "resolution": resolution, "note": note, "resolved_at": at.isoformat()})


def _team(view: dict[str, Any], state: dict[str, Any], actor: str, at: datetime,
          body: dict[str, Any]) -> list[dict[str, Any]]:
    _check_not_closed(view, state)
    task_id = _required_text(body.get("task_id"), "task_id")
    task = _task(state, task_id)
    if task.get("is_side_work") and state.get("side_work_frozen"):
        raise ValueError("side work leases are currently frozen")
    if task.get("is_exploration") and state.get("exploration_frozen"):
        raise ValueError("discretionary exploration leases are currently frozen")
    live = [a for a in _mapping(state, "assignments").values()
            if isinstance(a, dict) and a.get("task_id") == task_id and a.get("status") == "active"]
    if task.get("status") != "open" or live:
        raise ValueError("team can only form for an open task without active assignments")
    if pending := unmet_dependencies(state, task):
        raise ValueError(f"task dependency is not completed with required evidence: {', '.join(pending)}")
    required = _string_list(body.get("required_capabilities", task.get("required_capabilities", [])),
                            "required_capabilities", required=True)
    if len(required) > MAX_TEAM_CAPABILITIES:
        raise ValueError(f"team proposals support at most {MAX_TEAM_CAPABILITIES} capabilities")
    team_id = _required_text(body.get("team_id"), "team_id")
    if team_id in _mapping(state, "teams"):
        raise ValueError(f"team already exists: {team_id}")

    from .adaptive import agent_load

    capacity_view = {**view, "research": state}
    candidates: list[tuple[str, int, list[str], int]] = []
    for agent_id in sorted(_session_agents(view)):
        try:
            agent = _agent(view, agent_id)
        except ValueError:
            continue
        load = agent_load(capacity_view, agent_id, at, include_dispatches=False)
        if load >= _capacity(agent) or not set(required).intersection(agent["capabilities"]):
            continue
        if _agent_has_capacity_conflict(state, task, agent_id):
            continue
        candidates.append((agent_id, agent["generation"], agent["capabilities"], load))

    # Dynamic set cover: minimize member count, then existing load, then stable IDs.
    cap_index = {cap: idx for idx, cap in enumerate(required)}
    full = (1 << len(required)) - 1
    choices: dict[int, tuple[str, ...]] = {0: ()}
    candidate_by_id = {item[0]: item for item in candidates}

    def score(member_ids: tuple[str, ...]) -> tuple[Any, ...]:
        return (len(member_ids), sum(candidate_by_id[item][3] for item in member_ids), member_ids)

    for agent_id, _generation, capabilities, _load in candidates:
        mask = sum(1 << cap_index[cap] for cap in set(capabilities).intersection(required))
        for old_mask, members in list(choices.items()):
            new_mask = old_mask | mask
            if new_mask == old_mask:
                continue
            new_members = tuple(sorted((*members, agent_id)))
            prior = choices.get(new_mask)
            if prior is None or score(new_members) < score(prior):
                choices[new_mask] = new_members
    chosen = choices.get(full)
    preferred = body.get("members")
    if preferred is not None:
        # The Scheduler's chosen team is honoured when it is valid: every member available
        # and the team covers every required capability. Otherwise the request fails rather
        # than silently substituting a different team.
        preferred_ids = tuple(sorted(set(_string_list(preferred, "members", required=True))))
        if any(agent_id not in candidate_by_id for agent_id in preferred_ids):
            raise ValueError("a preferred team member is not an available Ready candidate")
        covered = set().union(*(set(candidate_by_id[a][2]) for a in preferred_ids)) if preferred_ids else set()
        if not set(required).issubset(covered):
            raise ValueError("the preferred team does not cover the required capabilities")
        chosen = preferred_ids
    if chosen is None:
        raise ValueError("no available Ready team covers the requested capabilities")
    lease_until = body.get("lease_until")
    if lease_until is not None:
        lease_at = datetime.fromisoformat(str(lease_until).replace("Z", "+00:00"))
        if lease_at <= at:
            raise ValueError("team lease must end in the future")
        lease_until = lease_at.isoformat()
    _check_branch_independence(state, task, list(chosen))
    members = [{"agent_id": item[0], "generation": item[1], "capabilities": item[2]} for item in
               (candidate_by_id[agent_id] for agent_id in chosen)]
    assignments = [{"assignment_id": f"{team_id}/{member['agent_id']}", "task_id": task_id,
                    "agent_id": member["agent_id"], "generation": member["generation"], "status": "active",
                    "assigned_by": actor, "assigned_at": at.isoformat(), "team_id": team_id,
                    **({"lease_until": lease_until} if lease_until else {})}
                   for member in members]
    team = {
        "team_id": team_id,
        "task_id": task_id,
        "required_capabilities": required,
        "members": members,
        "require_independent_review": bool(body.get("require_independent_review", task.get("require_independent_review", False))),
        "review_scope": "current_contributions",
        "status": "active",
        "formed_by": actor,
        "formed_at": at.isoformat(),
        **({"prediction": _prediction(body["prediction"])} if body.get("prediction") is not None else {}),
    }
    return _event("team_formed", {"team": team, "assignments": assignments})


def _prediction(raw: Any) -> dict[str, Any]:
    """The forecast an assignment was made on, kept so outcomes can test the formula."""
    if not isinstance(raw, dict):
        raise ValueError("prediction must be an object")

    def prob(x: Any, name: str) -> float:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0.0 <= float(x) <= 1.0:
            raise ValueError(f"prediction {name} must be a probability")
        return float(x)

    out: dict[str, Any] = {"model": str(raw.get("model") or "pairwise")[:40]}
    if raw.get("best") is not None:
        out["best"] = str(raw["best"])[:160]
    if raw.get("p_team") is not None:
        out["p_team"] = prob(raw["p_team"], "p_team")
    member_p = raw.get("member_p") or {}
    if not isinstance(member_p, dict):
        raise ValueError("prediction member_p must be an object")
    out["member_p"] = {str(k): prob(v, "member_p") for k, v in member_p.items()}
    raw_c = raw.get("c") or {}
    if not isinstance(raw_c, dict):
        raise ValueError("prediction c must map each member to its complementarity")
    out["c"] = {str(k): prob(v, "c") for k, v in raw_c.items()}
    return out


def _agent_has_capacity_conflict(state: dict[str, Any], task: dict[str, Any], agent_id: str) -> bool:
    peer_ids = {item["id"] for item in _branch_peer(state, task)}
    return any(item.get("task_id") in peer_ids and item.get("agent_id") == agent_id
               for item in _mapping(state, "assignments").values())


def _add_dependency(state: dict[str, Any], actor: str, at: datetime,
                    body: dict[str, Any]) -> list[dict[str, Any]]:
    task_id = _required_text(body.get("task_id"), "task_id")
    dependency_id = _required_text(body.get("dependency_id"), "dependency_id")
    task = _task(state, task_id)
    if dependency_id in task.get("dependencies", []):
        raise ValueError("dependency already exists")
    _check_dependency(state, task_id, dependency_id)
    return _event("dependency_added", {"task_id": task_id, "dependency_id": dependency_id,
                                        "added_by": actor, "added_at": at.isoformat()})


def _review(view: dict[str, Any], state: dict[str, Any], actor: str, generation: int,
            at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    result_id = _required_text(body.get("result_id"), "result_id")
    result = _result(state, result_id)
    if result.get("author_id") == actor:
        raise PermissionError("a researcher cannot independently review their own result")
    agent = _agent(view, actor, generation)
    reviews = _mapping(state, "reviews")
    review_id = _required_text(body.get("review_id"), "review_id")
    if review_id in reviews:
        raise ValueError(f"review already exists: {review_id}")
    if any(item.get("result_id") == result_id and item.get("reviewer_id") == actor for item in reviews.values()):
        raise ValueError("reviewer already reviewed this result")
    decision = body.get("decision")
    if not isinstance(decision, str) or decision not in {"accept", "revise", "challenge"}:
        raise ValueError("review decision must be accept, revise or challenge")
    record = {"review_id": review_id, "result_id": result_id, "task_id": result["task_id"],
              "reviewer_id": actor, "generation": agent["generation"], "author_id": result["author_id"],
              "decision": decision, "critique": _required_text(body.get("critique"), "critique"),
              "evidence": _evidence(body.get("evidence", []), state.get("_project")),
              "recorded_at": at.isoformat()}
    if decision == "accept" and result.get("prerequisite_outcome"):
        record["verification"] = validate_prerequisite_review(
            view, result["prerequisite_outcome"], body.get("verification"), record["evidence"],
        )
    if result.get("source_improvement"):
        from .fingerprint import digest
        if body.get("improvement_binding") != digest(result["source_improvement"]) or not body.get("improvement_review_dispatch"):
            raise PermissionError("source review must bind the exact candidate and review dispatch")
        dispatch = ((view.get("dispatch") or {}).get("dispatches") or {}).get(body["improvement_review_dispatch"], {})
        ctx = dispatch.get("context") or {}
        if (dispatch.get("dispatch_kind") != "review" or dispatch.get("agent_id") != actor
                or dispatch.get("generation") != agent["generation"] or ctx.get("result_id") != result_id
                or ctx.get("improvement_binding") != body["improvement_binding"]):
            raise PermissionError("source review must be bound to its authenticated review dispatch")
        record["improvement_binding"] = body["improvement_binding"]
        record["improvement_review_dispatch"] = body["improvement_review_dispatch"]
    return _event("review_recorded", {"review": record})


def source_result_current(view: dict[str, Any], result: dict[str, Any]) -> bool:
    meta = result.get("source_improvement") or {}
    control, state = view["control"], view["research"]
    task = state["tasks"].get(result.get("task_id"), {})
    assignment = state["assignments"].get(result.get("assignment_id"), {})
    grants = control.get("grants", {})
    review = next((r for r in state.get("reviews", {}).values() if r["result_id"] == result.get("result_id")), None)
    return (bool(meta) and control.get("mode") == "running"
            and grants.get(result.get("author_id"), {}).get("generation") == result.get("generation")
            and (review is None or grants.get(review["reviewer_id"], {}).get("generation") == review.get("generation"))
            and meta.get("epoch") == control.get("epoch")
            and meta.get("objective_revision") == control.get("objective_revision")
            and meta.get("strategy_id") == state.get("active_strategy_id")
            and meta.get("criteria_revision") == state.get("criteria_revision")
            and task.get("status") in {"active", "awaiting_review", "completed"}
            and result.get("assignment_id") in task.get("assignment_ids", [])
            and assignment.get("status") == "completed"
            and assignment.get("last_result_id") == result.get("result_id"))


def _pending_source_results(state, task):
    for aid in task.get("assignment_ids", []):
        assignment = state["assignments"].get(aid, {})
        result = state["results"].get(assignment.get("last_result_id"), {})
        if assignment.get("status") == "completed" and result.get("source_improvement") and not result.get("source_evaluation"):
            return True
    return False


def _current_task_assignments(state: dict[str, Any], task: dict[str, Any]) -> list[dict[str, Any]]:
    current_team = task.get("team_id")
    assignments = _mapping(state, "assignments")
    return [assignment for aid in task.get("assignment_ids", [])
            if (assignment := assignments.get(aid)) and assignment.get("task_id") == task["id"]
            and assignment.get("status") not in {"expired", "failed", "cancelled"}
            and (not current_team or assignment.get("team_id") == current_team)]


def _primary_result_review(reviews: dict[str, Any], result: dict[str, Any]) -> dict[str, Any] | None:
    result_id = result.get("result_id")
    primary = reviews.get(result.get("primary_review_id"))
    if primary is not None and primary.get("result_id") == result_id:
        return primary
    # Compatibility with projections written before the first verdict was indexed.
    return min((rv for rv in reviews.values() if rv.get("result_id") == result_id),
               key=lambda rv: (rv.get("recorded_at", ""), rv.get("review_id", "")), default=None)


def team_required_reviews(state: dict[str, Any], task: dict[str, Any]
                          ) -> list[tuple[dict[str, Any], dict[str, Any] | None]] | None:
    """Current completed team contributions and their first independent verdicts."""
    team = _mapping(state, "teams").get(task.get("team_id")) or {}
    # Saved teams without a scope retain the closure rule under which their events were accepted.
    if (team.get("review_scope") != "current_contributions"
            or len(team.get("members", [])) < 2
            or not (task.get("require_independent_review") or team.get("require_independent_review"))):
        return None
    reviews = _mapping(state, "reviews")
    rows = []
    for assignment in _current_task_assignments(state, task):
        if assignment.get("status") != "completed":
            continue
        result_id = assignment.get("last_result_id")
        result = _mapping(state, "results").get(result_id, {})
        rows.append((result, _primary_result_review(reviews, result)))
    return rows


def completed_dependency_results(state: dict[str, Any], task_id: str) -> list[dict[str, Any]]:
    """Select current completed contributions that may feed a dependent task."""
    task = _mapping(state, "tasks").get(task_id)
    if not task or task.get("status") != "completed":
        return []
    results = _mapping(state, "results")
    reviews = _mapping(state, "reviews")
    team = _mapping(state, "teams").get(task.get("team_id")) or {}
    prerequisite = bool(task.get("prerequisite"))
    review_required = bool(prerequisite or task.get("require_independent_review") or team.get("require_independent_review"))
    result_ids = [assignment.get("last_result_id") for assignment in _current_task_assignments(state, task)
                  if assignment.get("status") == "completed"]
    if "assignment_ids" not in task:  # older projections may store only the task's result pointer
        result_ids = [task.get("latest_result_id")]
    elif not task.get("team_id"):
        result_ids = [rid for rid in result_ids if rid == task.get("latest_result_id")]
    selected = []
    current_ids = list(dict.fromkeys(result_ids))
    for result_id in current_ids:
        result = results.get(result_id)
        if not result or result.get("status") != "complete" or result.get("task_id") != task_id:
            continue
        if result.get("source_improvement") and (result.get("source_evaluation") or {}).get("recommendation") != "advance_to_owner_decision":
            continue
        verdict = _primary_result_review(reviews, result) if review_required or result.get("primary_review_id") else None
        if (review_required or verdict is not None) and (verdict or {}).get("decision") != "accept":
            continue
        if prerequisite and (result.get("prerequisite_outcome") != "verified" or not result.get("evidence")
                             or not verdict or not verdict.get("verification") or not verdict.get("evidence")):
            continue
        selected.append(result)
    if prerequisite and len(selected) != len(current_ids):
        return []
    return selected


def unmet_dependencies(state: dict[str, Any], task: dict[str, Any]) -> list[str]:
    """Legacy dependencies need completion. A prerequisite also needs verified, reviewed evidence."""
    tasks = _mapping(state, "tasks")
    unmet = []
    for dependency_id in task.get("dependencies") or []:
        dependency = tasks.get(dependency_id, {})
        if dependency.get("status") != "completed" or (
            dependency.get("prerequisite") and not completed_dependency_results(state, dependency_id)
        ):
            unmet.append(dependency_id)
    return unmet


def validate_prerequisite_outcome(view: dict[str, Any], status: str, outcome: Any, evidence: Any) -> str | None:
    if status != "complete":
        if outcome is not None:
            raise ValueError("report a prerequisite outcome with DONE once the investigation has finished")
        return None
    if not isinstance(outcome, str) or outcome not in {"verified", "unavailable", "unknown"}:
        raise ValueError("DONE requires PREREQUISITE: VERIFIED, UNAVAILABLE or UNKNOWN")
    if outcome != "unknown":
        from .harmony import validate_evidence_entries
        ok, issues = validate_evidence_entries(view, evidence, require_nonempty=True)
        if not ok:
            raise ValueError("prerequisite outcome needs evidence: " + "; ".join(issues))
    return outcome


def validate_prerequisite_review(view: dict[str, Any], outcome: str, verification: Any, evidence: Any) -> str:
    verification = _required_text(verification, "independent VERIFY statement")
    if outcome != "unknown":
        from .harmony import validate_evidence_entries
        ok, issues = validate_evidence_entries(view, evidence, require_nonempty=True)
        if not ok:
            raise ValueError("independent prerequisite review needs evidence: " + "; ".join(issues))
    return verification


def _team_contributions_accepted(rows: list[tuple[dict[str, Any], dict[str, Any] | None]]) -> bool:
    return bool(rows) and all(bool(result.get("source_evaluation")) if result.get("source_improvement")
                              else verdict is not None and verdict.get("decision") == "accept"
                              for result, verdict in rows)


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Return deterministic research facts for one version-1 command."""
    kind = command.get("kind") if isinstance(command, dict) else None
    if not isinstance(kind, str) or not kind.startswith("research."):
        return []
    state, actor, generation, at = _context(view, command)
    body = command.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("command.body must be a dictionary")
    action = kind.removeprefix("research.")
    if action == "open":
        return _open(view, state, actor, at, body)
    if action == "close_opportunity":
        return _close_opportunity(state, actor, at, body)
    if action == "assign":
        if command.get("principal") and command["principal"].get("role") != "owner":
            raise PermissionError("only the dispatcher may assign another agent")
        return _assign(view, state, actor, at, body)
    if action == "claim":
        control = view.get("control") or {}
        if control.get("mode") != "running" or body.get("epoch") != control.get("epoch"):
            raise PermissionError("work offer is no longer active")
        if (body.get("objective_revision") != control.get("objective_revision")
                or body.get("strategy_id") != state.get("active_strategy_id")):
            raise PermissionError("work offer context changed")
        agent = _agent(view, actor, generation)
        if _sessions.on_hold(agent, at) or agent.get("reachability") == "disconnected":
            raise PermissionError("agent cannot claim work while held or disconnected")
        if not body.get("lease_until"):
            raise ValueError("self-claims require a bounded lease")
        lease_seconds = (_at({"at": body["lease_until"]}) - at).total_seconds()
        if not 0 < lease_seconds <= 86400:
            raise ValueError("self-claim lease must expire within 24 hours")
        return _assign(view, state, actor, at, {**body, "agent_id": actor, "origin": "workspace"})
    if action == "result":
        return _result_command(view, state, actor, generation, at, body)
    if action == "request_help":
        return _request_help(state, actor, generation, at, body)
    if action == "claim_help":
        return _claim_help(view, state, actor, generation, at, body)
    if action == "expire_help":
        return _expire_help(state, at, body)
    if action == "release_help_claim":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("only the runtime/owner principal can release a help claim")
        return _expire_help(state, at, body, release=True)
    if action == "reply_help":
        return _reply_help(view, state, actor, generation, at, body)
    if action == "resolve_help":
        return _resolve_help(state, actor, at, body)
    if action == "propose_team":
        if command.get("principal") and command["principal"].get("role") != "owner":
            raise PermissionError("only the dispatcher may form a team")
        return _team(view, state, actor, at, body)
    if action == "add_dependency":
        return _add_dependency(state, actor, at, body)
    if action == "review":
        return _review(view, state, actor, generation, at, body)
    if action == "source_evaluated":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("protected source evaluation requires owner authority")
        result = _result(state, _required_text(body.get("result_id"), "result_id"))
        meta = result.get("source_improvement")
        if not meta or result.get("source_evaluation"):
            raise ValueError("a pending source candidate is required")
        from .fingerprint import digest
        if body.get("binding") != digest(meta):
            raise PermissionError("evaluation must bind exact source candidate")
        report = deepcopy(body.get("report"))
        if not isinstance(report, dict) or report.get("candidate") != result["result_id"]:
            raise ValueError("evaluation report does not identify the result")
        if report.get("recommendation") not in {"advance_to_owner_decision", "do_not_advance"}:
            raise ValueError("invalid source recommendation")
        if report["recommendation"] == "advance_to_owner_decision":
            review = next((r for r in state["reviews"].values() if r["result_id"] == result["result_id"]), None)
            if (report.get("status") != "improved" or not review or review.get("decision") != "accept"
                    or review.get("improvement_binding") != digest(meta)):
                raise PermissionError("positive recommendation needs exact independent review and improvement")
        current = (source_result_current(view, result) and not report.get("historical")
                   and report.get("status") not in {"stale", "restored_historical", "cancelled", "interrupted"})
        report["historical"] = not current
        if not current:
            if report["status"] == "improved":
                report["status"] = "stale"
            report["recommendation"] = "do_not_advance"
        return _event("source_evaluated", {"result_id": result["result_id"], "current": current, "report": report})
    if action == "propose_strategy":
        return _propose_strategy(state, actor, at, body, generation=generation)
    if action == "approve_strategy":
        return _approve_strategy(state, actor, at, body, command)
    if action == "verify_check":
        return _verify_check(state, actor, at, body)
    if action == "retract_check":
        return _retract_check(state, actor, at, body)
    if action == "open_blind_probe":
        return _open_blind_probe(state, actor, at, body)
    if action == "reveal_blind_probes":
        return _reveal_blind_probes(state, actor, at, body)
    if action == "record_novelty_check":
        return _record_novelty_check(state, actor, at, body)
    if action == "triage_opportunity":
        return _triage_opportunity(state, actor, at, body)
    if action == "freeze_side_work":
        return _freeze_side_work(state, actor, at, body)
    if action == "resume_side_work":
        return _resume_side_work(state, actor, at, body)
    if action == "file_appeal":
        return _file_appeal(state, actor, at, body)
    if action == "respond_appeal":
        return _respond_appeal(state, actor, at, body)
    if action == "rule_appeal":
        return _rule_appeal(state, actor, at, body, command)
    if action == "complete_project":
        return _complete_project(view, state, actor, at, body)
    if action == "expire_assignment":
        return _expire_assignment(view, state, actor, at, body)
    if action == "cancel_assignment":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("only the runtime/owner principal can cancel an active assignment")
        return _cancel_assignment(state, actor, at, body)
    if action == "renew_assignment":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("only the runtime/owner principal can renew a work lease")
        return _renew_assignment(state, at, body)
    if action == "renew_help_claim":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("only the runtime/owner principal can renew a help claim")
        return _renew_help_claim(state, at, body)
    if action == "request_rework":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("only the runtime/owner principal can reopen reviewed work")
        return _request_rework(state, at, body)
    if action == "propose_formula":
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("only the runtime/owner principal records proposed formulas")
        return _propose_formula(state, at, body)
    if action in {"retire_task", "activate_task"}:
        if (command.get("principal") or {}).get("role") != "owner":
            raise PermissionError("only the runtime/owner principal can retire or activate tasks")
        return _set_task_lifecycle(state, at, body, retire=action == "retire_task")
    raise ValueError(f"unknown research command: {kind}")


def _propose_formula(state: dict[str, Any], at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    """Record a decision formula an agent proposed; outcomes, not authority, decide its use."""
    from . import formulas as _formulas

    formula_id = _required_text(body.get("formula_id"), "formula_id")
    if formula_id in (state.get("formulas") or {}):
        raise ValueError(f"formula already recorded: {formula_id}")
    expression = _required_text(body.get("expression"), "expression")
    _formulas.compile_formula(expression)  # data, never code: rejected unless it is a safe formula
    record = {"formula_id": formula_id, "target": str(body.get("target") or "team_member_contribution"),
              "expression": expression, "proposed_by": _required_text(body.get("proposed_by"), "proposed_by"),
              "rationale": str(body.get("rationale") or ""), "status": "active", "proposed_at": at.isoformat()}
    return _event("formula_proposed", {"formula": record})


def _set_task_lifecycle(state: dict[str, Any], at: datetime, body: dict[str, Any], *, retire: bool) -> list[dict[str, Any]]:
    """Retire an open/proposed task nobody holds, or activate a proposed one (strategy decisions)."""
    task_id = _required_text(body.get("task_id"), "task_id")
    task = _task(state, task_id)
    if retire:
        if task.get("status") not in {"open", "proposed"}:
            raise ValueError(f"only an open or proposed task can be retired (status {task.get('status')})")
        if any(a.get("task_id") == task_id and a.get("status") == "active" for a in _mapping(state, "assignments").values()):
            raise ValueError("a task with an active assignment cannot be retired")
        return _event("task_retired", {"task_id": task_id, "reason": _required_text(body.get("reason"), "reason"),
                                       "retired_at": at.isoformat()})
    if task.get("status") != "proposed":
        raise ValueError("only a proposed task can be activated")
    return _event("task_activated", {"task_id": task_id, "reason": str(body.get("reason", "")), "activated_at": at.isoformat()})


def _renew_assignment(state: dict[str, Any], at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    """Extend an active assignment's lease (e.g. by time the project spent paused).

    The same agent and generation keep the work; only the lease end moves forward.
    """
    assignment_id = _required_text(body.get("assignment_id"), "assignment_id")
    assignment = _record(_mapping(state, "assignments"), assignment_id, "assignment")
    if assignment.get("status") != "active":
        raise ValueError("only an active assignment can be renewed")
    new_until = datetime.fromisoformat(str(body.get("lease_until")).replace("Z", "+00:00"))
    if new_until <= at:
        raise ValueError("renewed lease must end in the future")
    current = assignment.get("lease_until")
    if current is not None and new_until <= datetime.fromisoformat(str(current).replace("Z", "+00:00")):
        raise ValueError("renewal must extend the lease")
    granted = body.get("granted_s")
    if granted is not None and (isinstance(granted, bool) or not isinstance(granted, (int, float)) or granted <= 0):
        raise ValueError("granted_s must be a positive number")
    return _event("assignment_renewed", {"assignment_id": assignment_id, "lease_until": new_until.isoformat(),
                                          "renewed_at": at.isoformat(), "reason": str(body.get("reason", ""))[:200],
                                          **({"granted_s": float(granted)} if granted is not None else {})})


def _renew_help_claim(state: dict[str, Any], at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    """Extend a live help claim (e.g. by time the project spent paused); same claimant."""
    help_id = _required_text(body.get("help_id"), "help_id")
    request = _record(_mapping(state, "help_requests"), help_id, "help request")
    if request.get("status") != "claimed":
        raise ValueError("only a claimed help request can be renewed")
    new_until = datetime.fromisoformat(str(body.get("expires_at")).replace("Z", "+00:00"))
    if new_until <= at or new_until <= datetime.fromisoformat(str(request["expires_at"]).replace("Z", "+00:00")):
        raise ValueError("renewal must extend the claim into the future")
    granted = body.get("granted_s")
    return _event("help_claim_renewed", {"help_id": help_id, "expires_at": new_until.isoformat(), "renewed_at": at.isoformat(),
                                          **({"granted_s": float(granted)} if isinstance(granted, (int, float)) and not isinstance(granted, bool) else {})})


def _request_rework(state: dict[str, Any], at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    """Reopen a reviewed task after a non-accepting independent review.

    Prior results, assignments and reviews stay as history; the critique travels with the
    task so the next attempt starts from it.
    """
    task_id = _required_text(body.get("task_id"), "task_id")
    task = _task(state, task_id)
    if task.get("status") != "awaiting_review":
        raise ValueError("only work awaiting review can be reopened for rework")
    review_id = _required_text(body.get("review_id"), "review_id")
    review = _record(_mapping(state, "reviews"), review_id, "review")
    if review.get("task_id") != task_id or review.get("decision") == "accept":
        raise ValueError("rework requires a non-accepting review of this task")
    if any(isinstance(a, dict) and a.get("task_id") == task_id and a.get("status") == "active"
           for a in _mapping(state, "assignments").values()):
        raise ValueError("task still has active assignments")
    return _event("rework_requested", {"task_id": task_id, "review_id": review_id,
                                        "critique": str(review.get("critique", "")),
                                        "decision": review.get("decision"), "requested_at": at.isoformat()})


def _expire_assignment(
    view: dict[str, Any], state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]
) -> list[dict[str, Any]]:
    """Explicitly release an expired or disconnected-agent assignment so the branch cannot deadlock (#3)."""
    assignment_id = _required_text(body.get("assignment_id"), "assignment_id")
    assignment = _record(_mapping(state, "assignments"), assignment_id, "assignment")
    if assignment.get("status") != "active":
        raise ValueError("only an active assignment can be expired")
    lease_until = assignment.get("lease_until")
    lease_expired = False
    if lease_until is not None:
        lease_expired = at >= datetime.fromisoformat(str(lease_until).replace("Z", "+00:00"))
    agent_id = str(assignment.get("agent_id", ""))
    agent = _session_agents(view).get(agent_id)
    agent_lost = (
        isinstance(agent, dict)
        and (
            str(agent.get("state", "")).casefold() == "disconnected"
            or str(agent.get("reachability", "")).casefold() == "disconnected"
            or (
                isinstance(agent.get("generation"), int)
                and agent["generation"] != assignment.get("generation")
            )
        )
    )
    if not lease_expired and not agent_lost:
        raise ValueError("assignment lease has not expired and assigned agent generation is still reachable")
    reason = str(body.get("reason") or ("lease_expired" if lease_expired else "agent_lost_or_rotated"))
    return _event("assignment_expired", {
        "assignment_id": assignment_id,
        "task_id": assignment["task_id"],
        "agent_id": agent_id,
        "generation": assignment.get("generation"),
        "expired_by": actor,
        "expired_at": at.isoformat(),
        "reason": reason[:500],
    })


def _cancel_assignment(
    state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]
) -> list[dict[str, Any]]:
    """Cancel an active assignment when its objective, strategy, or dependencies are invalidated."""
    assignment_id = _required_text(body.get("assignment_id"), "assignment_id")
    assignment = _record(_mapping(state, "assignments"), assignment_id, "assignment")
    if assignment.get("status") != "active":
        raise ValueError("only an active assignment can be cancelled")
    reason = _required_text(body.get("reason", "context_invalidated"), "reason")
    return _event("assignment_cancelled", {
        "assignment_id": assignment_id,
        "task_id": assignment["task_id"],
        "agent_id": assignment.get("agent_id"),
        "generation": assignment.get("generation"),
        "cancelled_by": actor,
        "cancelled_at": at.isoformat(),
        "reason": reason[:500],
        **({"dispatch_failure": deepcopy(body["dispatch_failure"])} if isinstance(body.get("dispatch_failure"), dict) else {}),
    })


def _propose_strategy(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any],
                      *, generation: int) -> list[dict[str, Any]]:
    strategy_id = _required_text(body.get("strategy_id"), "strategy_id")
    if strategy_id in _mapping(state, "strategies"):
        raise ValueError(f"strategy already exists: {strategy_id}")
    checks_raw = body.get("acceptance_checks")
    if not isinstance(checks_raw, list) or not checks_raw:
        raise ValueError("strategy requires a non-empty acceptance_checks list")
    total_weight = 0
    has_final = False
    checks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in checks_raw:
        if not isinstance(item, dict):
            raise ValueError("each acceptance check must be an object")
        cid = _required_text(item.get("check_id"), "check_id")
        if cid in seen_ids:
            raise ValueError(f"duplicate check_id: {cid}")
        seen_ids.add(cid)
        weight = item.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
            raise ValueError("check weight must be a positive integer")
        is_final = bool(item.get("is_final_review", False))
        if is_final:
            has_final = True
        total_weight += weight
        checks.append({
            "check_id": cid,
            "title": _required_text(item.get("title"), "check title"),
            "weight": weight,
            "is_final_review": is_final,
            "verified": False,
            "evidence_refs": [],
            "verified_by": None,
            "retracted_reason": None,
        })
    if total_weight != 100:
        raise ValueError(f"acceptance check weights must sum to 100, got {total_weight}")
    if not has_final:
        raise ValueError("acceptance checks must include a nonzero final independent review check")
    layers = body.get("solution_layers", [])
    if not isinstance(layers, list):
        raise ValueError("solution_layers must be a list")
    branches = body.get("branches", [])
    if isinstance(branches, list):
        for branch in branches:
            if isinstance(branch, dict) and "expected_minutes" in branch:
                validate_expected_minutes(branch["expected_minutes"])
    record = {
        "strategy_id": strategy_id,
        "bottleneck": _required_text(body.get("bottleneck"), "bottleneck"),
        "baseline": _required_text(body.get("baseline"), "baseline"),
        "acceptance_checks": checks,
        "solution_layers": deepcopy(layers),
        "branches": deepcopy(branches),
        "assumptions": _string_list(body.get("assumptions", []), "assumptions"),
        "owner_questions": _string_list(body.get("owner_questions", []), "owner_questions"),
        "retire_task_ids": _string_list(body.get("retire_task_ids", []), "retire_task_ids"),
        "activate_task_ids": _string_list(body.get("activate_task_ids", []), "activate_task_ids"),
        **({"strategy_round": int(body["strategy_round"])} if isinstance(body.get("strategy_round"), int) else {}),
        **({"objective_revision": int(body["objective_revision"])} if isinstance(body.get("objective_revision"), int) else {}),
        **({"revises": str(body["revises"])} if body.get("revises") else {}),
        **({"rationale": str(body["rationale"])} if body.get("rationale") else {}),
        "proposed_by": actor,
        "proposed_at": at.isoformat(),
        "status": "proposed",
        "criteria_revision": None,
    }
    if "role_decisions" in body:
        from .org_roles import validate_update

        record["role_decisions"] = validate_update({"preferences": body["role_decisions"]})["preferences"]
        record["role_decision_generation"] = generation
    return _event("strategy_proposed", {"strategy": record})


def _approve_strategy(
    state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any], command: dict[str, Any]
) -> list[dict[str, Any]]:
    strategy_id = _required_text(body.get("strategy_id"), "strategy_id")
    strategy = _record(_mapping(state, "strategies"), strategy_id, "strategy")
    if strategy.get("status") == "frozen":
        return []
    principal = command.get("principal") or {}
    if state.get("active_strategy_id") is not None and principal.get("role") != "owner":
        raise PermissionError("changing frozen acceptance criteria requires owner approval")
    new_rev = int(state.get("criteria_revision", 0)) + 1
    return _event("strategy_approved", {
        "strategy_id": strategy_id,
        "criteria_revision": new_rev,
        "approved_by": actor,
        "approved_at": at.isoformat(),
    })


def _verify_check(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    if not state.get("active_strategy_id"):
        raise ValueError("cannot verify progress check before a strategy is frozen")
    check_id = _required_text(body.get("check_id"), "check_id")
    checks = _mapping(state, "progress_checks")
    check = _record(checks, check_id, "progress check")
    evidence = _evidence(body.get("evidence_refs", body.get("evidence", [])), state.get("_project"))
    if not evidence:
        raise ValueError("verifying a progress check requires linked evidence")
    author_id = body.get("author_id")
    if author_id and author_id == actor:
        raise PermissionError("check verifier must be independent of the result author")
    if check.get("is_final_review"):
        unmet = [c["check_id"] for c in checks.values() if not c.get("is_final_review") and not c.get("verified")]
        if unmet:
            raise ValueError(f"final review check cannot pass while required checks remain unmet: {', '.join(sorted(unmet))}")
    if check.get("verified"):
        return []
    return _event("check_verified", {
        "check_id": check_id,
        "criteria_revision": state.get("criteria_revision", 1),
        "verified_by": actor,
        "verified_at": at.isoformat(),
        "evidence_refs": evidence,
        "note": str(body.get("note", "")),
    })


def _retract_check(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    check_id = _required_text(body.get("check_id"), "check_id")
    check = _record(_mapping(state, "progress_checks"), check_id, "progress check")
    if not check.get("verified"):
        raise ValueError("cannot retract a check that is not currently verified")
    reason = _required_text(body.get("reason"), "reason")
    return _event("check_retracted", {
        "check_id": check_id,
        "criteria_revision": state.get("criteria_revision", 1),
        "retracted_by": actor,
        "retracted_at": at.isoformat(),
        "reason": reason,
    })


def _open_blind_probe(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    probe_id = _required_text(body.get("probe_id"), "probe_id")
    if probe_id in _mapping(state, "blind_probes"):
        raise ValueError(f"blind probe already exists: {probe_id}")
    axis = _required_text(body.get("axis"), "axis")
    if axis not in {"assumptions", "representation", "decomposition", "algorithm"}:
        raise ValueError("blind probe axis must be assumptions, representation, decomposition, or algorithm")
    record = {
        "probe_id": probe_id,
        "opportunity_id": _required_text(body.get("opportunity_id"), "opportunity_id"),
        "agent_id": _required_text(body.get("agent_id", actor), "agent_id"),
        "axis": axis,
        "mechanism": _required_text(body.get("mechanism"), "mechanism"),
        "testable_advantage": _required_text(body.get("testable_advantage"), "testable_advantage"),
        "failure_condition": _required_text(body.get("failure_condition"), "failure_condition"),
        "cheapest_test": _required_text(body.get("cheapest_test"), "cheapest_test"),
        "sealed": True,
        "recorded_by": actor,
        "recorded_at": at.isoformat(),
    }
    return _event("blind_probe_recorded", {"probe": record})


def _reveal_blind_probes(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    opportunity_id = _required_text(body.get("opportunity_id"), "opportunity_id")
    probes = [p for p in _mapping(state, "blind_probes").values() if p.get("opportunity_id") == opportunity_id and p.get("sealed")]
    if not probes:
        return []
    return _event("blind_probes_revealed", {
        "opportunity_id": opportunity_id,
        "probe_ids": sorted(p["probe_id"] for p in probes),
        "revealed_by": actor,
        "revealed_at": at.isoformat(),
    })


def _record_novelty_check(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    check_id = _required_text(body.get("novelty_id"), "novelty_id")
    if check_id in _mapping(state, "novelty_checks"):
        raise ValueError(f"novelty check already exists: {check_id}")
    verdict = _required_text(body.get("verdict"), "verdict")
    if verdict not in {"equivalent_work", "known_method_new_setting", "supported_new_result", "unresolved"}:
        raise ValueError("invalid novelty verdict")
    record = {
        "novelty_id": check_id,
        "claim_id": _required_text(body.get("claim_id"), "claim_id"),
        "sources": _string_list(body.get("sources"), "sources", required=True),
        "search_terms": _string_list(body.get("search_terms"), "search_terms", required=True),
        "scope": _required_text(body.get("scope"), "scope"),
        "verdict": verdict,
        "comparison": _required_text(body.get("comparison"), "comparison"),
        "reviewer_id": actor,
        "checked_at": at.isoformat(),
    }
    return _event("novelty_checked", {"novelty": record})


def _triage_opportunity(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    opportunity_id = _required_text(body.get("opportunity_id"), "opportunity_id")
    _record(_mapping(state, "opportunities"), opportunity_id, "opportunity")
    decision = _required_text(body.get("decision"), "decision")
    if decision not in {"test_now", "defer", "close", "promote_parallel_branch"}:
        raise ValueError("triage decision must be test_now, defer, close, or promote_parallel_branch")
    if decision == "promote_parallel_branch":
        if not body.get("independent_evidence") or not body.get("budget") or not body.get("task_owner"):
            raise ValueError("promoting a side branch requires independent_evidence, budget, and task_owner")
    return _event("opportunity_triaged", {
        "opportunity_id": opportunity_id,
        "decision": decision,
        "relation_to_goal": _required_text(body.get("relation_to_goal", "side"), "relation_to_goal"),
        "cheapest_test": str(body.get("cheapest_test", "")),
        "stop_condition": str(body.get("stop_condition", "")),
        "triaged_by": actor,
        "triaged_at": at.isoformat(),
    })


def _freeze_side_work(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    scope = str(body.get("scope", "side"))
    if scope not in {"side", "exploration", "both"}:
        raise ValueError("freeze scope must be side, exploration, or both")
    return _event("side_work_frozen", {
        "scope": scope,
        "reason": _required_text(body.get("reason"), "reason"),
        "frozen_by": actor,
        "frozen_at": at.isoformat(),
    })


def _resume_side_work(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    scope = str(body.get("scope", "side"))
    if scope not in {"side", "exploration", "both"}:
        raise ValueError("resume scope must be side, exploration, or both")
    return _event("side_work_resumed", {
        "scope": scope,
        "reason": _required_text(body.get("reason", "condition cleared"), "reason"),
        "resumed_by": actor,
        "resumed_at": at.isoformat(),
    })


def _file_appeal(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    appeal_id = _required_text(body.get("appeal_id"), "appeal_id")
    if appeal_id in _mapping(state, "appeals"):
        raise ValueError(f"appeal already exists: {appeal_id}")
    category = str(body.get("category", "scheduling"))
    if category not in {"scheduling", "supervision", "strategy", "spending", "policy_exception"}:
        raise ValueError("invalid appeal category")
    record = {
        "appeal_id": appeal_id,
        "decision_id": _required_text(body.get("decision_id"), "decision_id"),
        "decision_revision": int(body.get("decision_revision", 1)),
        "decision_maker": _required_text(body.get("decision_maker"), "decision_maker"),
        "claimant_id": actor,
        "category": category,
        "requires_owner": category in {"spending", "policy_exception"},
        "disputed_assumption": _required_text(body.get("disputed_assumption"), "disputed_assumption"),
        "proposed_alternative": _required_text(body.get("proposed_alternative"), "proposed_alternative"),
        "evidence_refs": _evidence(body.get("evidence_refs", []), state.get("_project")),
        "responses": [],
        "ruling": None,
        "status": "open",
        "filed_at": at.isoformat(),
    }
    return _event("appeal_filed", {"appeal": record})


def _respond_appeal(state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]) -> list[dict[str, Any]]:
    appeal_id = _required_text(body.get("appeal_id"), "appeal_id")
    appeal = _record(_mapping(state, "appeals"), appeal_id, "appeal")
    if appeal.get("status") != "open":
        raise ValueError("appeal is not open for responses")
    return _event("appeal_responded", {
        "appeal_id": appeal_id,
        "actor": actor,
        "text": _required_text(body.get("text"), "text"),
        "responded_at": at.isoformat(),
    })


def _rule_appeal(
    state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any], command: dict[str, Any]
) -> list[dict[str, Any]]:
    appeal_id = _required_text(body.get("appeal_id"), "appeal_id")
    appeal = _record(_mapping(state, "appeals"), appeal_id, "appeal")
    if appeal.get("status") != "open":
        raise ValueError("appeal is already ruled")
    principal = command.get("principal") or {}
    if appeal.get("requires_owner") and principal.get("role") != "owner":
        raise PermissionError("spending and policy exception appeals require owner authority")
    if actor == appeal.get("decision_maker"):
        raise PermissionError("the original decision maker cannot rule on an appeal of their own decision")
    if actor == appeal.get("claimant_id") and principal.get("role") != "owner":
        raise PermissionError("the claimant cannot rule on their own appeal")
    target_rev = int(body.get("current_decision_revision", appeal["decision_revision"]))
    if target_rev != appeal["decision_revision"]:
        raise ValueError("appeal ruling must apply against the current decision revision")
    ruling = _required_text(body.get("ruling"), "ruling")
    if ruling not in {"uphold", "revise", "reopen"}:
        raise ValueError("appeal ruling must be uphold, revise, or reopen")
    return _event("appeal_ruled", {
        "appeal_id": appeal_id,
        "ruling": ruling,
        "reasons": _required_text(body.get("reasons"), "reasons"),
        "affected_reservations": _string_list(body.get("affected_reservations", []), "affected_reservations"),
        "reviewer_id": actor,
        "ruled_at": at.isoformat(),
    })


def _complete_project(
    view: dict[str, Any], state: dict[str, Any], actor: str, at: datetime, body: dict[str, Any]
) -> list[dict[str, Any]]:
    control = view.get("control", {}) if isinstance(view, dict) else {}
    obj_rev = int(control.get("objective_revision", 0)) if isinstance(control, dict) else 0
    existing = state.get("project_closure")
    if isinstance(existing, dict) and existing.get("objective_revision") == obj_rev:
        return []
    progress = compute_progress(state)
    if progress["measurable"] and progress["percent"] != 100:
        raise ValueError(f"cannot complete project while verified progress is {progress['percent']}% (must be 100%)")
    if not progress["measurable"] and not body.get("independent_review_id"):
        raise ValueError("project completion requires 100% verified progress or an independent_review_id")
    if body.get("independent_review_id"):
        rev = _record(_mapping(state, "reviews"), str(body["independent_review_id"]), "review")
        if rev.get("decision") != "accept":
            raise ValueError("project completion requires an accepted independent review")
    open_opps = sorted(
        opp_id for opp_id, opp in _mapping(state, "opportunities").items()
        if opp.get("status") == "open"
    )
    return _event("project_completed", {
        "objective_revision": obj_rev,
        "completed_by": actor,
        "completed_at": at.isoformat(),
        "summary": _required_text(body.get("summary", "Objective verified and closed."), "summary"),
        "evidence_refs": _evidence(body.get("evidence_refs", []), state.get("_project")),
        "limits": str(body.get("limits", "")),
        "archived_opportunities": open_opps,
    })


def compute_progress(state: dict[str, Any]) -> dict[str, Any]:
    """Compute verified problem progress (0..100%) solely from frozen weighted checks linked to evidence (K32)."""
    active_id = state.get("active_strategy_id")
    checks = state.get("progress_checks", {}) if isinstance(state, dict) else {}
    if not active_id or not checks:
        return {
            "measurable": False,
            "percent": None,
            "label": "İlerleme henüz ölçülemiyor",
            "criteria_revision": int(state.get("criteria_revision", 0)) if isinstance(state, dict) else 0,
            "checks": [],
            "last_accepted_change": None,
            "next_unmet_check": None,
        }
    ordered = list(checks.values())
    percent = sum(int(c["weight"]) for c in ordered if c.get("verified"))
    unmet = [c for c in ordered if not c.get("verified")]
    history = state.get("progress_history", [])
    last_change = history[-1] if history else None
    return {
        "measurable": True,
        "percent": percent,
        "label": f"%{percent} doğrulandı",
        "criteria_revision": int(state.get("criteria_revision", 0)),
        "strategy_id": active_id,
        "checks": deepcopy(ordered),
        "last_accepted_change": deepcopy(last_change),
        "next_unmet_check": deepcopy(unmet[0]) if unmet else None,
    }


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Apply one research fact without mutating the supplied state."""
    if not isinstance(event, dict) or not str(event.get("kind", "")).startswith("research."):
        return deepcopy(state) if isinstance(state, dict) else {}
    next_state = deepcopy(state) if isinstance(state, dict) else {}
    project = event.get("project")
    if project is not None:
        if not isinstance(project, str) or not project.strip():
            raise ValueError("event.project must be a non-empty string")
        if next_state.get("_project") not in (None, project):
            raise ValueError("cannot reduce events from different projects into one research state")
        next_state["_project"] = project
    defaults = _new_state()
    for key, value in defaults.items():
        next_state.setdefault(key, value)
    body = event.get("body", {})
    if not isinstance(body, dict):
        raise ValueError("event.body must be a dictionary")
    kind = event["kind"]
    if kind == "research.opportunity_opened":
        item = deepcopy(body["opportunity"])
        next_state["opportunities"][item["id"]] = item
    elif kind == "research.opened":
        item = deepcopy(body["task"])
        next_state["tasks"][item["id"]] = item
    elif kind == "research.opportunity_closed":
        opportunity = _record(next_state["opportunities"], body["opportunity_id"], "opportunity")
        opportunity.update({"status": "closed", "closed_by": body["closed_by"],
                            "closed_at": body["closed_at"]})
    elif kind == "research.assigned":
        item = deepcopy(body["assignment"])
        next_state["assignments"][item["assignment_id"]] = item
        task = _task(next_state, item["task_id"])
        task["assignment_ids"].append(item["assignment_id"])
        task["status"] = "active"
    elif kind == "research.result_recorded":
        item = deepcopy(body["result"])
        next_state["results"][item["result_id"]] = item
        assignment = _record(next_state["assignments"], item["assignment_id"], "assignment")
        task = _task(next_state, item["task_id"])
        assignment["last_result_id"] = item["result_id"]
        if item["status"] == "complete":
            # E5: Scope completion strictly to this assignment; never close sibling active assignments.
            assignment["status"] = "completed"
            # Judge completion on the assignments still in play: earlier attempts that expired or
            # failed are history and must not hold the task open forever.
            task_assignments = _current_task_assignments(next_state, task)
            all_completed = bool(task_assignments) and all(a.get("status") == "completed" for a in task_assignments)
            team = next_state["teams"].get(task["team_id"]) if task.get("team_id") else None
            # For multi-member teams, require all required capabilities to be covered by completed members
            # (a failed/expired member's required capability must not be silently dropped).
            if all_completed and team is not None:
                completed_agents = {a.get("agent_id") for a in task_assignments if a.get("status") == "completed"}
                member_caps = {
                    m.get("agent_id"): set(m.get("capabilities") or [])
                    for m in (team.get("members") or []) if isinstance(m, dict)
                }
                covered_caps = set().union(*(member_caps.get(aid, set()) for aid in completed_agents)) if completed_agents else set()
                req_caps = set(team.get("required_capabilities") or [])
                if req_caps and not req_caps.issubset(covered_caps):
                    all_completed = False
                    team["status"] = "incomplete"
                    task["status"] = "open"
                    task["team_id"] = None
                    task["latest_result_id"] = item["result_id"]
                    return next_state
            needs_review = (bool(task.get("require_independent_review")) or bool(team and team.get("require_independent_review"))
                            or any((next_state["results"].get(a.get("last_result_id")) or {}).get("source_improvement")
                                   for a in task_assignments))
            if all_completed:
                if needs_review:
                    task["status"] = "awaiting_review"
                    if team is not None:
                        team["status"] = "awaiting_review"
                else:
                    task["status"] = "completed"
                    if team is not None:
                        team["status"] = "completed"
            else:
                task["status"] = "active"
        elif item["status"] == "failed":
            assignment["status"] = "failed"
            remaining = [other for other in next_state["assignments"].values()
                         if other.get("task_id") == task["id"] and other.get("status") == "active"]
            task["status"] = "active" if remaining else "open"
            if not remaining and task.get("team_id"):
                next_state["teams"][task["team_id"]]["status"] = "failed"
                task["team_id"] = None
        else:
            task["status"] = "active"
        task["latest_result_id"] = item["result_id"]
    elif kind == "research.help_requested":
        item = deepcopy(body["help_request"])
        next_state["help_requests"][item["help_id"]] = item
    elif kind == "research.help_claimed":
        request = _record(next_state["help_requests"], body["help_id"], "help request")
        claim = deepcopy(body["claim"])
        request.update({"status": "claimed", "claimant_id": claim["agent_id"],
                        "claimant_generation": claim["generation"], "claimed_at": claim["claimed_at"],
                        "expires_at": claim["expires_at"]})
        request["claims"].append(claim)
    elif kind == "research.help_expired":
        request = _record(next_state["help_requests"], body["help_id"], "help request")
        request.update({"status": "open", "last_expired_claimant_id": body.get("claimant_id"),
                        "last_expired_at": body["expired_at"], "claimant_id": None,
                        "claimant_generation": None, "claimed_at": None, "expires_at": None})
        if body.get("reason"):
            request["last_release_reason"] = body["reason"]
    elif kind == "research.help_reply_recorded":
        request = _record(next_state["help_requests"], body["help_id"], "help request")
        reply = deepcopy(body["reply"])
        request["replies"].append(reply)
        if reply["outcome"] == "answered":
            request["status"] = "awaiting_requester"
            request["expires_at"] = None
        else:
            # A failed reply is audit data; it never closes the issue.
            request.update({"status": "open", "claimant_id": None, "claimant_generation": None,
                            "claimed_at": None, "expires_at": None})
    elif kind == "research.help_resolved":
        request = _record(next_state["help_requests"], body["help_id"], "help request")
        request["resolution"] = {"resolution": body["resolution"], "note": body.get("note"),
                                 "requester_id": body["requester_id"], "resolved_at": body["resolved_at"]}
        request["resolutions"].append(deepcopy(request["resolution"]))
        if body["resolution"] == "resolved":
            request["status"] = "resolved"
        else:
            request.update({"status": "open", "claimant_id": None, "claimant_generation": None,
                            "claimed_at": None, "expires_at": None})
    elif kind == "research.team_formed":
        team = deepcopy(body["team"])
        next_state["teams"][team["team_id"]] = team
        task = _task(next_state, team["task_id"])
        task.update({"status": "active", "team_id": team["team_id"]})
        for assignment in body["assignments"]:
            item = deepcopy(assignment)
            next_state["assignments"][item["assignment_id"]] = item
            task["assignment_ids"].append(item["assignment_id"])
    elif kind == "research.dependency_added":
        task = _task(next_state, body["task_id"])
        task["dependencies"].append(body["dependency_id"])
    elif kind == "research.review_recorded":
        item = deepcopy(body["review"])
        first_review = not any(review["result_id"] == item["result_id"] for review in next_state["reviews"].values())
        next_state["reviews"][item["review_id"]] = item
        if first_review:
            _result(next_state, item["result_id"])["primary_review_id"] = item["review_id"]
        if first_review and item.get("decision") == "accept":
            task = next_state["tasks"].get(item["task_id"])
            if task and _pending_source_results(next_state, task):
                return next_state
            if task and task.get("status") == "awaiting_review":
                team_reviews = team_required_reviews(next_state, task)
                accepted = (task.get("latest_result_id") == item["result_id"] if team_reviews is None
                            else any(result.get("result_id") == item["result_id"] for result, _ in team_reviews)
                            and _team_contributions_accepted(team_reviews))
                if accepted:
                    task["status"] = "completed"
                    if task.get("team_id") and task["team_id"] in next_state["teams"]:
                        next_state["teams"][task["team_id"]]["status"] = "completed"
    elif kind == "research.source_evaluated":
        result = _result(next_state, body["result_id"])
        result["source_evaluation"] = deepcopy(body["report"])
        task = _task(next_state, result["task_id"])
        latest = next_state["results"].get(task.get("latest_result_id"), {})
        reviewed = any(rv["result_id"] == latest.get("result_id") and rv.get("decision") == "accept"
                       for rv in next_state["reviews"].values())
        team_reviews = team_required_reviews(next_state, task)
        accepted = (latest.get("source_evaluation") or reviewed if team_reviews is None
                    else any(member.get("result_id") == result["result_id"] for member, _ in team_reviews)
                    and _team_contributions_accepted(team_reviews))
        if (body["current"] and task.get("status") == "awaiting_review"
                and not _pending_source_results(next_state, task)
                and accepted):
            # Investigation completed; no acceptance-check or adoption credit is implied.
            task["status"] = "completed"
            if task.get("team_id") and task["team_id"] in next_state["teams"]:
                next_state["teams"][task["team_id"]]["status"] = "completed"
    elif kind == "research.strategy_proposed":
        strat = deepcopy(body["strategy"])
        next_state["strategies"][strat["strategy_id"]] = strat
    elif kind == "research.strategy_approved":
        strat = _record(next_state["strategies"], body["strategy_id"], "strategy")
        strat["status"] = "frozen"
        strat["criteria_revision"] = body["criteria_revision"]
        strat["approved_by"] = body["approved_by"]
        strat["approved_at"] = body["approved_at"]
        next_state["active_strategy_id"] = strat["strategy_id"]
        next_state["criteria_revision"] = body["criteria_revision"]
        previous = next_state.get("progress_checks") or {}
        carried: dict[str, Any] = {}
        for c in strat["acceptance_checks"]:
            old = previous.get(c["check_id"])
            # Same check (id and title) under a revised strategy: its verified evidence still holds.
            if isinstance(old, dict) and old.get("verified") and old.get("title") == c["title"] and not c.get("is_final_review"):
                carried[c["check_id"]] = {**deepcopy(c), **{k: deepcopy(old[k]) for k in ("verified", "verified_by", "verified_at", "evidence_refs") if k in old}}
            else:
                carried[c["check_id"]] = deepcopy(c)
        next_state["progress_checks"] = carried
        next_state["progress_history"].append({
            "kind": "strategy_approved",
            "strategy_id": strat["strategy_id"],
            "criteria_revision": body["criteria_revision"],
            "at": body["approved_at"],
        })
    elif kind == "research.check_verified":
        check = _record(next_state["progress_checks"], body["check_id"], "progress check")
        check["verified"] = True
        check["verified_by"] = body["verified_by"]
        check["verified_at"] = body["verified_at"]
        check["evidence_refs"] = deepcopy(body["evidence_refs"])
        check["retracted_reason"] = None
        next_state["progress_history"].append({
            "kind": "check_verified",
            "check_id": body["check_id"],
            "criteria_revision": body["criteria_revision"],
            "verified_by": body["verified_by"],
            "at": body["verified_at"],
        })
    elif kind == "research.check_retracted":
        check = _record(next_state["progress_checks"], body["check_id"], "progress check")
        check["verified"] = False
        check["retracted_reason"] = body["reason"]
        next_state["progress_history"].append({
            "kind": "check_retracted",
            "check_id": body["check_id"],
            "criteria_revision": body["criteria_revision"],
            "reason": body["reason"],
            "retracted_by": body["retracted_by"],
            "at": body["retracted_at"],
        })
    elif kind == "research.blind_probe_recorded":
        probe = deepcopy(body["probe"])
        next_state["blind_probes"][probe["probe_id"]] = probe
    elif kind == "research.blind_probes_revealed":
        for pid in body.get("probe_ids", []):
            if pid in next_state["blind_probes"]:
                next_state["blind_probes"][pid]["sealed"] = False
                next_state["blind_probes"][pid]["revealed_at"] = body["revealed_at"]
    elif kind == "research.novelty_checked":
        nov = deepcopy(body["novelty"])
        next_state["novelty_checks"][nov["novelty_id"]] = nov
    elif kind == "research.opportunity_triaged":
        opp = _record(next_state["opportunities"], body["opportunity_id"], "opportunity")
        opp["triage"] = deepcopy(body)
        if body["decision"] == "close":
            opp["status"] = "closed"
    elif kind == "research.side_work_frozen":
        if body["scope"] in {"side", "both"}:
            next_state["side_work_frozen"] = True
        if body["scope"] in {"exploration", "both"}:
            next_state["exploration_frozen"] = True
    elif kind == "research.side_work_resumed":
        if body["scope"] in {"side", "both"}:
            next_state["side_work_frozen"] = False
        if body["scope"] in {"exploration", "both"}:
            next_state["exploration_frozen"] = False
    elif kind == "research.appeal_filed":
        appeal = deepcopy(body["appeal"])
        next_state["appeals"][appeal["appeal_id"]] = appeal
    elif kind == "research.appeal_responded":
        appeal = _record(next_state["appeals"], body["appeal_id"], "appeal")
        appeal.setdefault("responses", []).append({
            "actor": body["actor"], "text": body["text"], "responded_at": body["responded_at"],
        })
    elif kind == "research.appeal_ruled":
        appeal = _record(next_state["appeals"], body["appeal_id"], "appeal")
        appeal["ruling"] = deepcopy(body)
        appeal["status"] = "ruled"
    elif kind == "research.project_completed":
        next_state["project_closure"] = deepcopy(body)
        for opp_id in body.get("archived_opportunities", []):
            if opp_id in next_state["opportunities"] and next_state["opportunities"][opp_id].get("status") == "open":
                next_state["opportunities"][opp_id]["status"] = "archived"
    elif kind == "research.assignment_renewed":
        assignment = _record(next_state["assignments"], body["assignment_id"], "assignment")
        if body.get("granted_s") is not None:
            assignment.setdefault("lease_granted_s", body["granted_s"])
        assignment["lease_until"] = body["lease_until"]
        assignment.setdefault("renewals", []).append({"at": body["renewed_at"], "reason": body.get("reason", "")})
    elif kind == "research.help_claim_renewed":
        request = _record(next_state["help_requests"], body["help_id"], "help request")
        if body.get("granted_s") is not None:
            request.setdefault("claim_granted_s", body["granted_s"])
        request["expires_at"] = body["expires_at"]
    elif kind == "research.rework_requested":
        task = _task(next_state, body["task_id"])
        task.setdefault("rework", []).append({"review_id": body["review_id"], "critique": body["critique"],
                                              "decision": body.get("decision"), "at": body["requested_at"]})
        task["previous_assignment_ids"] = [*task.get("previous_assignment_ids", []), *task.get("assignment_ids", [])]
        task["assignment_ids"] = []
        if task.get("team_id"):
            task["previous_team_ids"] = [*task.get("previous_team_ids", []), task["team_id"]]
            task["team_id"] = None
        task["status"] = "open"
    elif kind == "research.assignment_expired":
        assignment = _record(next_state["assignments"], body["assignment_id"], "assignment")
        assignment["status"] = "expired"
        assignment["expired_at"] = body["expired_at"]
        assignment["expired_reason"] = body.get("reason", "lease_expired")
        task = _task(next_state, body["task_id"])
        remaining = [
            other for other in next_state["assignments"].values()
            if other.get("task_id") == task["id"] and other.get("status") == "active"
        ]
        if not remaining:
            task["status"] = "open"
            if task.get("team_id") and task["team_id"] in next_state["teams"]:
                next_state["teams"][task["team_id"]]["status"] = "expired"
                task["team_id"] = None
    elif kind == "research.assignment_cancelled":
        assignment = _record(next_state["assignments"], body["assignment_id"], "assignment")
        assignment["status"] = "cancelled"
        assignment["cancelled_at"] = body["cancelled_at"]
        assignment["cancelled_reason"] = body.get("reason", "context_invalidated")
        if "dispatch_failure" in body:
            assignment["dispatch_failure"] = deepcopy(body["dispatch_failure"])
        task = _task(next_state, body["task_id"])
        remaining = [
            other for other in next_state["assignments"].values()
            if other.get("task_id") == task["id"] and other.get("status") == "active"
        ]
        if not remaining and task.get("status") == "active":
            task["status"] = "open"
            if task.get("team_id") and task["team_id"] in next_state["teams"]:
                next_state["teams"][task["team_id"]]["status"] = "cancelled"
                task["team_id"] = None
    elif kind == "research.formula_proposed":
        next_state.setdefault("formulas", {})[body["formula"]["formula_id"]] = deepcopy(body["formula"])
    elif kind == "research.task_retired":
        task = _task(next_state, body["task_id"])
        task.update({"status": "retired", "retired_reason": body["reason"], "retired_at": body["retired_at"]})
    elif kind == "research.task_activated":
        task = _task(next_state, body["task_id"])
        task.update({"status": "open", "activated_at": body["activated_at"]})
    # Unknown research facts are ignored for forward-compatible replay.
    return next_state
