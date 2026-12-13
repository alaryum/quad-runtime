"""Owner-approved role preferences shared by projects in one QUAD profile."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .agents import provider_of

EVENT = "control.org_role_preferences_changed"
TEAM_EVENT = "control.org_role_decision_recorded"
DRIVE_PATH = "ORG/ROLE_PREFERENCES.md"
PILOT_SCORES = {"sol_medium": 55, "quadron": 57, "luna": 28}
ROLES = {"coordination": "coordination", "planning": "planning", "deep_research": "substantial independent research"}
CLASSES = {"luna": "Luna", "sol": "Sol", "quadron": "Quadron"}
SCORE_LABELS = {"sol_medium": "Sol medium", "quadron": "Quadron", "luna": "Luna"}


def validate_update(body: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(body, Mapping) or not body or set(body) - {"preferences", "scores"}:
        raise ValueError("role preferences accept only typed preferences and owner working scores")
    changes: dict[str, Any] = {}
    if "preferences" in body:
        preferences = body["preferences"]
        if not isinstance(preferences, Mapping) or not preferences or any(
                role not in ROLES or (value is not None and (not isinstance(value, str) or value not in CLASSES))
                for role, value in preferences.items()):
            raise ValueError("preferences must map general roles to luna, sol, quadron, or null to revoke")
        changes["preferences"] = dict(preferences)
    if "scores" in body:
        scores = body["scores"]
        if not isinstance(scores, Mapping) or not scores or any(
                label not in SCORE_LABELS or (value is not None and (type(value) is not int or not 0 <= value <= 100))
                for label, value in scores.items()):
            raise ValueError("scores must be integers from 0 to 100 or null to revoke")
        changes["scores"] = dict(scores)
    return changes


def agent_class(agent: Mapping[str, Any]) -> str | None:
    provider = provider_of(agent)
    if provider == "chatgpt" and agent.get("transport") == "chat":
        return "quadron"
    if provider != "codex" or agent.get("transport") != "local":
        return None
    options = agent.get("cli_options") or {}
    model = str(options.get("model") or agent.get("model") or "")
    if "luna" in model.split("-"):
        return "luna"
    if "sol" in model.split("-"):
        return "sol"
    return None


def can_propose(agent: Mapping[str, Any]) -> bool:
    return (agent_class(agent) in {"luna", "sol"} and agent.get("state") == "ready"
            and bool(agent.get("verified") or agent.get("readiness") == "verified")
            and bool(set(agent.get("capabilities") or []) & {"strategy", "supervision"}))


def reviewed_role_decision(view: Mapping[str, Any], strategy_id: str, principal: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the accepted proposal and its original, still-enrolled agent generation."""
    author = principal.get("id")
    generation = principal.get("generation")
    agent = ((view.get("sessions") or {}).get("agents") or {}).get(author) or {}
    control = view.get("control") or {}
    grant = (control.get("grants") or {}).get(author) or {}
    research = view.get("research") or {}
    strategy = (research.get("strategies") or {}).get(strategy_id) or {}
    if (not can_propose(agent) or agent.get("generation") != generation or grant.get("generation") != generation
            or strategy.get("proposed_by") != author or strategy.get("role_decision_generation") != generation
            or strategy.get("status") != "frozen" or research.get("active_strategy_id") != strategy_id
            or control.get("mode") != "running" or strategy.get("objective_revision") != control.get("objective_revision")):
        raise PermissionError("An approved strategy by the active enrolled proposer is required")
    selected = f"strategy_selected:{strategy_id}"
    if not any(row.get("dispatch_kind") == "review" and row.get("status") == "replied"
               and row.get("agent_id") != author and selected in (row.get("actions") or [])
               and strategy_id in ((row.get("context") or {}).get("strategy_ids") or [])
               for row in ((view.get("dispatch") or {}).get("dispatches") or {}).values()):
        raise PermissionError("An independent accepted strategy review is required")
    return validate_update({"preferences": strategy.get("role_decisions")})


def effective_policy(snapshot: Mapping[str, Any], *, pilot: bool = False) -> dict[str, Any]:
    saved = snapshot.get("org_role_policy") or {}
    defaults = {"coordination": "luna", "deep_research": "quadron"} if pilot else {}
    scores = dict(PILOT_SCORES) if pilot else {}
    for target, updates in ((defaults, saved.get("preferences") or {}), (scores, saved.get("scores") or {})):
        for key, value in updates.items():
            if value is None:
                target.pop(key, None)
            else:
                target[key] = value
    return {"preferences": defaults, "scores": scores}


def briefing_note(policy: Mapping[str, Any]) -> str:
    scores = policy.get("scores") or {}
    roles = policy.get("preferences") or {}
    notes = []
    if scores:
        notes.append("The owner's unmeasured working scores are " + ", ".join(
            f"{SCORE_LABELS[name]} {scores[name]}/100" for name in SCORE_LABELS if name in scores
        ) + ".")
    if roles:
        notes.append("The owner prefers " + ", ".join(
            f"{CLASSES[roles[role]]} for {label}" for role, label in ROLES.items() if role in roles
        ) + ".")
    if notes:
        notes.append("Propose general role changes to the owner without sharing project-specific evidence across projects.")
    return " ".join(notes)


def render_org_policy(policy: Mapping[str, Any]) -> str:
    note = briefing_note(policy)
    return "# Organization role preferences\n\n" + (note or "No profile-wide role preferences or working scores are active.") + "\n"
