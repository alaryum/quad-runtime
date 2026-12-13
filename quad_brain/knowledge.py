"""Project-scoped scientific memory for QUAD's command/event runtime.

The module stores only durable knowledge facts. It performs no I/O and has no
dependency on runtime, research, artifact, or provider implementations.
"""
from __future__ import annotations

from copy import deepcopy
import json
import re
from collections.abc import Mapping
from typing import Any


_COMMANDS = {
    "knowledge.claim": "claim",
    "knowledge.evidence": "evidence",
    "knowledge.contradict": "contradiction",
    "knowledge.checkpoint": "checkpoint",
    "knowledge.retract": "retraction",
    "knowledge.record_reuse": "reuse",
}
_FACTS = {
    "knowledge.claim_recorded": "claim",
    "knowledge.evidence_recorded": "evidence",
    "knowledge.contradiction_recorded": "contradiction",
    "knowledge.checkpoint_saved": "checkpoint",
    "knowledge.retracted": "retraction",
    "knowledge.reuse_recorded": "reuse",
}
_UNCERTAINTY_LEVELS = {"unknown", "low", "moderate", "high"}
_CLAIM_KINDS = {"hypothesis", "claim", "decision"}
_CLAIM_STATUSES = {"proposed", "supported", "refuted", "uncertain", "withdrawn"}
_EVIDENCE_KINDS = {
    "source", "observation", "experiment", "analysis", "peer_review",
    "negative_result", "counterexample",
}
_RESULTS = {"positive", "negative", "inconclusive"}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
QUARANTINED_CLAIM_PREFIXES = ("late-", "stale-reply-")


def empty_state() -> dict[str, Any]:
    """Return an empty projection for one project."""
    return {
        "project": None,
        "claims": {},
        "evidence": {},
        "contradictions": {},
        "checkpoints": {},
        "retractions": {},
        "reuses": [],
        "agent_expertise": {},
    }


def _text(value: Any, field: str, *, limit: int | None = 2000) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    result = value.strip()
    if limit is not None and len(result) > limit:
        raise ValueError(f"{field} exceeds {limit} characters")
    return result


def _id(value: Any, field: str) -> str:
    return _text(value, field, limit=160)


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _project(command: Mapping[str, Any], state: Mapping[str, Any]) -> str:
    project = _id(command.get("project"), "command.project")
    stored = state.get("project")
    if stored is not None and stored != project:
        raise PermissionError("knowledge state is scoped to another project")
    return project


def _knowledge_state(view: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(view, Mapping):
        raise ValueError("view must map domain names to snapshots")
    state = view.get("knowledge", {})
    if not isinstance(state, Mapping):
        raise ValueError("view.knowledge must be a mapping")
    return state


def _uncertainty(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("uncertainty must be an object with level and basis")
    level = value.get("level")
    if not isinstance(level, str) or level not in _UNCERTAINTY_LEVELS:
        raise ValueError(f"uncertainty.level must be one of {sorted(_UNCERTAINTY_LEVELS)}")
    basis = _text(value.get("basis"), "uncertainty.basis", limit=500)
    factors = value.get("factors", [])
    if not isinstance(factors, list) or len(factors) > 8:
        raise ValueError("uncertainty.factors must be a list of at most 8 items")
    clean_factors = [_text(item, "uncertainty factor", limit=240) for item in factors]
    return {"level": level, "basis": basis, "factors": clean_factors}


def _claim_revision(state: Mapping[str, Any], claim_id: str, revision: int) -> dict[str, Any]:
    try:
        versions = state["claims"][claim_id]["revisions"]
        return versions[str(revision)]
    except (KeyError, TypeError):
        raise KeyError(f"missing claim revision {claim_id}@{revision}") from None


def _evidence_record(state: Mapping[str, Any], evidence_id: str) -> dict[str, Any]:
    try:
        return state["evidence"][evidence_id]
    except (KeyError, TypeError):
        raise KeyError(f"missing evidence {evidence_id}") from None


def open_contradictions(state: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Return live conflicts while retaining every historical contradiction fact.

    Withdrawal closes the conflict for that exact operand. A later revision
    closes it only if it cites the conflict and has compatible live evidence
    pinned to that revision. A revision number or status alone is insufficient.
    """
    contradictions = state.get("contradictions") or {}
    if not contradictions:
        return {}
    retracted_claims: set[tuple[Any, Any]] = set()
    retracted_evidence: set[Any] = set()
    retracted_conflicts: set[Any] = set()
    superseded_evidence: set[Any] = set()
    for record in (state.get("retractions") or {}).values():
        ref = record.get("target") if isinstance(record, Mapping) else None
        if not isinstance(ref, Mapping):
            continue
        if ref.get("type") == "claim":
            retracted_claims.add((ref.get("claim_id"), ref.get("revision")))
        elif ref.get("type") == "evidence":
            retracted_evidence.add(ref.get("id"))
        elif ref.get("type") == "contradiction":
            retracted_conflicts.add(ref.get("contradiction_id"))
        superseded_evidence.update(
            dependent.get("id") for dependent in record.get("flagged_dependents") or []
            if isinstance(dependent, Mapping) and dependent.get("type") == "evidence"
        )

    evidence_outcomes: set[tuple[Any, Any, Any]] = set()
    for evidence_id, record in (state.get("evidence") or {}).items():
        ref = record.get("claim") if isinstance(record, Mapping) else None
        if (isinstance(ref, Mapping) and evidence_id not in retracted_evidence
                and evidence_id not in superseded_evidence and not record.get("retracted_by")):
            evidence_outcomes.add((ref.get("claim_id"), ref.get("revision"), record.get("result")))

    def superseded_or_withdrawn(ref: Any, contradiction_id: str) -> bool:
        if not isinstance(ref, Mapping):
            return False
        cid, revision = ref.get("claim_id"), ref.get("revision")
        if (cid, revision) in retracted_claims:
            return True
        slot = ((state.get("claims") or {}).get(cid) or {})
        versions = slot.get("revisions") or {}
        if (versions.get(str(revision)) or {}).get("status") == "withdrawn":
            return True
        current = slot.get("current_revision")
        if type(current) is not int or type(revision) is not int or current <= revision:
            return False
        latest = versions.get(str(current)) or {}
        result = {"supported": "positive", "refuted": "negative"}.get(latest.get("status"))
        if not result or (cid, current, result) not in evidence_outcomes:
            return False
        return any(
            isinstance(link, Mapping) and str(link.get("relation", "")).casefold() in {"resolves", "addresses"}
            and isinstance(link.get("target"), Mapping) and link["target"].get("type") == "contradiction"
            and link["target"].get("contradiction_id") == contradiction_id
            for link in latest.get("source_links") or []
        )

    return {
        cid: record for cid, record in contradictions.items()
        if isinstance(record, Mapping) and cid not in retracted_conflicts
        and (not isinstance(record.get("evidence"), Mapping) or record["evidence"].get("id") not in retracted_evidence)
        and not superseded_or_withdrawn(record.get("claim"), cid)
        and not superseded_or_withdrawn(record.get("rival_claim"), cid)
    }


def _normalize_ref(ref: Any, project: str, state: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(ref, Mapping):
        raise ValueError("reference must be an object")
    kind = ref.get("type")
    ref_project = _id(ref.get("project"), "reference.project")
    if ref_project != project:
        raise PermissionError("cross-project knowledge references are denied")
    if kind == "claim":
        claim_id = _id(ref.get("claim_id"), "reference.claim_id")
        revision = _positive_int(ref.get("revision"), "reference.revision")
        _claim_revision(state, claim_id, revision)
        return {"type": "claim", "project": project, "claim_id": claim_id, "revision": revision}
    if kind == "evidence":
        evidence_id = _id(ref.get("id"), "reference.id")
        revision = _positive_int(ref.get("revision"), "reference.revision")
        record = _evidence_record(state, evidence_id)
        if record.get("revision") != revision:
            raise KeyError(f"missing evidence revision {evidence_id}@{revision}")
        return {"type": "evidence", "project": project, "id": evidence_id, "revision": revision}
    if kind == "contradiction":
        contradiction_id = _id(ref.get("contradiction_id"), "reference.contradiction_id")
        if contradiction_id not in state.get("contradictions", {}):
            raise KeyError(f"missing contradiction {contradiction_id}")
        return {"type": "contradiction", "project": project, "contradiction_id": contradiction_id}
    if kind == "artifact":
        artifact_id = _id(ref.get("id"), "reference.id")
        sha256 = ref.get("sha256")
        if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256.lower()):
            raise ValueError("artifact.sha256 must be a 64-character hexadecimal digest")
        size = _nonnegative_int(ref.get("size"), "artifact.size")
        return {
            "type": "artifact", "project": project, "id": artifact_id,
            "sha256": sha256.lower(), "size": size,
        }
    if kind == "event":
        return {"type": "event", "project": project, "seq": _positive_int(ref.get("seq"), "event.seq")}
    raise ValueError("reference.type must be claim, evidence, contradiction, artifact, or event")


def _source_links(value: Any, project: str, state: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) > 16:
        raise ValueError("source_links must be a list of at most 16 links")
    links: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError("each source link must be an object")
        target = _normalize_ref(item.get("target"), project, state)
        relation = _text(item.get("relation"), "source link relation", limit=80)
        links.append({"target": target, "relation": relation})
    return links


def _dependencies(value: Any, project: str, state: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) > 12:
        raise ValueError("dependencies must be a list of at most 12 references")
    return [_normalize_ref(ref, project, state) for ref in value]


def decide(view: Mapping[str, Any], command: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Translate one ``knowledge.*`` command into a domain fact."""
    if not isinstance(command, Mapping):
        raise ValueError("command must be an object")
    kind = command.get("kind")
    record_kind = _COMMANDS.get(kind)
    if record_kind is None:
        raise ValueError(f"unsupported knowledge command: {kind!r}")
    state = _knowledge_state(view)
    project = _project(command, state)
    body = command.get("body", {})
    if not isinstance(body, Mapping):
        raise ValueError("command.body must be an object")

    if record_kind == "claim":
        claim_id = _id(body.get("claim_id"), "claim_id")
        current = state.get("claims", {}).get(claim_id)
        current_revision = current.get("current_revision", 0) if current else 0
        revision = _positive_int(body.get("revision"), "revision")
        if revision != current_revision + 1:
            raise ValueError(f"claim revision must be {current_revision + 1}")
        claim_kind = body.get("claim_kind", "claim")
        if not isinstance(claim_kind, str) or claim_kind not in _CLAIM_KINDS:
            raise ValueError(f"claim_kind must be one of {sorted(_CLAIM_KINDS)}")
        status = body.get("status", "proposed")
        if not isinstance(status, str) or status not in _CLAIM_STATUSES:
            raise ValueError(f"status must be one of {sorted(_CLAIM_STATUSES)}")
        links = _source_links(body.get("source_links", []), project, state)
        if revision > 1:
            prior = {"type": "claim", "project": project, "claim_id": claim_id, "revision": revision - 1}
            if not any(link["target"] == prior and link["relation"] == "supersedes" for link in links):
                if len(links) >= 16:
                    raise ValueError("claim revision plus supersedes link exceeds 16 source links")
                links.insert(0, {"target": prior, "relation": "supersedes"})
        record = {
            "claim_id": claim_id,
            "revision": revision,
            "project": project,
            "claim_kind": claim_kind,
            "text": _text(body.get("text"), "text", limit=3000),
            "status": status,
            "uncertainty": _uncertainty(body.get("uncertainty")),
            "source_links": links,
        }
        for scope_key in ("task_id", "branch_id", "opportunity_id", "assignment_id"):
            if body.get(scope_key) is not None:
                record[scope_key] = _id(body.get(scope_key), scope_key)
        return [{"kind": "knowledge.claim_recorded", "body": {"claim": record}}]

    if record_kind == "evidence":
        evidence_id = _id(body.get("evidence_id"), "evidence_id")
        if evidence_id in state.get("evidence", {}):
            raise ValueError(f"evidence id already exists: {evidence_id}")
        claim = body.get("claim")
        if not isinstance(claim, Mapping):
            raise ValueError("evidence.claim must pin a claim revision")
        claim_ref = _normalize_ref({**claim, "type": "claim"}, project, state)
        evidence_kind = body.get("evidence_kind")
        if not isinstance(evidence_kind, str) or evidence_kind not in _EVIDENCE_KINDS:
            raise ValueError(f"evidence_kind must be one of {sorted(_EVIDENCE_KINDS)}")
        result = body.get("result")
        if not isinstance(result, str) or result not in _RESULTS:
            raise ValueError(f"result must be one of {sorted(_RESULTS)}")
        if evidence_kind in {"negative_result", "counterexample"} and result != "negative":
            raise ValueError(f"{evidence_kind} evidence must have result='negative'")
        links = _source_links(body.get("source_links", []), project, state)
        if not links:
            raise ValueError("evidence requires at least one pinned source link")
        method = _text(body.get("method"), "method", limit=1000) if body.get("method") is not None else ""
        conditions = _text(body.get("conditions"), "conditions", limit=1000) if body.get("conditions") is not None else ""
        if evidence_kind == "negative_result" and (not method or not conditions):
            raise ValueError("negative results require method and conditions")
        record = {
            "evidence_id": evidence_id,
            "revision": 1,
            "project": project,
            "claim": claim_ref,
            "evidence_kind": evidence_kind,
            "result": result,
            "statement": _text(body.get("statement"), "statement", limit=3000),
            "method": method,
            "conditions": conditions,
            "uncertainty": _uncertainty(body.get("uncertainty")),
            "source_links": links,
        }
        for scope_key in ("task_id", "branch_id", "opportunity_id", "assignment_id"):
            if body.get(scope_key) is not None:
                record[scope_key] = _id(body.get(scope_key), scope_key)
        return [{"kind": "knowledge.evidence_recorded", "body": {"evidence": record}}]

    if record_kind == "contradiction":
        contradiction_id = _id(body.get("contradiction_id"), "contradiction_id")
        if contradiction_id in state.get("contradictions", {}):
            raise ValueError(f"contradiction id already exists: {contradiction_id}")
        claim_input = body.get("claim")
        evidence_input = body.get("evidence")
        rival_claim_input = body.get("rival_claim")
        if not isinstance(claim_input, Mapping):
            raise ValueError("contradiction requires a pinned claim reference")
        claim_ref = _normalize_ref({**claim_input, "type": "claim"}, project, state)
        evidence_ref = None
        rival_claim_ref = None
        if isinstance(evidence_input, Mapping):
            evidence_ref = _normalize_ref({**evidence_input, "type": "evidence"}, project, state)
            evidence_record = _evidence_record(state, evidence_ref["id"])
            if evidence_record["claim"]["claim_id"] != claim_ref["claim_id"]:
                raise ValueError("contradicting evidence must target the pinned claim")
            if evidence_record["claim"] != claim_ref and not body.get("allow_cross_revision"):
                raise ValueError("contradicting evidence must target the pinned claim revision")
        elif isinstance(rival_claim_input, Mapping):
            rival_claim_ref = _normalize_ref({**rival_claim_input, "type": "claim"}, project, state)
            if rival_claim_ref == claim_ref:
                raise ValueError("rival_claim cannot be identical to claim")
        else:
            raise ValueError("contradiction requires pinned claim and evidence (or rival_claim) references")
        record = {
            "contradiction_id": contradiction_id,
            "project": project,
            "claim": claim_ref,
            "evidence": evidence_ref,
            **({"rival_claim": rival_claim_ref} if rival_claim_ref else {}),
            "explanation": _text(body.get("explanation"), "explanation", limit=2000),
        }
        for scope_key in ("task_id", "branch_id", "opportunity_id", "assignment_id"):
            if body.get(scope_key) is not None:
                record[scope_key] = _id(body.get(scope_key), scope_key)
        return [{"kind": "knowledge.contradiction_recorded", "body": {"contradiction": record}}]

    if record_kind == "retraction":
        retraction_id = _id(body.get("retraction_id"), "retraction_id")
        if retraction_id in state.get("retractions", {}):
            raise ValueError(f"retraction id already exists: {retraction_id}")
        target = _normalize_ref(body.get("target"), project, state)
        reason = _text(body.get("reason"), "reason", limit=2000)
        # Find transitive dependent claims, evidence, contradictions, and checkpoints.
        flagged: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, int]] = set()
        frontier: list[dict[str, Any]] = [target]
        while frontier:
            cur_target = frontier.pop(0)
            for cid, slot in state.get("claims", {}).items():
                for rev_k, rec in slot.get("revisions", {}).items():
                    key = ("claim", cid, int(rev_k))
                    if key in seen_keys:
                        continue
                    if any(link.get("target") == cur_target for link in rec.get("source_links", [])):
                        seen_keys.add(key)
                        dep = {"type": "claim", "claim_id": cid, "revision": int(rev_k)}
                        flagged.append(dep)
                        frontier.append({"type": "claim", "project": project, "claim_id": cid, "revision": int(rev_k)})
            for ev_id, ev_rec in state.get("evidence", {}).items():
                key = ("evidence", ev_id, int(ev_rec.get("revision", 1)))
                if key in seen_keys:
                    continue
                if ev_rec.get("claim") == cur_target or any(link.get("target") == cur_target for link in ev_rec.get("source_links", [])):
                    seen_keys.add(key)
                    flagged.append({"type": "evidence", "id": ev_id, "revision": int(ev_rec.get("revision", 1))})
                    frontier.append({"type": "evidence", "project": project, "id": ev_id, "revision": int(ev_rec.get("revision", 1))})
            for cp_id, cp in state.get("checkpoints", {}).items():
                key = ("checkpoint", cp_id, 0)
                if key in seen_keys:
                    continue
                if any(dep == cur_target for dep in cp.get("dependencies", [])):
                    seen_keys.add(key)
                    flagged.append({"type": "checkpoint", "checkpoint_id": cp_id})
        record = {
            "retraction_id": retraction_id,
            "project": project,
            "target": target,
            "reason": reason,
            "flagged_dependents": flagged,
        }
        return [{"kind": "knowledge.retracted", "body": {"retraction": record}}]

    if record_kind == "reuse":
        reuse_id = _id(body.get("reuse_id"), "reuse_id")
        outcome = _text(body.get("outcome"), "outcome", limit=80)
        if outcome not in {"changed_method", "avoided_rerun", "explicit_replication"}:
            raise ValueError("reuse outcome must be changed_method, avoided_rerun, or explicit_replication")
        source_project = _id(body.get("source_project"), "source_project")
        source_id = _id(body.get("source_id"), "source_id")
        source_revision = _positive_int(body.get("source_revision", 1), "source_revision")
        record = {
            "reuse_id": reuse_id,
            "project": project,
            "source_project": source_project,
            "source_id": source_id,
            "source_revision": source_revision,
            "target_task_id": _id(body.get("target_task_id"), "target_task_id"),
            "agent_id": _id(body.get("agent_id", command.get("actor", "unknown")), "agent_id"),
            "method_id": _text(body.get("method_id", source_id), "method_id", limit=160),
            "outcome": outcome,
            "note": _text(body.get("note", outcome), "note", limit=1000),
        }
        return [{"kind": "knowledge.reuse_recorded", "body": {"reuse": record}}]

    checkpoint_id = _id(body.get("checkpoint_id"), "checkpoint_id")
    if checkpoint_id in state.get("checkpoints", {}):
        raise ValueError(f"checkpoint id already exists: {checkpoint_id}")
    record: dict[str, Any] = {
        "checkpoint_id": checkpoint_id,
        "project": project,
        "title": _text(body.get("title"), "title", limit=240),
        # A checkpoint is what a successor resumes from: its content is kept whole.
        "summary": _text(body.get("summary"), "summary", limit=None),
        "next_action": _text(body.get("next_action"), "next_action", limit=None),
        "dependencies": _dependencies(body.get("dependencies", []), project, state),
        "assumptions": _text_list(body.get("assumptions", []), "assumptions", limit=None, item_limit=None),
    }
    # E6: Optional explicit scoping metadata for researcher/task/assignment/generation/handoff.
    for opt_field in ("task_id", "assignment_id", "researcher_id", "handoff_id", "branch_id", "opportunity_id"):
        if body.get(opt_field) is not None:
            record[opt_field] = _id(body.get(opt_field), opt_field)
    if body.get("task_revision") is not None:
        record["task_revision"] = _positive_int(body.get("task_revision"), "task_revision")
    if body.get("generation") is not None:
        record["generation"] = _positive_int(body.get("generation"), "generation")
    elif command.get("generation") is not None:
        record["generation"] = _positive_int(command.get("generation"), "command.generation")
    if "researcher_id" not in record and command.get("actor"):
        record["researcher_id"] = _id(command.get("actor"), "command.actor")
    if body.get("expertise_notes") is not None:
        record["expertise_notes"] = _text_list(body.get("expertise_notes"), "expertise_notes", limit=None, item_limit=None)
    if body.get("failed_methods") is not None:
        record["failed_methods"] = _text_list(body.get("failed_methods"), "failed_methods", limit=None, item_limit=None)
    if body.get("working_notes") is not None:
        record["working_notes"] = _text(body.get("working_notes"), "working_notes", limit=None)
    if body.get("open_requests") is not None:
        record["open_requests"] = _text_list(body.get("open_requests"), "open_requests", limit=None, item_limit=None)
    if body.get("evidence_refs") is not None:
        record["evidence_refs"] = _text_list(body.get("evidence_refs"), "evidence_refs", limit=64, item_limit=300)
    if body.get("notebook_path") is not None:
        record["notebook_path"] = _text(body.get("notebook_path"), "notebook_path", limit=300)
    if body.get("uncertainty") is not None and isinstance(body.get("uncertainty"), str) and body["uncertainty"].strip():
        record["uncertainty"] = _text(body.get("uncertainty"), "uncertainty", limit=1000)
    if body.get("messages_sent") is not None:
        record["messages_sent"] = _text_list(body.get("messages_sent"), "messages_sent", limit=32, item_limit=160)
    return [{"kind": "knowledge.checkpoint_saved", "body": {"checkpoint": record}}]


def _text_list(value: Any, field: str, *, limit: int | None, item_limit: int | None) -> list[str]:
    if not isinstance(value, list) or (limit is not None and len(value) > limit):
        raise ValueError(f"{field} must be a list of at most {limit} items")
    return [_text(item, field[:-1] if field.endswith("s") else field, limit=item_limit) for item in value]


def reduce(state: Mapping[str, Any] | None, event: Mapping[str, Any]) -> dict[str, Any]:
    """Apply one persisted knowledge fact. Unknown event kinds are ignored."""
    next_state = deepcopy(dict(state or empty_state()))
    for key, value in empty_state().items():
        next_state.setdefault(key, deepcopy(value))
    if not isinstance(event, Mapping):
        raise ValueError("event must be an object")
    record_kind = _FACTS.get(event.get("kind"))
    if record_kind is None:
        return next_state
    project = _id(event.get("project"), "event.project")
    if next_state.get("project") not in {None, project}:
        raise PermissionError("event project does not match knowledge projection")
    next_state["project"] = project
    body = event.get("body", {})
    if not isinstance(body, Mapping):
        raise ValueError("event.body must be an object")
    record = body.get(record_kind)
    if not isinstance(record, Mapping) or record.get("project") != project:
        raise ValueError(f"{record_kind} record project does not match event project")
    record = deepcopy(dict(record))
    record["seq"] = _positive_int(event.get("seq"), "event.seq")
    actor = event.get("actor")
    at = event.get("at")
    if actor is not None:
        record["actor"] = actor
    if at is not None:
        record["at"] = at

    if record_kind == "claim":
        claim_id = _id(record.get("claim_id"), "claim.claim_id")
        revision = _positive_int(record.get("revision"), "claim.revision")
        slot = next_state["claims"].setdefault(claim_id, {"current_revision": 0, "revisions": {}})
        if revision != slot["current_revision"] + 1:
            raise ValueError("claim revisions must be appended in order")
        slot["revisions"][str(revision)] = record
        slot["current_revision"] = revision
    elif record_kind == "evidence":
        key = _id(record.get("evidence_id"), "evidence.evidence_id")
        if key in next_state["evidence"]:
            raise ValueError(f"evidence id already exists: {key}")
        if record.get("revision") != 1:
            raise ValueError("evidence facts are immutable revision 1 records")
        next_state["evidence"][key] = record
    elif record_kind == "contradiction":
        key = _id(record.get("contradiction_id"), "contradiction.contradiction_id")
        if key in next_state["contradictions"]:
            raise ValueError(f"contradiction id already exists: {key}")
        next_state["contradictions"][key] = record
    elif record_kind == "retraction":
        key = _id(record.get("retraction_id"), "retraction.retraction_id")
        if key in next_state["retractions"]:
            raise ValueError(f"retraction id already exists: {key}")
        next_state["retractions"][key] = record
        target = record.get("target") or {}
        if target.get("type") == "claim":
            cid = target.get("claim_id")
            rev = str(target.get("revision"))
            if cid in next_state["claims"] and rev in next_state["claims"][cid]["revisions"]:
                next_state["claims"][cid]["revisions"][rev]["status"] = "withdrawn"
                next_state["claims"][cid]["revisions"][rev]["retracted_by"] = key
        elif target.get("type") == "evidence":
            eid = target.get("id")
            if eid in next_state["evidence"]:
                next_state["evidence"][eid]["retracted_by"] = key
    elif record_kind == "reuse":
        next_state.setdefault("reuses", []).append(record)
        exp = next_state.setdefault("agent_expertise", {}).setdefault(record["agent_id"], {"verified_reuses": 0, "methods": []})
        exp["verified_reuses"] += 1
        if record["method_id"] not in exp["methods"]:
            exp["methods"].append(record["method_id"])
    else:
        key = _id(record.get("checkpoint_id"), "checkpoint.checkpoint_id")
        if key in next_state["checkpoints"]:
            raise ValueError(f"checkpoint id already exists: {key}")
        next_state["checkpoints"][key] = record
    return next_state


def _project_records(state: Mapping[str, Any], project: str) -> list[dict[str, Any]]:
    if state.get("project") not in {None, project}:
        return []
    records: list[dict[str, Any]] = []
    for claim_id, slot in state.get("claims", {}).items():
        current = slot.get("current_revision", 0)
        for revision_key, record in slot.get("revisions", {}).items():
            if record.get("project") == project:
                records.append({"type": "claim", **deepcopy(record), "is_current": int(revision_key) == current})
    for section in ("evidence", "contradictions", "checkpoints"):
        for record in state.get(section, {}).values():
            if record.get("project") == project:
                records.append({"type": section[:-1] if section.endswith("s") else section, **deepcopy(record)})
    return records


def search(
    state: Mapping[str, Any],
    query: str,
    *,
    project: str,
    limit: int = 20,
    include_superseded: bool = False,
) -> dict[str, Any]:
    """Search immutable records in one project. ``*`` returns all project records."""
    project = _id(project, "project")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be non-empty text; use '*' to list all records")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    records = _project_records(state, project)
    terms = [term.casefold() for term in query.split() if term != "*"]
    matches = []
    for record in records:
        if record["type"] == "claim" and not include_superseded and not record["is_current"]:
            continue
        haystack = json.dumps(record, ensure_ascii=False, sort_keys=True).casefold()
        if not terms or all(term in haystack for term in terms):
            matches.append(record)
    matches.sort(key=lambda item: (-int(item.get("seq", 0)), item["type"], str(item.get("claim_id", item.get("evidence_id", item.get("contradiction_id", item.get("checkpoint_id", "")))))))
    hits = matches[:limit]
    return {"project": project, "query": query, "total": len(matches), "truncated": len(matches) > limit, "hits": hits}


def _resolve_dependency(state: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, Any]:
    kind = ref["type"]
    if kind == "claim":
        record = _claim_revision(state, ref["claim_id"], ref["revision"])
        slot = state["claims"][ref["claim_id"]]
        return {"ref": dict(ref), "summary": record["text"], "current_revision": slot["current_revision"]}
    if kind == "evidence":
        record = _evidence_record(state, ref["id"])
        return {"ref": dict(ref), "summary": record["statement"], "result": record["result"]}
    if kind == "contradiction":
        record = state["contradictions"][ref["contradiction_id"]]
        return {"ref": dict(ref), "summary": record["explanation"]}
    if kind == "artifact":
        return {"ref": dict(ref), "summary": "Content-addressed source; verify bytes against sha256."}
    return {"ref": dict(ref), "summary": f"Immutable project event #{ref['seq']}."}


def build_restore_packet(
    state: Mapping[str, Any],
    *,
    project: str,
    checkpoint_id: str | None = None,
    researcher_id: str | None = None,
    task_id: str | None = None,
    task_revision: int | None = None,
    assignment_id: str | None = None,
    generation: int | None = None,
    handoff_id: str | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Build a deterministic resume packet scoped by researcher, task, assignment, and generation (E6)."""
    project = _id(project, "project")
    if max_chars is not None and (isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 512):
        raise ValueError("max_chars must be at least 512")
    if state.get("project") not in {None, project}:
        raise PermissionError("restore packet project does not match knowledge state")
    all_checkpoints = [r for r in state.get("checkpoints", {}).values() if r.get("project") == project]
    unmapped_checkpoints = sorted(
        cp["checkpoint_id"]
        for cp in all_checkpoints
        if not cp.get("task_id") and not cp.get("assignment_id")
    )
    scope_filters = {
        k: v
        for k, v in (
            ("researcher_id", researcher_id),
            ("task_id", task_id),
            ("task_revision", task_revision),
            ("assignment_id", assignment_id),
            ("generation", generation),
            ("handoff_id", handoff_id),
        )
        if v is not None
    }

    def _matches_scope(cp: Mapping[str, Any]) -> bool:
        for key, expected in scope_filters.items():
            actual = cp.get(key)
            if key == "researcher_id" and actual is None:
                actual = cp.get("actor")
            if actual != expected:
                return False
        return True

    checkpoint = None
    if checkpoint_id is not None:
        checkpoint = state.get("checkpoints", {}).get(_id(checkpoint_id, "checkpoint_id"))
        if checkpoint is None or checkpoint.get("project") != project:
            raise KeyError(f"missing checkpoint {checkpoint_id} in project {project}")
        if scope_filters and not _matches_scope(checkpoint):
            raise PermissionError(f"checkpoint {checkpoint_id} does not match the requested researcher/task/assignment scope")
    elif scope_filters:
        scoped = [cp for cp in all_checkpoints if _matches_scope(cp)]
        if scoped:
            checkpoint = max(scoped, key=lambda item: int(item.get("seq", 0)))
    elif all_checkpoints:
        checkpoint = max(all_checkpoints, key=lambda item: int(item.get("seq", 0)))

    dependencies: list[dict[str, Any]] = []
    assumptions: list[str] = []
    checkpoint_ref = None
    if checkpoint:
        checkpoint_ref = checkpoint["checkpoint_id"]
        summary = checkpoint["summary"]
        next_action = checkpoint["next_action"]
        assumptions = list(checkpoint.get("assumptions", []))
        for ref in checkpoint.get("dependencies", []):
            try:
                dependencies.append(_resolve_dependency(state, ref))
            except KeyError:
                dependencies.append({"ref": dict(ref), "missing": True})
    else:
        summary = "No matching checkpoint has been recorded for this scope. This packet uses only the current project's saved scientific facts."
        latest_claims = []
        for claim_id, slot in state.get("claims", {}).items():
            revision = slot.get("current_revision", 0)
            if revision:
                latest_claims.append((claim_id, revision))
        if not latest_claims:
            next_action = "Record the first claim, its uncertainty, and the source or observation that could test it."
        else:
            claim_id, revision = max(
                latest_claims,
                key=lambda item: int(state["claims"][item[0]]["revisions"][str(item[1])].get("seq", 0)),
            )
            next_action = f"Add evidence for {claim_id}@{revision}, including method, conditions, uncertainty, and a pinned source link."

    dependency_claims = {item["ref"].get("claim_id") for item in dependencies if item["ref"].get("type") == "claim"}
    for item in dependencies:
        ref = item["ref"]
        if ref.get("type") == "evidence" and ref.get("id") in state.get("evidence", {}):
            linked = state["evidence"][ref["id"]]["claim"]
            dependency_claims.add(linked["claim_id"])
    contradictions = [
        {"contradiction_id": record["contradiction_id"], "claim": record["claim"], "explanation": record["explanation"]}
        for record in open_contradictions(state).values()
        if record.get("project") == project and (not dependency_claims or record["claim"]["claim_id"] in dependency_claims)
    ]
    contradictions.sort(key=lambda item: item["contradiction_id"])
    negatives = [
        {"evidence_id": record["evidence_id"], "claim": record["claim"], "statement": record["statement"], "conditions": record["conditions"]}
        for record in state.get("evidence", {}).values()
        if record.get("project") == project and record.get("evidence_kind") == "negative_result"
        and (not dependency_claims or record["claim"]["claim_id"] in dependency_claims)
    ]
    negatives.sort(key=lambda item: item["evidence_id"])
    # Required for resuming: the checkpoint's own content (summary, next action, dependencies,
    # assumptions, failed methods, notes, open requests) is never cut. Related contradictions
    # and negative results are ranked context: with a budget, those that do not fit are named
    # in ``omitted`` (ids to fetch), never truncated; without one, everything is included.
    packet: dict[str, Any] = {
        "project": project,
        "checkpoint_id": checkpoint_ref,
        "scope": scope_filters,
        "summary": summary,
        "next_action": next_action,
        "dependencies": dependencies,
        "assumptions": assumptions,
        "open_contradictions": contradictions,
        "negative_results": negatives,
        "expertise_notes": list(checkpoint.get("expertise_notes", [])) if checkpoint else [],
        "failed_methods": list(checkpoint.get("failed_methods", [])) if checkpoint else [],
        "working_notes": checkpoint.get("working_notes", "") if checkpoint else "",
        "open_requests": list(checkpoint.get("open_requests", [])) if checkpoint else [],
        "unmapped_checkpoints": unmapped_checkpoints if scope_filters else [],
        "omitted": {"open_contradictions": [], "negative_results": []},
        "over_budget": False,
    }
    if max_chars is not None:
        size = lambda: len(json.dumps(packet, ensure_ascii=False, separators=(",", ":")))  # noqa: E731
        while size() > max_chars and (packet["open_contradictions"] or packet["negative_results"]):
            field = "open_contradictions" if len(packet["open_contradictions"]) >= len(packet["negative_results"]) else "negative_results"
            item = packet[field].pop()
            packet["omitted"][field].append(item.get("contradiction_id") or item.get("evidence_id"))
        packet["over_budget"] = size() > max_chars
    return packet


def get_record_by_id(state: Mapping[str, Any] | None, record_id: str) -> dict[str, Any] | None:
    """Resolve any claim, evidence, contradiction, checkpoint, or retraction by ID (fetchable omitted pointers)."""
    if not isinstance(state, Mapping) or not isinstance(record_id, str) or not record_id.strip():
        return None
    rid = record_id.strip()
    claims = state.get("claims") or {}
    if rid in claims and isinstance(claims[rid], Mapping):
        slot = claims[rid]
        rev = slot.get("current_revision", 1)
        rec = (slot.get("revisions") or {}).get(str(rev))
        if isinstance(rec, Mapping):
            return {"kind": "claim", "id": rid, **dict(rec)}
    for bucket, kind in (("evidence", "evidence"), ("contradictions", "contradiction"), ("checkpoints", "checkpoint"), ("retractions", "retraction")):
        mapping = state.get(bucket) or {}
        if rid in mapping and isinstance(mapping[rid], Mapping):
            return {"kind": kind, "id": rid, **dict(mapping[rid])}
    return None


__all__ = ["build_restore_packet", "decide", "empty_state", "reduce", "search"]
