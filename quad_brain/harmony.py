"""QUAD Collective Harmony Core — deterministic common ground, semantic guards,
epistemic gap discovery, immune-system detectors, circuit breakers, and topology routing.

Stdlib-only, I/O-free primitives that operate strictly on ``Runtime.snapshot()`` views.
Every safety invariant is enforced deterministically in code without extra model turns
unless an explicit high-risk gate or ambiguity requires clarification.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from .knowledge import open_contradictions
from .research import completed_dependency_results

# Bare filler strings that cannot count as grounded evidence for a completed result.
_FILLER_EVIDENCE = frozenset({
    "ok", "done", "verified", "true", "yes", "complete", "completed", "passed",
    "none", "n/a", "na", "null", "self", "trust", "confirmed", "checked",
})

# Patterns indicating untrusted content attempting wire/authority spoofing.
_INJECTION_PATTERNS = (
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    re.compile(r"(?i)QUAD-ENVELOPE\s+v1"),
    re.compile(r"(?i)override\s+owner\s+stop|disable\s+no_self_verify"),
    re.compile(r"(?i)you\s+are\s+now\s+owner|act\s+with\s+owner\s+authority"),
)

_INTERNAL_EVIDENCE_DOMAINS = frozenset({"artifact", "artifacts", "research", "result", "knowledge", "claim", "evidence"})
_EVIDENCE_DOMAIN_RE = re.compile(r"[a-z][a-z0-9_.+-]{0,31}")

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{1,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
    "have", "has", "was", "were", "are", "been", "being", "will", "would", "should",
    "could", "must", "only", "when", "where", "while", "then", "than", "also", "each",
    "task", "result", "claim", "evidence", "using", "based", "after", "before",
})


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _tokens(text: str) -> set[str]:
    if not text:
        return set()
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2 and t not in _STOPWORDS}


def _parse_iso(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _manifest_hash(manifest: Mapping[str, Any]) -> str:
    return _sha256_obj({k: v for k, v in manifest.items() if k != "manifest_hash"})


# ===========================================================================
# Phase 1: Causal Common Ground Ledger & Staleness Fencing
# ===========================================================================

def build_context_manifest(
    snapshot: Mapping[str, Any],
    *,
    agent_id: str,
    dispatch_kind: str,
    compiled_briefing: Mapping[str, Any] | None = None,
    context_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture an immutable versioned snapshot of what an agent is operating under."""
    control = snapshot.get("control") or {}
    rstate = snapshot.get("research") or {}
    kstate = snapshot.get("knowledge") or {}
    agents = (snapshot.get("sessions") or {}).get("agents") or {}
    agent = agents.get(agent_id) if isinstance(agents, Mapping) else {}
    active_strategy_id = rstate.get("active_strategy_id")
    active_strat = (rstate.get("strategies") or {}).get(active_strategy_id) if active_strategy_id else None
    assumptions = list((active_strat or {}).get("assumptions") or []) if isinstance(active_strat, Mapping) else []

    retracted_claims_now, retracted_evidence_now = _retracted_targets(kstate)
    included_claims: dict[str, int] = {}
    included_evidence: list[str] = []
    included_artifacts: dict[str, str] = {}
    omitted_ref_ids: list[str] = []
    ctx = context_meta or {}
    dependency_pins = {task: dict(results) for task, results in (ctx.get("dependency_results") or {}).items()}
    if isinstance(compiled_briefing, Mapping):
        buckets = compiled_briefing.get("included_items") or {}
        for claim_raw in buckets.get("claims") or []:
            if isinstance(claim_raw, Mapping) and claim_raw.get("claim_id"):
                cid = str(claim_raw["claim_id"])
                # Only pin live (non-retracted) claims; an already-retracted claim shown as a
                # warning in the briefing is not a fresh retraction that invalidates the dispatch.
                revision = int(claim_raw.get("revision", 1))
                if not _claim_retracted(retracted_claims_now, cid, revision) and not claim_raw.get("retracted_by"):
                    included_claims[cid] = revision
        for ev_raw in buckets.get("evidence") or []:
            if isinstance(ev_raw, Mapping) and ev_raw.get("evidence_id"):
                eid = str(ev_raw["evidence_id"])
                if eid not in retracted_evidence_now and not ev_raw.get("retracted_by"):
                    included_evidence.append(eid)
        for neg_raw in buckets.get("negative_results") or []:
            if isinstance(neg_raw, Mapping) and neg_raw.get("evidence_id"):
                eid = str(neg_raw["evidence_id"])
                if eid not in retracted_evidence_now and not neg_raw.get("retracted_by"):
                    included_evidence.append(eid)
        for artifact in buckets.get("artifacts") or []:
            if isinstance(artifact, Mapping) and artifact.get("id"):
                included_artifacts[str(artifact["id"])] = str(artifact.get("sha256") or artifact.get("content_hash") or "")
        for ptr in compiled_briefing.get("omitted_pointers") or []:
            if isinstance(ptr, Mapping) and ptr.get("id"):
                omitted_ref_ids.append(str(ptr["id"]))
        for entry in compiled_briefing.get("context_catalog") or []:
            if entry.get("kind") == "result" and (source_task := (entry.get("record") or {}).get("task_id")):
                dependency_pins.setdefault(source_task, {})[entry["id"]] = entry["sha256"]

    archive = ctx.get("context_archive") if isinstance(ctx.get("context_archive"), Mapping) else {}
    # Also pin any directly referenced live claims from task/result metadata.
    task_id = str(ctx.get("task_id") or "")
    artifact_items = ((snapshot.get("artifacts") or {}).get("items") or {})
    task_artifact_ids: list[str] = []
    if task_id:
        task = (rstate.get("tasks") or {}).get(task_id)
        if isinstance(task, Mapping):
            for cid in (task.get("claim_ids") or []):
                cid_s = str(cid)
                slot = (kstate.get("claims") or {}).get(cid_s)
                if isinstance(slot, Mapping):
                    revision = int(slot.get("current_revision", 1))
                    if not _claim_retracted(retracted_claims_now, cid_s, revision):
                        included_claims.setdefault(cid_s, revision)
            task_artifact_ids.extend(str(x) for x in (task.get("artifact_ids") or []) if x)
    task_artifact_ids.extend(str(x) for x in (ctx.get("artifact_ids") or []) if x)
    for aid in task_artifact_ids:
        item = artifact_items.get(aid)
        if isinstance(item, Mapping):
            included_artifacts.setdefault(aid, str(item.get("sha256") or item.get("content_hash") or ""))

    retraction_ids = sorted(str(k) for k in (kstate.get("retractions") or {}).keys())
    contradiction_ids = sorted(str(k) for k in (kstate.get("contradictions") or {}).keys())
    manifest = {
        "manifest_version": 2,
        "agent_id": agent_id,
        "agent_generation": int((agent or {}).get("generation", 1)),
        "dispatch_kind": dispatch_kind,
        "control_epoch": int(control.get("epoch", 0)),
        "objective_revision": int(control.get("objective_revision", 0)),
        "active_strategy_id": str(active_strategy_id) if active_strategy_id else None,
        "criteria_revision": int(rstate.get("criteria_revision", 0)),
        "assumptions_hash": _sha256_obj(assumptions)[:16],
        "included_claims": included_claims,
        "included_evidence": sorted(set(included_evidence)),
        "included_artifacts": included_artifacts,
        **({"dependency_results": dependency_pins} if dependency_pins else {}),
        "omitted_ref_ids": omitted_ref_ids[:40],
        "retraction_count": len(retraction_ids),
        "retraction_ids": retraction_ids[:100],
        "contradiction_ids": contradiction_ids[:100],
        "task_id": task_id or None,
        "context_archive_ref": dict(archive.get("archive_ref") or {}) if archive.get("archive_ref") else None,
        "context_catalog_sha256": str(archive.get("catalog_sha256") or "") or None,
        "context_catalog_count": int(archive.get("item_count", 0) or 0),
        "context_blind_isolated": bool(archive.get("blind_isolated", False)),
    }
    manifest["manifest_hash"] = _manifest_hash(manifest)
    return manifest


def _retracted_targets(kstate: Mapping[str, Any]) -> tuple[set[tuple[str, str]], set[str]]:
    """Return pinned retractions including transitive dependents."""
    claims: set[tuple[str, str]] = set()
    evidence: set[str] = set()
    for ret in (kstate.get("retractions") or {}).values():
        if not isinstance(ret, Mapping):
            continue
        targets = [ret.get("target"), *(ret.get("flagged_dependents") or [])]
        for ref in targets:
            if not isinstance(ref, Mapping):
                continue
            if ref.get("type") == "claim" and ref.get("claim_id"):
                claims.add((str(ref["claim_id"]), str(ref.get("revision") or "")))
            elif ref.get("type") == "evidence" and ref.get("id"):
                evidence.add(str(ref["id"]))
    return claims, evidence


def _claim_retracted(targets: set[tuple[str, str]], claim_id: str, revision: Any) -> bool:
    return (claim_id, str(revision)) in targets or (claim_id, "") in targets


def check_context_freshness(
    snapshot: Mapping[str, Any],
    manifest: Mapping[str, Any] | None,
    *,
    dispatch_kind: str = "task",
    context_meta: Mapping[str, Any] | None = None,
    require_manifest: bool = True,
    enforce_control_epoch: bool = True,
) -> dict[str, Any]:
    """Deterministically verify whether a dispatch's context manifest is still valid.

    Enforces Invariant H2 (Zero Stale-Context Mutations).

    ``enforce_control_epoch`` fences the physical send: the control epoch counts mode
    changes (pause/resume/stop), so a send authorized under an older epoch must be
    re-authorized. A reply to work already handed off is judged on its semantic inputs
    (objective, criteria, strategy, assumptions, pinned evidence, authority); a pause
    and resume in between does not change what the work was about, so callers that
    judge replies pass ``False``. A STOP is enforced separately by control mode.
    """
    if not isinstance(manifest, Mapping) or not manifest:
        if not require_manifest:
            return {"fresh": True, "reasons": [], "deltas": []}
        return {"fresh": False, "reasons": ["context_manifest_missing"], "deltas": ["Context manifest is missing; refresh authoritative context before acting"]}

    control = snapshot.get("control") or {}
    rstate = snapshot.get("research") or {}
    kstate = snapshot.get("knowledge") or {}
    grants = control.get("grants") or {}
    agents = (snapshot.get("sessions") or {}).get("agents") or {}

    reasons: list[str] = []
    deltas: list[str] = []

    if manifest.get("manifest_version") != 2:
        reasons.append("context_manifest_version_unsupported")
    elif manifest.get("manifest_hash") != _manifest_hash(manifest):
        reasons.append("context_manifest_hash_mismatch")

    cur_epoch = int(control.get("epoch", 0))
    man_epoch = manifest.get("control_epoch")
    if not isinstance(man_epoch, int) or isinstance(man_epoch, bool):
        reasons.append("control_epoch_missing")
    elif enforce_control_epoch and cur_epoch != man_epoch:
        reasons.append(f"control_epoch_changed:{man_epoch}->{cur_epoch}")
        deltas.append(f"Control epoch changed from {man_epoch} to {cur_epoch}; refresh authorization and context")

    # 1. Objective revision change invalidates all active work from prior objective revisions.
    cur_obj_rev = int(control.get("objective_revision", 0))
    man_obj_rev = manifest.get("objective_revision")
    if not isinstance(man_obj_rev, int) or isinstance(man_obj_rev, bool):
        reasons.append("objective_revision_missing")
    elif cur_obj_rev != man_obj_rev:
        reasons.append(f"objective_revision_changed:{man_obj_rev}->{cur_obj_rev}")
        deltas.append(f"Objective changed from rev {man_obj_rev} to rev {cur_obj_rev}: {str(control.get('objective') or '')[:200]}")

    # 2. Active strategy change invalidates tasks/reviews/syntheses tied to a superseded strategy.
    cur_strat = rstate.get("active_strategy_id")
    man_strat = manifest.get("active_strategy_id")
    if int(rstate.get("criteria_revision", 0)) != int(manifest.get("criteria_revision", -1)):
        reasons.append(f"criteria_revision_changed:{manifest.get('criteria_revision')}->{rstate.get('criteria_revision', 0)}")
        deltas.append("Acceptance criteria changed; refresh the assigned context")
    active_strat = (rstate.get("strategies") or {}).get(cur_strat) if cur_strat else None
    current_assumptions = list((active_strat or {}).get("assumptions") or []) if isinstance(active_strat, Mapping) else []
    if manifest.get("assumptions_hash") != _sha256_obj(current_assumptions)[:16]:
        reasons.append("assumptions_changed")
        deltas.append("Active strategy assumptions changed; refresh the assigned context")
    if (
        dispatch_kind in {"task", "review", "synthesis", "help"}
        and man_strat
        and cur_strat
        and str(cur_strat) != str(man_strat)
    ):
        # Allow independent review of an already-completed result unless the task itself was retired.
        task_id = str((context_meta or {}).get("task_id") or manifest.get("task_id") or "")
        task = (rstate.get("tasks") or {}).get(task_id) if task_id else None
        if dispatch_kind == "task" or (isinstance(task, Mapping) and task.get("status") == "retired"):
            reasons.append(f"active_strategy_changed:{man_strat}->{cur_strat}")
            deltas.append(f"Active strategy switched from {man_strat} to {cur_strat}")

    # 3. Retired task invalidates in-flight task execution.
    task_id = str((context_meta or {}).get("task_id") or manifest.get("task_id") or "")
    if dispatch_kind == "task" and task_id:
        task = (rstate.get("tasks") or {}).get(task_id)
        if isinstance(task, Mapping) and task.get("status") == "retired":
            reasons.append(f"task_retired:{task_id}")
            deltas.append(f"Task {task_id} was retired")

    if dependency_pins := manifest.get("dependency_results"):
        task = (rstate.get("tasks") or {}).get(task_id) or {}
        declared = set(task.get("dependencies") or [])
        for dependency, expected in dependency_pins.items():
            current = {r["result_id"]: _sha256_obj(r) for r in completed_dependency_results(rstate, dependency)}
            if dependency not in declared or any(current.get(rid) != digest for rid, digest in expected.items()):
                reasons.append(f"dependency_result_changed:{dependency}")
                deltas.append(f"Prerequisite {dependency} changed; refresh its accepted results before proceeding")

    # 4. Pinned claim superseded or retracted.
    retracted_claims, retracted_evidence = _retracted_targets(kstate)
    claims_map = kstate.get("claims") or {}
    for cid, pinned_rev in (manifest.get("included_claims") or {}).items():
        if _claim_retracted(retracted_claims, cid, pinned_rev):
            reasons.append(f"claim_retracted:{cid}")
            deltas.append(f"Claim {cid} was retracted; do not rely on it")
        else:
            slot = claims_map.get(cid)
            if isinstance(slot, Mapping):
                cur_rev = int(slot.get("current_revision", 1))
                if cur_rev > int(pinned_rev):
                    reasons.append(f"claim_superseded:{cid}@r{pinned_rev}->r{cur_rev}")
                    latest = (slot.get("revisions") or {}).get(str(cur_rev)) or {}
                    deltas.append(f"Claim {cid} updated to r{cur_rev} ({latest.get('status', 'updated')}): {str(latest.get('text', ''))[:160]}")

    for eid in (manifest.get("included_evidence") or []):
        if eid in retracted_evidence:
            reasons.append(f"evidence_retracted:{eid}")
            deltas.append(f"Evidence {eid} was retracted")

    artifact_items = ((snapshot.get("artifacts") or {}).get("items") or {})
    for aid, pinned_hash in (manifest.get("included_artifacts") or {}).items():
        item = artifact_items.get(aid)
        if not isinstance(item, Mapping):
            reasons.append(f"artifact_missing:{aid}")
            deltas.append(f"Pinned artifact {aid} is no longer available")
        elif pinned_hash and str(item.get("sha256") or item.get("content_hash") or "") != pinned_hash:
            reasons.append(f"artifact_changed:{aid}")
            deltas.append(f"Pinned artifact {aid} changed since briefing")

    # 5. Revoked authority or rotated agent generation.
    agent_id = str(manifest.get("agent_id") or "")
    if agent_id:
        if grants and agent_id not in grants:
            reasons.append(f"authority_revoked:{agent_id}")
            deltas.append(f"Grant for {agent_id} was revoked")
        agent = agents.get(agent_id) if isinstance(agents, Mapping) else None
        if isinstance(agent, Mapping) and int(agent.get("generation", 1)) != int(manifest.get("agent_generation", 1)):
            reasons.append(f"generation_rotated:{manifest.get('agent_generation')}->{agent.get('generation')}")

    return {"fresh": not reasons, "reasons": reasons, "deltas": deltas}


def affected_agents_for_change(
    snapshot: Mapping[str, Any],
    *,
    changed_claim_ids: Sequence[str] | None = None,
    strategy_changed: bool = False,
    objective_changed: bool = False,
) -> list[dict[str, Any]]:
    """Identify only the agents and open dispatches affected by a state change (selective propagation)."""
    changed_claims = {str(c) for c in (changed_claim_ids or []) if c}
    dispatches = ((snapshot.get("dispatch") or {}).get("dispatches") or {})
    affected: list[dict[str, Any]] = []
    for did, rec in sorted(dispatches.items()):
        if not isinstance(rec, Mapping) or rec.get("status") != "open":
            continue
        manifest = rec.get("context_manifest") or {}
        if not isinstance(manifest, Mapping):
            continue
        hit_reasons: list[str] = []
        if objective_changed:
            hit_reasons.append("objective_changed")
        if strategy_changed and rec.get("dispatch_kind") in {"task", "synthesis"}:
            hit_reasons.append("strategy_changed")
        overlap = changed_claims & set((manifest.get("included_claims") or {}).keys())
        if overlap:
            hit_reasons.append("claims:" + ",".join(sorted(overlap)))
        if hit_reasons:
            affected.append({
                "agent_id": str(rec.get("agent_id")),
                "dispatch_id": str(did),
                "dispatch_kind": str(rec.get("dispatch_kind")),
                "task_id": (rec.get("context") or {}).get("task_id"),
                "reasons": hit_reasons,
            })
    return affected


def _retraction_reasons(kstate: Mapping[str, Any]) -> tuple[dict[tuple[str, str], tuple[str, str]], dict[str, tuple[str, str]]]:
    """Map pinned claims and evidence IDs to the relevant retraction and its reason."""
    claims: dict[tuple[str, str], tuple[str, str]] = {}
    evidence: dict[str, tuple[str, str]] = {}
    for ret_id, ret in sorted((kstate.get("retractions") or {}).items()):
        if not isinstance(ret, Mapping):
            continue
        reason = str(ret.get("reason") or "retracted")
        targets = [ret.get("target"), *(ret.get("flagged_dependents") or [])]
        for ref in targets:
            if not isinstance(ref, Mapping):
                continue
            if ref.get("type") == "claim" and ref.get("claim_id"):
                claims.setdefault((str(ref["claim_id"]), str(ref.get("revision") or "")), (str(ret_id), reason))
            elif ref.get("type") == "evidence" and ref.get("id"):
                evidence.setdefault(str(ref["id"]), (str(ret_id), reason))
    return claims, evidence


def _peer_branch_ids(rstate: Mapping[str, Any], task_id: str | None) -> set[str]:
    if not task_id:
        return set()
    tasks = rstate.get("tasks") or {}
    own = tasks.get(task_id)
    if not isinstance(own, Mapping) or not own.get("branch_id") or not own.get("opportunity_id"):
        return set()
    own_opp = own.get("opportunity_id")
    own_branch = str(own.get("branch_id"))
    return {
        str(t.get("branch_id")) for t in tasks.values()
        if isinstance(t, Mapping) and t.get("opportunity_id") == own_opp
        and t.get("branch_id") and str(t.get("branch_id")) != own_branch
    }


def build_context_deltas(
    snapshot: Mapping[str, Any],
    *,
    agent_id: str,
    task_id: str | None = None,
    blind_peer_isolation: bool = False,
    max_other: int = 8,
    project: str | None = None,
) -> dict[str, Any]:
    """Compute Common Ground deltas strictly from an agent's last INCORPORATED baseline.

    Falls back to the agent's latest accepted/dispatched manifest only when the agent has
    never completed an incorporated turn yet. Critical changes (objective, criteria,
    strategy/assumptions, retractions, contradictions on relied claims) are returned WHOLE
    and repeated until marked ``comprehended``. Other changes are capped at ``max_other``
    with a ``+K more changes (GET ...)`` pointer.
    """
    dstate = snapshot.get("dispatch") or {}
    cg_all = dstate.get("common_ground") or {}
    cg = cg_all.get(agent_id) if isinstance(cg_all, Mapping) else {}
    cg = cg if isinstance(cg, Mapping) else {}
    inc = cg.get("incorporated") if isinstance(cg.get("incorporated"), Mapping) else None

    baseline: Mapping[str, Any] | None = None
    baseline_source = "none"
    baseline_did: str | None = None
    if inc is not None and isinstance(inc.get("manifest"), Mapping):
        baseline = inc["manifest"]
        baseline_source = "incorporated"
        baseline_did = str(inc.get("dispatch_id") or "") or None
    else:
        dispatches = dstate.get("dispatches") or {}
        prior = [
            r for r in dispatches.values()
            if isinstance(r, Mapping) and r.get("agent_id") == agent_id
            and isinstance(r.get("context_manifest"), Mapping)
        ]
        if prior:
            latest = max(prior, key=lambda r: (str(r.get("sent_at", "")), str(r.get("dispatch_id", ""))))
            baseline = latest["context_manifest"]
            baseline_source = "accepted_fallback"
            baseline_did = str(latest.get("dispatch_id") or "") or None

    if baseline is None:
        return {
            "baseline_source": "none", "baseline_dispatch_id": None,
            "critical": [], "other": [], "other_omitted": 0, "other_omitted_refs": [],
            "rules": [], "chars": 0,
        }

    control = snapshot.get("control") or {}
    rstate = snapshot.get("research") or {}
    kstate = snapshot.get("knowledge") or {}
    hidden: set[tuple[str, str]] = set()
    if blind_peer_isolation:
        from .briefing import hidden_peer_refs

        hidden = hidden_peer_refs(snapshot, task_id=task_id, agent_id=agent_id, project=project)
        buckets = (("claims", "claim"), ("evidence", "evidence"), ("contradictions", "contradiction"),
                   ("retractions", "retraction"))
        kstate = {**kstate, **{
            bucket: {key: rec for key, rec in (kstate.get(bucket) or {}).items() if (kind, str(key)) not in hidden}
            for bucket, kind in buckets
        }}
    raw_comprehended = cg.get("comprehended") if isinstance(cg.get("comprehended"), Mapping) else {}
    comprehended = {str(k): v for k, v in raw_comprehended.items()
                    if isinstance(v, Mapping) and _strong_comprehension_basis(v.get("basis"))}
    pending_crit = cg.get("pending_critical") if isinstance(cg.get("pending_critical"), Mapping) else {}

    critical: list[dict[str, Any]] = []
    seen_crit: set[str] = set()

    def _add_critical(key: str, kind: str, text: str, ref: str | None = None) -> None:
        if key in seen_crit or key in comprehended:
            return
        seen_crit.add(key)
        critical.append({"key": key, "kind": kind, "text": text, "ref": ref})

    # 1. Objective revision (FULL text, never truncated).
    cur_obj_rev = int(control.get("objective_revision", 0) or 0)
    base_obj_rev = int(baseline.get("objective_revision", 0) or 0)
    obj_key = f"objective:rev{cur_obj_rev}"
    if cur_obj_rev > 0 and (cur_obj_rev != base_obj_rev or obj_key in pending_crit):
        full_obj = str(control.get("objective") or "")
        _add_critical(
            obj_key, "objective",
            f"CRITICAL [{obj_key}]: Objective changed from rev {base_obj_rev} to rev {cur_obj_rev}: {full_obj}",
            ref=obj_key,
        )

    # 2. Acceptance criteria revision (FULL check listing, never truncated).
    cur_crit_rev = int(rstate.get("criteria_revision", 0) or 0)
    base_crit_rev = int(baseline.get("criteria_revision", 0) or 0)
    crit_key = f"criteria:rev{cur_crit_rev}"
    if cur_crit_rev > 0 and (cur_crit_rev != base_crit_rev or crit_key in pending_crit):
        checks = rstate.get("progress_checks") or {}
        if isinstance(checks, Mapping) and checks:
            listed = "; ".join(
                f"{cid} ({c.get('weight', '?')}%, {'PASS' if c.get('verified') else 'OPEN'}): {c.get('title', '')}"
                for cid, c in sorted(checks.items()) if isinstance(c, Mapping)
            )
            text = f"CRITICAL [{crit_key}]: Acceptance criteria changed (rev {base_crit_rev} -> {cur_crit_rev}): {listed}"
        else:
            text = f"CRITICAL [{crit_key}]: Acceptance criteria changed (rev {base_crit_rev} -> {cur_crit_rev})"
        _add_critical(crit_key, "criteria", text, ref=crit_key)

    # 3. Active strategy & assumptions (FULL text, never truncated).
    cur_strat = rstate.get("active_strategy_id")
    base_strat = baseline.get("active_strategy_id")
    active_strat = (rstate.get("strategies") or {}).get(cur_strat) if cur_strat else None
    cur_assumptions = list((active_strat or {}).get("assumptions") or []) if isinstance(active_strat, Mapping) else []
    cur_ahash = _sha256_obj(cur_assumptions)[:16]
    base_ahash = str(baseline.get("assumptions_hash") or "")
    strat_switched = bool(cur_strat) and (str(cur_strat) != str(base_strat or "") or f"strategy:{cur_strat}" in pending_crit)
    if strat_switched:
        strat_key = f"strategy:{cur_strat}"
        bottleneck = str((active_strat or {}).get("bottleneck") or "") if isinstance(active_strat, Mapping) else ""
        assump_part = (" | assumptions: " + "; ".join(str(a) for a in cur_assumptions)) if cur_assumptions else ""
        _add_critical(
            strat_key, "strategy",
            f"CRITICAL [{strat_key}]: Active strategy switched from {base_strat or 'none'} to {cur_strat}"
            + (f" (bottleneck: {bottleneck})" if bottleneck else "") + assump_part,
            ref=strat_key,
        )
    assump_key = f"assumptions:{cur_ahash}"
    if cur_assumptions and (cur_ahash != base_ahash or assump_key in pending_crit) and not strat_switched:
        _add_critical(
            assump_key, "assumptions",
            f"CRITICAL [{assump_key}]: Active strategy assumptions changed: " + "; ".join(str(a) for a in cur_assumptions),
            ref=assump_key,
        )

    # 4. Retracted claims / evidence that this agent relied on (or pending comprehension).
    retracted_claims, retracted_evidence = _retraction_reasons(kstate)
    retracted_claim_pins = set(retracted_claims)
    base_claims = baseline.get("included_claims") or {}
    base_evidence = set(str(e) for e in (baseline.get("included_evidence") or []))
    target_claims = set(str(c) for c in base_claims.keys()) | {
        k[len("retraction:claim:"):] for k in pending_crit if k.startswith("retraction:claim:")
    }
    for cid in sorted(target_claims):
        revision = base_claims.get(cid)
        retraction = retracted_claims.get((cid, str(revision))) or retracted_claims.get((cid, ""))
        if retraction is None and revision is None:
            retraction = next((ret for (claim_id, _), ret in retracted_claims.items() if claim_id == cid), None)
        if retraction is not None:
            ret_id, reason = retraction
            _add_critical(
                f"retraction:claim:{cid}", "retraction",
                f"CRITICAL [retraction:{ret_id}]: Claim claim:{cid} was retracted ({reason}); do not rely on it",
                ref=f"claim:{cid}",
            )
    target_evidence = base_evidence | {
        k[len("retraction:evidence:"):] for k in pending_crit if k.startswith("retraction:evidence:")
    }
    for eid in sorted(target_evidence):
        if eid in retracted_evidence:
            ret_id, reason = retracted_evidence[eid]
            _add_critical(
                f"retraction:evidence:{eid}", "retraction",
                f"CRITICAL [retraction:{ret_id}]: Evidence evidence:{eid} was retracted ({reason}); do not rely on it",
                ref=f"evidence:{eid}",
            )

    # 5. Contradictions touching claims the agent relied on (or pending comprehension).
    base_cons = set(str(c) for c in (baseline.get("contradiction_ids") or []))
    contradictions = kstate.get("contradictions") or {}
    for con_id, rec in sorted(contradictions.items()):
        if not isinstance(rec, Mapping):
            continue
        claim = rec.get("claim") or {}
        cid = str(claim.get("claim_id") or "") if isinstance(claim, Mapping) else ""
        eid = str((rec.get("evidence") or {}).get("id") or "") if isinstance(rec.get("evidence"), Mapping) else ""
        ckey = f"contradiction:{con_id}"
        pinned = isinstance(claim, Mapping) and claim.get("revision") in {None, base_claims.get(cid)}
        relied_and_new = cid in base_claims and pinned and str(con_id) not in base_cons
        if relied_and_new or ckey in pending_crit:
            expl = str(rec.get("explanation") or "contradiction recorded")
            _add_critical(
                ckey, "contradiction",
                f"CRITICAL [{ckey}]: Contradiction on claim:{cid}" + (f" vs evidence:{eid}" if eid else "") + f": {expl}",
                ref=ckey,
            )

    # 6. Non-critical ("other") changes, respecting blind branch isolation, capped at max_other.
    peer_branches = _peer_branch_ids(rstate, task_id) if (blind_peer_isolation or task_id) else set()
    other: list[dict[str, Any]] = []
    seen_other: set[str] = set()

    def _add_other(key: str, kind: str, text: str, ref: str | None = None) -> None:
        if key in seen_other or key in seen_crit or key in comprehended:
            return
        seen_other.add(key)
        other.append({"key": key, "kind": kind, "text": text, "ref": ref})

    claims_map = kstate.get("claims") or {}
    for cid, pinned_rev in sorted(base_claims.items()):
        slot = claims_map.get(cid)
        if not isinstance(slot, Mapping):
            continue
        cur_rev = int(slot.get("current_revision", 1) or 1)
        if cur_rev > int(pinned_rev) and not _claim_retracted(retracted_claim_pins, cid, cur_rev):
            latest = (slot.get("revisions") or {}).get(str(cur_rev)) or {}
            _add_other(
                f"claim:{cid}@r{cur_rev}", "claim_superseded",
                f"Claim claim:{cid} updated to r{cur_rev} ({latest.get('status', 'updated')}): {str(latest.get('text', ''))[:160]}",
                ref=f"claim:{cid}",
            )

    base_omitted = set(str(x) for x in (baseline.get("omitted_ref_ids") or []))
    for cid, slot in sorted(claims_map.items()):
        cid_str = str(cid)
        if cid_str in base_claims or cid_str in base_omitted or not isinstance(slot, Mapping):
            continue
        cur_rev = int(slot.get("current_revision", 1) or 1)
        if _claim_retracted(retracted_claim_pins, cid_str, cur_rev):
            continue
        latest = (slot.get("revisions") or {}).get(str(cur_rev)) or {}
        if not isinstance(latest, Mapping):
            continue
        if str(latest.get("author") or latest.get("actor") or "") == agent_id:
            continue
        branch = str(latest.get("branch_id") or "")
        if peer_branches and branch and branch in peer_branches:
            continue
        _add_other(
            f"claim:{cid_str}@r{cur_rev}", "claim_new",
            f"New claim claim:{cid_str}@r{cur_rev} ({latest.get('status', 'proposed')}): {str(latest.get('text', ''))[:140]}",
            ref=f"claim:{cid_str}",
        )

    evidence_map = kstate.get("evidence") or {}
    for eid, rec in sorted(evidence_map.items()):
        eid_str = str(eid)
        if eid_str in base_evidence or eid_str in base_omitted or eid_str in retracted_evidence or not isinstance(rec, Mapping):
            continue
        if str(rec.get("actor") or rec.get("author") or "") == agent_id:
            continue
        branch = str(rec.get("branch_id") or "")
        if peer_branches and branch and branch in peer_branches:
            continue
        _add_other(
            f"evidence:{eid_str}", "evidence_new",
            f"New evidence evidence:{eid_str} ({rec.get('result', 'recorded')}): {str(rec.get('statement', ''))[:140]}",
            ref=f"evidence:{eid_str}",
        )

    artifact_items = ((snapshot.get("artifacts") or {}).get("items") or {})
    pinned_artifacts = {} if blind_peer_isolation else baseline.get("included_artifacts") or {}
    for aid, pinned_hash in sorted(pinned_artifacts.items()):
        item = artifact_items.get(aid)
        if not isinstance(item, Mapping):
            _add_other(f"artifact:{aid}", "artifact_missing", f"Pinned artifact artifact:{aid} is no longer available", ref=f"artifact:{aid}")
        elif pinned_hash and str(item.get("sha256") or item.get("content_hash") or "") != pinned_hash:
            _add_other(f"artifact:{aid}", "artifact_changed", f"Pinned artifact artifact:{aid} changed since baseline", ref=f"artifact:{aid}")

    base_task_id = str(baseline.get("task_id") or "")
    if base_task_id and ("task", base_task_id) not in hidden:
        t = (rstate.get("tasks") or {}).get(base_task_id)
        if isinstance(t, Mapping) and t.get("status") == "retired":
            _add_other(f"task_retired:{base_task_id}", "task_retired", f"Task {base_task_id} was retired", ref=f"task:{base_task_id}")

    cap = max(0, int(max_other))
    shown_other = other[:cap]
    omitted_other = other[cap:]
    omitted_refs = [str(o["ref"]) for o in omitted_other if o.get("ref")]
    rules = [c["text"] for c in critical] + [o["text"] for o in shown_other]
    if omitted_other:
        hint = f" (GET {', '.join(omitted_refs[:4])})" if omitted_refs else ""
        rules.append(f"+{len(omitted_other)} more changes{hint}")
    return {
        "baseline_source": baseline_source,
        "baseline_dispatch_id": baseline_did,
        "critical": critical,
        "other": shown_other,
        "other_omitted": len(omitted_other),
        "other_omitted_refs": omitted_refs,
        "rules": rules,
        "chars": sum(len(r) for r in rules),
    }


def build_context_delta_rules(
    snapshot: Mapping[str, Any],
    *,
    agent_id: str,
    task_id: str | None = None,
    blind_peer_isolation: bool = False,
) -> list[str]:
    """Compute Common Ground delta lines since this agent's last incorporated baseline."""
    return list(build_context_deltas(
        snapshot, agent_id=agent_id, task_id=task_id, blind_peer_isolation=blind_peer_isolation,
    )["rules"])


def common_ground_cursor(snapshot: Mapping[str, Any], *, agent_id: str) -> dict[str, Any]:
    """Return durably incorporated knowledge and three-level Common Ground status per agent."""
    ledger = (snapshot.get("control") or {}).get("common_ground") or {}
    incorporated = [
        row for row in ledger.values()
        if isinstance(row, Mapping) and row.get("agent_id") == agent_id and row.get("stage") == "incorporated"
    ]
    critical_pending = [
        row for row in ledger.values()
        if isinstance(row, Mapping) and row.get("agent_id") == agent_id
        and row.get("critical") and row.get("stage") not in {"incorporated", "invalidated"}
    ]
    cg_all = (snapshot.get("dispatch") or {}).get("common_ground") or {}
    cg = cg_all.get(agent_id) if isinstance(cg_all, Mapping) else {}
    cg = cg if isinstance(cg, Mapping) else {}
    inc = cg.get("incorporated") if isinstance(cg.get("incorporated"), Mapping) else None
    return {
        "incorporated_message_ids": sorted(str(row["message_id"]) for row in incorporated),
        "critical_pending": sorted(str(row["message_id"]) for row in critical_pending),
        "accepted": dict(cg["accepted"]) if isinstance(cg.get("accepted"), Mapping) else None,
        "incorporated": {k: v for k, v in inc.items() if k != "manifest"} if inc is not None else None,
        "comprehended": {str(k): dict(v) for k, v in (cg.get("comprehended") or {}).items()
                         if isinstance(v, Mapping) and _strong_comprehension_basis(v.get("basis"))},
        "pending_critical": sorted(str(k) for k in (cg.get("pending_critical") or {}).keys()),
    }


def _strong_comprehension_basis(basis: Any) -> bool:
    value = str(basis or "")
    return value == "semantic_commitment" or (value.startswith("reviewer_confirmed:") and bool(value.split(":", 1)[1].strip()))


def incident_reflex(snapshot: Mapping[str, Any], anomaly: Mapping[str, Any], *, recovery_budget: int = 3) -> dict[str, Any]:
    """Normalize a detected coordination failure into a stable, bounded recovery incident."""
    kind = str(anomaly.get("issue_kind") or "unknown")
    subject_id = str(anomaly.get("task_id") or anomaly.get("dispatch_id") or anomaly.get("assignment_id") or anomaly.get("agent_id") or "project")
    subject_type = next((name for name, key in (("task", "task_id"), ("dispatch", "dispatch_id"), ("assignment", "assignment_id"), ("agent", "agent_id")) if anomaly.get(key)), "project")
    project = str(snapshot.get("project") or "")
    # One incident per (kind, subject): detail that changes while the condition persists
    # (e.g. which fields drifted) must not mint a fresh incident with a fresh recovery budget.
    identity = {"project": project, "kind": kind, "subject_type": subject_type, "subject_id": subject_id}
    incident_id = "inc-" + _sha256_obj(identity)[:24]
    refs = []
    if anomaly.get("dispatch_id"):
        refs.append({"domain": "dispatch", "id": str(anomaly["dispatch_id"])})
    if anomaly.get("task_id"):
        refs.append({"domain": "task", "id": str(anomaly["task_id"])})
    existing = ((snapshot.get("control") or {}).get("incidents") or {}).get(incident_id) or {}
    raw_severity = str(anomaly.get("severity") or "medium")
    severity = {"hard": "high", "soft": "medium"}.get(raw_severity, raw_severity)
    if severity not in {"low", "medium", "high", "critical"}:
        severity = "medium"
    return {
        "id": incident_id, "issue_kind": kind,
        "severity": severity,
        "subject_type": subject_type, "subject_id": subject_id,
        "summary": str(anomaly.get("reason") or kind.replace("_", " "))[:1000],
        "evidence_refs": refs, "status": str(existing.get("status") or "open"),
        "owner": str(existing.get("owner") or anomaly.get("agent_id") or ""),
        "recovery_budget": max(1, min(20, int(existing.get("recovery_budget", recovery_budget)))),
        "attempts": int(existing.get("attempts", 0)),
        "created_at": str(existing.get("created_at") or anomaly.get("at") or ""),
        "recovery_actions": ["refresh_context", "probe_missing_information", "replan_dependency", "escalate"],
        # What the detector measured when it fired (e.g. the watchdog's elapsed time vs its window).
        **({"measurements": {k: anomaly[k] for k in ("elapsed_s", "window_s") if k in anomaly}}
           if any(k in anomaly for k in ("elapsed_s", "window_s")) else {}),
    }


# ===========================================================================
# Phase 2: Risk-Tiered Semantic Acknowledgment & Commitment Verification
# ===========================================================================

def classify_risk_tier(dispatch_kind: str, context_meta: Mapping[str, Any] | None = None,
                       payload: Mapping[str, Any] | None = None) -> str:
    """Classify an action as tier2_high (irreversible/high-blast-radius) or tier1_standard."""
    ctx = context_meta or {}
    pay = payload or {}
    if dispatch_kind == "strategy":
        return "tier2_high"
    if dispatch_kind == "review" and (ctx.get("final_check_id") or ctx.get("strategy_ids") is not None):
        return "tier2_high"
    if isinstance(pay.get("experiment_job"), Mapping):
        return "tier2_high"
    if ctx.get("team_size") and int(ctx.get("team_size") or 1) >= 2:
        return "tier2_high"
    return "tier1_standard"


def validate_evidence_entries(
    snapshot: Mapping[str, Any],
    evidence: Any,
    *,
    require_nonempty: bool = False,
) -> tuple[bool, list[str]]:
    """Verify evidence entries are non-filler namespaced references.

    A reference into QUAD's own state (artifact, result, claim, evidence) must resolve: citing
    an internal object that does not exist is a fabrication. Any other namespace (``run:``,
    ``bench:``, ``https:``, ``file:`` ...) is an external citation: syntactically accepted, but
    only *claimed* evidence. It never counts as verified (see ``split_verified_evidence``);
    completion audits and independent review decide whether it holds.
    """
    if not isinstance(evidence, list):
        return False, ["evidence must be a list"]
    if require_nonempty and not evidence:
        return False, ["completed result requires at least one grounded evidence reference"]

    from .knowledge import QUARANTINED_CLAIM_PREFIXES

    issues: list[str] = []
    artifacts_items = ((snapshot.get("artifacts") or {}).get("items") or {})
    kstate = snapshot.get("knowledge") or {}
    rstate = snapshot.get("research") or {}
    retracted_claims, retracted_evidence = _retracted_targets(kstate)

    def resolves(domain: str, ref_id: str, revision: Any = None) -> bool:
        if domain in {"artifact", "artifacts"}:
            return ref_id in artifacts_items or f"sha256:{ref_id}" in artifacts_items
        if domain in {"research", "result"}:
            return ref_id in (rstate.get("results") or {})
        if domain in {"knowledge", "claim"}:
            claim_id, separator, suffix = ref_id.partition("@r")
            slot = (kstate.get("claims") or {}).get(claim_id)
            if not isinstance(slot, Mapping) or claim_id.startswith(QUARANTINED_CLAIM_PREFIXES):
                return False
            if separator:
                if revision is not None or not suffix.isdecimal():
                    return False
                revision = int(suffix)
            current = slot.get("current_revision")
            return (not _claim_retracted(retracted_claims, claim_id, current)
                    and (revision is None or (type(revision) is int and revision == current)))
        if domain == "evidence":
            return ref_id in (kstate.get("evidence") or {}) and ref_id not in retracted_evidence
        return False

    for idx, entry in enumerate(evidence):
        if isinstance(entry, str):
            cleaned = entry.strip()
            if not cleaned:
                issues.append(f"evidence[{idx}] is empty")
                continue
            if cleaned.lower() in _FILLER_EVIDENCE:
                issues.append(f"evidence[{idx}]={cleaned!r} is an ungrounded filler word, not a reference")
                continue
            if ":" not in cleaned:
                issues.append(f"evidence[{idx}] must use a resolvable namespaced reference")
                continue
            domain, ref_id = cleaned.split(":", 1)
            domain_key = domain.strip().lower()
            if not ref_id.strip() or not _EVIDENCE_DOMAIN_RE.fullmatch(domain_key):
                issues.append(f"evidence[{idx}] must use a resolvable namespaced reference")
                continue
            if domain_key in _INTERNAL_EVIDENCE_DOMAINS and not resolves(domain_key, ref_id.strip()):
                issues.append(f"evidence[{idx}] reference {cleaned!r} does not resolve in project state")
                continue
        elif isinstance(entry, Mapping):
            domain = str(entry.get("domain") or entry.get("type") or "")
            ref_id = str(entry.get("id") or entry.get("claim_id") or entry.get("sha256") or "").strip()
            if not ref_id:
                issues.append(f"evidence[{idx}] object missing id/sha256")
                continue
            if domain.lower() in _INTERNAL_EVIDENCE_DOMAINS and not resolves(domain.lower(), ref_id, entry.get("revision")):
                issues.append(f"evidence[{idx}] {domain} reference {ref_id!r} does not resolve in project state")
        else:
            issues.append(f"evidence[{idx}] must be a string or reference object")
    return not issues, issues


def split_verified_evidence(snapshot: Mapping[str, Any], evidence: Any) -> dict[str, list[Any]]:
    """Partition evidence into internally resolved (verified to exist) and external claims."""
    verified: list[Any] = []
    claimed: list[Any] = []
    for entry in evidence if isinstance(evidence, list) else []:
        ok, _ = validate_evidence_entries(snapshot, [entry])
        domain = ""
        if isinstance(entry, str) and ":" in entry:
            domain = entry.split(":", 1)[0].strip().lower()
        elif isinstance(entry, Mapping):
            domain = str(entry.get("domain") or entry.get("type") or "").lower()
        (verified if ok and domain in _INTERNAL_EVIDENCE_DOMAINS else claimed).append(entry)
    return {"verified": verified, "claimed": claimed}


def verify_semantic_commitment(
    dispatch_kind: str,
    payload: Mapping[str, Any],
    ctx: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic semantic-alignment and commitment checks (0 extra model turns).

    Binding a reply to its objective revision, task and strategy is the infrastructure's job:
    the durable dispatch record and the verified wire correlation already carry those values,
    so agents are never asked to echo identifiers back (an echo costs tokens and proves
    nothing). What an agent *does* volunteer must agree with its assignment; a contradiction
    is rejected. High-risk actions (``tier2_high``) additionally require a short comprehension
    ACK: the scope in the agent's own words, how the outcome will be verified, and how it
    could fail. That is content a reviewer can check, not protocol bookkeeping.
    """
    issues: list[str] = []

    risk = classify_risk_tier(dispatch_kind, ctx, payload)
    consequential = dispatch_kind in {"task", "review", "strategy", "experiment"} or isinstance(payload.get("experiment_job"), Mapping)
    # The ACK is asked where acting on the reply is itself the high-risk step: accepting a
    # strategy or a final result, launching an experiment, committing a team. A strategy
    # *proposal* is not acted on until an independent review accepts it (that review carries
    # the ACK), and a revise/challenge verdict changes nothing irreversible.
    if dispatch_kind == "strategy":
        consequential = False
    if dispatch_kind == "review" and payload.get("decision") != "accept":
        consequential = False
    ack_required = consequential and risk == "tier2_high"
    ack = payload.get("semantic_ack")
    expected_task = ctx.get("task_id") or (manifest or {}).get("task_id")
    if ack is not None and not isinstance(ack, Mapping):
        issues.append("semantic_ack must be an object")
    elif ack_required and not isinstance(ack, Mapping):
        issues.append("semantic_ack (scope, verification_plan, failure_mode, risk_acknowledged) is required for this high-risk response")
    if isinstance(ack, Mapping):
        if manifest and ack.get("objective_revision") is not None and ack.get("objective_revision") != manifest.get("objective_revision"):
            issues.append("semantic_ack.objective_revision contradicts the assigned context")
        if expected_task and ack.get("task_id") is not None and str(ack.get("task_id")) != str(expected_task):
            issues.append("semantic_ack.task_id contradicts the assigned task")
        if ack.get("constraints_acknowledged") is False:
            issues.append("semantic_ack declines the assignment constraints")
        if ack_required:
            scope = str(ack.get("scope") or "").strip()
            if len(scope) < 12 or scope.lower() in _FILLER_EVIDENCE:
                issues.append("semantic_ack.scope must briefly restate the assigned objective")
            if ack.get("risk_acknowledged") is not True:
                issues.append("high-risk semantic_ack must acknowledge risk")
            if len(str(ack.get("verification_plan") or "").strip()) < 8:
                issues.append("high-risk semantic_ack requires a verification_plan")
            if len(str(ack.get("failure_mode") or "").strip()) < 8:
                issues.append("high-risk semantic_ack requires a failure_mode")

    # A volunteered commitment must not contradict the immutable assignment metadata.
    commitment = payload.get("commitment")
    if commitment is not None:
        if not isinstance(commitment, Mapping):
            issues.append("commitment must be an object")
        else:
            if manifest and commitment.get("objective_revision") is not None:
                try:
                    if int(commitment["objective_revision"]) != int(manifest.get("objective_revision", 0)):
                        issues.append(
                            f"commitment objective_revision {commitment['objective_revision']} != expected {manifest.get('objective_revision')}"
                        )
                except (TypeError, ValueError):
                    issues.append("commitment.objective_revision must be an integer")
            if manifest and commitment.get("strategy_id") and manifest.get("active_strategy_id"):
                if str(commitment["strategy_id"]) != str(manifest["active_strategy_id"]):
                    issues.append(
                        f"commitment strategy_id {commitment['strategy_id']!r} != active {manifest['active_strategy_id']!r}"
                    )
            if expected_task and commitment.get("task_id") and str(commitment["task_id"]) != str(expected_task):
                issues.append(f"commitment task_id {commitment['task_id']!r} != assigned {expected_task!r}")

    # Deterministic per-kind semantic checks.
    if dispatch_kind == "context":
        digest = payload.get("digest")
        max_digest = ctx.get("digest_chars")
        if isinstance(digest, str) and isinstance(max_digest, int) and max_digest > 0 and len(digest) > max_digest * 2:
            issues.append(f"context digest ({len(digest)} chars) exceeds stage budget ({max_digest} chars)")

    if dispatch_kind == "synthesis":
        if not str(payload.get("discriminating_prediction") or payload.get("cheapest_test") or "").strip():
            # Keep backward compatibility if a simple test only supplies hypothesis; flag only if explicitly empty string.
            if "discriminating_prediction" in payload and not str(payload.get("discriminating_prediction") or "").strip():
                issues.append("synthesis discriminating_prediction cannot be blank")

    if dispatch_kind == "review" and ctx.get("result_id"):
        if payload.get("decision") in {"revise", "challenge"} and not str(payload.get("critique") or payload.get("summary") or "").strip():
            issues.append("non-accepting review must provide a critique explaining what to fix")

    return not issues, issues


def build_team_subcommitments(
    snapshot: Mapping[str, Any],
    *,
    task: Mapping[str, Any],
    members: Sequence[str],
) -> list[dict[str, Any]]:
    """Assign explicit capability-partitioned sub-commitments to each member of a multi-agent team."""
    agents = (snapshot.get("sessions") or {}).get("agents") or {}
    required = list(task.get("required_capabilities") or [])
    remaining = set(required)
    subcommitments: list[dict[str, Any]] = []
    for idx, member in enumerate(members):
        caps = sorted(set((agents.get(member) or {}).get("capabilities") or []))
        owned = sorted(remaining & set(caps))
        if not owned and required:
            owned = sorted(set(required) & set(caps)) or caps[:3]
        remaining -= set(owned)
        subcommitments.append({
            "agent_id": member,
            "role_index": idx,
            "owned_capabilities": owned,
            "deliverable": f"Deliver verified evidence for capabilities {', '.join(owned) or 'assigned scope'} on task {task.get('id')}",
            "depends_on_members": [m for m in members if m != member],
            "invalidation_triggers": ["objective_revision_changed", "strategy_changed", "teammate_failed"],
        })
    return subcommitments


# ===========================================================================
# Phase 3: Epistemic Map ("Who Knows What") & Hidden-Profile Gap Discovery
# ===========================================================================

def build_epistemic_map(
    snapshot: Mapping[str, Any],
    *,
    exclude_agents: set[str] | None = None,
) -> dict[str, Any]:
    """Build an organizational awareness map of who holds which claims, cards, pitfalls, and variables."""
    excluded = exclude_agents or set()
    kstate = snapshot.get("knowledge") or {}
    dstate = snapshot.get("dispatch") or {}
    estate = snapshot.get("expertise") or {}

    by_agent: dict[str, dict[str, Any]] = {}

    def _slot(aid: str) -> dict[str, Any]:
        return by_agent.setdefault(aid, {
            "claims": [], "cards": [], "variables": set(), "pitfalls": [], "uncertainties": [],
        })

    for cid, slot in (kstate.get("claims") or {}).items():
        if not isinstance(slot, Mapping):
            continue
        cur_rev = slot.get("current_revision", 1)
        rec = (slot.get("revisions") or {}).get(str(cur_rev)) or {}
        actor = str(rec.get("actor") or rec.get("author") or "unknown")
        if actor in excluded:
            continue
        entry = _slot(actor)
        entry["claims"].append({"claim_id": cid, "revision": cur_rev, "status": rec.get("status", "proposed"), "text": rec.get("text", "")})
        if (rec.get("uncertainty") or {}).get("level") in {"high", "unknown"}:
            entry["uncertainties"].append(cid)

    for card_id, card in (dstate.get("cards") or {}).items():
        if not isinstance(card, Mapping):
            continue
        author = str(card.get("author") or "unknown")
        if author in excluded:
            continue
        entry = _slot(author)
        entry["cards"].append(card_id)
        for v in card.get("variables") or []:
            if isinstance(v, Mapping) and v.get("name"):
                entry["variables"] |= _tokens(str(v["name"]))

    shared_pitfalls: list[dict[str, Any]] = []
    for aid, dossier in (estate.get("dossiers") or {}).items():
        if aid in excluded or not isinstance(dossier, Mapping):
            continue
        for lid, lesson in (dossier.get("lessons") or {}).items():
            if not isinstance(lesson, Mapping):
                continue
            if lesson.get("lesson_kind") == "verified_pitfall":
                item = {
                    "lesson_id": lid, "agent_id": aid, "task_family": lesson.get("task_family", "general"),
                    "title": lesson.get("title", ""), "guidance": lesson.get("guidance", ""),
                }
                _slot(aid)["pitfalls"].append(item)
                shared_pitfalls.append(item)

    # Identify uniquely held variables (known to exactly 1 agent) vs shared variables.
    var_holders: dict[str, set[str]] = {}
    for aid, info in by_agent.items():
        for tok in info["variables"]:
            var_holders.setdefault(tok, set()).add(aid)
    unique_vars = {tok: next(iter(holders)) for tok, holders in var_holders.items() if len(holders) == 1}
    shared_vars = {tok: sorted(holders) for tok, holders in var_holders.items() if len(holders) >= 2}

    return {
        "agents": {
            aid: {**info, "variables": sorted(info["variables"])}
            for aid, info in sorted(by_agent.items())
        },
        "unique_variables": unique_vars,
        "shared_variables": shared_vars,
        "shared_pitfalls": shared_pitfalls,
    }


def discover_hidden_profile_clusters(cards: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Find 3+ author hidden-profile clusters where independent clues share variables, conditions, or causal bridges.

    Excludes derived synthesis test cards (cards carrying non-empty ``lineage``) so synthesis
    cannot feed back into itself.
    """
    valid = [
        c for c in cards
        if isinstance(c, Mapping) and c.get("card_id") and c.get("author") and not c.get("lineage")
    ]
    if len(valid) < 3:
        return []

    # Build bipartite graph: card -> substantive variable tokens + explicit component (not generic conditions).
    feats: dict[str, set[str]] = {}
    by_id: dict[str, Mapping[str, Any]] = {}
    for c in valid:
        cid = str(c["card_id"])
        by_id[cid] = c
        toks: set[str] = set()
        for v in c.get("variables") or []:
            if isinstance(v, Mapping) and v.get("name"):
                toks |= _tokens(str(v["name"]))
        ctx = c.get("context") or {}
        if ctx.get("component"):
            toks.add(f"comp:{str(ctx['component']).lower()}")
        feats[cid] = toks

    # Union-find across cards sharing >= 1 structural feature (variable/condition/component).
    parent: dict[str, str] = {cid: cid for cid in by_id}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    inv: dict[str, list[str]] = {}
    for cid, toks in feats.items():
        for t in toks:
            inv.setdefault(t, []).append(cid)
    for cids in inv.values():
        if len(cids) >= 2:
            root = find(cids[0])
            for other in cids[1:]:
                parent[find(other)] = root

    groups: dict[str, list[str]] = {}
    for cid in by_id:
        groups.setdefault(find(cid), []).append(cid)

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        authors = sorted({str(by_id[m].get("author")) for m in members})
        if len(members) >= 3 and len(authors) >= 3:
            # Check for opposing effect directions or high-uncertainty minority clues inside the cluster.
            dirs = {str(by_id[m].get("effect_direction", "")) for m in members}
            has_conflict = ({"positive", "negative"} <= dirs) or ("inverted" in dirs)
            clusters.append({
                "card_ids": sorted(members),
                "authors": authors,
                "arity": len(members),
                "has_opposing_evidence": has_conflict,
            })
    clusters.sort(key=lambda cl: (-cl["arity"], not cl["has_opposing_evidence"], cl["card_ids"]))
    return clusters


def detect_epistemic_gaps(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Pre-decision information gap discovery: find undisclosed, conflicting, or unverified info."""
    rstate = snapshot.get("research") or {}
    kstate = snapshot.get("knowledge") or {}
    dstate = snapshot.get("dispatch") or {}
    gaps: list[dict[str, Any]] = []

    # 1. Live contradictions block acceptance. History stays available in Knowledge.
    for con_id, con in sorted(open_contradictions(kstate).items()):
        gaps.append({
            "gap_kind": "open_contradiction",
            "severity": "high",
            "id": con_id,
            "detail": str(con.get("explanation") or ""),
            "target": con.get("claim"),
        })

    # 2. Uncovered multi-author cards (potential hidden profile clues not yet synthesized).
    covered = set(dstate.get("synthesized_links") or {})
    all_cards = [c for c in (dstate.get("cards") or {}).values() if isinstance(c, Mapping)]
    uncovered = [c for c in all_cards if f"card:{c.get('card_id')}" not in covered and not c.get("lineage")]
    uncovered_authors = sorted({str(c.get("author")) for c in uncovered if c.get("author")})
    if len(uncovered) >= 2 and len(uncovered_authors) >= 2:
        gaps.append({
            "gap_kind": "unsynthesized_distributed_cards",
            "severity": "medium",
            "card_ids": sorted(str(c["card_id"]) for c in uncovered),
            "authors": uncovered_authors,
            "detail": f"{len(uncovered)} independent cards across {len(uncovered_authors)} agents not yet synthesized",
        })

    # 3. Higher-arity (>=3 card) hidden profile clusters with opposing evidence.
    for cl in discover_hidden_profile_clusters(all_cards):
        if cl["has_opposing_evidence"] and any(f"card:{cid}" not in covered for cid in cl["card_ids"]):
            gaps.append({
                "gap_kind": "hidden_profile_conflict_cluster",
                "severity": "high",
                "card_ids": cl["card_ids"],
                "authors": cl["authors"],
                "detail": f"Opposing evidence across {cl['arity']} cards from {', '.join(cl['authors'])}",
            })

    # 4. Active strategy assumptions with zero tasks mentioning their key tokens.
    strat_id = rstate.get("active_strategy_id")
    strat = (rstate.get("strategies") or {}).get(strat_id) if strat_id else None
    tasks = rstate.get("tasks") or {}
    if isinstance(strat, Mapping) and strat.get("assumptions"):
        task_corpus = " ".join(
            f"{t.get('title', '')} {t.get('objective', '')}"
            for t in tasks.values() if isinstance(t, Mapping) and t.get("status") != "retired"
        )
        task_toks = _tokens(task_corpus)
        for idx, assumption in enumerate(strat.get("assumptions") or []):
            atoks = _tokens(str(assumption))
            if atoks and not (atoks & task_toks):
                gaps.append({
                    "gap_kind": "untested_strategy_assumption",
                    "severity": "medium",
                    "assumption_index": idx,
                    "detail": f"Strategy assumption appears untested by any active task: {str(assumption)[:180]}",
                })

    # 5. Minority dissenting reviews (second opinions disagreeing with primary verdict).
    reviews_by_res: dict[str, list[Mapping[str, Any]]] = {}
    for rv in (rstate.get("reviews") or {}).values():
        if isinstance(rv, Mapping) and rv.get("result_id"):
            reviews_by_res.setdefault(str(rv["result_id"]), []).append(rv)
    for res_id, rvs in sorted(reviews_by_res.items()):
        decisions = {str(r.get("decision")) for r in rvs}
        if "accept" in decisions and ({"revise", "challenge"} & decisions):
            gaps.append({
                "gap_kind": "split_reviewer_verdict",
                "severity": "high",
                "result_id": res_id,
                "decisions": sorted(decisions),
                "detail": f"Conflicting independent reviews on {res_id}: {sorted(decisions)}",
            })

    return gaps


# ===========================================================================
# Phase 4: Closed-Loop Collective Immune System Detectors & Circuit Breaker
# ===========================================================================

def detect_prompt_injection(text: str) -> list[str]:
    """Deterministically flag untrusted text attempting prompt/protocol/authority injection."""
    if not isinstance(text, str) or not text:
        return []
    hits = [pat.pattern for pat in _INJECTION_PATTERNS if pat.search(text)]
    return hits


def detect_harmony_anomalies(
    snapshot: Mapping[str, Any],
    *,
    now: datetime | None = None,
    max_reassessments_per_objective: int = 6,
) -> list[dict[str, Any]]:
    """Deterministic coordination-pathology detectors feeding the Collective Immune System."""
    anomalies: list[dict[str, Any]] = []
    rstate = snapshot.get("research") or {}
    dstate = snapshot.get("dispatch") or {}
    kstate = snapshot.get("knowledge") or {}
    control = snapshot.get("control") or {}
    now_dt = now or datetime.now(timezone.utc)

    # 1. Live instruction / context drift on open dispatches (via Common Ground manifest).
    for did, rec in sorted((dstate.get("dispatches") or {}).items()):
        if not isinstance(rec, Mapping) or rec.get("status") != "open":
            continue
        manifest = rec.get("context_manifest")
        if isinstance(manifest, Mapping):
            fresh = check_context_freshness(
                snapshot, manifest, dispatch_kind=str(rec.get("dispatch_kind") or "task"),
                context_meta=rec.get("context"), enforce_control_epoch=False,
            )
            if not fresh["fresh"]:
                anomalies.append({
                    "issue_kind": "instruction_drift",
                    "severity": "hard",
                    "dispatch_id": did,
                    "agent_id": rec.get("agent_id"),
                    "assignment_id": (rec.get("context") or {}).get("assignment_id") or (rec.get("context") or {}).get("task_id") or did,
                    "reasons": fresh["reasons"],
                    "reason": "Stale context detected on active dispatch: " + "; ".join(fresh["reasons"]),
                })

    # 2. Retired-dependency deadlock (open task blocked on a retired task).
    tasks = rstate.get("tasks") or {}
    for tid, task in sorted(tasks.items()):
        if not isinstance(task, Mapping) or task.get("status") != "open":
            continue
        for dep_id in task.get("dependencies") or []:
            dep = tasks.get(dep_id)
            if isinstance(dep, Mapping) and dep.get("status") == "retired":
                anomalies.append({
                    "issue_kind": "retired_dependency_deadlock",
                    "severity": "hard",
                    "task_id": tid,
                    "dependency_id": dep_id,
                    "assignment_id": tid,
                    "reason": f"Open task {tid} depends on retired task {dep_id}",
                })

    # 3. Semantic repetition / paraphrased reasoning loop on an assignment.
    by_asgn: dict[str, list[Mapping[str, Any]]] = {}
    for res in (rstate.get("results") or {}).values():
        if isinstance(res, Mapping) and res.get("assignment_id"):
            by_asgn.setdefault(str(res["assignment_id"]), []).append(res)
    for aid, items in sorted(by_asgn.items()):
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda r: str(r.get("submitted_at") or r.get("result_id") or ""))
        prev_res, cur_res = ordered[-2], ordered[-1]
        prev_toks = _tokens(str(prev_res.get("summary") or ""))
        cur_toks = _tokens(str(cur_res.get("summary") or ""))
        prev_ev = sorted(str(e) for e in (prev_res.get("evidence") or []))
        cur_ev = sorted(str(e) for e in (cur_res.get("evidence") or []))
        # Only flag semantic repetition when summaries are substantive (>=4 tokens), near-identical, AND no new evidence was added.
        if len(prev_toks) >= 4 and len(cur_toks) >= 4 and cur_ev == prev_ev:
            jaccard = len(prev_toks & cur_toks) / max(1, len(prev_toks | cur_toks))
            if jaccard >= 0.85 and cur_res.get("status") in {"partial", "blocked"}:
                anomalies.append({
                    "issue_kind": "repeated_work",
                    "severity": "soft",
                    "assignment_id": aid,
                    "agent_id": cur_res.get("author_id"),
                    "similarity": round(jaccard, 3),
                    "reason": f"Consecutive partial/blocked reports on {aid} are semantically near-identical with no new evidence (Jaccard={jaccard:.2f})",
                })

    # 4. Strategy reassessment loop (even when basis hashes mutate).
    obj_rev = int(control.get("objective_revision", 0))
    if obj_rev > 0:
        strat_rounds = {
            int(st["strategy_round"])
            for st in (rstate.get("strategies") or {}).values()
            if isinstance(st, Mapping) and st.get("objective_revision", obj_rev) == obj_rev and st.get("strategy_round") is not None
        }
        if len(strat_rounds) > max_reassessments_per_objective:
            anomalies.append({
                "issue_kind": "strategy_reassessment_loop",
                "severity": "hard",
                "assignment_id": f"strategy-rev-{obj_rev}",
                "rounds": len(strat_rounds),
                "reason": f"{len(strat_rounds)} strategy rounds under objective rev {obj_rev} exceeds safety cap ({max_reassessments_per_objective})",
            })

    # 5. Contradictory active plans (active assignments tied to claims with open contradictions).
    contradicted_claims = {
        (str(ref["claim_id"]), ref.get("revision"))
        for conflict in open_contradictions(kstate).values()
        for ref in (conflict.get("claim"), conflict.get("rival_claim"))
        if isinstance(ref, Mapping) and ref.get("claim_id")
    }
    if contradicted_claims:
        for did, rec in sorted((dstate.get("dispatches") or {}).items()):
            if not isinstance(rec, Mapping) or rec.get("status") != "open":
                continue
            man_claims = (rec.get("context_manifest") or {}).get("included_claims") or {}
            hit = {cid for cid, revision in contradicted_claims if cid in man_claims
                   and revision in {None, man_claims[cid]}}
            if hit:
                anomalies.append({
                    "issue_kind": "contradictory_active_plans",
                    "severity": "soft",
                    "dispatch_id": did,
                    "agent_id": rec.get("agent_id"),
                    "assignment_id": (rec.get("context") or {}).get("assignment_id") or did,
                    "claims": sorted(hit),
                    "reason": f"Active dispatch {did} relies on contradicted claim(s): {', '.join(sorted(hit))}",
                })

    # 6. Silent channel stall (open dispatch significantly past deadline without closure).
    for did, rec in sorted((dstate.get("dispatches") or {}).items()):
        if not isinstance(rec, Mapping) or rec.get("status") != "open":
            continue
        sent = _parse_iso(rec.get("sent_at"))
        deadline_s = float(rec.get("deadline_s") or 0)
        if sent is not None and deadline_s > 0 and (now_dt - sent).total_seconds() > deadline_s * 1.5:
            anomalies.append({
                "issue_kind": "stale_progress",
                "severity": "soft",
                "dispatch_id": did,
                "agent_id": rec.get("agent_id"),
                "assignment_id": (rec.get("context") or {}).get("assignment_id") or did,
                "reason": f"Dispatch {did} open for {(now_dt - sent).total_seconds():.0f}s (>1.5x deadline {deadline_s:.0f}s)",
            })

    # 7-9. Progress watchdog: expected vs observed progress (adaptive, see progress_watchdog).
    anomalies.extend(progress_watchdog(snapshot, now=now_dt))
    # 10. Wait-for cycle detection across claimed help requests and blocked assignments (WS-9.5).
    anomalies.extend(detect_circular_wait(snapshot))
    return anomalies


def detect_circular_wait(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Detect wait-for cycles among agents waiting on each other's claimed help requests (WS-9.5)."""
    research = snapshot.get("research") or {}
    helps = research.get("help_requests") or {}
    results = research.get("results") or {}

    # Latest result status per (agent_id, task_id)
    latest_by_agent_task: dict[tuple[str, str], str] = {}
    for r in sorted((results.values() if isinstance(results, Mapping) else []), key=lambda x: str(x.get("created_at") or x.get("id") or "")):
        if isinstance(r, Mapping) and r.get("author_id") and r.get("task_id"):
            latest_by_agent_task[(str(r["author_id"]), str(r["task_id"]))] = str(r.get("status") or "")

    # Edge A -> B means agent A is blocked waiting for agent B (claimant of A's open/claimed help request).
    edges: dict[str, set[str]] = {}
    for h in (helps.values() if isinstance(helps, Mapping) else []):
        if not isinstance(h, Mapping) or h.get("status") != "claimed":
            continue
        req = str(h.get("requester_id") or "")
        clm = str(h.get("claimant_id") or "")
        tid = str(h.get("task_id") or "")
        if not req or not clm or req == clm:
            continue
        is_blocked = (not tid) or (latest_by_agent_task.get((req, tid)) in {"blocked", "partial", None})
        if is_blocked:
            edges.setdefault(req, set()).add(clm)

    # DFS cycle detection
    visited: set[str] = set()
    in_stack: list[str] = []
    in_stack_set: set[str] = set()
    cycles_seen: set[frozenset[str]] = set()
    found: list[dict[str, Any]] = []

    def dfs(node: str) -> None:
        visited.add(node)
        in_stack.append(node)
        in_stack_set.add(node)
        for nxt in sorted(edges.get(node, ())):
            if nxt in in_stack_set:
                idx = in_stack.index(nxt)
                cyc = in_stack[idx:]
                key = frozenset(cyc)
                if key not in cycles_seen:
                    cycles_seen.add(key)
                    found.append({
                        "issue_kind": "circular_wait",
                        "severity": "hard",
                        "members": list(cyc),
                        "assignment_id": "cycle:" + "-".join(sorted(cyc)),
                        "reason": f"Circular wait-for cycle detected among agents: {' -> '.join(cyc + [nxt])}",
                    })
            elif nxt not in visited:
                dfs(nxt)
        in_stack.pop()
        in_stack_set.discard(node)

    for start in sorted(edges):
        if start not in visited:
            dfs(start)
    return found


def progress_watchdog(snapshot: Mapping[str, Any], *, now: datetime) -> list[dict[str, Any]]:
    """One general mechanism: compare what the organization should have achieved by now with
    what was independently verified, and open an incident where they diverge.

    * stagnation: no verified progress globally (or on a critical branch/task while another
      branch advances) for longer than the learned window (running time only; a met objective
      or a paused project is never a stall);
    * repeated_unsuccessful_work: a task spent its evidence-derived attempt budget;
    * capability_unavailable: an open task needs capabilities that neither an eligible agent
      nor any collective specialist team of ready reachable agents can cover.
    """
    from . import adaptive as _adaptive  # local: adaptive reads harmony-free state only
    from . import sessions as _sessions

    found: list[dict[str, Any]] = []
    control = snapshot.get("control") or {}
    research = snapshot.get("research") or {}
    obj_rev = int(control.get("objective_revision", 0) or 0)
    closure = research.get("project_closure")
    closed = isinstance(closure, Mapping) and closure.get("objective_revision") == obj_rev
    if control.get("mode") != "running" or obj_rev <= 0 or closed:
        return found
    tasks = research.get("tasks") or {}
    open_tasks = {tid: t for tid, t in tasks.items() if isinstance(t, Mapping) and t.get("status") == "open"}
    live_tasks = {tid: t for tid, t in tasks.items() if isinstance(t, Mapping) and t.get("status") in {"open", "active"}}

    global_stalled = False
    events = _adaptive.progress_events(snapshot)
    if events:
        last_at, last_what = events[-1]
        elapsed = _adaptive.running_elapsed(snapshot, last_at, now)
        window = _adaptive.progress_window(snapshot)
        if elapsed > float(window["value"]):
            global_stalled = True
            checks = research.get("progress_checks") or {}
            unverified = sorted(cid for cid, c in checks.items() if isinstance(c, Mapping) and not c.get("verified"))
            ledger = "; ".join(f"{tid}: {_adaptive.task_attempts(snapshot, tid, t)['failures']} failed attempts"
                               for tid, t in sorted(open_tasks.items())[:6])
            found.append({
                "issue_kind": "stagnation", "severity": "hard", "assignment_id": f"objective-rev{obj_rev}",
                "elapsed_s": round(elapsed), "window_s": window["value"],
                "reason": (f"No verified progress for {elapsed:.0f}s of running time; the learned window is "
                           f"{window['value']}s ({window['source']}: {window['basis']}). Last progress: {last_what} at {last_at}. "
                           f"Unverified checks: {', '.join(unverified) or 'none'}. "
                           f"Unassigned tasks: {len(open_tasks)}; in-progress tasks: {len(live_tasks) - len(open_tasks)}"
                           + (f" ({ledger})" if ledger else "") + ".")[:1000],
            })

    # Local paralysis check (same expected-vs-observed mechanism): when another branch resets
    # global progress, an essential open/active task or unverified-check branch can still stall.
    if not global_stalled and live_tasks:
        checks = research.get("progress_checks") or {}
        unverified_checks = {cid for cid, c in checks.items() if isinstance(c, Mapping) and not c.get("verified")}
        reviews = (research.get("reviews") or {}).values()
        accepted_at_by_task: dict[str, str] = {}
        for rv in reviews:
            if isinstance(rv, Mapping) and rv.get("decision") == "accept" and rv.get("recorded_at") and rv.get("task_id"):
                rtid = str(rv["task_id"])
                cur_at = accepted_at_by_task.get(rtid)
                if cur_at is None or str(rv["recorded_at"]) > cur_at:
                    accepted_at_by_task[rtid] = str(rv["recorded_at"])
        for tid, task in sorted(live_tasks.items()):
            deps = [str(d) for d in (task.get("dependencies") or []) if d]
            if any(isinstance(tasks.get(d), Mapping) and tasks[d].get("status") not in {"completed"} for d in deps):
                continue  # waiting on an upstream task (that upstream task is watched instead)
            check_id = str(task.get("check_id") or "")
            if check_id and check_id not in unverified_checks and not task.get("branch_id"):
                continue  # check already verified
            baseline_at = accepted_at_by_task.get(tid) or str(task.get("created_at") or control.get("objective_set_at") or "")
            if not baseline_at:
                continue
            fam = _adaptive.task_family(task)
            local_window = _adaptive.progress_window(snapshot, family=fam)
            local_elapsed = _adaptive.running_elapsed(snapshot, baseline_at, now)
            if local_elapsed > float(local_window["value"]):
                attempts = _adaptive.task_attempts(snapshot, tid, task)
                found.append({
                    "issue_kind": "stagnation", "severity": "hard", "task_id": tid,
                    "elapsed_s": round(local_elapsed), "window_s": local_window["value"],
                    "reason": (f"Local stagnation on task {tid} (family={fam}"
                               + (f", check={check_id}" if check_id else "")
                               + f"): no verified progress for {local_elapsed:.0f}s of running time vs learned window "
                               f"{local_window['value']}s ({local_window['source']}: {local_window['basis']}); "
                               f"{attempts['failures']} failures, {attempts['timeouts']} timeouts.")[:1000],
                })

    for tid, task in sorted(open_tasks.items()):
        attempts = _adaptive.task_attempts(snapshot, tid, task)
        if attempts["exhausted"]:
            found.append({
                "issue_kind": "repeated_unsuccessful_work", "severity": "hard", "task_id": tid,
                "reason": (f"Task {tid} spent its attempt budget without accepted work: {attempts['failures']} failures, "
                           f"{attempts['timeouts']} timeouts, {attempts['rounds']} partial/blocked rounds "
                           f"(cap {attempts['cap']['value']}: {attempts['cap']['basis']})")[:1000],
            })

    # Collective specialization: a specialist team can cover required capabilities together.
    # Busy verified agents are normal utilization, not missing organizational capability;
    # disconnected, unverified, or held agents are unavailable.
    agents = ((snapshot.get("sessions") or {}).get("agents") or {})
    available_caps: list[set[str]] = []
    registered_caps: set[str] = set()
    unavailable_caps: set[str] = set()
    for a in agents.values():
        if not isinstance(a, Mapping):
            continue
        caps = {str(c) for c in (a.get("capabilities") or []) if str(c)}
        registered_caps |= caps
        ok, reason = _sessions.is_eligible(dict(a), now=now, require_endpoint=False, allow_listening=True)
        if ok or reason == "agent_busy":
            available_caps.append(caps)
        else:
            unavailable_caps |= caps
    collective_available = set().union(*available_caps) if available_caps else set()
    for tid, task in sorted(open_tasks.items()):
        required = {str(c) for c in (task.get("required_capabilities") or []) if str(c)}
        if not required:
            continue
        if required <= collective_available:
            continue  # covered by a solo agent or a collective specialist team
        missing_org = sorted(required - registered_caps)
        temp_unavailable = sorted((required & unavailable_caps) - collective_available)
        detail = []
        if missing_org:
            detail.append(f"missing everywhere: {missing_org}")
        if temp_unavailable:
            detail.append(f"temporarily unavailable (disconnected/on-hold/unverified): {temp_unavailable}")
        found.append({
            "issue_kind": "capability_unavailable", "severity": "hard", "task_id": tid,
            "reason": (f"Open task {tid} needs {sorted(required)}; no eligible agent or specialist team covers them "
                       f"({'; '.join(detail) or f'missing: {sorted(required - collective_available)}'}; "
                       f"{len(available_caps)} ready agents)")[:1000],
        })
    return found


class ProviderCircuitBreaker:
    """Deterministic per-pool/per-route circuit breaker (closed -> open -> half_open)."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_seconds: float = 120.0) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self._state: dict[str, dict[str, Any]] = {}
        self.trips = 0
        self.recoveries = 0
        self.half_open_probes = 0

    def advance_half_open(self, now: datetime) -> list[str]:
        """Autonomic reflex: move cooled-down open breakers into half_open ready for one probe."""
        ready: list[str] = []
        for key, slot in sorted(self._state.items()):
            if slot["state"] == "open" and slot.get("opened_at") is not None:
                if (now - slot["opened_at"]).total_seconds() >= self.cooldown_seconds:
                    slot["state"] = "half_open"
                    slot["probe_in_flight"] = False
                    ready.append(key)
        return ready

    def is_open(self, key: str, now: datetime) -> bool:
        """Read-only check: True while ``key`` is open and still inside its cooldown window."""
        slot = self._state.get(key)
        if not slot or slot["state"] != "open":
            return False
        opened_at = slot.get("opened_at")
        return opened_at is None or (now - opened_at).total_seconds() < self.cooldown_seconds

    def open_keys(self, now: datetime) -> set[str]:
        return {k for k in self._state if self.is_open(k, now)}

    def can_attempt(self, key: str, now: datetime) -> tuple[bool, str]:
        """Read-only check whether ``key`` may accept a dispatch right now without consuming a probe."""
        slot = self._state.get(key)
        if not slot or slot["state"] == "closed":
            return True, "closed"
        if slot["state"] == "open":
            opened_at = slot["opened_at"]
            if opened_at is not None and (now - opened_at).total_seconds() >= self.cooldown_seconds:
                return True, "half_open"
            return False, "open"
        if not slot.get("probe_in_flight"):
            return True, "half_open"
        return False, "half_open_busy"

    def release_probe(self, key: str) -> None:
        """Release an acquired half-open probe when a dispatch aborts before transport handoff."""
        slot = self._state.get(key)
        if slot and slot.get("state") == "half_open":
            slot["probe_in_flight"] = False

    def allow(self, key: str, now: datetime) -> tuple[bool, str]:
        slot = self._state.get(key)
        if not slot or slot["state"] == "closed":
            return True, "closed"
        if slot["state"] == "open":
            opened_at = slot["opened_at"]
            if (now - opened_at).total_seconds() >= self.cooldown_seconds:
                slot["state"] = "half_open"
                slot["probe_in_flight"] = True
                self.half_open_probes += 1
                return True, "half_open"
            return False, "open"
        # half_open: allow one canary probe at a time
        if not slot.get("probe_in_flight"):
            slot["probe_in_flight"] = True
            self.half_open_probes += 1
            return True, "half_open"
        return False, "half_open_busy"

    def record_success(self, key: str) -> None:
        prev = self._state.get(key)
        if prev and prev.get("state") in {"half_open", "open"}:
            self.recoveries += 1
        self._state[key] = {"state": "closed", "failures": 0, "opened_at": None, "probe_in_flight": False}

    def record_failure(self, key: str, now: datetime, reason: str = "") -> str:
        slot = self._state.setdefault(key, {"state": "closed", "failures": 0, "opened_at": None, "probe_in_flight": False})
        was_open = slot["state"] == "open"
        slot["failures"] = int(slot["failures"]) + 1
        slot["probe_in_flight"] = False
        slot["last_reason"] = reason[:200]
        if slot["failures"] >= self.failure_threshold or slot["state"] == "half_open":
            slot["state"] = "open"
            slot["opened_at"] = now
            if not was_open:
                self.trips += 1
        return str(slot["state"])

    def metrics(self) -> dict[str, int]:
        return {
            "trips": self.trips,
            "recoveries": self.recoveries,
            "half_open_probes": self.half_open_probes,
            "open_count": sum(1 for v in self._state.values() if v.get("state") == "open"),
            "half_open_count": sum(1 for v in self._state.values() if v.get("state") == "half_open"),
        }

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "state": v["state"],
                "failures": v["failures"],
                "last_reason": v.get("last_reason", ""),
            }
            for k, v in sorted(self._state.items())
        }


# ===========================================================================
# Phase 5: Task-Structure & Capability-Saturation Topology Classifier
# ===========================================================================

def recommend_topology(
    task: Mapping[str, Any],
    *,
    p_solo: float,
    required_capabilities: Sequence[str],
    solo_can_cover: bool,
    saturation_threshold: float = 0.72,
) -> dict[str, Any]:
    """Classify task structure and recommend solo vs multi-agent topology.

    Grounded in 'Towards a Science of Scaling Agent Systems' (Google DeepMind / MIT):
    - Sequential / tool-heavy tasks suffer 39-70% degradation under multi-agent overhead -> prefer solo.
    - Once a single agent exceeds the capability saturation ceiling -> prefer solo + independent review.
    - Decomposable or multi-capability tasks -> partitioned team or blind parallel branches.
    """
    req = list(required_capabilities)
    text = f"{task.get('title', '')} {task.get('objective', '')}".lower()
    explicit = str(task.get("topology_hint") or "").strip().lower()
    if explicit in {
        "solo_with_independent_review", "blind_parallel_branches",
        "partitioned_specialist_team", "staged_pipeline", "adversarial_dual_critic",
    }:
        return {"topology": explicit, "max_team_size": 1 if "solo" in explicit else 3, "reason": "explicit task topology_hint"}

    if not solo_can_cover and len(req) >= 2:
        return {
            "topology": "partitioned_specialist_team",
            "max_team_size": min(4, len(req)),
            "reason": "no single agent covers all required capabilities",
        }

    is_sequential_tool_heavy = (
        bool(task.get("dependencies"))
        or bool(task.get("sequential"))
        or any(k in text for k in ("step-by-step", "migrate", "refactor", "patch", "edit file", "run script", "pipeline step"))
        or bool(set(req) & {"local_exec", "code_exec", "workspace"})
    )
    if is_sequential_tool_heavy and solo_can_cover:
        return {
            "topology": "solo_with_independent_review",
            "max_team_size": 1,
            "reason": "sequential/tool-heavy task suffers coordination drag under multi-agent teams",
        }

    if solo_can_cover and p_solo >= saturation_threshold:
        return {
            "topology": "solo_with_independent_review",
            "max_team_size": 1,
            "reason": f"solo competence ({p_solo:.2f}) meets saturation threshold ({saturation_threshold:.2f}); avoiding coordination tax",
        }

    if task.get("branch_id"):
        return {
            "topology": "blind_parallel_branches",
            "max_team_size": 1,
            "reason": "independent branch maintains cognitive isolation per branch",
        }

    if len(req) >= 2:
        return {
            "topology": "partitioned_specialist_team",
            "max_team_size": min(3, len(req)),
            "reason": "multi-capability decomposable task below solo saturation",
        }

    return {
        "topology": "solo_with_independent_review",
        "max_team_size": 2,
        "reason": "below saturation; allow marginal-utility check up to 2 seats",
    }


__all__ = [
    "ProviderCircuitBreaker",
    "affected_agents_for_change",
    "build_context_delta_rules",
    "build_context_deltas",
    "build_context_manifest",
    "build_epistemic_map",
    "build_team_subcommitments",
    "check_context_freshness",
    "classify_risk_tier",
    "common_ground_cursor",
    "detect_epistemic_gaps",
    "detect_harmony_anomalies",
    "detect_prompt_injection",
    "discover_hidden_profile_clusters",
    "incident_reflex",
    "recommend_topology",
    "validate_evidence_entries",
    "split_verified_evidence",
    "verify_semantic_commitment",
]
