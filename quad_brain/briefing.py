"""Token-budgeted, provenance-aware context briefings for QUAD model roles.

Compiles plain detached dictionaries from ``Runtime.snapshot()`` into compact
English briefings tailored to each role, enforcing blind peer isolation (K7),
prioritizing task-relevant claims, failed methods, and contradictions under
archive growth (K14), and emitting compact SHA-256 pointers for omitted items.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote, unquote

from .knowledge import QUARANTINED_CLAIM_PREFIXES, open_contradictions
from .research import completed_dependency_results

SUPPORTED_ROLES = frozenset({
    "quadron",
    "claude",
    "neon",
    "codex",
    "local_luna",
    "independent_critic",
    "supervisor",
    "carrier",
    "owner",
})

_ROLE_DIRECTIVES: dict[str, str] = {
    "quadron": "Research the objective; propose tasks, strategy revisions or teams when evidence warrants; report evidence and uncertainty; never self-validate.",
    "claude": "Provide high-leverage reasoning, synthesis, or implementation; separate evidence, inference, and uncertainty.",
    "neon": "Provide high-leverage reasoning, synthesis, or implementation; separate evidence, inference, and uncertainty.",
    "codex": "Research, review, or execute assigned local work using declared tools; report evidence and blockers.",
    "local_luna": "Execute only assigned local work using declared tools; report exact receipts, outputs, or blockers.",
    "independent_critic": "Audit claims independently against evidence, assumptions, and falsifiers; record counterexamples and conflicts.",
    "supervisor": "Audit operational progress, drift, and repeated loops from observed events; never accept your own diagnosis.",
    "carrier": "Perform mechanical transport only; preserve payload bytes verbatim and reconcile uncertain deliveries by ID.",
    "owner": "Review verified progress, blockers, and decisions requiring owner authority.",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{1,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
    "have", "has", "was", "were", "are", "been", "being", "will", "would", "should",
    "could", "must", "only", "when", "where", "while", "then", "than", "also", "each",
    "both", "some", "more", "most", "very", "such", "about", "after", "before",
    "task", "project", "claim", "evidence", "result", "method", "status", "using",
})

_INLINE_KNOWLEDGE_CHARS = 1200


def _req_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _context_ref(kind: str, record_id: str, revision: Any, digest: str) -> str:
    ref_id = quote(record_id, safe="") if kind == "result" else record_id
    suffix = f"@r{revision}" if revision is not None else ""
    return f"{kind}:{ref_id}{suffix}#sha256:{digest}"


def retrieve_context_page(
    briefing: Mapping[str, Any], *, cursor: int = 0, limit: int = 8,
    allowed_refs: Sequence[str] | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """Fetch a bounded page from the exact authorized snapshot catalog.

    Refs are SHA-256 pins over the full source record. ``allowed_refs`` is an
    optional caller authorization fence; omitted refs are never inferred from
    the model's request. ``query`` searches exact catalog source records, including
    items shown only as truncated excerpts. The catalog has project and blind
    peer filtering applied before compilation.
    """
    if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
        raise ValueError("cursor must be a non-negative integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 to 100")
    catalog = briefing.get("context_catalog", [])
    if not isinstance(catalog, list):
        raise ValueError("briefing has no valid context catalog")
    for entry in catalog:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("record"), Mapping):
            raise ValueError("briefing context catalog is malformed")
        digest = _canonical_sha256(entry["record"])
        if digest != entry.get("sha256") or not str(entry.get("ref", "")).endswith(f"#sha256:{digest}"):
            raise ValueError("briefing context catalog revision pin failed")
    allow = None if allowed_refs is None else {str(ref) for ref in allowed_refs}
    entries = [entry for entry in catalog if isinstance(entry, Mapping)
               and (allow is None or entry.get("ref") in allow)]
    if query is not None:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        query_tokens = _tokens(query)
        if query_tokens:
            ranked = []
            for entry in entries:
                source = json.dumps(entry["record"], ensure_ascii=False, sort_keys=True, default=str)
                overlap = len(query_tokens & _tokens(source))
                if overlap:
                    ranked.append((-overlap, str(entry["ref"]), entry))
            entries = [entry for _score, _ref, entry in sorted(ranked)]
        else:
            entries = []
    page = entries[cursor:cursor + limit]
    return {
        "items": [dict(entry) for entry in page],
        "cursor": cursor,
        "next_cursor": cursor + len(page) if cursor + len(page) < len(entries) else None,
        "total": len(entries),
    }


def render_you_block(
    agent_id: str,
    agent: Mapping[str, Any] | None,
    *,
    project: str,
    role: str,
) -> str:
    """Compact <=600-char identity, capabilities, messaging, and Drive memory pointers block (WS-8.3)."""
    from . import agents as _agents
    from . import prompts as _prompts

    prov = _agents.provider_of(agent)
    caps = sorted(set((agent or {}).get("capabilities") or []))
    role_file = {
        "quadron": "QUADRON", "codex": "CODEX_LUNA", "local_luna": "CODEX_LUNA", "claude": "CLAUDE",
        "neon": "NEON", "supervisor": "SUPERVISOR", "carrier": "CARRIER",
    }.get(str(role or "").lower(), "QUADRON")
    rver = _prompts.ROLE_VERSIONS.get(role_file, 1)
    cli_options = (agent or {}).get("cli_options")
    profile = ""
    if prov == "codex" and isinstance(cli_options, Mapping) and cli_options.get("model") and cli_options.get("effort"):
        profile = f" | Requested model: `{cli_options['model']}` (`{cli_options['effort']}`)"
    text = (
        f"## You\n"
        f"- Identity: `{agent_id}` ({prov}){profile} | Role: `{role}` (`drive:ORG/ROLES/{role_file}.md` v{rver})\n"
        f"- Verified capabilities: {', '.join(caps) or 'none'}\n"
        f"- Memory: `drive:AGENTS/{agent_id}/PROFILE.md` | `drive:projects/{project}/agents/{agent_id}/WORKING.md`\n"
        f"- Communicate: `SAY: <to> :: <msg>` | `URGENT: <to> :: <msg>` | `REPLY: <msg_id> :: <answer>` | `ASK: <q>`"
    )
    return text[:600]


def render_library_hits(hits: Sequence[Mapping[str, Any]], *, limit: int = 3) -> str:
    """Render up to 3 cross-project library references for briefing `## Prior work elsewhere`."""
    rows = []
    for h in list(hits)[:limit]:
        rows.append(
            f"- [{str(h.get('kind', '')).upper()} `{h.get('project')}/{h.get('record_id')}` "
            f"({h.get('status', '')})]: {str(h.get('title', ''))[:120]} -> `drive:{h.get('drive_path', '')}`"
        )
    if not rows:
        return ""
    return "## Prior work elsewhere\n" + "\n".join(rows)


def _tokens(text: str) -> set[str]:
    if not text:
        return set()
    raw = _TOKEN_RE.findall(text.lower())
    out: set[str] = set()
    for tok in raw:
        parts = [p for p in re.split(r"[_.-]+", tok) if len(p) > 1]
        if len(tok) > 1 and tok not in _STOPWORDS:
            out.add(tok)
        for p in parts:
            if p not in _STOPWORDS:
                out.add(p)
    return out


def _truncate(text: str, limit: int) -> str:
    cleaned = " ".join(str(text).split())
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 3:
        return cleaned[:limit]
    return cleaned[: limit - 3].rstrip() + "..."


def _whole(text: str) -> str:
    """Required content is never cut: whitespace is normalized, nothing is dropped."""
    return " ".join(str(text).split())


def _extract_claims(knowledge: Mapping[str, Any], project: str) -> list[dict[str, Any]]:
    raw_claims = knowledge.get("claims", {})
    if not isinstance(raw_claims, Mapping):
        return []
    items: list[dict[str, Any]] = []
    for claim_id, entry in raw_claims.items():
        if not isinstance(entry, Mapping):
            continue
        if "revisions" in entry and isinstance(entry["revisions"], Mapping):
            cur_rev = entry.get("current_revision", 0)
            record = entry["revisions"].get(str(cur_rev))
            if not isinstance(record, Mapping):
                # Fallback to highest numeric revision key.
                rev_keys = sorted(
                    (int(k) for k in entry["revisions"] if str(k).isdigit()),
                    reverse=True,
                )
                record = entry["revisions"].get(str(rev_keys[0])) if rev_keys else None
            if not isinstance(record, Mapping):
                continue
        else:
            record = entry
        rec_project = record.get("project")
        if rec_project is not None and rec_project != project:
            continue
        cid = str(record.get("claim_id") or claim_id)
        items.append({
            "id": cid,
            "kind": "claim",
            "revision": record.get("revision", 1),
            "status": str(record.get("status", "proposed")),
            "claim_kind": str(record.get("claim_kind", "claim")),
            "text": str(record.get("text", "")),
            "uncertainty": record.get("uncertainty"),
            "retracted_by": record.get("retracted_by"),
            "actor": record.get("actor") or record.get("author"),
            "task_id": record.get("task_id"),
            "branch_id": record.get("branch_id"),
            "opportunity_id": record.get("opportunity_id"),
            "seq": int(record.get("seq", 0) or 0),
            "source_links": list(record.get("source_links", [])) if isinstance(record.get("source_links"), list) else [],
            "raw": dict(record),
        })
    return items


def _extract_evidence(knowledge: Mapping[str, Any], project: str) -> list[dict[str, Any]]:
    raw_ev = knowledge.get("evidence", {})
    if not isinstance(raw_ev, Mapping):
        return []
    items: list[dict[str, Any]] = []
    for ev_id, record in raw_ev.items():
        if not isinstance(record, Mapping):
            continue
        rec_project = record.get("project")
        if rec_project is not None and rec_project != project:
            continue
        eid = str(record.get("evidence_id") or ev_id)
        ev_kind = str(record.get("evidence_kind", "observation"))
        res = str(record.get("result", "inconclusive"))
        is_negative = ev_kind in {"negative_result", "counterexample"} or res == "negative"
        claim_ref = record.get("claim")
        claim_id = claim_ref.get("claim_id") if isinstance(claim_ref, Mapping) else None
        items.append({
            "id": eid,
            "kind": "negative_result" if is_negative else "evidence",
            "evidence_kind": ev_kind,
            "result": res,
            "claim_id": claim_id,
            "statement": str(record.get("statement", "")),
            "method": str(record.get("method", "")),
            "conditions": str(record.get("conditions", "")),
            "uncertainty": record.get("uncertainty"),
            "retracted_by": record.get("retracted_by"),
            "actor": record.get("actor") or record.get("author"),
            "task_id": record.get("task_id"),
            "branch_id": record.get("branch_id"),
            "opportunity_id": record.get("opportunity_id"),
            "seq": int(record.get("seq", 0) or 0),
            "source_links": list(record.get("source_links", [])) if isinstance(record.get("source_links"), list) else [],
            "raw": dict(record),
        })
    return items


def _extract_contradictions(knowledge: Mapping[str, Any], project: str) -> list[dict[str, Any]]:
    if not isinstance(knowledge.get("contradictions", {}), Mapping):
        return []
    items: list[dict[str, Any]] = []
    for con_id, record in open_contradictions(knowledge).items():
        rec_project = record.get("project")
        if rec_project is not None and rec_project != project:
            continue
        cid = str(record.get("contradiction_id") or con_id)
        claim_ref = record.get("claim")
        ev_ref = record.get("evidence")
        items.append({
            "id": cid,
            "kind": "contradiction",
            "claim_id": claim_ref.get("claim_id") if isinstance(claim_ref, Mapping) else None,
            "evidence_id": ev_ref.get("id") if isinstance(ev_ref, Mapping) else None,
            "explanation": str(record.get("explanation", "")),
            "actor": record.get("actor") or record.get("author"),
            "task_id": record.get("task_id"),
            "branch_id": record.get("branch_id"),
            "opportunity_id": record.get("opportunity_id"),
            "seq": int(record.get("seq", 0) or 0),
            "raw": dict(record),
        })
    return items


def _extract_checkpoints(knowledge: Mapping[str, Any], project: str) -> list[dict[str, Any]]:
    raw_cp = knowledge.get("checkpoints", {})
    if not isinstance(raw_cp, Mapping):
        return []
    items: list[dict[str, Any]] = []
    for cp_id, record in raw_cp.items():
        if not isinstance(record, Mapping):
            continue
        rec_project = record.get("project")
        if rec_project is not None and rec_project != project:
            continue
        items.append({
            "id": str(record.get("checkpoint_id") or cp_id),
            "kind": "checkpoint",
            "title": str(record.get("title", "")),
            "summary": str(record.get("summary", "")),
            "next_action": str(record.get("next_action", "")),
            "dependencies": list(record.get("dependencies", [])) if isinstance(record.get("dependencies"), list) else [],
            "assumptions": list(record.get("assumptions", [])) if isinstance(record.get("assumptions"), list) else [],
            "actor": record.get("actor") or record.get("agent_id"),
            "task_id": record.get("task_id"),
            "assignment_id": record.get("assignment_id"),
            "branch_id": record.get("branch_id"),
            "opportunity_id": record.get("opportunity_id"),
            "seq": int(record.get("seq", 0) or 0),
            "raw": dict(record),
        })
    return items


def _extract_failed_results(research: Mapping[str, Any], project: str) -> list[dict[str, Any]]:
    raw_results = research.get("results", {})
    if not isinstance(raw_results, Mapping):
        return []
    items: list[dict[str, Any]] = []
    for res_id, record in raw_results.items():
        if not isinstance(record, Mapping):
            continue
        status = str(record.get("status", ""))
        if status not in {"failed", "blocked"}:
            continue
        if record.get("project") is not None and record.get("project") != project:
            continue
        items.append({
            "id": str(record.get("result_id") or res_id),
            "kind": "negative_result",
            "evidence_kind": f"result_{status}",
            "result": "negative",
            "claim_id": None,
            "statement": str(record.get("summary", "")),
            "method": str(record.get("plan_revision") or record.get("approach") or ""),
            "conditions": f"task={record.get('task_id', '')}",
            "actor": record.get("author_id") or record.get("agent_id"),
            "task_id": record.get("task_id"),
            "assignment_id": record.get("assignment_id"),
            "branch_id": record.get("branch_id"),
            "opportunity_id": record.get("opportunity_id"),
            "seq": int(record.get("seq", 0) or 0),
            "source_links": [],
            "raw": dict(record),
        })
    return items


def _collect_peer_context(
    research: Mapping[str, Any],
    task: Mapping[str, Any] | None,
    agent_id: str,
) -> dict[str, set[str]]:
    """Identify peer/sibling branch tasks, agents, assignments, and results."""
    peer_task_ids: set[str] = set()
    peer_branch_ids: set[str] = set()
    peer_agent_ids: set[str] = set()
    peer_assignment_ids: set[str] = set()
    peer_result_ids: set[str] = set()

    if not task:
        return {
            "tasks": peer_task_ids,
            "branches": peer_branch_ids,
            "agents": peer_agent_ids,
            "assignments": peer_assignment_ids,
            "results": peer_result_ids,
        }

    own_task_id = str(task.get("id", ""))
    own_opp = task.get("opportunity_id")
    own_branch = task.get("branch_id")
    own_blind_group = task.get("blind_group")
    own_deps = set(task.get("dependencies", []) or [])

    tasks = research.get("tasks", {})
    if isinstance(tasks, Mapping):
        for tid, other in tasks.items():
            if not isinstance(other, Mapping):
                continue
            oid = str(other.get("id") or tid)
            if oid == own_task_id or oid in own_deps:
                continue
            same_opp = own_opp is not None and other.get("opportunity_id") == own_opp
            same_group = own_blind_group is not None and other.get("blind_group") == own_blind_group
            diff_branch = other.get("branch_id") is not None and other.get("branch_id") != own_branch
            if same_group or (same_opp and (diff_branch or (own_branch is not None and not other.get("branch_id")))):
                peer_task_ids.add(oid)
                if diff_branch:
                    peer_branch_ids.add(str(other["branch_id"]))

    assignments = research.get("assignments", {})
    if isinstance(assignments, Mapping):
        for aid, asgn in assignments.items():
            if not isinstance(asgn, Mapping):
                continue
            if str(asgn.get("task_id", "")) in peer_task_ids:
                peer_assignment_ids.add(str(asgn.get("assignment_id") or aid))
                peer_agent = asgn.get("agent_id")
                if isinstance(peer_agent, str) and peer_agent and peer_agent != agent_id:
                    peer_agent_ids.add(peer_agent)

    results = research.get("results", {})
    if isinstance(results, Mapping):
        for rid, res in results.items():
            if not isinstance(res, Mapping):
                continue
            if (
                str(res.get("task_id", "")) in peer_task_ids
                or str(res.get("assignment_id", "")) in peer_assignment_ids
            ):
                peer_result_ids.add(str(res.get("result_id") or rid))
                peer_author = res.get("author_id") or res.get("agent_id")
                if isinstance(peer_author, str) and peer_author and peer_author != agent_id:
                    peer_agent_ids.add(peer_author)

    return {
        "tasks": peer_task_ids,
        "branches": peer_branch_ids,
        "agents": peer_agent_ids,
        "assignments": peer_assignment_ids,
        "results": peer_result_ids,
    }


def _is_peer_record(record: Mapping[str, Any], peers: dict[str, set[str]], own_opp: Any) -> bool:
    """Return True if the record's own provenance places it on a blind peer task."""
    if record.get("task_id") and str(record["task_id"]) in peers["tasks"]:
        return True
    rec_opp = record.get("opportunity_id")
    if ((rec_opp is None or rec_opp == own_opp)
            and record.get("branch_id") in peers["branches"]):
        return True
    if record.get("assignment_id") and str(record["assignment_id"]) in peers["assignments"]:
        return True
    actor = record.get("actor") or record.get("author_id") or record.get("author") or record.get("agent_id")
    return bool(actor in peers["agents"] and not record.get("task_id") and not record.get("assignment_id")
                and (rec_opp is None or rec_opp == own_opp))


def _provenance_refs(record: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Extract structured provenance references, including legacy result links."""
    refs: set[tuple[str, str]] = set()
    values = [record.get(field) for field in ("claim", "rival_claim", "evidence", "target")]
    values.extend(record.get("dependencies") or [])
    values.extend(record.get("evidence_refs") or [])
    values.extend(record.get("flagged_dependents") or [])
    if isinstance(record.get("evidence"), list):
        values.extend(record["evidence"])
    for link in record.get("source_links") or []:
        if isinstance(link, Mapping):
            values.append(link.get("target"))
    for field, kind in (("claim_id", "claim"), ("other_claim_id", "claim"), ("revision_of", "result"),
                        ("retracted_by", "retraction")):
        if record.get(field):
            refs.add((kind, str(record[field])))
    refs.update(("result", str(result_id)) for result_id in record.get("influenced_by") or [])
    id_fields = {"claim": "claim_id", "contradiction": "contradiction_id", "event": "seq"}
    for value in values:
        if isinstance(value, Mapping):
            kind = str(value.get("type") or value.get("domain") or value.get("kind") or "")
            kind = {"research": "result", "knowledge": "claim", "artifacts": "artifact"}.get(kind, kind)
            ident = value.get(id_fields.get(kind, "id"), value.get("id"))
            if kind and ident is not None:
                refs.add((kind, str(ident)))
            elif value.get("id"):
                for legacy_kind in ("result", "task", "branch"):
                    refs.add((legacy_kind, str(value["id"])))
            for field in ("result_id", "task_id", "assignment_id", "branch_id"):
                if value.get(field):
                    refs.add((field.removesuffix("_id"), str(value[field])))
        elif isinstance(value, str) and ":" in value:
            kind, ident = value.split(":", 1)
            kind = {"research": "result", "knowledge": "claim", "artifacts": "artifact"}.get(kind, kind)
            base = re.sub(r"@r?\d+$", "", ident.split("#sha256:", 1)[0])
            refs.add((kind, unquote(base) if kind == "result" else base))
    return refs


def _blind_provenance(
    knowledge: Mapping[str, Any], research: Mapping[str, Any], peers: dict[str, set[str]],
    *, project: str | None, opportunity: Any,
) -> set[tuple[str, str]]:
    """Propagate peer visibility across pinned references before ranking or paging."""
    hidden = {(kind, item_id)
              for kind, group in (("task", "tasks"), ("branch", "branches"),
                                  ("assignment", "assignments"), ("result", "results"))
              for item_id in peers[group]}
    # Quarantined replies may contain peer output, and older rows omitted task scope.
    claims = knowledge.get("claims")
    if isinstance(claims, Mapping):
        hidden.update(("claim", str(claim_id)) for claim_id in claims
                      if str(claim_id).startswith(QUARANTINED_CLAIM_PREFIXES))
    if not hidden:
        return hidden
    dependents: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    sources = ((knowledge, "claims", "claim"), (knowledge, "evidence", "evidence"),
               (knowledge, "contradictions", "contradiction"), (knowledge, "checkpoints", "checkpoint"),
               (knowledge, "retractions", "retraction"),
               (research, "results", "result"), (research, "tasks", "task"),
               (research, "assignments", "assignment"))
    for source, bucket, kind in sources:
        records = source.get(bucket)
        if not isinstance(records, Mapping):
            continue
        for item_id, slot in records.items():
            if not isinstance(slot, Mapping):
                continue
            ref = (kind, str(item_id))
            revisions = slot.get("revisions") if kind == "claim" else None
            for record in revisions.values() if isinstance(revisions, Mapping) else (slot,):
                if not isinstance(record, Mapping) or (project is not None and record.get("project", project) != project):
                    continue
                if kind not in {"task", "assignment"} and _is_peer_record(record, peers, opportunity):
                    hidden.add(ref)
                for source_ref in _provenance_refs(record):
                    dependents[source_ref].add(ref)
                if kind == "claim" and ref[1].startswith(QUARANTINED_CLAIM_PREFIXES):
                    for link in record.get("source_links") or []:
                        if isinstance(link, Mapping) and link.get("relation") == "archived_stale_reply":
                            target = link.get("target") or {}
                            if isinstance(target, Mapping) and target.get("type") == "artifact" and target.get("id"):
                                dependents[ref].add(("artifact", str(target["id"])))
                if record.get("seq") is not None:
                    event = ("event", str(record["seq"]))
                    dependents[ref].add(event)
    pending = deque(hidden)
    while pending:
        for dependent in dependents[pending.popleft()] - hidden:
            hidden.add(dependent)
            pending.append(dependent)
    return hidden


def hidden_peer_refs(snapshot: Mapping[str, Any], *, task_id: str | None, agent_id: str,
                     project: str | None = None) -> set[tuple[str, str]]:
    """Return the hidden provenance keys shared by briefings and Common Ground deltas."""
    research = snapshot.get("research") or {}
    knowledge = snapshot.get("knowledge") or {}
    task = (research.get("tasks") or {}).get(task_id)
    task = {**task, "id": task_id} if isinstance(task, Mapping) else None
    project = project or research.get("_project") or knowledge.get("project")
    return _blind_provenance(knowledge, research, _collect_peer_context(research, task, agent_id),
                             project=project, opportunity=(task or {}).get("opportunity_id"))


def _item_searchable_text(item: Mapping[str, Any]) -> str:
    kind = item["kind"]
    if kind == "claim":
        return f"{item['id']} {item['text']} {item['status']} {item['claim_kind']}"
    if kind in {"evidence", "negative_result"}:
        return (
            f"{item['id']} {item.get('claim_id') or ''} {item['statement']} "
            f"{item['method']} {item['conditions']} {item['evidence_kind']}"
        )
    if kind == "contradiction":
        return f"{item['id']} {item.get('claim_id') or ''} {item.get('evidence_id') or ''} {item['explanation']}"
    if kind == "checkpoint":
        return f"{item['id']} {item['title']} {item['summary']} {item['next_action']}"
    return str(item.get("id", ""))


def _applicability(item: Mapping[str, Any]) -> str:
    """Compact exact scope copied from the source record, when present."""
    raw = item.get("raw") if isinstance(item.get("raw"), Mapping) else {}
    fields = (("p", "project"), ("t", "task_id"), ("a", "assignment_id"),
              ("b", "branch_id"), ("o", "opportunity_id"))
    values = [f"{short}={raw[key]}" for short, key in fields if raw.get(key) is not None]
    return ",".join(values) if values else "scope=unspecified"


def _high_risk_negative(item: Mapping[str, Any], task_tokens: set[str], direct_ref_ids: set[str]) -> bool:
    """Select only explicit risk or materially task-relevant negative findings."""
    raw = item.get("raw") if isinstance(item.get("raw"), Mapping) else {}
    uncertainty = item.get("uncertainty")
    level = uncertainty.get("level") if isinstance(uncertainty, Mapping) else None
    explicit = (
        raw.get("critical") is True
        or str(raw.get("risk_level", raw.get("severity", ""))).lower() in {"high", "critical", "severe"}
        or str(level).lower() in {"high", "critical", "severe"}
    )
    if explicit:
        return True
    if item.get("kind") not in {"negative_result", "contradiction"} and not (
        item.get("kind") == "claim" and item.get("status") in {"uncertain", "refuted"}
    ):
        return False
    linked = str(item.get("id", "")) in direct_ref_ids or str(item.get("claim_id", "")) in direct_ref_ids
    relevant = bool(_tokens(_item_searchable_text(item)) & task_tokens)
    # An unscoped generic negative is not made critical merely by archive growth.
    return linked or (relevant and any(raw.get(k) is not None for k in ("task_id", "branch_id", "opportunity_id")))


def _format_item_line(item: Mapping[str, Any], max_line_chars: int = 260) -> str:
    kind = item["kind"]
    if kind == "contradiction":
        target = f"claim={item['claim_id']}" if item.get("claim_id") else "claim"
        ev = f", ev={item['evidence_id']}" if item.get("evidence_id") else ""
        body = f"- [{item['id']}] ({target}{ev}): {item['explanation']}"
        return _truncate(body, max_line_chars)
    if kind == "negative_result":
        unc = item.get("uncertainty")
        unc_tag = f" unc={unc.get('level')}" if isinstance(unc, Mapping) and unc.get("level") else ""
        body = (f"- [{item['id']}] {item.get('evidence_kind', 'negative_result')}/"
                f"{item.get('result', 'negative')}{unc_tag}: {item.get('statement', '')}"
                f" ({_applicability(item)})")
        return _truncate(body, max_line_chars)
    if kind == "claim":
        rev = item.get("revision", 1)
        status = item.get("status", "proposed")
        retracted = " RETRACTED" if item.get("retracted_by") else ""
        unc = item.get("uncertainty")
        unc_tag = f" unc={unc.get('level')}" if isinstance(unc, Mapping) and unc.get("level") else ""
        return _truncate(f"- [{item['id']}@r{rev}] ({status}{retracted}{unc_tag}): {item['text']}", max_line_chars)
    if kind == "evidence":
        cid = f" claim={item['claim_id']}" if item.get("claim_id") else ""
        retracted = " RETRACTED" if item.get("retracted_by") else ""
        unc = item.get("uncertainty")
        unc_tag = f" unc={unc.get('level')}" if isinstance(unc, Mapping) and unc.get("level") else ""
        extras: list[str] = []
        if item.get("method"):
            extras.append(f"method={item['method']}")
        if item.get("conditions"):
            extras.append(f"cond={item['conditions']}")
        extra_str = (" | " + " | ".join(extras)) if extras else ""
        return _truncate(
            f"- [{item['id']}] ({item.get('evidence_kind', 'evidence')}/{item.get('result', '')}{cid}{retracted}{unc_tag}): {item['statement']}{extra_str}",
            max_line_chars,
        )
    if kind == "checkpoint":
        return _truncate(
            f"- [{item['id']}] {item['title']}: {item['summary']} | next: {item['next_action']}",
            max_line_chars,
        )
    return _truncate(f"- [{item.get('id', '')}]", max_line_chars)


def _format_progress(research: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    strategy = research.get("strategy")
    criteria = research.get("acceptance_criteria")
    progress = research.get("verified_progress", research.get("progress"))
    if isinstance(strategy, Mapping):
        if criteria is None:
            criteria = strategy.get("acceptance_criteria") or strategy.get("checks")
        if progress is None:
            progress = strategy.get("verified_progress") or strategy.get("progress")
    if progress is None and isinstance(criteria, list) and criteria:
        total_w = sum(
            float(c.get("weight", 0))
            for c in criteria
            if isinstance(c, Mapping) and isinstance(c.get("weight"), (int, float))
        )
        passed_w = sum(
            float(c.get("weight", 0))
            for c in criteria
            if isinstance(c, Mapping)
            and c.get("verified") is True
            and isinstance(c.get("weight"), (int, float))
        )
        if total_w > 0:
            progress = {"percent": round(100.0 * passed_w / total_w, 1), "passed_weight": passed_w, "total_weight": total_w}
    return strategy, criteria, progress


def compile_briefing(
    snapshot: dict[str, Any],
    *,
    project: str,
    agent_id: str,
    role: str,
    task_id: str | None = None,
    assignment_id: str | None = None,
    max_chars: int = 6000,
    blind_peer_isolation: bool = False,
    changed_rules: list[str] | None = None,
    objective_in_changed_rules: bool = False,
) -> dict[str, Any]:
    """Compile a deterministic, token-budgeted English briefing from a Runtime snapshot."""
    clean_project = _req_str(project, "project")
    clean_agent = _req_str(agent_id, "agent_id")
    clean_role = _req_str(role, "role")
    if clean_role not in SUPPORTED_ROLES:
        raise ValueError(f"unsupported role {clean_role!r}; expected one of {sorted(SUPPORTED_ROLES)}")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 100:
        raise ValueError("max_chars must be an integer >= 100")
    if not isinstance(snapshot, Mapping):
        raise ValueError("snapshot must be a mapping")
    if changed_rules is not None:
        if not isinstance(changed_rules, list) or any(not isinstance(r, str) or not r.strip() for r in changed_rules):
            raise ValueError("changed_rules must be a list of non-empty strings")
        clean_rules = [r.strip() for r in changed_rules]
    else:
        clean_rules = []

    control = snapshot.get("control", {}) if isinstance(snapshot.get("control"), Mapping) else {}
    research = dict(snapshot["research"]) if isinstance(snapshot.get("research"), Mapping) else {}
    knowledge = snapshot.get("knowledge", {}) if isinstance(snapshot.get("knowledge"), Mapping) else {}

    objective = str(control.get("objective", "") or "").strip()
    objective_revision = int(control.get("objective_revision", 0) or 0)
    control_mode = str(control.get("mode", "unknown"))
    control_epoch = int(control.get("epoch", 0) or 0)

    tasks_map = research.get("tasks", {}) if isinstance(research.get("tasks"), Mapping) else {}
    assignments_map = research.get("assignments", {}) if isinstance(research.get("assignments"), Mapping) else {}
    # Resolve assignment & task.
    resolved_assignment: dict[str, Any] | None = None
    if assignment_id is not None and assignment_id in assignments_map and isinstance(assignments_map[assignment_id], Mapping):
        resolved_assignment = dict(assignments_map[assignment_id])
    else:
        for aid, asgn in assignments_map.items():
            if not isinstance(asgn, Mapping):
                continue
            if asgn.get("agent_id") == clean_agent and (task_id is None or asgn.get("task_id") == task_id):
                if asgn.get("status") == "active" or resolved_assignment is None:
                    resolved_assignment = {**dict(asgn), "assignment_id": asgn.get("assignment_id", aid)}
                    if asgn.get("status") == "active":
                        break

    resolved_task_id = task_id or (resolved_assignment.get("task_id") if resolved_assignment else None)
    resolved_task: dict[str, Any] | None = None
    if resolved_task_id is not None and resolved_task_id in tasks_map and isinstance(tasks_map[resolved_task_id], Mapping):
        resolved_task = {**dict(tasks_map[resolved_task_id]), "id": tasks_map[resolved_task_id].get("id", resolved_task_id)}

    resolved_assignment_id = (
        resolved_assignment.get("assignment_id") if resolved_assignment else assignment_id
    )

    # Identify blind peers when isolation is requested.
    peers = (
        _collect_peer_context(research, resolved_task, clean_agent)
        if blind_peer_isolation
        else {"tasks": set(), "branches": set(), "agents": set(), "assignments": set(), "results": set()}
    )
    own_opp = resolved_task.get("opportunity_id") if resolved_task else None
    hidden = (_blind_provenance(knowledge, research, peers, project=clean_project, opportunity=own_opp)
              if blind_peer_isolation else set())
    redacted_peer_items = 0
    if blind_peer_isolation:
        redacted_peer_items += len(peers["tasks"]) + len(peers["assignments"]) + len(peers["results"])

    # Extract knowledge records and strip blind peer records.
    all_claims = _extract_claims(knowledge, clean_project)
    all_evidence = _extract_evidence(knowledge, clean_project) + _extract_failed_results(research, clean_project)
    all_contradictions = _extract_contradictions(knowledge, clean_project)
    all_checkpoints = _extract_checkpoints(knowledge, clean_project)

    def _filter_peers(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal redacted_peer_items
        if not blind_peer_isolation:
            return records
        kept: list[dict[str, Any]] = []
        for rec in records:
            kind = rec["kind"]
            if kind == "negative_result":
                kind = "result" if rec["evidence_kind"].startswith("result_") else "evidence"
            if (kind, rec["id"]) in hidden:
                redacted_peer_items += 1
            else:
                kept.append(rec)
        return kept

    claims = _filter_peers(all_claims)
    evidence = _filter_peers(all_evidence)
    contradictions = _filter_peers(all_contradictions)
    checkpoints = _filter_peers(all_checkpoints)

    # Select latest relevant checkpoint for this agent/task.
    relevant_checkpoints = [
        cp for cp in checkpoints
        if (
            (resolved_task_id and cp.get("task_id") == resolved_task_id)
            or (resolved_assignment_id and cp.get("assignment_id") == resolved_assignment_id)
            or cp.get("actor") == clean_agent
        )
    ]
    relevant_checkpoints.sort(key=lambda cp: (-cp["seq"], cp["id"]))
    active_checkpoint = relevant_checkpoints[0] if relevant_checkpoints else None

    # Build relevance query profile from task, assignment, dependencies, and checkpoint.
    direct_ref_ids: set[str] = set()
    task_query_parts: list[str] = []
    if resolved_task:
        task_query_parts.extend([
            str(resolved_task.get("id", "")),
            str(resolved_task.get("title", "")),
            str(resolved_task.get("objective", "")),
            str(resolved_task.get("approach") or ""),
            str(resolved_task.get("method") or ""),
            str(resolved_task.get("question") or ""),
        ])
        for key in ("claim_id",):
            if resolved_task.get(key):
                direct_ref_ids.add(str(resolved_task[key]))
        for key in ("claim_ids", "related_claims", "evidence_ids", "dependencies", "keywords", "proof_obligations"):
            vals = resolved_task.get(key)
            if isinstance(vals, list):
                for v in vals:
                    if isinstance(v, str):
                        direct_ref_ids.add(v)
                        task_query_parts.append(v)
                    elif isinstance(v, Mapping):
                        for rk in ("claim_id", "id", "contradiction_id"):
                            if v.get(rk):
                                direct_ref_ids.add(str(v[rk]))
                        task_query_parts.append(str(v))
    if resolved_assignment:
        if resolved_assignment.get("plan"):
            task_query_parts.append(str(resolved_assignment["plan"]))
        for inf in resolved_assignment.get("influenced_by", []) or []:
            if isinstance(inf, str):
                direct_ref_ids.add(inf)
    if active_checkpoint:
        task_query_parts.extend([active_checkpoint["title"], active_checkpoint["summary"], active_checkpoint["next_action"]])
        for dep in active_checkpoint.get("dependencies", []):
            if isinstance(dep, Mapping):
                for rk in ("claim_id", "id", "contradiction_id"):
                    if dep.get(rk):
                        direct_ref_ids.add(str(dep[rk]))

    # A declared prerequisite can expose each of its current accepted contributions.
    dep_summaries: list[str] = []
    dep_catalog: list[dict[str, Any]] = []
    if resolved_task:
        for dep_id in resolved_task.get("dependencies", []) or []:
            dep_task = tasks_map.get(dep_id)
            if isinstance(dep_task, Mapping):
                if dep_task.get("project", clean_project) != clean_project or ("task", str(dep_id)) in hidden:
                    continue
                dep_status = str(dep_task.get("status", "unknown"))
                dep_title = str(dep_task.get("title", dep_id))
                task_query_parts.append(dep_title)
                task_query_parts.append(str(dep_task.get("objective", "")))
                dep_summaries.append(f"{dep_id} ({dep_status}: {_truncate(dep_title, 90)})")
                for result in completed_dependency_results(research, dep_id):
                    rid = result["result_id"]
                    if result.get("project", clean_project) != clean_project or ("result", rid) in hidden:
                        continue
                    task_query_parts.append(str(result.get("summary", "")))
                    direct_ref_ids.add(rid)
                    dep_catalog.append({"id": rid, "kind": "result", "raw": result,
                                        "source_digest": _canonical_sha256(result)})
            else:
                dep_summaries.append(str(dep_id))

    task_tokens = _tokens(" ".join(task_query_parts))
    objective_tokens = _tokens(objective) - task_tokens

    # Combine rankable knowledge pool and compute corpus IDF so task-specific terms
    # defeat large archives of generic distractors (K14).
    candidate_items = [*contradictions, *evidence, *claims]
    doc_tokens: dict[str, set[str]] = {
        item["id"]: _tokens(_item_searchable_text(item)) for item in candidate_items
    }
    doc_freq: dict[str, int] = {}
    for toks in doc_tokens.values():
        for tok in toks:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    corpus_size = max(1, len(candidate_items))

    # Propagate direct references: if a contradiction or evidence pins a directly-referenced claim,
    # boost both the claim and the linked contradiction/evidence!
    expanded_direct_ids = set(direct_ref_ids)
    for item in candidate_items:
        if item["id"] in direct_ref_ids:
            if item.get("claim_id"):
                expanded_direct_ids.add(str(item["claim_id"]))
            if item.get("evidence_id"):
                expanded_direct_ids.add(str(item["evidence_id"]))
        elif item.get("claim_id") and str(item["claim_id"]) in direct_ref_ids:
            expanded_direct_ids.add(item["id"])
            if item.get("evidence_id"):
                expanded_direct_ids.add(str(item["evidence_id"]))

    def _score_item(item: Mapping[str, Any]) -> float:
        score = 0.0
        iid = item["id"]
        if iid in direct_ref_ids:
            score += 120.0
        elif iid in expanded_direct_ids:
            score += 85.0
        if item.get("task_id") and item["task_id"] == resolved_task_id:
            score += 75.0
        if item.get("claim_id") and str(item["claim_id"]) in direct_ref_ids:
            score += 65.0

        toks = doc_tokens.get(iid, set())
        task_overlap = toks & task_tokens
        for tok in task_overlap:
            idf = math.log(1.0 + corpus_size / (1.0 + doc_freq.get(tok, 1))) + 1.0
            score += 4.5 * idf

        obj_overlap = toks & objective_tokens
        for tok in obj_overlap:
            idf = math.log(1.0 + corpus_size / (1.0 + doc_freq.get(tok, 1))) + 0.5
            score += 0.8 * idf

        # Prioritize contradictions and failed methods / negative results when relevant
        # (or even gently when no task tokens exist).
        if item["kind"] == "contradiction":
            # Contradictions need evidence-based relevance; a global archive
            # contradiction is not automatically entitled to scarce prompt room.
            score += 10.0 if (task_overlap or iid in direct_ref_ids or score > 0) else 0.0
        elif item["kind"] == "negative_result":
            score += 14.0 if (task_overlap or iid in direct_ref_ids or score > 0) else 0.0
        elif item["kind"] == "claim" and item.get("status") in {"refuted", "uncertain"}:
            score += 4.0 if (task_overlap or score > 0) else 0.5

        return round(score, 4)

    scored_items = [(_score_item(item), item) for item in candidate_items]
    high_risk_ids = {
        item["id"] for item in candidate_items
        if _high_risk_negative(item, task_tokens, direct_ref_ids)
    }
    priority_risk_id = next((item["id"] for _score, item in sorted(
        scored_items, key=lambda pair: (-pair[0], -pair[1]["seq"], pair[1]["id"])
    ) if item["id"] in high_risk_ids), None)
    scored_items.sort(key=lambda pair: (
        0 if pair[1]["id"] == priority_risk_id else 1,
        -pair[0], -pair[1]["seq"], pair[1]["id"],
    ))

    # Extract strategy / acceptance criteria / progress if present in research.
    strategy, acceptance_criteria, verified_progress = _format_progress(research)

    # Assemble core header + objective + strategy + changed rules + task contract.
    core_lines: list[str] = [
        f"# QUAD Briefing | project={clean_project} | agent={clean_agent} ({clean_role})",
        (
            f"control: mode={control_mode}, epoch={control_epoch}, "
            f"objective_revision={objective_revision}, "
            f"blind_isolated={'yes' if blind_peer_isolation else 'no'}"
        ),
        f"role_directive: {_ROLE_DIRECTIVES[clean_role]}",
    ]
    if objective and not objective_in_changed_rules:
        core_lines.append(f"objective: {_whole(objective)}")

    if strategy is not None or acceptance_criteria is not None or verified_progress is not None:
        core_lines.append("")
        core_lines.append("## Strategy & Progress")
        if isinstance(strategy, str) and strategy.strip():
            core_lines.append(f"- strategy: {_whole(strategy)}")
        elif isinstance(strategy, Mapping):
            summary = strategy.get("summary") or strategy.get("name") or strategy.get("bottleneck") or ""
            if summary:
                core_lines.append(f"- strategy: {_whole(str(summary))}")
        if verified_progress is not None:
            if isinstance(verified_progress, Mapping):
                pct = verified_progress.get("percent")
                if pct is not None:
                    core_lines.append(f"- verified_progress: {pct}%")
                else:
                    core_lines.append(f"- verified_progress: {_truncate(json.dumps(verified_progress, sort_keys=True), 160)}")
            else:
                core_lines.append(f"- verified_progress: {verified_progress}")
        if isinstance(acceptance_criteria, list) and acceptance_criteria:
            crit_parts: list[str] = []
            for crit in acceptance_criteria:
                if isinstance(crit, Mapping):
                    label = crit.get("name") or crit.get("id") or crit.get("criterion") or "check"
                    weight = crit.get("weight")
                    status_tag = "PASS" if crit.get("verified") else "OPEN"
                    crit_parts.append(f"{label}({weight}%:{status_tag})" if weight is not None else f"{label}({status_tag})")
                else:
                    crit_parts.append(str(crit))
            core_lines.append(f"- acceptance_criteria: {'; '.join(crit_parts)}")

    if clean_rules:
        core_lines.append("")
        core_lines.append("## Changed Rules")
        for rule in clean_rules:
            core_lines.append(f"- {_whole(rule)}")

    included_ids: list[str] = []
    included_buckets: dict[str, list[dict[str, Any]]] = {
        "claims": [],
        "negative_results": [],
        "evidence": [],
        "contradictions": [],
        "checkpoints": [],
    }

    if resolved_task or resolved_assignment or active_checkpoint:
        core_lines.append("")
        core_lines.append("## Assigned Task")
        contract = approach = ""
        if resolved_task:
            core_lines.append(
                f"- task_id: {resolved_task['id']} | status: {resolved_task.get('status', 'open')} | "
                f"title: {_whole(str(resolved_task.get('title', '')))}"
            )
            contract = _whole(resolved_task.get("objective") or "")
            core_lines.append(f"- contract: {contract}")
            if resolved_task.get("branch_id"):
                core_lines.append(
                    f"- branch: {resolved_task['branch_id']} (opportunity={resolved_task.get('opportunity_id')})"
                )
            approach = _whole(resolved_task.get("approach") or "")
            if approach and approach != contract and ("task", resolved_task_id) not in hidden:
                core_lines.append(f"- approach: {approach}")
            if resolved_task.get("proof_obligations"):
                po = resolved_task["proof_obligations"]
                po_text = "; ".join(str(x) for x in po) if isinstance(po, list) else str(po)
                core_lines.append(f"- proof_obligations: {_whole(po_text)}")
            if resolved_task.get("next_checkpoint") or resolved_task.get("checkpoint"):
                cp_val = resolved_task.get("next_checkpoint") or resolved_task.get("checkpoint")
                core_lines.append(f"- next_checkpoint: {_whole(str(cp_val))}")
            if dep_summaries:
                core_lines.append(f"- dependencies: {_whole('; '.join(dep_summaries))}")
            if dep_catalog:
                core_lines.append("- dependency results (GET exact refs for full evidence):")
                if not blind_peer_isolation and any(item["raw"].get("author_id") != clean_agent for item in dep_catalog):
                    core_lines.append("If one changed your result, add USED: <result ID> :: <what its evidence changed>.")
                for item in dep_catalog:
                    result = item["raw"]
                    summary = _truncate(str(result.get("summary", "")), 64)
                    ref = _context_ref("result", item["id"], None, item["source_digest"])
                    core_lines.append(f"  - {summary} — `{ref}`")
                    included_ids.append(item["id"])
        if resolved_assignment:
            core_lines.append(
                f"- assignment: {resolved_assignment_id} (gen={resolved_assignment.get('generation', 1)}, "
                f"status={resolved_assignment.get('status', 'active')})"
            )
            plan = _whole(resolved_assignment.get("plan") or "")
            if plan and plan not in {contract, approach} and ("assignment", resolved_assignment_id) not in hidden:
                core_lines.append(f"- plan: {plan}")
        if active_checkpoint:
            cp_raw = active_checkpoint.get("raw") or {}
            cp_extras: list[str] = []
            if max_chars >= 1200:
                if active_checkpoint.get("assumptions"):
                    cp_extras.append("assumptions: " + "; ".join(str(a) for a in active_checkpoint["assumptions"][:4]))
                if cp_raw.get("failed_methods"):
                    cp_extras.append("failed_methods: " + "; ".join(str(m) for m in cp_raw["failed_methods"][:4]))
            extra_suffix = (" | " + " | ".join(cp_extras)) if cp_extras else ""
            core_lines.append(
                f"- resume_checkpoint [{active_checkpoint['id']}]: "
                f"{_whole(active_checkpoint['summary'])} | "
                f"next_action: {_whole(active_checkpoint['next_action'])}{extra_suffix}"
            )
            included_ids.append(active_checkpoint["id"])
            included_buckets["checkpoints"].append(active_checkpoint["raw"])

    # Inject the agent's verified Personal Expertise Dossier if present in snapshot (budgeted).
    expertise_state = snapshot.get("expertise")
    if not blind_peer_isolation and isinstance(expertise_state, Mapping) and expertise_state.get("dossiers"):
        from . import expertise as _expertise
        task_kw = list(_tokens(f"{objective} {resolved_task.get('title', '') if resolved_task else ''} {resolved_task.get('objective', '') if resolved_task else ''}"))
        dossier_budget = min(1200, max(260, max_chars // 4))
        dossier_text = _expertise.render_agent_dossier(
            expertise_state, clean_agent, task_keywords=task_kw, max_chars=dossier_budget
        )
        if dossier_text:
            core_lines.append("")
            core_lines.append(dossier_text)

    # Inject active Supervision prompt amendments & playbook lessons so approved canaries change live behavior (#8).
    sup_state = snapshot.get("supervision")
    if isinstance(sup_state, Mapping) and sup_state.get("active_canaries"):
        from . import supervision as _supervision
        overrides = _supervision.active_overrides(snapshot)
        amendments = [
            *overrides.get("prompt_amendments", []),
            *overrides.get("playbook_lessons", []),
        ]
        if amendments:
            core_lines.append("")
            core_lines.append("## Active Organizational Amendments & Playbook")
            for item in amendments:
                core_lines.append(
                    f"- [{item['surface']}:{item['target_key']} v{item.get('version', 1)}] "
                    f"{_whole(str(item.get('text', item.get('patch', ''))))}"
                )

    core_text = "\n".join(core_lines)
    # The core (objective, strategy, task contract, proof obligations, dependencies, rules) is
    # required information and is never truncated. When it alone exceeds the budget the
    # briefing says so (``over_budget``) and the caller delivers it by other means (staging).
    over_budget = len(core_text) > max_chars

    # Budget remaining characters across ranked knowledge items and omitted pointers.
    # Reserve space for omitted pointers footer when candidate_items may be truncated.
    pointer_reserve = min(320, max(96, max_chars // 8)) if candidate_items else 0
    # Reserve only one short discovery cue even if many critical records exist.
    cue_reserve = 0
    if priority_risk_id is not None:
        priority_item = next(item for item in candidate_items if item["id"] == priority_risk_id)
        priority_ref = _context_ref(priority_item["kind"], priority_item["id"], priority_item.get("revision"),
                                    _canonical_sha256(priority_item["raw"]))
        cue_chars = len(f"\n\nCritical context ({_applicability(priority_item)})\nGET: {priority_ref}")
        risk_section = {
            "contradiction": "\n\n## Open Contradictions",
            "negative_result": "\n\n## Failed Methods & Negative Results",
            "claim": "\n\n## Relevant Claims",
            "evidence": "\n\n## Relevant Evidence",
        }.get(priority_item["kind"], "")
        risk_line = _format_item_line(priority_item, max_line_chars=min(400, max(200, max_chars // 8)))
        base_room = min(_INLINE_KNOWLEDGE_CHARS, max(0, max_chars - len(core_text) - pointer_reserve))
        # Spend available room on the actual finding first. Reserve a discovery
        # cue only when the complete risk line cannot fit in the working set.
        if len(risk_section) + len(risk_line) + 1 > base_room:
            cue_reserve = cue_chars
    knowledge_budget = min(_INLINE_KNOWLEDGE_CHARS,
                           max(0, max_chars - len(core_text) - pointer_reserve - cue_reserve))

    selected_by_section: dict[str, list[tuple[dict[str, Any], str]]] = {
        "contradiction": [],
        "negative_result": [],
        "claim": [],
        "evidence": [],
    }
    section_headers = {
        "contradiction": "\n\n## Open Contradictions",
        "negative_result": "\n\n## Failed Methods & Negative Results",
        "claim": "\n\n## Relevant Claims",
        "evidence": "\n\n## Relevant Evidence",
    }
    bucket_key_map = {
        "contradiction": "contradictions",
        "negative_result": "negative_results",
        "claim": "claims",
        "evidence": "evidence",
    }

    used_knowledge_chars = 0
    omitted_items: list[dict[str, Any]] = []
    # Deduplicate only byte-for-byte equivalent briefing content, after blind
    # filtering. The source records remain addressable in the catalog below.
    seen_content: set[str] = set()

    for score, item in scored_items:
        if score <= 0 and item["id"] not in high_risk_ids:
            omitted_items.append(item)
            continue
        content_fields = {
            "claim": ("text", "status", "claim_kind", "uncertainty", "retracted_by"),
            "evidence": ("statement", "method", "conditions", "result", "evidence_kind", "claim_id", "uncertainty", "retracted_by"),
            "negative_result": ("statement", "method", "conditions", "result", "evidence_kind", "claim_id"),
            "contradiction": ("explanation", "claim_id", "evidence_id"),
        }.get(item["kind"], ("title", "summary", "next_action", "dependencies", "assumptions"))
        content_key = _canonical_sha256({
            "kind": item["kind"], "scope": _applicability(item), **{key: item.get(key) for key in content_fields},
        })
        if content_key in seen_content:
            omitted_items.append(item)
            continue
        seen_content.add(content_key)
        sec = item["kind"]
        line_limit = min(400, max(200, max_chars // 8)) if item["id"] in high_risk_ids else min(240, max(90, max_chars // 8))
        line = _format_item_line(item, max_line_chars=line_limit)
        extra_chars = len(line) + 1  # newline
        if not selected_by_section[sec]:
            extra_chars += len(section_headers[sec])
        if used_knowledge_chars + extra_chars <= knowledge_budget:
            selected_by_section[sec].append((item, line))
            used_knowledge_chars += extra_chars
            included_ids.append(item["id"])
            included_buckets[bucket_key_map[sec]].append(item["raw"])
        else:
            omitted_items.append(item)

    # Also record omitted checkpoints (other than active_checkpoint) as pointers.
    for cp in checkpoints:
        if active_checkpoint and cp["id"] == active_checkpoint["id"]:
            continue
        omitted_items.append(cp)

    omitted_pointers = [
        {
            "id": item["id"],
            "kind": item["kind"],
            "sha256": (digest := _canonical_sha256(item["raw"])),
            "short_sha256": digest[:12],
            "revision": item.get("revision"),
        }
        for item in omitted_items
    ]

    # Render final markdown text strictly within max_chars.
    parts = [core_text]
    for sec in ("contradiction", "negative_result", "claim", "evidence"):
        entries = selected_by_section[sec]
        if entries:
            parts.append(section_headers[sec])
            for _, line in entries:
                parts.append("\n" + line)

    text = "".join(parts)

    omitted_risk = next((item for item in omitted_items if item["id"] in high_risk_ids), None)
    if omitted_risk is not None:
        risk_ref = _context_ref(omitted_risk["kind"], omitted_risk["id"], omitted_risk.get("revision"),
                                _canonical_sha256(omitted_risk["raw"]))
        cue = f"\n\nCritical context ({_applicability(omitted_risk)})\nGET: {risk_ref}"
        if len(text) + len(cue) <= max_chars:
            text += cue

    if omitted_pointers:
        footer_header = f"\n\nCATALOG {len(omitted_pointers)} omitted records. FIND: <keyword>"
        remaining = max_chars - len(text)
        if remaining >= len(footer_header):
            text += footer_header
        elif remaining >= 24:
            compact = f"\n\n[omitted:{len(omitted_pointers)}]"
            if len(compact) <= remaining:
                text += compact

    if len(text) > max_chars and not over_budget:
        text = text[:max_chars]

    # Ensure included_ids only reports IDs actually present as exact tokens in rendered text.
    verified_included_ids = [
        iid for iid in dict.fromkeys(included_ids)
        if re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(iid)}(?![A-Za-z0-9_.-])", text)
    ]

    # The exact-source catalog includes every authorized current knowledge
    # record, including those represented by truncated prompt lines. Omission
    # pointers remain a separate legacy view of records absent from the prompt.
    context_catalog = []
    authorized_items = [*candidate_items, *checkpoints, *dep_catalog]
    for item in authorized_items:
        revision = item.get("revision")
        digest = item.get("source_digest") or _canonical_sha256(item["raw"])
        context_catalog.append({
            "ref": _context_ref(item["kind"], item["id"], revision, digest),
            "id": item["id"], "kind": item["kind"], "revision": revision,
            "sha256": digest, "record": item["raw"],
        })
    context_catalog.sort(key=lambda entry: (entry["kind"], entry["id"], str(entry["revision"]), entry["sha256"]))
    full_catalog_digest = _canonical_sha256([
        {"ref": entry["ref"], "kind": entry["kind"], "id": entry["id"], "sha256": entry["sha256"]}
        for entry in context_catalog
    ])
    utf8_bytes = len(text.encode("utf-8"))
    return {
        "project": clean_project,
        "agent_id": clean_agent,
        "role": clean_role,
        "task_id": resolved_task_id,
        "assignment_id": resolved_assignment_id,
        "objective": objective,
        "objective_revision": objective_revision,
        "control_mode": control_mode,
        "control_epoch": control_epoch,
        "strategy": strategy,
        "acceptance_criteria": acceptance_criteria,
        "verified_progress": verified_progress,
        "task": resolved_task,
        "changed_rules": clean_rules,
        "blind_isolated": bool(blind_peer_isolation),
        "redacted_peer_items": redacted_peer_items,
        "included_ids": verified_included_ids,
        "included_items": included_buckets,
        "omitted_pointers": omitted_pointers,
        "context_catalog": context_catalog,
        "context_catalog_sha256": full_catalog_digest,
        "omitted_count": len(omitted_pointers),
        "char_count": len(text),
        "utf8_bytes": utf8_bytes,
        "provider_token_count": None,
        "provider_token_count_exact": False,
        "core_chars": len(core_text),
        "over_budget": over_budget,
        "required_payload_oversize": over_budget,
        "max_chars": max_chars,
        "text": text,
    }


def measure_critical_evidence_recall(
    snapshot: dict[str, Any],
    *,
    project: str,
    agent_id: str,
    role: str,
    task_id: str,
    critical_ids: list[str],
    max_chars: int = 4000,
    assignment_id: str | None = None,
    blind_peer_isolation: bool = False,
) -> dict[str, Any]:
    """Measure recall of critical evidence IDs in a budget-capped briefing (K14)."""
    if not isinstance(critical_ids, list) or any(not isinstance(cid, str) or not cid.strip() for cid in critical_ids):
        raise ValueError("critical_ids must be a list of non-empty strings")
    unique_critical = list(dict.fromkeys(cid.strip() for cid in critical_ids))

    briefing = compile_briefing(
        snapshot,
        project=project,
        agent_id=agent_id,
        role=role,
        task_id=task_id,
        assignment_id=assignment_id,
        max_chars=max_chars,
        blind_peer_isolation=blind_peer_isolation,
    )

    included_set = set(briefing["included_ids"])
    rendered_text = briefing["text"]
    found_ids = [cid for cid in unique_critical if cid in included_set and cid in rendered_text]
    missed_ids = [cid for cid in unique_critical if cid not in found_ids]
    recall = round(len(found_ids) / len(unique_critical), 4) if unique_critical else 1.0

    return {
        "recall": recall,
        "found_ids": found_ids,
        "missed_ids": missed_ids,
        "critical_total": len(unique_critical),
        "included_total": len(briefing["included_ids"]),
        "omitted_total": len(briefing["omitted_pointers"]),
        "char_count": briefing["char_count"],
        "max_chars": max_chars,
        "within_budget": briefing["char_count"] <= max_chars,
        "briefing": briefing,
    }
