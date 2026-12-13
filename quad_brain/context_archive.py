"""Compact, project-scoped persistence and bounded retrieval for briefing omissions.

The archive contains pointers to immutable per-record artifacts, not copies of every
record in each dispatch. ArtifactStore content addressing deduplicates unchanged source
records across dispatches; the small dispatch catalog binds those records to the exact
project, agent generation, dispatch, and blind-isolation view that produced them.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .research import completed_dependency_results


MAX_CATALOG_BYTES = 16 * 1024 * 1024
MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_PAGE_BYTES = 1024 * 1024
MAX_PAGE_ITEMS = 100


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _search_text(kind: str, record: Mapping[str, Any]) -> str:
    fields = {
        "claim": ("text", "status", "claim_kind"),
        "evidence": ("statement", "method", "conditions", "result", "evidence_kind"),
        "result": ("result_id", "task_id", "author_id", "summary"),
        "negative_result": ("summary", "statement", "method", "approach", "status"),
        "contradiction": ("explanation",),
        "checkpoint": ("title", "summary", "next_action", "failed_methods", "working_notes"),
        "retraction": ("reason", "note"),
    }.get(kind, ("title", "summary", "text"))
    pieces = [str(record.get(key) or "") for key in fields]
    if kind == "result":
        pieces.insert(0, "prerequisite")
    return " ".join(" ".join(pieces).split())[:1200]


def _query_terms(query: str) -> set[str]:
    return {word.lower() for word in re.findall(r"[\w.-]{2,}", query, flags=re.UNICODE)}


def archive_context_catalog(
    store: Any,
    briefing: Mapping[str, Any],
    *,
    project: str,
    dispatch_id: str,
    agent_id: str,
    generation: int,
    blind_isolated: bool = False,
) -> dict[str, Any]:
    """Persist omitted records once by content hash and return a compact dispatch pointer."""
    if not all(isinstance(v, str) and v.strip() for v in (project, dispatch_id, agent_id)):
        raise ValueError("project, dispatch_id, and agent_id are required")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ValueError("generation must be a positive integer")
    if not isinstance(briefing, Mapping) or briefing.get("project") != project or briefing.get("agent_id") != agent_id:
        raise PermissionError("briefing project/agent binding mismatch")
    raw_catalog = briefing.get("context_catalog", [])
    if not isinstance(raw_catalog, list):
        raise ValueError("briefing context_catalog must be a list")
    if len(raw_catalog) > 100_000:
        raise ValueError("briefing context catalog exceeds entry limit")

    entries: list[dict[str, Any]] = []
    source_blobs: dict[str, bytes] = {}
    pending: list[tuple[Mapping[str, Any], str, str]] = []
    for row in raw_catalog:
        if not isinstance(row, Mapping) or not isinstance(row.get("record"), Mapping):
            raise ValueError("briefing context catalog has a malformed entry")
        record_bytes = _json_bytes(row["record"])
        if len(record_bytes) > MAX_RECORD_BYTES:
            raise ValueError("source record exceeds archive record limit")
        source_sha = _sha(record_bytes)
        ref = str(row.get("ref") or "")
        if row.get("sha256") != source_sha or not ref.endswith(f"#sha256:{source_sha}"):
            raise ValueError("briefing source record hash does not match its reference")
        source_blobs.setdefault(source_sha, record_bytes)
        pending.append((row, ref, source_sha))

    if not callable(getattr(store, "put_compact_batch", None)):
        raise TypeError("ArtifactStore must provide batched put_compact_batch for context archives")
    sorted_hashes = sorted(source_blobs)
    stored_refs = store.put_compact_batch(project, [source_blobs[digest] for digest in sorted_hashes])
    if not isinstance(stored_refs, list) or len(stored_refs) != len(sorted_hashes):
        raise ValueError("ArtifactStore returned an incomplete compact batch")
    for expected_sha, stored_ref in zip(sorted_hashes, stored_refs):
        if not isinstance(stored_ref, Mapping) or stored_ref.get("sha256") != expected_sha or stored_ref.get("project") != project:
            raise ValueError("ArtifactStore compact batch returned a mismatched content reference")
    ref_by_hash = dict(zip(sorted_hashes, stored_refs))
    for row, ref, source_sha in pending:
        entries.append({
            "ref": ref,
            "id": str(row.get("id") or ""),
            "kind": str(row.get("kind") or ""),
            "revision": row.get("revision"),
            "source_sha256": source_sha,
            "artifact_ref": ref_by_hash[source_sha],
            "search_text": _search_text(str(row.get("kind") or ""), row["record"]),
        })

    entries.sort(key=lambda item: (item["ref"], item["source_sha256"]))
    catalog_data = {
        "version": 1,
        "project": project,
        "dispatch_id": dispatch_id,
        "agent_id": agent_id,
        "generation": generation,
        "blind_isolated": bool(blind_isolated),
        "task_id": briefing.get("task_id"),
        "entries": entries,
    }
    catalog_bytes = _json_bytes(catalog_data)
    if len(catalog_bytes) > MAX_CATALOG_BYTES:
        raise ValueError("context catalog exceeds archive byte limit")
    archive_ref = store.put_compact(project, catalog_bytes, expected_sha256=_sha(catalog_bytes))
    return {
        "archive_ref": archive_ref,
        "catalog_sha256": _sha(catalog_bytes),
        "item_count": len(entries),
        "raw_bytes": sum(int(row["artifact_ref"]["size"]) for row in entries),
        "unique_sources": len(source_blobs),
        "blind_isolated": bool(blind_isolated),
        "dispatch_id": dispatch_id,
    }


def _current_source(snapshot: Mapping[str, Any], entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
    kind, item_id = str(entry.get("kind") or ""), str(entry.get("id") or "")
    knowledge = snapshot.get("knowledge") or {}
    ref_kind = "claim" if kind == "claim" else "evidence" if kind in {"evidence", "negative_result"} else kind
    for retraction in (knowledge.get("retractions") or {}).values():
        if not isinstance(retraction, Mapping):
            continue
        for target in [retraction.get("target"), *(retraction.get("flagged_dependents") or [])]:
            if not isinstance(target, Mapping):
                continue
            target_id = target.get("claim_id") if target.get("type") == "claim" else target.get("id")
            target_revision = target.get("revision")
            pinned_revision = entry.get("revision")
            same_revision = target_revision is None or pinned_revision is None or str(target_revision) == str(pinned_revision)
            if target.get("type") == ref_kind and str(target_id or "") == item_id and same_revision:
                return None
    if kind == "claim":
        slot = (knowledge.get("claims") or {}).get(item_id)
        if not isinstance(slot, Mapping):
            return None
        revision = slot.get("current_revision")
        if str(revision) != str(entry.get("revision")):
            return None
        record = (slot.get("revisions") or {}).get(str(revision))
        if isinstance(record, Mapping) and record.get("retracted_by"):
            return None
        return record if isinstance(record, Mapping) else None
    if kind in {"evidence", "negative_result"}:
        source = (knowledge.get("evidence") or {}).get(item_id)
        if isinstance(source, Mapping):
            return None if source.get("retracted_by") else source
        source = (snapshot.get("research") or {}).get("results", {}).get(item_id)
        return source if isinstance(source, Mapping) else None
    if kind == "result":
        research = snapshot.get("research") or {}
        source = (research.get("results") or {}).get(item_id)
        if isinstance(source, Mapping) and isinstance(source.get("task_id"), str):
            return next((row for row in completed_dependency_results(research, source["task_id"])
                         if row.get("result_id") == item_id), None)
        return None
    bucket = {"contradiction": "contradictions", "checkpoint": "checkpoints", "retraction": "retractions"}.get(kind)
    if bucket:
        source = (knowledge.get(bucket) or {}).get(item_id)
        return source if isinstance(source, Mapping) else None
    return None


def fetch_context_page(
    store: Any,
    archive_ref: Mapping[str, Any],
    *,
    project: str,
    dispatch_id: str,
    agent_id: str,
    generation: int,
    catalog_sha256: str,
    blind_isolated: bool,
    requested_refs: Sequence[str] | None = None,
    query: str | None = None,
    snapshot: Mapping[str, Any],
    task_id: str | None = None,
    cursor: int = 0,
    limit: int = 8,
    max_bytes: int = 65_536,
    offset: int = 0,
) -> dict[str, Any]:
    """Fetch only explicitly requested authorized refs, bounded by item count and bytes.

    The owner/runtime must pass binding data from the stored dispatch record, never from
    an agent-supplied envelope. Current project state is checked before any record is
    returned, so superseded/retracted material cannot be fed back into active execution.
    """
    if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
        raise ValueError("cursor must be a non-negative integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_PAGE_ITEMS:
        raise ValueError(f"limit must be from 1 to {MAX_PAGE_ITEMS}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 1 <= max_bytes <= MAX_PAGE_BYTES:
        raise ValueError(f"max_bytes must be from 1 to {MAX_PAGE_BYTES}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if (requested_refs is None) == (query is None):
        raise ValueError("provide exactly one of requested_refs or query")
    if offset and (requested_refs is None or len(requested_refs) != 1):
        raise ValueError("offset requires requested_refs with exactly one ref")
    if requested_refs is not None:
        if not isinstance(requested_refs, Sequence) or isinstance(requested_refs, (str, bytes)):
            raise ValueError("requested_refs must be a list of exact catalog references")
        if any(not isinstance(ref, str) or not ref for ref in requested_refs):
            raise ValueError("requested_refs contains an invalid reference")
        if len(set(requested_refs)) != len(requested_refs):
            raise ValueError("requested_refs must not contain duplicates")
        if len(requested_refs) > 5_000:
            raise ValueError("requested_refs exceeds selection limit")
    else:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("query must be a non-empty string of at most 500 characters")

    catalog_bytes = store.get_compact(archive_ref, project=project, max_bytes=MAX_CATALOG_BYTES)
    if _sha(catalog_bytes) != catalog_sha256:
        raise PermissionError("catalog digest does not match stored dispatch binding")
    try:
        catalog = json.loads(catalog_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("stored context catalog is malformed") from exc
    if not isinstance(catalog, Mapping) or catalog.get("version") != 1:
        raise ValueError("unsupported context catalog version")
    expected = {"project": project, "dispatch_id": dispatch_id, "agent_id": agent_id,
                "generation": generation, "blind_isolated": bool(blind_isolated)}
    if any(catalog.get(key) != value for key, value in expected.items()):
        raise PermissionError("context archive is bound to a different dispatch, agent generation, or visibility scope")
    pinned_task = catalog.get("task_id")
    if pinned_task is not None and task_id is not None and pinned_task != task_id:
        raise PermissionError("context archive is bound to a different task")
    task_id = pinned_task or task_id
    entries = catalog.get("entries")
    if not isinstance(entries, list):
        raise ValueError("stored context catalog entries are malformed")
    by_ref = {str(entry.get("ref")): entry for entry in entries if isinstance(entry, Mapping)}
    if blind_isolated:
        from .briefing import hidden_peer_refs

        hidden = hidden_peer_refs(snapshot, task_id=task_id, agent_id=agent_id, project=project)
        by_ref = {
            ref: entry for ref, entry in by_ref.items()
            if (entry.get("kind"), entry.get("id")) not in hidden
            and not (entry.get("kind") == "negative_result"
                     and ({("evidence", entry.get("id")), ("result", entry.get("id"))} & hidden))
        }
    if requested_refs is not None:
        if any(ref not in by_ref for ref in requested_refs):
            raise PermissionError("requested context ref is not authorized by this dispatch catalog")
        selected = list(requested_refs)
    else:
        terms = _query_terms(str(query))
        scored: list[tuple[int, str]] = []
        for ref, entry in by_ref.items():
            text_terms = _query_terms(f"{entry.get('id', '')} {entry.get('search_text', '')}")
            overlap = len(terms & text_terms)
            if overlap:
                scored.append((overlap, ref))
        selected = [ref for _score, ref in sorted(scored, key=lambda item: (-item[0], item[1]))]
    selected_refs = selected[cursor:cursor + limit]
    items: list[dict[str, Any]] = []
    used = 0
    for ref in selected_refs:
        entry = by_ref[ref]
        source = _current_source(snapshot, entry)
        if not isinstance(source, Mapping):
            raise PermissionError(f"context ref {ref!r} is no longer current or available")
        record_bytes = store.get_compact(entry["artifact_ref"], project=project, max_bytes=MAX_RECORD_BYTES)
        if _sha(record_bytes) != entry.get("source_sha256") or _json_bytes(source) != record_bytes:
            raise PermissionError(f"context ref {ref!r} failed current revision/content verification")
        single = requested_refs is not None and len(requested_refs) == 1
        oversized = single and (offset > 0 or len(_json_bytes({
            "items": [{"ref": ref, "id": entry["id"], "kind": entry["kind"],
                       "revision": entry.get("revision"), "sha256": entry["source_sha256"],
                       "record": json.loads(record_bytes)}],
            "cursor": cursor, "next_cursor": None, "requested_total": 1,
            "catalog_sha256": catalog_sha256})) > max_bytes)
        if oversized and cursor == 0:
            total = len(record_bytes)
            if offset >= total:
                raise ValueError("offset is past the end of the record")
            base_item = {"ref": ref, "id": entry["id"], "kind": entry["kind"],
                         "revision": entry.get("revision"), "sha256": entry["source_sha256"],
                         "source_sha256": entry["source_sha256"], "total_size": total,
                         "offset": offset, "length": 0, "next_offset": None, "bytes_b64": ""}
            envelope = {"items": [base_item], "cursor": cursor, "next_cursor": None,
                        "requested_total": 1, "catalog_sha256": catalog_sha256}
            overhead = len(_json_bytes(envelope)) + 8  # digits of length/next_offset headroom
            budget = max_bytes - overhead
            if budget < 4:
                raise ValueError("max_bytes is too small to carry a record slice")
            chunk = min(total - offset, (budget // 4) * 3)
            piece = record_bytes[offset:offset + chunk]
            end = offset + len(piece)
            slice_item = {**base_item, "length": len(piece), "bytes_b64": base64.b64encode(piece).decode("ascii"),
                          "next_offset": end if end < total else None}
            result = {"items": [slice_item], "cursor": cursor, "next_cursor": None,
                      "requested_total": 1, "catalog_sha256": catalog_sha256}
            size_now = len(_json_bytes(result))
            if size_now > max_bytes:
                raise ValueError("max_bytes is too small to carry a record slice")
            result["page_bytes"] = size_now
            return result
        item = {"ref": ref, "id": entry["id"], "kind": entry["kind"],
                "revision": entry.get("revision"), "sha256": entry["source_sha256"],
                "record": json.loads(record_bytes)}
        candidate = [*items, item]
        next_cursor_candidate = cursor + len(candidate) if cursor + len(candidate) < len(selected) else None
        response_size = len(_json_bytes({"items": candidate, "cursor": cursor,
                                         "next_cursor": next_cursor_candidate,
                                         "requested_total": len(selected),
                                         "catalog_sha256": catalog_sha256}))
        if response_size > max_bytes:
            if not items:
                raise ValueError("single context record exceeds page byte limit")
            break
        items.append(item)
        used = response_size
    next_cursor = cursor + len(items) if cursor + len(items) < len(selected) else None
    return {"items": items, "cursor": cursor, "next_cursor": next_cursor,
            "requested_total": len(selected), "page_bytes": used,
            "catalog_sha256": catalog_sha256}


__all__ = ["archive_context_catalog", "fetch_context_page"]
