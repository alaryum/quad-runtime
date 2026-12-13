"""Publish one local or mounted-Drive collection of verified Quadron results."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from .drive import FolderDrive, _relative_parts, _validate_project


RESULT_COLLECTION = "results/QUADRON_RESULTS.jsonl"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _render(project: str, records: Sequence[Mapping[str, Any]]) -> tuple[bytes, int]:
    indexed: dict[str, dict[str, Any]] = {}
    for record in records:
        delivery = record.get("delivery_id")
        sha = record.get("file_sha256")
        path = record.get("relative_path")
        reply = record.get("reply_text")
        if (record.get("project") != project or not isinstance(delivery, str) or not delivery
                or not isinstance(sha, str) or not _SHA256.fullmatch(sha)
                or not isinstance(path, str) or not isinstance(reply, str) or not reply):
            raise ValueError("verified Quadron result receipt is invalid or belongs to another project")
        parts = _relative_parts(path)
        if len(parts) != 3 or parts[:2] != ("agents", record.get("recipient")):
            raise ValueError("verified Quadron result receipt has an invalid source path")
        item = {
            "project": project, "delivery_id": delivery, "recipient": record.get("recipient"),
            "generation": record.get("generation"), "assignment_id": record.get("assignment_id"),
            "relative_path": path, "file_sha256": sha, "collected_at": record.get("collected_at"),
            "dispatch_status": record.get("dispatch_status") or "unknown",
            **{key: record[key] for key in ("first_observed_at", "verified_at") if record.get(key)},
            "reply_sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest(), "reply_text": reply,
        }
        if delivery in indexed and indexed[delivery] != item:
            raise ValueError("verified Quadron result receipts conflict for one delivery")
        indexed[delivery] = item
    lines = [json.dumps(indexed[key], ensure_ascii=False, sort_keys=True, separators=(",", ":")) for key in sorted(indexed)]
    return ("\n".join(lines) + "\n").encode("utf-8"), len(lines)


def publish_result_collection(
    profile_root: Path, project: str, receipts: Callable[[str], Sequence[Mapping[str, Any]]], *,
    drive: FolderDrive | None = None, on_local: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Serialize export across processes and preserve a usable local copy before writing to Drive."""
    project = _validate_project(project)
    local = FolderDrive(profile_root / "quadron-results")
    # Drive I/O may block. This database serializes result exports only, independently of the runtime ledger.
    with closing(sqlite3.connect(local.root / "publication.sqlite3", timeout=5, isolation_level=None)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS view_publications (project TEXT NOT NULL, root_id TEXT NOT NULL, "
                   "sha256 TEXT NOT NULL, PRIMARY KEY (project, root_id))")
        db.execute("BEGIN IMMEDIATE")
        data, count = _render(project, receipts(project))
        if not count:
            db.commit()
            return {"location": "waiting", "count": 0}

        def publish(target_drive: FolderDrive) -> dict[str, Any]:
            target = target_drive.project_path(project, RESULT_COLLECTION)
            row = db.execute("SELECT sha256 FROM view_publications WHERE project=? AND root_id=?",
                             (project, target_drive.root_id)).fetchone()
            result = target_drive.write_managed(target, data, last_sha=row[0] if row else None,
                                                conflict_root=target_drive.project_root(project))
            db.execute("INSERT OR REPLACE INTO view_publications(project,root_id,sha256) VALUES(?,?,?)",
                       (project, target_drive.root_id, result["sha256"]))
            return {"path": str(target), "count": count, "sha256": result["sha256"],
                    "changed": not result["unchanged"], "conflict_path": result["conflict_path"]}

        local_view = {**publish(local), "location": "local"}
        if drive is None:
            db.commit()
            return {**local_view, "drive_status": "not_configured"}
        if on_local is not None:
            on_local({**local_view, "drive_status": "pending"})
        try:
            mounted = publish(drive)
        except (OSError, ValueError) as exc:
            db.commit()
            return {**local_view, "drive_status": "unavailable", "drive_error": str(exc)[:250]}
        db.commit()
        return {**mounted, "location": "mounted_drive", "local_recovery_path": local_view["path"]}
