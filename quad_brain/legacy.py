"""Read-only planning helpers for reviewing a QUAD 1.1 SQLite profile.

This module never upgrades or writes the source database. It builds a compact,
deterministic inventory and migration preview; a later importer must recheck the
manifest fence and require an explicit approval before creating domain commands.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any


MAPPING_VERSION = 1
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
_JSON_COLUMNS = frozenset(
    {
        "applied_actions_json",
        "baseline_kpi_json",
        "baseline_snapshot_json",
        "canary_kpi_json",
        "capabilities_json",
        "card_json",
        "charter_json",
        "command_json",
        "conductor_state_json",
        "decision_json",
        "details_json",
        "evidence_json",
        "evidence_refs_json",
        "forensics_handled_json",
        "holdout_env_json",
        "holdout_memo_json",
        "holdout_command_json",
        "lint_report_json",
        "mailbus_meta_json",
        "members_json",
        "metric_json",
        "metric_parser_json",
        "packet_json",
        "patch_json",
        "patch_spec_json",
        "reasons_json",
        "subscriptions_json",
        "tags_json",
        "validation_failures_json",
        "weakness_evidence_json",
    }
)
_HASH_COLUMNS = frozenset(
    {"sha256", "packet_hash", "body_hash", "decision_sha256", "evidence_artifact_hash"}
)


def _mapping(target: str, policy: str, note: str = "") -> dict[str, str]:
    return {"target": target, "policy": policy, "note": note}


# This is the reviewed source inventory from quad_v2/store.py, its TF-ACF and
# NEXUS schema strings, and quad_v2/fabric.py. "candidate" means reviewable
# source material only; it never means trusted, verified, or ready to dispatch.
TABLE_MAP: dict[str, dict[str, str]] = {
    "meta": _mapping("archive.profile_metadata", "archive"),
    "projects": _mapping("control.set_objective", "review", "Do not replace a target objective automatically."),
    "brief_revisions": _mapping("knowledge.checkpoint", "candidate", "Preserve revision and source hash."),
    "principals": _mapping("archive.identities", "archive", "Do not recreate identities or grants."),
    "sessions": _mapping("archive.sessions", "archive", "Historical sessions are not live readiness proof."),
    "project_members": _mapping("archive.memberships", "archive"),
    "capabilities": _mapping("archive.grants", "archive", "Never carry old authority forward."),
    "capability_offers": _mapping("archive.grants", "archive"),
    "owner_directives": _mapping("archive.owner_directives", "archive"),
    "tasks": _mapping("research.open", "status_review", "Open work is quarantined; closed work remains historical."),
    "task_dependencies": _mapping("research.open", "candidate", "Import only with both selected tasks present."),
    "task_checkpoints": _mapping("research.result", "candidate", "Keep source revision and evidence reference."),
    "task_reviews": _mapping("research.review", "candidate", "Retain original reviewer as an unverified source reference."),
    "jobs": _mapping("archive.dispatch", "dispatch", "Never resend or enqueue a historical job."),
    "attempts": _mapping("archive.dispatch", "dispatch", "Ambiguous attempts stay quarantined."),
    "resource_holds": _mapping("archive.resources", "archive", "Do not recreate leases or process ownership."),
    "artifacts": _mapping("artifacts.record", "candidate", "Metadata only; do not copy external bytes."),
    "events": _mapping("archive.events", "archive", "Legacy events are evidence, not new runtime events."),
    "messages": _mapping("signals.publish", "archive", "Do not replay messages or restore sender authority."),
    "message_receipts": _mapping("signals.receipt", "archive", "Keep receipt history without replay."),
    "idempotency": _mapping("archive.idempotency", "archive", "Old operation keys are not new runtime keys."),
    "quadron_sessions": _mapping("archive.dispatch", "dispatch", "No legacy session is considered Ready."),
    "quadron_packets": _mapping("archive.dispatch", "dispatch", "No packet is automatically resubmitted."),
    "epistemic_ledger": _mapping("knowledge.claim", "candidate", "Preserve status and provenance; never promote to verified."),
    "quota_envelopes": _mapping("archive.quota", "archive", "Old quota observations are stale."),
    "quota_usage": _mapping("archive.quota", "archive"),
    "user_question_inbox": _mapping("archive.questions", "archive", "Do not surface stale questions as current prompts."),
    "apex_pulses": _mapping("archive.pulses", "archive"),
    "quadron_exposure": _mapping("archive.exposure", "archive"),
    "campaigns": _mapping("archive.experiments", "archive", "Do not resume old campaigns."),
    "eval_contracts": _mapping("knowledge.evidence", "candidate", "A contract is historical evidence, not an executable command."),
    "builder_attempts": _mapping("knowledge.evidence", "candidate", "Keep logs and paths as references only."),
    "pulse_audits": _mapping("archive.pulses", "archive"),
    "carrier_heartbeats": _mapping("archive.sessions", "archive", "Heartbeat state is not readiness proof."),
    "conflict_reports": _mapping("supervision.flag", "candidate", "Preserve the original status and reporter reference."),
    "safeguard_incidents": _mapping("supervision.flag", "candidate"),
    "ops_telemetry": _mapping("archive.measurements", "archive"),
    "evolution_proposals": _mapping("archive.proposals", "archive", "Never apply an old proposal automatically."),
    "institutional_lessons": _mapping("knowledge.checkpoint", "candidate", "Import as unverified historical lessons."),
    "structural_rfcs": _mapping("archive.proposals", "archive"),
    "drive_ingested_files": _mapping("archive.artifact_receipts", "archive", "No external provider access or file copying."),
    "fabric_agents": _mapping("archive.sessions", "archive", "Agent names and endpoints do not establish new identity."),
    "fabric_signals": _mapping("signals.publish", "dispatch", "Closed signals are history; open/claimed ones are quarantined."),
    "fabric_inbox": _mapping("signals.receipt", "archive"),
    "fabric_relays": _mapping("archive.dispatch", "dispatch", "Never replay a relay or infer delivery."),
    "fabric_meta": _mapping("archive.profile_metadata", "archive"),
    "fabric_registrations": _mapping("archive.sessions", "dispatch", "Registration codes and session bindings are stale."),
    "fabric_weaknesses": _mapping("supervision.flag", "candidate"),
    "fabric_teams": _mapping("research.propose_team", "status_review", "Do not recreate an active team automatically."),
}

_KEY_COLUMNS: dict[str, tuple[str, ...]] = {
    "meta": ("key",),
    "projects": ("id",),
    "brief_revisions": ("project_id", "revision"),
    "principals": ("id",),
    "sessions": ("id",),
    "project_members": ("project_id", "principal_id"),
    "capabilities": ("id",),
    "capability_offers": ("id",),
    "owner_directives": ("id",),
    "tasks": ("id",),
    "task_dependencies": ("task_id", "depends_on_task_id"),
    "task_checkpoints": ("id",),
    "task_reviews": ("id",),
    "jobs": ("id",),
    "attempts": ("id",),
    "resource_holds": ("hold_key",),
    "artifacts": ("id",),
    "events": ("seq",),
    "messages": ("id",),
    "message_receipts": ("message_id", "principal_id"),
    "idempotency": ("operation_key",),
    "quadron_sessions": ("session_id",),
    "quadron_packets": ("packet_id",),
    "epistemic_ledger": ("entry_id",),
    "quota_envelopes": ("provider",),
    "quota_usage": ("id",),
    "user_question_inbox": ("question_id",),
    "apex_pulses": ("id",),
    "quadron_exposure": ("id",),
    "campaigns": ("project_id",),
    "eval_contracts": ("contract_id",),
    "builder_attempts": ("attempt_id",),
    "pulse_audits": ("pulse_id",),
    "carrier_heartbeats": ("carrier_name",),
    "conflict_reports": ("conflict_id",),
    "safeguard_incidents": ("incident_id",),
    "ops_telemetry": ("id",),
    "evolution_proposals": ("proposal_id",),
    "institutional_lessons": ("lesson_id",),
    "structural_rfcs": ("rfc_id",),
    "drive_ingested_files": ("project_id", "sha256"),
    "fabric_agents": ("project_id", "agent_id"),
    "fabric_signals": ("signal_id",),
    "fabric_inbox": ("id",),
    "fabric_relays": ("relay_id",),
    "fabric_meta": ("project_id", "key"),
    "fabric_registrations": ("token",),
    "fabric_weaknesses": ("weakness_id",),
    "fabric_teams": ("team_id",),
}

_CLOSED_DISPATCH: dict[str, frozenset[str]] = {
    "jobs": frozenset({"cancelled", "canceled", "closed", "collected", "complete", "completed", "failed", "used"}),
    "attempts": frozenset({"cancelled", "canceled", "closed", "complete", "completed", "failed", "observed", "rejected"}),
    "quadron_sessions": frozenset({"retired"}),
    "quadron_packets": frozenset({"cancelled", "harvested"}),
    "fabric_signals": frozenset({"cancelled", "closed", "complete", "completed", "resolved"}),
    "fabric_relays": frozenset({"cancelled", "closed", "complete", "completed", "failed", "resolved"}),
    "fabric_registrations": frozenset({"cancelled", "closed", "expired", "rejected", "resolved"}),
}
_IN_FLIGHT_DISPATCH: dict[str, frozenset[str]] = {
    "jobs": frozenset({"ready", "sending", "sent", "unknown", "result_ready"}),
    "attempts": frozenset({"intent", "intent_recorded", "sent", "sending", "unknown", "unconfirmed"}),
    "quadron_sessions": frozenset({"ready", "sent_unconfirmed", "active", "awaiting_rehydration", "quarantined_no_rollout"}),
    "quadron_packets": frozenset({"ready", "dispatch_claimed", "sent_unconfirmed", "active"}),
    "fabric_signals": frozenset({"open", "pending", "claimed", "active", "sent", "sending", "unknown"}),
    "fabric_relays": frozenset({"open", "pending", "ready", "claimed", "active", "sent", "sending", "unknown", "retry"}),
    "fabric_registrations": frozenset({"open", "pending", "active", "ready", "sent", "claimed"}),
}
_TASK_CLOSED = frozenset({"cancelled", "canceled", "complete", "completed", "done", "failed", "rejected"})
_TASK_OPEN = frozenset({"accepted", "blocked", "in_progress", "ready", "running"})
_TEAM_CLOSED = frozenset({"cancelled", "canceled", "closed", "complete", "completed", "disbanded", "done"})
_TEAM_OPEN = frozenset({"active", "forming", "open", "proposed", "ready"})
_ISSUE_SAMPLE_LIMIT = 100


class SourceChangedError(RuntimeError):
    """Raised when the source's manifest changes during a preview."""


class ManifestMismatchError(ValueError):
    """Raised when a caller's expected content fence does not match the source."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _source_manifest(path: Path) -> dict[str, Any]:
    """Hash the explicit database and SQLite sidecars that can affect its contents."""
    if not path.is_file():
        raise FileNotFoundError(f"SQLite source is not a regular file: {path}")
    files: list[dict[str, Any]] = []
    for role, companion in (
        ("database", path),
        ("wal", Path(f"{path}-wal")),
        ("rollback_journal", Path(f"{path}-journal")),
    ):
        if companion.exists():
            digest, size = _sha256_file(companion)
            files.append({"role": role, "sha256": digest, "size_bytes": size})
    identity = hashlib.sha256(_canonical_json(files)).hexdigest()
    return {"files": files, "sha256": identity}


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _row_key(table: str, row: sqlite3.Row, ordinal: int) -> str:
    parts = [str(row[column]) for column in _KEY_COLUMNS.get(table, ()) if column in row.keys() and row[column] is not None]
    return ":".join(parts) if parts else f"row:{ordinal}"


def _row_problem(table: str, row: sqlite3.Row, columns: set[str], selected_projects: set[str]) -> str | None:
    for column in _KEY_COLUMNS.get(table, ()):
        if column not in columns:
            continue
        value = row[column]
        if value is None or (isinstance(value, str) and not value.strip()):
            return f"missing_key:{column}"
    if "project_id" in columns:
        project_id = row["project_id"]
        if not isinstance(project_id, str) or not project_id or project_id not in selected_projects:
            return "missing_source_project"
    for column in _JSON_COLUMNS & columns:
        value = row[column]
        if value is None:
            continue
        try:
            json.loads(value)
        except (TypeError, ValueError):
            return f"malformed_json:{column}"
    for column in _HASH_COLUMNS & columns:
        value = row[column]
        if value is not None and (not isinstance(value, str) or not _SHA256_RE.fullmatch(value)):
            return f"malformed_sha256:{column}"
    return None


def _classify(table: str, row: sqlite3.Row, columns: set[str]) -> tuple[str, str | None, bool | None]:
    policy = TABLE_MAP[table]["policy"]
    if policy == "dispatch":
        if table == "fabric_registrations":
            # Registration secrets and bindings are never reusable, regardless of state.
            status = str(row["state"] if "state" in columns else "").casefold()
            if status in _CLOSED_DISPATCH[table]:
                return "archive", "registration_closed", True
            if status in _IN_FLIGHT_DISPATCH[table]:
                return "quarantined", "registration_not_reusable", False
            return "unrecognized", "unknown_dispatch_state", False
        status_column = "status" if "status" in columns else "state"
        if status_column not in columns:
            return "unrecognized", "missing_dispatch_state", False
        status = str(row[status_column]).casefold()
        if status in _CLOSED_DISPATCH[table]:
            return "archive", "dispatch_closed_historical", True
        if status in _IN_FLIGHT_DISPATCH[table]:
            return "quarantined", "dispatch_not_replayed", False
        return "unrecognized", "unknown_dispatch_state", False
    if policy == "status_review":
        status = str(row["status"]).casefold() if "status" in columns else ""
        closed = _TASK_CLOSED if table == "tasks" else _TEAM_CLOSED
        opened = _TASK_OPEN if table == "tasks" else _TEAM_OPEN
        if status in closed:
            return "candidate", "closed_source_record", None
        if status in opened:
            return "quarantined", "open_work_not_requeued", None
        return "unrecognized", "unknown_source_status", None
    if table == "task_dependencies":
        return "candidate", None, None
    if policy == "candidate":
        return "candidate", None, None
    if policy == "review":
        return "archive", "requires_explicit_owner_review", None
    return "archive", None, None


def build_import_plan(
    source_path: str | Path,
    *,
    source_project: str,
    target_project: str,
    generation: int,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Inventory one explicitly selected legacy project without modifying its DB.

    ``generation`` is the caller's trusted runtime generation. The plan binds that
    generation to the exact source manifest and target project. Passing a prior
    ``expected_manifest_sha256`` makes stale-plan detection explicit.
    """
    path = Path(source_path).expanduser().resolve(strict=True)
    if not source_project or not isinstance(source_project, str):
        raise ValueError("source_project must be an explicit non-empty project id")
    if not target_project or not isinstance(target_project, str):
        raise ValueError("target_project must be an explicit non-empty project id")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ValueError("generation must be a positive integer")

    manifest_before = _source_manifest(path)
    if expected_manifest_sha256 is not None and manifest_before["sha256"] != expected_manifest_sha256:
        raise ManifestMismatchError("legacy source manifest does not match expected_manifest_sha256")

    uri = path.as_uri() + "?mode=ro&immutable=1"
    table_counts: dict[str, dict[str, Any]] = {}
    issues: list[dict[str, str]] = []
    issue_counts: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    selected_projects: set[str] = set()
    meta: dict[str, str] = {}
    source_schema: dict[str, Any] = {}
    supported_schema = True

    def issue(table: str, key: str, reason: str) -> None:
        issue_counts[reason] += 1
        if len(issues) < _ISSUE_SAMPLE_LIMIT:
            issues.append({"table": table, "source_key": key, "reason": reason})

    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=3.0)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            data_version = int(db.execute("PRAGMA data_version").fetchone()[0])
            user_version = int(db.execute("PRAGMA user_version").fetchone()[0])
            objects = {
                str(row["name"]): str(row["type"])
                for row in db.execute(
                    "SELECT name,type FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'"
                )
            }
            tables = {name for name, kind in objects.items() if kind == "table"}
            present_known = tables & TABLE_MAP.keys()

            if "meta" in tables:
                meta_cols = {str(row[1]) for row in db.execute('PRAGMA table_info("meta")')}
                if {"key", "value"} <= meta_cols:
                    meta = {
                        str(row["key"]): str(row["value"])
                        for row in db.execute('SELECT "key","value" FROM "meta"')
                        if row["key"] is not None and row["value"] is not None
                    }
            core_version = meta.get("schema_version")
            tfacf_version = meta.get("tfacf_schema")
            nexus_version = meta.get("nexus_schema")
            supported_schema = core_version in {"1", "2", "3", "4"} and tfacf_version in {None, "1"} and nexus_version in {None, "2"}
            source_schema = {
                "schema_version": core_version,
                "tfacf_schema": tfacf_version,
                "nexus_schema": nexus_version,
                "user_version": user_version,
                "profile_identity": meta.get("profile_identity"),
                "supported": supported_schema,
            }
            if not supported_schema:
                issue("meta", "schema_version", "unsupported_legacy_schema")

            project_ids: set[str] = set()
            if "projects" in tables:
                project_columns = {str(row[1]) for row in db.execute('PRAGMA table_info("projects")')}
                if "id" in project_columns:
                    project_ids = {
                        str(row[0])
                        for row in db.execute('SELECT "id" FROM "projects" WHERE "id" IS NOT NULL')
                        if str(row[0])
                    }
            selected_projects = project_ids
            if source_project not in project_ids:
                raise ValueError(f"source project is absent from the legacy database: {source_project}")
            task_ids: set[str] = set()
            if "tasks" in tables:
                task_columns = {str(row[1]) for row in db.execute('PRAGMA table_info("tasks")')}
                if {"id", "project_id"} <= task_columns:
                    task_ids = {
                        str(row[0])
                        for row in db.execute('SELECT "id" FROM "tasks" WHERE "project_id"=?', (source_project,))
                    }

            known_unknown = sorted(tables - TABLE_MAP.keys())
            for table in sorted(present_known):
                columns = {str(row[1]) for row in db.execute(f"PRAGMA table_info({_quote_identifier(table)})")}
                expected = set(_KEY_COLUMNS[table])
                if table in TABLE_MAP and TABLE_MAP[table]["policy"] == "dispatch":
                    expected.add("state" if table in {"attempts", "fabric_registrations", "fabric_relays"} else "status")
                if table in {"tasks", "fabric_teams"}:
                    expected.add("status")
                missing = sorted(expected - columns)
                count = int(db.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)}").fetchone()[0])
                if table == "projects":
                    selected_count = int(
                        db.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)} WHERE id=?", (source_project,)).fetchone()[0]
                    )
                elif "project_id" in columns:
                    selected_count = int(
                        db.execute(
                            f"SELECT COUNT(*) FROM {_quote_identifier(table)} WHERE project_id=?",
                            (source_project,),
                        ).fetchone()[0]
                    )
                elif table == "task_dependencies" and "tasks" in tables:
                    selected_count = int(
                        db.execute(
                            f"SELECT COUNT(*) FROM {_quote_identifier(table)} WHERE "
                            '"task_id" IN (SELECT "id" FROM "tasks" WHERE "project_id"=?) AND '
                            '"depends_on_task_id" IN (SELECT "id" FROM "tasks" WHERE "project_id"=?)',
                            (source_project, source_project),
                        ).fetchone()[0]
                    )
                elif table == "message_receipts" and "messages" in tables:
                    selected_count = int(
                        db.execute(
                            f"SELECT COUNT(*) FROM {_quote_identifier(table)} WHERE "
                            '"message_id" IN (SELECT "id" FROM "messages" WHERE "project_id"=?)',
                            (source_project,),
                        ).fetchone()[0]
                    )
                elif table == "attempts" and "jobs" in tables:
                    selected_count = int(
                        db.execute(
                            f"SELECT COUNT(*) FROM {_quote_identifier(table)} WHERE "
                            '"job_id" IN (SELECT "id" FROM "jobs" WHERE "project_id"=?)',
                            (source_project,),
                        ).fetchone()[0]
                    )
                else:
                    selected_count = count
                record = {
                    "target": TABLE_MAP[table]["target"],
                    "policy": TABLE_MAP[table]["policy"],
                    "source_rows": count,
                    "selected_rows": 0,
                    "out_of_scope_rows": 0,
                    "candidate": 0,
                    "archive": 0,
                    "quarantined": 0,
                    "unrecognized": 0,
                }
                table_counts[table] = record
                if missing:
                    record["unrecognized"] = selected_count
                    record["selected_rows"] = selected_count
                    record["out_of_scope_rows"] = count - selected_count
                    issue(table, "", "missing_columns:" + ",".join(missing))
                    totals["unrecognized"] += selected_count
                    totals["source_rows"] += count
                    totals["selected_rows"] += selected_count
                    totals["out_of_scope_rows"] += count - selected_count
                    if TABLE_MAP[table]["policy"] == "dispatch":
                        totals["dispatch_quarantined"] += selected_count
                    continue

                if table == "projects":
                    query = f"SELECT * FROM {_quote_identifier(table)} WHERE id=?"
                    cursor = db.execute(query, (source_project,))
                    record["out_of_scope_rows"] = count - selected_count
                elif "project_id" in columns:
                    cursor = db.execute(f"SELECT * FROM {_quote_identifier(table)} WHERE project_id=?", (source_project,))
                    record["out_of_scope_rows"] = count - selected_count
                elif table == "task_dependencies" and "tasks" in tables:
                    cursor = db.execute(
                        f"SELECT * FROM {_quote_identifier(table)} WHERE "
                        '"task_id" IN (SELECT "id" FROM "tasks" WHERE "project_id"=?) AND '
                        '"depends_on_task_id" IN (SELECT "id" FROM "tasks" WHERE "project_id"=?)',
                        (source_project, source_project),
                    )
                    record["out_of_scope_rows"] = count - selected_count
                elif table == "message_receipts" and "messages" in tables:
                    cursor = db.execute(
                        f"SELECT * FROM {_quote_identifier(table)} WHERE "
                        '"message_id" IN (SELECT "id" FROM "messages" WHERE "project_id"=?)',
                        (source_project,),
                    )
                    record["out_of_scope_rows"] = count - selected_count
                elif table == "attempts" and "jobs" in tables:
                    cursor = db.execute(
                        f"SELECT * FROM {_quote_identifier(table)} WHERE "
                        '"job_id" IN (SELECT "id" FROM "jobs" WHERE "project_id"=?)',
                        (source_project,),
                    )
                    record["out_of_scope_rows"] = count - selected_count
                else:
                    cursor = db.execute(f"SELECT * FROM {_quote_identifier(table)}")
                selected_count = 0
                for ordinal, row in enumerate(cursor, start=1):
                    selected_count += 1
                    key = _row_key(table, row, ordinal)
                    problem = _row_problem(table, row, columns, selected_projects)
                    if table == "task_dependencies" and not {
                        str(row["task_id"]),
                        str(row["depends_on_task_id"]),
                    } <= task_ids:
                        problem = "dependency_outside_selected_project"
                    if not supported_schema:
                        disposition, reason = "unrecognized", "unsupported_legacy_schema"
                        dispatch_closed = False if TABLE_MAP[table]["policy"] == "dispatch" else None
                    elif problem:
                        disposition, reason, dispatch_closed = "quarantined", problem, False if TABLE_MAP[table]["policy"] == "dispatch" else None
                    else:
                        disposition, reason, dispatch_closed = _classify(table, row, columns)
                    record[disposition] += 1
                    if reason:
                        issue(table, key, reason)
                    if dispatch_closed is True:
                        totals["dispatch_closed"] += 1
                    elif dispatch_closed is False:
                        totals["dispatch_quarantined"] += 1
                    totals[disposition] += 1
                    totals["selected_rows"] += 1
                record["selected_rows"] = selected_count
                totals["source_rows"] += count
                totals["out_of_scope_rows"] += int(record["out_of_scope_rows"])

            for table in known_unknown:
                count = int(db.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)}").fetchone()[0])
                columns = {str(row[1]) for row in db.execute(f"PRAGMA table_info({_quote_identifier(table)})")}
                if "project_id" in columns:
                    selected_count = int(
                        db.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)} WHERE project_id=?", (source_project,)).fetchone()[0]
                    )
                else:
                    selected_count = count
                table_counts[table] = {
                    "target": "",
                    "policy": "unrecognized",
                    "source_rows": count,
                    "selected_rows": selected_count,
                    "out_of_scope_rows": count - selected_count,
                    "candidate": 0,
                    "archive": 0,
                    "quarantined": 0,
                    "unrecognized": selected_count,
                }
                totals["source_rows"] += count
                totals["selected_rows"] += selected_count
                totals["unrecognized"] += selected_count
                totals["out_of_scope_rows"] += count - selected_count
                issue(table, "", "unrecognized_table")

            unknown_views = sorted(name for name, kind in objects.items() if kind == "view" and name not in TABLE_MAP)
            for name in unknown_views:
                issue(name, "", "unrecognized_view")
            ending_data_version = int(db.execute("PRAGMA data_version").fetchone()[0])
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"cannot read legacy SQLite source: {exc}") from exc

    manifest_after = _source_manifest(path)
    if manifest_before != manifest_after or ending_data_version != data_version:
        raise SourceChangedError("legacy source changed while the read-only inventory was running")

    plan_seed = {
        "mapping_version": MAPPING_VERSION,
        "manifest_sha256": manifest_before["sha256"],
        "source_project": source_project,
        "target_project": target_project,
        "generation": generation,
    }
    plan_id = hashlib.sha256(_canonical_json(plan_seed)).hexdigest()
    return {
        "v": 1,
        "plan_id": plan_id,
        "mapping_version": MAPPING_VERSION,
        "source": str(path),
        "source_project": source_project,
        "target_project": target_project,
        "generation": generation,
        "source_manifest": manifest_before,
        "generation_fence": {
            "generation": generation,
            "source_manifest_sha256": manifest_before["sha256"],
            "source_data_version": data_version,
            "source_schema_version": source_schema["schema_version"],
            "profile_identity": source_schema["profile_identity"],
        },
        "source_schema": source_schema,
        "counts": {
            "source_rows": totals["source_rows"],
            "selected_rows": totals["selected_rows"],
            "candidate": totals["candidate"],
            "archive": totals["archive"],
            "quarantined": totals["quarantined"],
            "unrecognized": totals["unrecognized"],
            "out_of_scope_rows": totals["out_of_scope_rows"],
            "dispatch_closed": totals["dispatch_closed"],
            "dispatch_quarantined": totals["dispatch_quarantined"],
        },
        "tables": table_counts,
        "issue_counts": dict(sorted(issue_counts.items())),
        "issues": issues,
        "issues_truncated": sum(issue_counts.values()) > len(issues),
        "imported": False,
    }


def command_for_plan(plan: dict[str, Any], *, command_id: str, actor: str, at: str) -> dict[str, Any]:
    """Create the small runtime command that records a preview audit event."""
    if not plan.get("plan_id") or not plan.get("source_manifest", {}).get("sha256"):
        raise ValueError("plan is missing its deterministic id or source manifest fence")
    return {
        "v": 1,
        "id": command_id,
        "project": plan["target_project"],
        "actor": actor,
        "generation": plan["generation"],
        "kind": "legacy.plan_preview",
        "at": at,
        "body": {
            "plan_id": plan["plan_id"],
            "source_project": plan["source_project"],
            "target_project": plan["target_project"],
            "source_manifest_sha256": plan["source_manifest"]["sha256"],
            "mapping_version": plan["mapping_version"],
            "generation": plan["generation"],
            "counts": plan["counts"],
        },
    }


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Record a preview summary; scanning and import execution stay outside decide()."""
    if command.get("kind") != "legacy.plan_preview":
        raise ValueError(f"unsupported legacy command: {command.get('kind')!r}")
    project = command.get("project")
    generation = command.get("generation")
    body = command.get("body")
    if not isinstance(project, str) or not project or not isinstance(body, dict):
        raise ValueError("legacy.plan_preview requires project and object body")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ValueError("legacy.plan_preview requires a positive generation fence")
    if body.get("generation") != generation:
        raise ValueError("preview generation does not match the command generation")
    if not isinstance(body.get("plan_id"), str) or not _SHA256_RE.fullmatch(body.get("plan_id", "")):
        raise ValueError("preview plan_id must be a SHA-256 identifier")
    if not isinstance(body.get("source_manifest_sha256"), str) or not _SHA256_RE.fullmatch(body["source_manifest_sha256"]):
        raise ValueError("preview requires a source manifest SHA-256 fence")
    if not isinstance(body.get("source_project"), str) or not body["source_project"]:
        raise ValueError("preview requires a source project")
    if body.get("target_project") != project:
        raise ValueError("preview target_project does not match the command project")
    if body.get("mapping_version") != MAPPING_VERSION:
        raise ValueError("preview mapping_version is not supported")
    expected_plan_id = hashlib.sha256(
        _canonical_json(
            {
                "mapping_version": body["mapping_version"],
                "manifest_sha256": body["source_manifest_sha256"],
                "source_project": body["source_project"],
                "target_project": body["target_project"],
                "generation": generation,
            }
        )
    ).hexdigest()
    if body["plan_id"] != expected_plan_id:
        raise ValueError("preview plan_id does not match its manifest/project/generation fence")
    counts = body.get("counts")
    required_counts = {"candidate", "archive", "quarantined", "unrecognized", "dispatch_closed", "dispatch_quarantined"}
    if not isinstance(counts, dict) or not required_counts <= counts.keys() or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts.values()
    ):
        raise ValueError("preview counts are missing or invalid")
    legacy_state = view.get("legacy", {}) if isinstance(view, dict) else {}
    plans = legacy_state.get("plans", {}) if isinstance(legacy_state, dict) else {}
    if body["plan_id"] in plans:
        return []
    return [
        {
            "kind": "legacy.plan_previewed",
            "body": {
                "plan_id": body["plan_id"],
                "source_project": body["source_project"],
                "source_manifest_sha256": body["source_manifest_sha256"],
                "mapping_version": body.get("mapping_version", MAPPING_VERSION),
                "generation": generation,
                "counts": {key: counts[key] for key in sorted(counts)},
            },
        }
    ]


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Reduce preview audit events; all unrelated event kinds are ignored."""
    if event.get("kind") != "legacy.plan_previewed":
        return dict(state)
    body = event.get("body")
    if not isinstance(body, dict) or not isinstance(body.get("plan_id"), str):
        raise ValueError("legacy.plan_previewed requires a plan_id")
    next_state = dict(state)
    plans = dict(next_state.get("plans", {}))
    plans.setdefault(body["plan_id"], dict(body))
    next_state["plans"] = plans
    return next_state


def execute_selected_import(
    runtime: Any,
    source_path: str | Path,
    plan: dict[str, Any],
    *,
    principal: dict[str, Any],
    selected_tables: tuple[str, ...] = ("epistemic_ledger", "institutional_lessons", "brief_revisions"),
    at: str = "2026-12-08T00:00:00+00:00",
) -> dict[str, Any]:
    """Idempotently import selected scientific records into ``runtime`` under the plan's manifest fence (K12).

    Legacy grants, live sessions, unverifiable rows, and in-flight/pending dispatch effects
    are strictly quarantined and never replayed.
    """
    path = Path(source_path).expanduser().resolve(strict=True)
    expected_sha = plan.get("source_manifest", {}).get("sha256")
    if not expected_sha:
        raise ValueError("plan is missing source_manifest.sha256")
    manifest_now = _source_manifest(path)
    if manifest_now["sha256"] != expected_sha:
        raise ManifestMismatchError("legacy source changed since preview plan was generated")
    if not plan.get("source_schema", {}).get("supported"):
        raise ValueError("cannot import from an unsupported legacy schema")

    source_project = plan["source_project"]
    target_project = plan["target_project"]
    generation = int(principal["generation"])
    actor = str(principal["id"])
    plan_id = plan["plan_id"]

    # Record preview audit event first (idempotent on command_id).
    preview_cmd = command_for_plan(
        {**plan, "generation": generation},
        command_id=f"legacy-preview-{plan_id[:24]}",
        actor=actor,
        at=at,
    )
    # Recompute plan_id if caller generation differs from preview generation? Require match!
    if int(plan["generation"]) != generation:
        raise ValueError("principal generation must match plan generation fence")
    runtime.submit(preview_cmd, principal=dict(principal))

    imported: list[dict[str, Any]] = []
    skipped_quarantined: list[dict[str, Any]] = []
    uri = path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=3.0)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        tables = {
            str(r["name"])
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        }
        selected_projects = {source_project}

        if "epistemic_ledger" in selected_tables and "epistemic_ledger" in tables:
            cols = {str(r[1]) for r in db.execute('PRAGMA table_info("epistemic_ledger")')}
            if {"entry_id", "project_id", "title", "body", "status"} <= cols:
                rows = db.execute('SELECT * FROM "epistemic_ledger" WHERE project_id=? ORDER BY entry_id', (source_project,)).fetchall()
                for idx, row in enumerate(rows, start=1):
                    key = _row_key("epistemic_ledger", row, idx)
                    problem = _row_problem("epistemic_ledger", row, cols, selected_projects)
                    if problem:
                        skipped_quarantined.append({"table": "epistemic_ledger", "key": key, "reason": problem})
                        continue
                    claim_id = f"legacy-{row['entry_id']}"
                    raw_status = str(row["status"]).strip().lower()
                    # Never promote legacy claims directly to verified/supported without fresh verification.
                    mapped_status = "refuted" if raw_status in {"refuted", "falsified", "negative"} else "uncertain"
                    text = f"[{row['title']}] {row['body']} (legacy status: {row['status']})"[:2900]
                    cmd_id = f"legacy-imp-{plan_id[:12]}-ep-{key}"
                    cmd = {
                        "v": 1, "id": cmd_id, "project": target_project, "actor": actor,
                        "generation": generation, "kind": "knowledge.claim", "at": at,
                        "body": {
                            "claim_id": claim_id,
                            "revision": 1,
                            "claim_kind": "claim",
                            "status": mapped_status,
                            "text": text,
                            "uncertainty": {
                                "level": "moderate",
                                "basis": f"Imported from legacy profile {source_project} (manifest {expected_sha[:12]}); requires fresh verification.",
                            },
                            "source_links": [],
                        },
                    }
                    events = runtime.submit(cmd, principal=dict(principal))
                    imported.append({"table": "epistemic_ledger", "source_key": key, "target_id": claim_id, "events": len(events)})

        if "institutional_lessons" in selected_tables and "institutional_lessons" in tables:
            cols = {str(r[1]) for r in db.execute('PRAGMA table_info("institutional_lessons")')}
            if "lesson_id" in cols:
                where = "WHERE project_id=?" if "project_id" in cols else ""
                params = (source_project,) if "project_id" in cols else ()
                rows = db.execute(f'SELECT * FROM "institutional_lessons" {where} ORDER BY lesson_id', params).fetchall()
                for idx, row in enumerate(rows, start=1):
                    key = _row_key("institutional_lessons", row, idx)
                    cp_id = f"legacy-lesson-{row['lesson_id']}"
                    title = str(row["title"]) if "title" in cols and row["title"] else f"Legacy lesson {row['lesson_id']}"
                    summary = str(row["body"] if "body" in cols and row["body"] else title)[:1100]
                    cmd_id = f"legacy-imp-{plan_id[:12]}-ls-{key}"
                    cmd = {
                        "v": 1, "id": cmd_id, "project": target_project, "actor": actor,
                        "generation": generation, "kind": "knowledge.checkpoint", "at": at,
                        "body": {
                            "checkpoint_id": cp_id,
                            "title": title[:240],
                            "summary": summary,
                            "next_action": "Review imported historical lesson before applying to active work.",
                            "dependencies": [],
                            "assumptions": [f"Imported from legacy project {source_project}; unverified."],
                        },
                    }
                    events = runtime.submit(cmd, principal=dict(principal))
                    imported.append({"table": "institutional_lessons", "source_key": key, "target_id": cp_id, "events": len(events)})

        if "brief_revisions" in selected_tables and "brief_revisions" in tables:
            cols = {str(r[1]) for r in db.execute('PRAGMA table_info("brief_revisions")')}
            if {"project_id", "revision"} <= cols:
                rows = db.execute('SELECT * FROM "brief_revisions" WHERE project_id=? ORDER BY revision', (source_project,)).fetchall()
                for idx, row in enumerate(rows, start=1):
                    key = _row_key("brief_revisions", row, idx)
                    cp_id = f"legacy-brief-r{row['revision']}"
                    summary = str(row["body"] if "body" in cols and row["body"] else f"Legacy brief revision {row['revision']}")[:1100]
                    cmd_id = f"legacy-imp-{plan_id[:12]}-br-{key}"
                    cmd = {
                        "v": 1, "id": cmd_id, "project": target_project, "actor": actor,
                        "generation": generation, "kind": "knowledge.checkpoint", "at": at,
                        "body": {
                            "checkpoint_id": cp_id,
                            "title": f"Legacy brief revision {row['revision']}",
                            "summary": summary,
                            "next_action": "Confirm scope with owner before acting on imported brief.",
                            "dependencies": [],
                            "assumptions": [f"Historical brief from {source_project}."],
                        },
                    }
                    events = runtime.submit(cmd, principal=dict(principal))
                    imported.append({"table": "brief_revisions", "source_key": key, "target_id": cp_id, "events": len(events)})

    return {
        "plan_id": plan_id,
        "source_manifest_sha256": expected_sha,
        "imported_count": len(imported),
        "quarantined_count": len(skipped_quarantined),
        "dispatch_replayed": 0,
        "imported": imported,
        "quarantined": skipped_quarantined,
    }
