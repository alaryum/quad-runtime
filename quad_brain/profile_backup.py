"""Verified backup of runtime state, artifacts, and local reply evidence."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from .artifacts import ArtifactStore, _assert_no_reparse, _reply_fallback_path, _safe_child, validate_project
from .runtime import Runtime

PROFILE_MANIFEST = "profile_backup_manifest.json"
_RUNTIME_MANIFEST = "backup_manifest.json"
_ARTIFACT_MANIFEST = ArtifactStore._BACKUP_MANIFEST
_PROFILE_REPLIES = Path("engine_io") / "replies"
_SUPPORT_REPLIES = Path("replies")
_REPLY_NAME = re.compile(r"[0-9a-f]{64}\.txt\Z")


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_verified(source: Path, output: Path, digest: str, size: int) -> None:
    _assert_no_reparse(output)
    if ArtifactStore._copy_file(source, output) != (digest, size):
        raise OSError(f"support file copy verification failed: {source.name}")


def _backup_reply_files(root: Path, projects: list[str], support: Path) -> dict[str, dict[str, Any]]:
    _assert_no_reparse(root)
    if not root.exists():
        return {}
    if not root.is_dir():
        raise NotADirectoryError(root)
    scoped_projects = []
    for project in projects:
        try:
            scoped_projects.append(validate_project(project))
        except ValueError:
            continue  # A runtime project with this ID cannot have scoped reply files.
    manifest = {}
    for source in sorted(root.iterdir()):
        _assert_no_reparse(source)
        if not _REPLY_NAME.fullmatch(source.name):
            continue
        if not source.is_file():
            raise ValueError(f"reply archive entry is not a regular file: {source.name}")
        digest, size = ArtifactStore._hash_file(source)
        project = next((p for p in scoped_projects if _reply_fallback_path(root, p, digest).name == source.name), None)
        if project is None:
            continue  # Legacy unscoped names and files without a matching profile project grant no access.
        relative = _SUPPORT_REPLIES / source.name
        _copy_verified(source, support / relative, digest, size)
        manifest[relative.as_posix()] = {"sha256": digest, "size": size, "reply_project": project}
    return manifest


def backup_profile(
    runtime: Runtime, store: ArtifactStore, dest_dir: str | Path,
    *, support_files: Mapping[str, str | Path] | None = None,
    reply_archive_root: str | Path | None = None,
) -> dict[str, Any]:
    """Back up the runtime DB first, then immutable artifacts and scoped reply files.

    Reply files default to the engine's standard directory beside the profile DB.
    A caller backing up a scratch DB snapshot can supply the original reply directory.
    Custom engine I/O directories are outside automatic discovery.
    """
    target = Path(os.path.abspath(Path(dest_dir)))
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError("profile backup destination must be empty")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".s-", dir=target.parent))
    try:
        runtime_meta = runtime.backup_to(stage / "runtime")
        artifact_meta = store.backup_to(stage / "artifacts")
        reply_root = (Path(reply_archive_root) if reply_archive_root is not None
                      else Path(runtime.db_path).parent / _PROFILE_REPLIES)
        support_root = stage / "support"
        support_manifest = _backup_reply_files(reply_root, runtime_meta["projects"], support_root)
        for relative, source_value in sorted((support_files or {}).items()):
            rel = Path(relative)
            if rel.anchor or not rel.parts or any(part in {"", ".", ".."} for part in rel.parts):
                raise ValueError(f"invalid support file path: {relative!r}")
            source = Path(source_value)
            _assert_no_reparse(source)
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"support file is missing or unsafe: {relative}")
            raw_sha, raw_size = ArtifactStore._hash_file(source)
            _copy_verified(source, _safe_child(support_root, rel), raw_sha, raw_size)
            support_manifest[rel.as_posix()] = {"sha256": raw_sha, "size": raw_size}
        manifest = {
            "v": 1,
            "kind": "quad-profile-backup",
            "runtime_manifest_sha256": _file_sha(stage / "runtime" / _RUNTIME_MANIFEST),
            "artifact_manifest_sha256": _file_sha(stage / "artifacts" / _ARTIFACT_MANIFEST),
            "runtime_db_sha256": runtime_meta["sha256"],
            "artifact_file_count": artifact_meta["file_count"],
            "artifact_catalog_items": artifact_meta["catalog"]["items"],
            "support_files": support_manifest,
        }
        path = stage / PROFILE_MANIFEST
        tmp = stage / f".{PROFILE_MANIFEST}.tmp"
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        if target.exists():
            target.rmdir()  # It was checked empty above; atomic publication replaces it.
        os.replace(stage, target)
        return {**manifest, "manifest_path": str(target / PROFILE_MANIFEST), "backup_path": str(target)}
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def restore_profile(
    backup_dir: str | Path,
    restore_dir: str | Path,
    domains: Mapping[str, Any],
    *,
    clock: Callable[[], datetime] | None = None,
) -> tuple[Runtime, ArtifactStore, dict[str, Any]]:
    """Verify the top-level binding and both parts, then restore into ``restore_dir``.

    The runtime DB and artifacts are restored together with the engine's scoped reply files.
    """
    base = Path(os.path.abspath(Path(backup_dir)))
    manifest_path = base / PROFILE_MANIFEST
    _assert_no_reparse(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("v") != 1 or manifest.get("kind") != "quad-profile-backup":
        raise ValueError("profile backup manifest is malformed")
    support_manifest = manifest.get("support_files", {})
    if not isinstance(support_manifest, dict):
        raise ValueError("profile backup support file manifest is malformed")
    allowed = {PROFILE_MANIFEST, "runtime", "artifacts"}
    if support_manifest:
        allowed.add("support")
    if {p.name for p in base.iterdir()} != allowed:
        raise ValueError("profile backup contains missing or unexpected top-level entries")
    runtime_manifest = base / "runtime" / _RUNTIME_MANIFEST
    artifact_manifest = base / "artifacts" / _ARTIFACT_MANIFEST
    for path, key in ((runtime_manifest, "runtime_manifest_sha256"), (artifact_manifest, "artifact_manifest_sha256")):
        if not path.is_file() or _file_sha(path) != manifest.get(key):
            raise ValueError(f"profile backup binding failed verification: {key}")
    # Verify both parts completely before creating anything in restore_dir.
    ArtifactStore.verify_backup(base / "artifacts")
    support_root = base / "support"
    _assert_no_reparse(support_root)
    actual_support = set()
    if support_root.exists():
        for path in support_root.rglob("*"):
            _assert_no_reparse(path)
            if path.is_file():
                actual_support.add(path.relative_to(support_root).as_posix())
    if actual_support != set(support_manifest):
        raise ValueError("profile backup support file set does not match its manifest")
    rt_manifest = json.loads(runtime_manifest.read_text(encoding="utf-8"))
    runtime_db = base / "runtime" / str(rt_manifest["db_file"])
    if Path(rt_manifest["db_file"]).name != rt_manifest["db_file"] or not runtime_db.is_file():
        raise ValueError("runtime backup database is missing")
    if _file_sha(runtime_db) != manifest.get("runtime_db_sha256"):
        raise ValueError("runtime backup database does not match the profile binding")
    reply_files = []
    for relative, metadata in support_manifest.items():
        rel = Path(relative)
        path = _safe_child(support_root, rel)
        if (rel.anchor or any(part in {"", ".", ".."} for part in rel.parts)
                or not isinstance(metadata, dict) or not path.is_file()
                or ArtifactStore._hash_file(path) != (metadata.get("sha256"), metadata.get("size"))):
            raise ValueError(f"profile backup support file failed verification: {relative}")
        if "reply_project" in metadata:
            project = metadata["reply_project"]
            digest = metadata["sha256"]
            if (not isinstance(project, str) or project not in rt_manifest.get("projects", [])
                    or rel.parent != _SUPPORT_REPLIES
                    or _reply_fallback_path(path.parent, project, digest).name != rel.name):
                raise ValueError(f"profile backup reply scope failed verification: {relative}")
            reply_files.append((path, digest, metadata["size"]))
    dest = Path(os.path.abspath(Path(restore_dir)))
    _assert_no_reparse(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError("profile restore destination must be empty")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        for source, digest, size in reply_files:
            output = _safe_child(dest, _PROFILE_REPLIES / source.name)
            _copy_verified(source, output, digest, size)
        store = ArtifactStore.verify_and_restore(base / "artifacts", dest / "artifacts")
        runtime, _rt = Runtime.verify_and_open_backup(base / "runtime", dest / "profile.sqlite3", domains, clock=clock)
        fenced = _fence_restored_outbox(dest / "profile.sqlite3")
    except BaseException:
        # Leave the (verified-empty) destination empty again so a retry can proceed.
        for child in list(dest.iterdir()):
            try:
                shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
            except OSError:
                pass  # never mask the original failure
        raise
    return runtime, store, {**manifest, "restored_outbox": fenced,
                            "restored_reply_count": len(reply_files),
                            "support_files_location": str(support_root) if support_manifest else None}


def _fence_restored_outbox(db_path: Path) -> dict[str, int]:
    """A backup is a past point in time: outbox rows queued or in flight then may have been sent
    since. Never let a restored profile send them again: queued rows are withdrawn and in-flight
    rows become ``uncertain`` (reconciliation, not resend). Their dispatches time out and the
    organization re-plans from the restored state."""
    conn = sqlite3.connect(str(db_path))
    try:
        with conn as db:  # commits; the explicit close below releases the file (Windows)
            return _fence_outbox_rows(db)
    finally:
        conn.close()


def _fence_outbox_rows(db: sqlite3.Connection) -> dict[str, int]:
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='source_config'").fetchone():
        db.execute("CREATE TABLE IF NOT EXISTS source_restore_fence(project TEXT PRIMARY KEY)")
        db.execute("INSERT OR IGNORE INTO source_restore_fence SELECT project FROM source_config")
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='carrier_jobs'").fetchone():
        return {"withdrawn": 0, "uncertain": 0}
    withdrawn = db.execute("UPDATE carrier_jobs SET state='cancelled', outcome='RESTORED_FROM_BACKUP' "
                           "WHERE state='queued'").rowcount
    uncertain = db.execute("UPDATE carrier_jobs SET state='uncertain', outcome='RESTORED_FROM_BACKUP' "
                           "WHERE state IN ('in_flight_send','in_flight_poll','in_flight_reconcile')").rowcount
    return {"withdrawn": int(withdrawn), "uncertain": int(uncertain)}


__all__ = ["backup_profile", "restore_profile", "PROFILE_MANIFEST", "main"]


def main(argv: list[str] | None = None) -> int:
    """Restore a verified bundle into a fresh local directory without reconnecting Drive."""
    parser = argparse.ArgumentParser(
        description="Restore a verified QUAD runtime and artifact backup into a new/empty directory."
    )
    parser.add_argument("--backup-dir", required=True, help="directory containing profile_backup_manifest.json")
    parser.add_argument("--restore-dir", required=True, help="new or empty local directory for restored profile data")
    args = parser.parse_args(argv)
    try:
        from importlib import import_module
        from .ui.composition import DOMAIN_MODULES

        domains = {name: import_module(module) for name, module in DOMAIN_MODULES.items()}
        runtime, store, report = restore_profile(args.backup_dir, args.restore_dir, domains)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        print(f"Profile restore failed: {exc}", file=sys.stderr)
        return 2
    support_location = report.get("support_files_location")
    result = {
        "status": "restored",
        "profile_db": str(runtime.db_path),
        "artifact_root": str(store.root),
        "restored_outbox": report.get("restored_outbox", {}),
        "support_files": {
            "retained_in_backup": support_location,
            "copied_into_restored_profile": bool(report["restored_reply_count"]),
            "restored_reply_count": report["restored_reply_count"],
            "drive_reconnected": False,
            "note": ("Support files such as drive.json and transfer settings remain in the verified backup; "
                     "inspect and apply them manually only after reviewing their contents." if support_location else
                     "This backup contains no retained support files."),
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
