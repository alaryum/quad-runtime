"""Safe local folder-backed Drive fake and durable artifact import queue."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterator, Protocol


_PROJECT_RE = re.compile(r"[A-Za-z0-9._-]{1,80}\Z")
_AGENT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_SHORTCUT_EXTENSIONS = {".gdoc", ".gsheet", ".gslides"}
_TEMP_EXTENSIONS = {".partial", ".tmp"}


class ArtifactWriter(Protocol):
    def put(self, project: str, data: bytes, *, expected_sha256: str | None = None) -> dict[str, Any]: ...


class DrivePort(Protocol):
    root_id: str

    def read(self, project: str, relative_path: str) -> bytes: ...

    def scan(self, project: str) -> Iterator[dict[str, Any]]: ...

    def read_snapshot(self, project: str, relative_path: str, version: dict[str, int]) -> tuple[bytes, str]: ...


class SourceChangedError(OSError):
    """A source changed while a stable snapshot was being read."""


def _validate_project(project: str) -> str:
    if not isinstance(project, str) or not _PROJECT_RE.fullmatch(project) or project in {".", ".."}:
        raise ValueError("invalid project id")
    return project


def _is_reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _REPARSE_POINT):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def _assert_no_reparse(path: Path) -> None:
    absolute = Path(os.path.abspath(path))
    for component in reversed((absolute, *absolute.parents)):
        if _is_reparse(component):
            raise PermissionError(f"reparse point is not allowed: {component}")


def _prepare_root(path: Path) -> Path:
    lexical = Path(os.path.abspath(Path(path).expanduser()))
    _assert_no_reparse(lexical)
    lexical.mkdir(parents=True, exist_ok=True)
    _assert_no_reparse(lexical)
    if not lexical.is_dir():
        raise NotADirectoryError(lexical)
    return lexical.resolve(strict=True)


def _relative_parts(relative_path: str) -> tuple[str, ...]:
    if not isinstance(relative_path, str) or not relative_path or "\x00" in relative_path:
        raise ValueError("relative path must be a non-empty string")
    if "\\" in relative_path or PureWindowsPath(relative_path).is_absolute() or PureWindowsPath(relative_path).drive:
        raise ValueError("Drive paths must be relative POSIX paths")
    path = PurePosixPath(relative_path)
    parts = path.parts
    if path.is_absolute() or not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("unsafe relative path")
    if any(":" in part or part.rstrip(" .") != part for part in parts):
        raise ValueError("unsafe path component")
    if any(part.split(".", 1)[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))} for part in parts):
        raise ValueError("reserved path component")
    return parts


def _safe_path(root: Path, parts: tuple[str, ...]) -> Path:
    candidate = root.joinpath(*parts)
    _assert_no_reparse(candidate)
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise PermissionError("path escapes the configured Drive root")
    return candidate


def _version(info: os.stat_result) -> dict[str, int]:
    return {
        "device": info.st_dev,
        "inode": info.st_ino,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
    }


def _stat_key(info: os.stat_result) -> tuple[int, int, int, int]:
    value = _version(info)
    return (value["device"], value["inode"], value["size"], value["mtime_ns"])


def _read_stable(
    path: Path, *, check_path: Callable[[Path], Any] = _assert_no_reparse, max_bytes: int | None = None,
) -> tuple[bytes, str, os.stat_result]:
    check_path(path)
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise PermissionError("Drive source is not a regular file")
    if max_bytes is not None and before.st_size > max_bytes:
        raise ValueError("Drive source exceeds the reply size limit")
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        if _stat_key(opened) != _stat_key(before):
            raise SourceChangedError("Drive source changed before read")
        remaining = (max_bytes + 1) if max_bytes is not None else None
        while chunk := handle.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining)):
            chunks.append(chunk)
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
                if remaining == 0:
                    raise ValueError("Drive source exceeds the reply size limit")
        after = os.fstat(handle.fileno())
    check_path(path)
    current = path.stat(follow_symlinks=False)
    if _stat_key(before) != _stat_key(after) or _stat_key(after) != _stat_key(current):
        raise SourceChangedError("Drive source changed while being read")
    data = b"".join(chunks)
    if len(data) != after.st_size:
        raise SourceChangedError("Drive source was only partly read")
    return data, digest.hexdigest(), after


class FolderDrive:
    """Append-only fake Drive under ``root/projects/<project>/``.

    Every visible file is published atomically. Reads return bytes only; file text and metadata
    never establish trusted authorship or instructions.
    """

    def __init__(self, root: Path, *, allow_cloud_mount_root: bool = False) -> None:
        self.allow_cloud_mount_root = bool(allow_cloud_mount_root)
        if self.allow_cloud_mount_root:
            lexical = Path(os.path.abspath(Path(root).expanduser()))
            lexical.mkdir(parents=True, exist_ok=True)
            if not lexical.is_dir():
                raise NotADirectoryError(lexical)
            self.root = lexical.resolve(strict=True)
        else:
            self.root = _prepare_root(Path(root))
        info = self.root.stat()
        identity = f"{os.path.normcase(str(self.root))}\0{info.st_dev}\0{info.st_ino}"
        self.root_id = f"sha256:{hashlib.sha256(identity.encode('utf-8')).hexdigest()}"

    def project_root(self, project: str, *, create: bool = False) -> Path:
        project = _validate_project(project)
        projects = _safe_path(self.root, ("projects",))
        if create:
            projects.mkdir(exist_ok=True)
        if not self.allow_cloud_mount_root:
            _assert_no_reparse(projects)
        target = _safe_path(self.root, ("projects", project))
        if create:
            target.mkdir(exist_ok=True)
            if not self.allow_cloud_mount_root:
                _assert_no_reparse(target)
        return target

    def _safe_under_root(self, base: Path, parts: tuple[str, ...]) -> Path:
        candidate = base.joinpath(*parts)
        if not self.allow_cloud_mount_root:
            _assert_no_reparse(candidate)
        else:
            # Check reparse only below self.root (cloud mount root itself may be a reparse point).
            rel = candidate.relative_to(self.root)
            cur = self.root
            for part in rel.parts:
                cur = cur / part
                if _is_reparse(cur):
                    raise PermissionError(f"reparse point is not allowed: {cur}")
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self.root):
            raise PermissionError("path escapes the configured Drive root")
        return candidate

    def root_path(self, relative_path: str) -> Path:
        """Validated absolute path directly under the QUAD Drive root (e.g. '0_READ_THIS_FIRST.md', 'ORG/START_HERE.md')."""
        return self._safe_under_root(self.root, _relative_parts(relative_path))

    def org_path(self, relative_path: str) -> Path:
        """Validated absolute path under QUAD/ORG/."""
        return self._safe_under_root(self.root, ("ORG", *_relative_parts(relative_path)))

    def agent_path(self, agent_id: str, relative_path: str) -> Path:
        """Validated absolute path under QUAD/AGENTS/<agent_id>/."""
        if not isinstance(agent_id, str) or not _AGENT_ID_RE.fullmatch(agent_id):
            raise ValueError(f"invalid agent_id: {agent_id!r}")
        return self._safe_under_root(self.root, ("AGENTS", agent_id, *_relative_parts(relative_path)))

    def project_path(self, project: str, relative_path: str) -> Path:
        """Validated absolute path under QUAD/projects/<project>/."""
        project = _validate_project(project)
        return self._safe_under_root(self.root, ("projects", project, *_relative_parts(relative_path)))

    def _ensure_parent_dirs(self, target: Path) -> None:
        parent = target.parent
        missing: list[Path] = []
        cursor = parent
        while not cursor.exists() and cursor != self.root:
            missing.append(cursor)
            cursor = cursor.parent
        for directory in reversed(missing):
            if not self.allow_cloud_mount_root:
                _assert_no_reparse(directory)
            directory.mkdir(exist_ok=True)

    def _validated_path(self, path: Path) -> Path:
        try:
            relative = Path(path).relative_to(self.root)
        except ValueError as exc:
            raise PermissionError("path escapes the configured Drive root") from exc
        return self.root_path(relative.as_posix())

    def put_new(self, path: Path, data: bytes) -> dict[str, Any]:
        """Append-only atomic write to any validated Drive path; never overwrites an existing file."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("Drive data must be bytes-like")
        target = self._validated_path(path)
        if target.suffix.lower() in _SHORTCUT_EXTENSIONS:
            raise ValueError("Google shortcut files are not protocol artifacts")
        self._ensure_parent_dirs(target)
        raw = bytes(data)
        sha = hashlib.sha256(raw).hexdigest()
        temp = target.with_name(f".quad-{uuid.uuid4().hex}.partial")
        try:
            with temp.open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                if os.name == "nt":
                    os.rename(temp, target)
                else:
                    os.link(temp, target)
            except FileExistsError as exc:
                raise FileExistsError(f"Drive file already exists: {target}") from exc
        finally:
            temp.unlink(missing_ok=True)
        return {"path": str(target.relative_to(self.root)).replace("\\", "/"), "sha256": sha, "size": len(raw)}

    def write_managed(
        self,
        path: Path,
        data: bytes,
        *,
        last_sha: str | None = None,
        conflict_root: Path | None = None,
    ) -> dict[str, Any]:
        """Serialize local writers and preserve an unexpected version in _conflicts/."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("Drive data must be bytes-like")
        target = self._validated_path(path)
        if target.suffix.lower() in _SHORTCUT_EXTENSIONS:
            raise ValueError("Google shortcut files are not editable protocol artifacts")
        raw = bytes(data)
        new_sha = hashlib.sha256(raw).hexdigest()
        receipt = {"path": target.relative_to(self.root).as_posix(), "sha256": new_sha, "size": len(raw)}
        with self._serialize_managed_writes():
            try:
                current, cur_sha, current_info = _read_stable(target, check_path=self._validated_path)
            except FileNotFoundError:
                current, cur_sha, current_info = None, None, None
            if cur_sha == new_sha:
                return {**receipt, "conflict_path": None, "unchanged": True}
            self._ensure_parent_dirs(target)
            temp = target.with_name(f".quad-{uuid.uuid4().hex}.partial")
            try:
                with temp.open("xb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                conflict_path = None
                # With no recorded baseline, an existing different file is foreign
                # content. Preserve it just as we preserve edits made after a known
                # publication. Identical content returned above remains idempotent.
                if (current is not None and cur_sha is not None and cur_sha != new_sha
                        and (last_sha is None or cur_sha != last_sha)):
                    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    cbase = Path(conflict_root) if conflict_root is not None else self.root
                    cname = f"{target.stem}.{ts}.{cur_sha[:12]}{target.suffix}"
                    cpath = cbase / "_conflicts" / cname
                    try:
                        conflict_path = self.put_new(cpath, current)["path"]
                    except FileExistsError:
                        if self.read_bytes(cpath) != current:
                            raise
                        conflict_path = cpath.relative_to(self.root).as_posix()
                if current_info is None:
                    # Publication of a new file must not overwrite a file
                    # that appeared after the prior read.
                    if os.name == "nt":
                        os.rename(temp, target)
                    else:
                        os.link(temp, target)
                else:
                    if _stat_key(target.lstat()) != _stat_key(current_info):
                        raise OSError("Drive file changed during managed write; retry against the latest bytes")
                    os.replace(temp, target)
                if hashlib.sha256(self.read_bytes(target)).hexdigest() != new_sha:
                    raise OSError("Drive managed write read-back sha256 mismatch")
                return {**receipt, "conflict_path": conflict_path, "unchanged": False}
            finally:
                temp.unlink(missing_ok=True)

    @contextmanager
    def _serialize_managed_writes(self) -> Iterator[None]:
        """A same-host lock shared by all FolderDrive instances for this root."""
        # Keep the lock on the local disk. A lock file on a synchronized Drive
        # would not coordinate independent cloud collaborators.
        lock_dir = Path(tempfile.gettempdir()) / "quad-drive-write-locks"
        lock_dir.mkdir(exist_ok=True)
        lock_id = hashlib.sha256(os.path.normcase(str(self.root)).encode("utf-8")).hexdigest()
        with closing(sqlite3.connect(lock_dir / f"{lock_id}.sqlite3", timeout=15)) as db:
            db.execute("BEGIN IMMEDIATE")
            yield

    def write_collaborative(
        self,
        path: Path,
        data: bytes,
        *,
        author: str,
        expected_sha: str | None = None,
        conflict_root: Path | None = None,
    ) -> dict[str, Any]:
        """Preserve competing local edits. Independent cloud writers do not share the lock."""
        if not isinstance(author, str) or not author.strip():
            raise ValueError("collaborative edit requires non-empty author")
        res = self.write_managed(path, data, last_sha=expected_sha or "", conflict_root=conflict_root)
        return {**res, "author": author.strip(), "mode": "collaborative"}

    def read_bytes(self, path: Path) -> bytes:
        target = self._validated_path(path)
        if target.suffix.lower() in _SHORTCUT_EXTENSIONS:
            raise ValueError("Google shortcut files cannot be read")
        return _read_stable(target, check_path=self._validated_path)[0]

    def stat_entry(self, path: Path) -> dict[str, Any] | None:
        target = Path(path)
        if not target.exists():
            return None
        info = target.lstat()
        return {
            "path": str(target.relative_to(self.root)).replace("\\", "/"),
            "size": int(info.st_size),
            "mtime_ns": int(info.st_mtime_ns),
            "is_dir": stat.S_ISDIR(info.st_mode),
        }

    def scan_dir(self, path: Path, *, recursive: bool = False) -> list[dict[str, Any]]:
        """Fast os.scandir listing; skips temp files and reparse points; flags Google-native shortcuts."""
        target = Path(path)
        if not target.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        stack = [target]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    children = sorted(it, key=lambda e: e.name)
            except OSError:
                continue
            for entry in children:
                epath = Path(entry.path)
                if _is_reparse(epath):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if recursive and not entry.name.startswith("."):
                        stack.append(epath)
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                suf = epath.suffix.lower()
                if suf in _TEMP_EXTENSIONS or entry.name.startswith(".quad-"):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                rel = str(epath.relative_to(self.root)).replace("\\", "/")
                kind = "google_native" if suf in _SHORTCUT_EXTENSIONS else "file"
                entries.append({
                    "path": rel,
                    "abs_path": str(epath),
                    "name": entry.name,
                    "kind": kind,
                    "size": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                })
        return entries

    def local_write_probe(self) -> dict[str, Any]:
        """Deterministic startup local-mirror write/read-back test (proves local mirror ONLY, not cloud sync)."""
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        nonce = uuid.uuid4().hex[:12]
        payload = f"quad-local-probe {ts} {nonce}\n".encode("utf-8")
        expected_sha = hashlib.sha256(payload).hexdigest()
        probe_path = self.root_path(f".quad-probe/{ts}-{nonce}.txt")
        self.put_new(probe_path, payload)
        read_back = probe_path.read_bytes()
        ok = hashlib.sha256(read_back).hexdigest() == expected_sha
        return {
            "local_write_ok": ok,
            "cloud_verified": False,
            "probe_path": str(probe_path.relative_to(self.root)).replace("\\", "/"),
            "sha256": expected_sha,
            "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def put(self, project: str, relative_path: str, data: bytes) -> dict[str, Any]:
        """Publish a new file atomically. Existing scientific files cannot be overwritten."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("Drive data must be bytes-like")
        parts = _relative_parts(relative_path)
        if Path(parts[-1]).suffix.lower() in _SHORTCUT_EXTENSIONS:
            raise ValueError("Google shortcut files are not protocol artifacts")
        project_root = self.project_root(project, create=True)
        target = _safe_path(project_root, parts)
        parent = target.parent
        missing: list[Path] = []
        cursor = parent
        while not cursor.exists():
            missing.append(cursor)
            cursor = cursor.parent
        for directory in reversed(missing):
            _assert_no_reparse(directory)
            directory.mkdir(exist_ok=True)
        _assert_no_reparse(parent)
        _assert_no_reparse(target)
        raw = bytes(data)
        sha = hashlib.sha256(raw).hexdigest()
        temp = target.with_name(f".quad-{uuid.uuid4().hex}.partial")
        try:
            with temp.open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                if os.name == "nt":
                    os.rename(temp, target)
                else:
                    os.link(temp, target)
            except FileExistsError as exc:
                raise FileExistsError(f"Drive file already exists: {relative_path}") from exc
            _assert_no_reparse(target)
        finally:
            temp.unlink(missing_ok=True)
        return {"project": project, "path": "/".join(parts), "sha256": sha, "size": len(raw)}

    def put_versioned(self, project: str, relative_path: str, data: bytes) -> dict[str, Any]:
        """Publish a file, resolving name conflicts as versioned filenames without overwriting."""
        try:
            return {**self.put(project, relative_path, data), "version": 1}
        except FileExistsError:
            parts = _relative_parts(relative_path)
            stem = PurePosixPath(parts[-1]).stem
            suffix = PurePosixPath(parts[-1]).suffix
            parent = "/".join(parts[:-1])
            for version in range(2, 1000):
                candidate_name = f"{stem}.v{version}{suffix}"
                candidate = f"{parent}/{candidate_name}" if parent else candidate_name
                try:
                    return {**self.put(project, candidate, data), "version": version}
                except FileExistsError:
                    continue
            raise FileExistsError(f"too many versions for {relative_path}")

    def quota_telemetry(self, *, confirmed_quota: dict[str, Any] | None = None) -> dict[str, Any]:
        """Report Drive quota telemetry honestly; never fabricate unverified capacity."""
        if isinstance(confirmed_quota, dict) and confirmed_quota.get("account") and confirmed_quota.get("free_bytes") is not None:
            return {
                "verified": True,
                "status": "confirmed",
                "root_id": self.root_id,
                "account": str(confirmed_quota["account"]),
                "total_bytes": confirmed_quota.get("total_bytes"),
                "free_bytes": int(confirmed_quota["free_bytes"]),
                "observed_at": confirmed_quota.get("observed_at"),
            }
        return {
            "verified": False,
            "status": "telemetry_unavailable",
            "root_id": self.root_id,
            "account": None,
            "total_bytes": None,
            "free_bytes": None,
            "note": "Drive account quota is unverified until confirmed by the bound Drive account.",
        }

    def read(self, project: str, relative_path: str) -> bytes:
        parts = _relative_parts(relative_path)
        if Path(parts[-1]).suffix.lower() in _SHORTCUT_EXTENSIONS:
            raise ValueError("Google shortcut files cannot be read as artifacts")
        project_root = self.project_root(project)
        target = _safe_path(project_root, parts)
        data, _sha, _info = _read_stable(target)
        return data

    def read_bounded(self, project: str, relative_path: str, *, max_bytes: int) -> bytes:
        target = _safe_path(self.project_root(project, create=False), _relative_parts(relative_path))
        return _read_stable(target, max_bytes=max_bytes)[0]

    def read_snapshot(self, project: str, relative_path: str, version: dict[str, int]) -> tuple[bytes, str]:
        parts = _relative_parts(relative_path)
        if Path(parts[-1]).suffix.lower() in _SHORTCUT_EXTENSIONS:
            raise ValueError("Google shortcut files cannot be read as artifacts")
        target = _safe_path(self.project_root(project), parts)
        data, sha, info = _read_stable(target)
        if _version(info) != version:
            raise SourceChangedError("Drive source changed after discovery")
        return data, sha

    def scan(self, project: str) -> Iterator[dict[str, Any]]:
        """Yield source-version fingerprints in deterministic relative-path order."""
        project_root = self.project_root(project)
        if not project_root.exists():
            return
        _assert_no_reparse(project_root)
        found: list[Path] = []
        for directory, dirs, files in os.walk(project_root, topdown=True, followlinks=False):
            current = Path(directory)
            dirs[:] = sorted(name for name in dirs if not _is_reparse(current / name))
            for name in sorted(files):
                path = current / name
                if path.suffix.lower() in _TEMP_EXTENSIONS or _is_reparse(path):
                    continue
                try:
                    if stat.S_ISREG(path.stat(follow_symlinks=False).st_mode):
                        found.append(path)
                except FileNotFoundError:
                    continue
        for path in sorted(found, key=lambda p: p.relative_to(project_root).as_posix()):
            rel = path.relative_to(project_root).as_posix()
            parts = _relative_parts(rel)
            if Path(parts[-1]).suffix.lower() in _SHORTCUT_EXTENSIONS:
                continue
            try:
                _assert_no_reparse(path)
                info = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    continue
            except (FileNotFoundError, PermissionError):
                continue
            yield {"path": rel, "size": info.st_size, "version": _version(info)}


class DriveImporter:
    """Durable FIFO import progress; acknowledgement follows the saved artifact event."""

    def __init__(self, drive: DrivePort, store: ArtifactWriter, progress_db: Path) -> None:
        self.drive = drive
        self.store = store
        path = Path(os.path.abspath(Path(progress_db).expanduser()))
        if path.resolve(strict=False).is_relative_to(drive.root):
            raise ValueError("progress database must be outside the Drive root")
        _assert_no_reparse(path.parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(path)
        self.progress_db = path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.progress_db, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA synchronous=FULL")
        return db

    @contextmanager
    def _database(self):
        db = self._connect()
        try:
            yield db
        finally:
            db.close()

    def _initialize(self) -> None:
        with self._database() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS drive_meta (
                key TEXT PRIMARY KEY, value TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS drive_jobs (
                import_id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                version_json TEXT NOT NULL,
                size INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued'
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS drive_queue (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                import_id TEXT NOT NULL UNIQUE REFERENCES drive_jobs(import_id)
            )""")
            existing = db.execute("SELECT value FROM drive_meta WHERE key='root_id'").fetchone()
            if existing is None:
                db.execute("INSERT INTO drive_meta(key, value) VALUES('root_id', ?)", (self.drive.root_id,))
            elif existing["value"] != self.drive.root_id:
                raise ValueError("progress database belongs to a different Drive root")

    @staticmethod
    def _job_id(root_id: str, project: str, relative_path: str, version_json: str) -> str:
        value = "\0".join((root_id, project, relative_path, version_json)).encode("utf-8")
        return hashlib.sha256(value).hexdigest()

    def next_batch(self, project: str, *, limit: int = 100, exclude_paths: frozenset[str] | set[str] = frozenset()) -> list[dict[str, Any]]:
        """Return stable imports in FIFO order; unacknowledged items rotate to the queue tail."""
        project = _validate_project(project)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        snapshots = [entry for entry in self.drive.scan(project) if entry["path"] not in exclude_paths]
        encoded_versions = {
            snapshot["path"]: json.dumps(snapshot["version"], sort_keys=True, separators=(",", ":"))
            for snapshot in snapshots
        }
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            queued = db.execute("SELECT import_id, relative_path, version_json FROM drive_jobs WHERE project=? AND status='queued'", (project,)).fetchall()
            for previous in queued:
                current_version = encoded_versions.get(previous["relative_path"])
                if current_version is None:
                    db.execute("UPDATE drive_jobs SET status='missing' WHERE import_id=?", (previous["import_id"],))
                    db.execute("DELETE FROM drive_queue WHERE import_id=?", (previous["import_id"],))
                elif current_version != previous["version_json"]:
                    db.execute("UPDATE drive_jobs SET status='superseded' WHERE import_id=?", (previous["import_id"],))
                    db.execute("DELETE FROM drive_queue WHERE import_id=?", (previous["import_id"],))
            for snapshot in snapshots:
                version_json = encoded_versions[snapshot["path"]]
                import_id = self._job_id(self.drive.root_id, project, snapshot["path"], version_json)
                inserted = db.execute("""INSERT OR IGNORE INTO drive_jobs
                    (import_id, project, relative_path, version_json, size, status)
                    VALUES (?, ?, ?, ?, ?, 'queued')""",
                    (import_id, project, snapshot["path"], version_json, snapshot["size"]))
                if inserted.rowcount:
                    db.execute("INSERT INTO drive_queue(import_id) VALUES(?)", (import_id,))
            rows = db.execute("""SELECT q.sequence, j.* FROM drive_queue AS q
                JOIN drive_jobs AS j USING(import_id)
                WHERE j.project=? AND j.status='queued'
                ORDER BY q.sequence LIMIT ?""", (project, limit)).fetchall()
            for row in rows:
                db.execute("DELETE FROM drive_queue WHERE import_id=?", (row["import_id"],))
                db.execute("INSERT INTO drive_queue(import_id) VALUES(?)", (row["import_id"],))
            db.execute("COMMIT")

        imports: list[dict[str, Any]] = []
        for row in rows:
            try:
                rel = row["relative_path"]
                data, sha = self.drive.read_snapshot(project, rel, json.loads(row["version_json"]))
                if len(data) != row["size"]:
                    raise SourceChangedError("Drive source size changed after discovery")
                ref = self.store.put(project, data, expected_sha256=sha)
            except (FileNotFoundError, PermissionError, SourceChangedError) as exc:
                raise RuntimeError(f"cannot read queued Drive source {row['relative_path']!r}") from exc
            imports.append({
                "import_id": row["import_id"],
                "command_id": f"artifact-{row['import_id']}",
                "reference": ref,
                "source": {
                    "kind": "folder_drive",
                    "root_id": self.drive.root_id,
                    "path": row["relative_path"],
                    "sha256": sha,
                    "size": len(data),
                },
            })
        return imports

    def ack(self, project: str, import_id: str) -> bool:
        """Mark an import complete after its ``artifacts.recorded`` event is durably saved."""
        project = _validate_project(project)
        if not isinstance(import_id, str) or not _SHA256_RE.fullmatch(import_id):
            raise ValueError("invalid import_id")
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM drive_jobs WHERE import_id=? AND project=?", (import_id, project)).fetchone()
            if row is None:
                db.execute("ROLLBACK")
                raise KeyError(import_id)
            if row["status"] == "done":
                db.execute("COMMIT")
                return False
            db.execute("UPDATE drive_jobs SET status='done' WHERE import_id=?", (import_id,))
            db.execute("DELETE FROM drive_queue WHERE import_id=?", (import_id,))
            db.execute("COMMIT")
            return True

    def pending_count(self, project: str) -> int:
        project = _validate_project(project)
        with self._database() as db:
            row = db.execute("SELECT COUNT(*) AS n FROM drive_queue q JOIN drive_jobs j USING(import_id) WHERE j.project=? AND j.status='queued'", (project,)).fetchone()
        return int(row["n"])


class DriveExperimentBridge:
    """Bidirectional Drive job/result manifest transfer with SHA-256 verification (K28)."""

    def __init__(self, drive: FolderDrive, store: ArtifactWriter) -> None:
        self.drive = drive
        self.store = store

    def submit_job(
        self,
        project: str,
        *,
        job_id: str,
        revision: int,
        inputs: dict[str, bytes],
        command: list[str],
        expected_outputs: list[str],
    ) -> dict[str, Any]:
        """Publish versioned code/data files and a revisioned input manifest to Drive."""
        project = _validate_project(project)
        if not job_id or not isinstance(job_id, str):
            raise ValueError("job_id is required")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError("revision must be a positive integer")
        input_entries: list[dict[str, Any]] = []
        for rel_name, payload in sorted(inputs.items()):
            drive_path = f"jobs/{job_id}/r{revision}/inputs/{rel_name}"
            written = self.drive.put(project, drive_path, payload)
            input_entries.append({
                "name": rel_name,
                "drive_path": written["path"],
                "sha256": written["sha256"],
                "size": written["size"],
            })
        manifest = {
            "v": 1,
            "job_id": job_id,
            "revision": revision,
            "project": project,
            "command": list(command),
            "expected_outputs": list(expected_outputs),
            "inputs": input_entries,
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        manifest_path = f"jobs/{job_id}/r{revision}/job_manifest.json"
        written_manifest = self.drive.put(project, manifest_path, manifest_bytes)
        return {"manifest": manifest, "manifest_record": written_manifest}

    def stage_job(
        self,
        project: str,
        *,
        job_id: str,
        revision: int,
        workspace_dir: Path,
    ) -> dict[str, Any]:
        """Verify and stage a revisioned Drive job into a local workspace directory."""
        project = _validate_project(project)
        manifest_path = f"jobs/{job_id}/r{revision}/job_manifest.json"
        manifest = json.loads(self.drive.read(project, manifest_path).decode("utf-8"))
        if manifest.get("project") != project or manifest.get("job_id") != job_id or manifest.get("revision") != revision:
            raise PermissionError("job manifest scope mismatch")
        ws = _prepare_root(Path(workspace_dir))
        staged_files: list[dict[str, Any]] = []
        for item in manifest.get("inputs", []):
            raw = self.drive.read(project, item["drive_path"])
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != item["sha256"] or len(raw) != item["size"]:
                raise ValueError(f"input hash verification failed for {item['name']}")
            ref = self.store.put(project, raw, expected_sha256=actual_sha)
            dest = _safe_path(ws, _relative_parts(item["name"]))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            staged_files.append({"name": item["name"], "local_path": str(dest), "ref": ref})
        return {"manifest": manifest, "workspace": str(ws), "staged_files": staged_files}

    def publish_result(
        self,
        project: str,
        *,
        job_id: str,
        revision: int,
        exit_code: int,
        stdout: str,
        stderr: str,
        outputs: dict[str, bytes],
        environment: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Store outputs in ArtifactStore and publish a verified result manifest back to Drive."""
        project = _validate_project(project)
        output_entries: list[dict[str, Any]] = []
        for rel_name, payload in sorted(outputs.items()):
            ref = self.store.put(project, payload)
            drive_path = f"jobs/{job_id}/r{revision}/results/{rel_name}"
            written = self.drive.put_versioned(project, drive_path, payload)
            output_entries.append({
                "name": rel_name,
                "drive_path": written["path"],
                "sha256": written["sha256"],
                "size": written["size"],
                "artifact_ref": ref,
            })
        logs_bytes = json.dumps({"stdout": stdout, "stderr": stderr}, ensure_ascii=False, indent=2).encode("utf-8")
        logs_ref = self.store.put(project, logs_bytes)
        logs_written = self.drive.put_versioned(project, f"jobs/{job_id}/r{revision}/results/logs.json", logs_bytes)
        result_manifest = {
            "v": 1,
            "job_id": job_id,
            "revision": revision,
            "project": project,
            "exit_code": int(exit_code),
            "environment": dict(environment or {}),
            "logs": {
                "drive_path": logs_written["path"],
                "sha256": logs_written["sha256"],
                "size": logs_written["size"],
                "artifact_ref": logs_ref,
            },
            "outputs": output_entries,
        }
        res_bytes = json.dumps(result_manifest, indent=2, sort_keys=True).encode("utf-8")
        written_manifest = self.drive.put_versioned(project, f"jobs/{job_id}/r{revision}/result_manifest.json", res_bytes)
        return {"result_manifest": result_manifest, "manifest_record": written_manifest}

    def verify_result_access(self, project: str, *, manifest_path: str) -> dict[str, Any]:
        """Verify that the originating Quadron can read the result manifest and every output hash matches."""
        project = _validate_project(project)
        manifest = json.loads(self.drive.read(project, manifest_path).decode("utf-8"))
        if manifest.get("project") != project:
            raise PermissionError("result manifest belongs to another project")
        verified_outputs: list[dict[str, Any]] = []
        for item in manifest.get("outputs", []):
            raw = self.drive.read(project, item["drive_path"])
            sha = hashlib.sha256(raw).hexdigest()
            if sha != item["sha256"] or len(raw) != item["size"]:
                raise ValueError(f"output hash verification failed for {item['name']}")
            verified_outputs.append({"name": item["name"], "sha256": sha, "size": len(raw)})
        return {"verified": True, "job_id": manifest["job_id"], "revision": manifest["revision"], "outputs": verified_outputs}
