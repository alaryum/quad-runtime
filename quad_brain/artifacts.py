"""Content-addressed local bytes and deterministic artifact domain transitions."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
import os
import re
import sqlite3
import stat
import uuid
import zlib
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


_PROJECT_RE = re.compile(r"[A-Za-z0-9._-]{1,80}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_COMPACT_ZLIB = b"QAC1Z"
_COMPACT_RAW = b"QAC1R"
_COMPACT_CHUNK_SIZE = 64 * 1024
_COMPACT_CATALOG = "compact_catalog.sqlite3"


def validate_project(project: str) -> str:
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


def _assert_no_reparse(path: Path, *, include_missing: bool = True) -> None:
    """Reject links in every existing component, including Windows junctions."""
    absolute = Path(os.path.abspath(path))
    for component in reversed((absolute, *absolute.parents)):
        if _is_reparse(component):
            raise PermissionError(f"reparse point is not allowed: {component}")
        if not include_missing and not component.exists():
            continue


def _prepare_root(path: Path) -> Path:
    lexical = Path(os.path.abspath(Path(path).expanduser()))
    _assert_no_reparse(lexical)
    lexical.mkdir(parents=True, exist_ok=True)
    _assert_no_reparse(lexical)
    if not lexical.is_dir():
        raise NotADirectoryError(lexical)
    return lexical.resolve(strict=True)


def _safe_child(root: Path, relative: Path) -> Path:
    candidate = root.joinpath(relative)
    # Check the lexical path before resolve so internal links are rejected too.
    _assert_no_reparse(candidate)
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise PermissionError("path escapes the configured root")
    return candidate


def _validate_ref(ref: Mapping[str, Any], project: str) -> dict[str, Any]:
    if not isinstance(ref, Mapping):
        raise ValueError("artifact ref must be an object")
    sha = ref.get("sha256")
    size = ref.get("size")
    ref_project = ref.get("project")
    artifact_id = ref.get("id")
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        raise ValueError("artifact sha256 must be 64 lowercase hexadecimal characters")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("artifact size must be a non-negative integer")
    if ref_project != project:
        raise ValueError("artifact project must match command project")
    if artifact_id != f"sha256:{sha}":
        raise ValueError("artifact id must match its sha256")
    return {"id": artifact_id, "sha256": sha, "size": size, "project": project}


class ArtifactStore:
    """Immutable SHA-256 byte store. Project identity lives in every returned ref."""

    def __init__(self, root: Path) -> None:
        self.root = _prepare_root(Path(root))
        self.objects = self.root / "objects"
        # Compact objects live separately so the legacy raw object layout never changes.
        self.compact_objects = self.root / "compact_objects"
        self.compact_catalog = self.root / _COMPACT_CATALOG
        self.project_refs = self.root / "project_refs"
        _assert_no_reparse(self.objects)
        self.objects.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(self.objects)
        _assert_no_reparse(self.compact_objects)
        self.compact_objects.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(self.compact_objects)
        _assert_no_reparse(self.project_refs)
        self.project_refs.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(self.project_refs)
        with self._catalog_connection() as connection:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS compact_projects ("
                "project_id INTEGER PRIMARY KEY, project TEXT NOT NULL UNIQUE)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS compact_items ("
                "project_id INTEGER NOT NULL, sha256 BLOB NOT NULL, size INTEGER NOT NULL, "
                "payload BLOB NOT NULL, PRIMARY KEY (project_id, sha256)) WITHOUT ROWID"
            )
            connection.commit()

    @contextmanager
    def _catalog_connection(self) -> Iterator[sqlite3.Connection]:
        _assert_no_reparse(self.compact_catalog)
        connection = sqlite3.connect(self.compact_catalog, timeout=30.0)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA synchronous=FULL")
        try:
            yield connection
        finally:
            connection.close()

    def _project_marker(self, project: str, sha256: str) -> Path:
        pdir = self.project_refs / validate_project(project)
        _assert_no_reparse(pdir)
        pdir.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(pdir)
        return _safe_child(self.project_refs, Path(project) / sha256)

    def _object_path(self, sha256: str) -> Path:
        if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
            raise ValueError("invalid sha256")
        directory = self.objects / sha256[:2]
        _assert_no_reparse(directory)
        directory.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(directory)
        if not directory.is_dir():
            raise RuntimeError(f"artifact shard directory was not created: {directory}")
        return _safe_child(self.objects, Path(sha256[:2]) / sha256)

    def _compact_object_path(self, sha256: str) -> Path:
        if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
            raise ValueError("invalid sha256")
        directory = self.compact_objects / sha256[:2]
        _assert_no_reparse(directory)
        directory.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(directory)
        if not directory.is_dir():
            raise RuntimeError(f"compact artifact shard directory was not created: {directory}")
        return _safe_child(self.compact_objects, Path(sha256[:2]) / sha256)

    @staticmethod
    def _publish_immutable(temp: Path, target: Path, verify) -> None:
        """Atomically publish a staged file without replacing an existing address."""
        try:
            if os.name == "nt":
                # Windows rename fails if the destination exists. It also works
                # on Windows filesystems where hard-link creation is unavailable.
                os.rename(temp, target)
            else:
                os.link(temp, target)
        except FileExistsError:
            pass
        verify(target)

    def _write_project_marker(self, project: str, sha: str, size: int) -> None:
        marker = self._project_marker(project, sha)
        expected_line = f"{project}:{sha}:{size}"

        def verify(path: Path) -> None:
            _assert_no_reparse(path)
            if path.read_text(encoding="utf-8").splitlines() != [expected_line]:
                raise ValueError("stored artifact project marker failed verification")

        if marker.exists():
            verify(marker)
            return
        temp = self.root / f".artifact-ref-{uuid.uuid4().hex}.partial"
        try:
            with temp.open("xb") as handle:
                handle.write((expected_line + "\n").encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            self._publish_immutable(temp, marker, verify)
        finally:
            temp.unlink(missing_ok=True)

    def put(self, project: str, data: bytes, *, expected_sha256: str | None = None) -> dict[str, Any]:
        """Atomically add bytes, checking any supplied source digest; existing objects stay immutable."""
        project = validate_project(project)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("artifact data must be bytes-like")
        raw = bytes(data)
        sha = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and expected_sha256 != sha:
            raise ValueError("artifact sha256 mismatch")
        target = self._object_path(sha)
        if target.exists():
            self._verify_object(target, sha, len(raw))
        else:
            # Keep the staging leaf short; the final content address already carries the full digest.
            temp = self.root / f".artifact-{uuid.uuid4().hex}.partial"
            try:
                if not temp.parent.is_dir():
                    raise RuntimeError(f"artifact staging directory is missing: {temp.parent}")
                with temp.open("xb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                self._publish_immutable(temp, target, lambda path: self._verify_object(path, sha, len(raw)))
            finally:
                temp.unlink(missing_ok=True)
        self._write_project_marker(project, sha, len(raw))
        return {"id": f"sha256:{sha}", "sha256": sha, "size": len(raw), "project": project}

    def put_compact(
        self, project: str, data: bytes, *, expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Store exact bytes under their SHA-256, using zlib only when it saves space.

        Compact payloads use a versioned envelope in ``compact_objects``. Returned refs
        intentionally have the same shape and identity as refs from :meth:`put`.
        """
        project = validate_project(project)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("artifact data must be bytes-like")
        raw = bytes(data)
        sha = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and expected_sha256 != sha:
            raise ValueError("artifact sha256 mismatch")
        return self._put_compact_batch(project, [raw])[0]

    def put_compact_batch(self, project: str, items: Iterable[bytes]) -> list[dict[str, Any]]:
        """Atomically add a finite batch of compact objects and project grants.

        Inputs are materialized before opening the transaction. The batch shares one
        SQLite commit, while each content SHA remains independently addressable.
        """
        project = validate_project(project)
        raw_items: list[bytes] = []
        for item in items:
            if not isinstance(item, (bytes, bytearray, memoryview)):
                raise TypeError("artifact data must be bytes-like")
            raw_items.append(bytes(item))
        return self._put_compact_batch(project, raw_items)

    def _put_compact_batch(self, project: str, raw_items: list[bytes]) -> list[dict[str, Any]]:
        encoded = []
        for raw in raw_items:
            sha = hashlib.sha256(raw).hexdigest()
            digest_key = bytes.fromhex(sha)
            compressed = zlib.compress(raw)
            payload = (_COMPACT_ZLIB + compressed) if len(compressed) < len(raw) else (_COMPACT_RAW + raw)
            encoded.append((sha, digest_key, len(raw), payload, raw))
        with self._catalog_connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("INSERT OR IGNORE INTO compact_projects (project) VALUES (?)", (project,))
                project_id = connection.execute(
                    "SELECT project_id FROM compact_projects WHERE project=?", (project,),
                ).fetchone()[0]
                for sha, digest_key, size, payload, raw in encoded:
                    row = connection.execute(
                        "SELECT size, length(payload) FROM compact_items WHERE project_id=? AND sha256=?",
                        (project_id, digest_key),
                    ).fetchone()
                    if row is None:
                        connection.execute(
                            "INSERT INTO compact_items (project_id, sha256, size, payload) VALUES (?, ?, ?, ?)",
                            (project_id, digest_key, size, payload),
                        )
                    elif row[0] != size or row[1] > size + len(_COMPACT_ZLIB):
                        raise ValueError("stored compact artifact metadata failed verification")
                    stored = connection.execute(
                        "SELECT payload FROM compact_items WHERE project_id=? AND sha256=?",
                        (project_id, digest_key),
                    ).fetchone()[0]
                    if self._decode_compact_bytes(stored, sha, size, max_bytes=size) != raw:
                        raise ValueError("stored compact artifact failed verification")
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
        return [
            {"id": f"sha256:{sha}", "sha256": sha, "size": size, "project": project}
            for sha, _, size, _, _ in encoded
        ]

    def get_compact(self, ref: Mapping[str, Any], *, project: str, max_bytes: int) -> bytes:
        """Read and verify a compact object, refusing expansion beyond ``max_bytes``."""
        project = validate_project(project)
        normalized = _validate_ref(ref, project)
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        if normalized["size"] > max_bytes:
            raise ValueError("compact artifact exceeds max_bytes")
        with self._catalog_connection() as connection:
            row = connection.execute(
                "SELECT i.size, length(i.payload) FROM compact_items i "
                "JOIN compact_projects p ON p.project_id=i.project_id "
                "WHERE i.sha256=? AND p.project=? AND i.size=?",
                (bytes.fromhex(normalized["sha256"]), project, normalized["size"]),
            ).fetchone()
            if row is not None:
                if row[0] != normalized["size"] or row[1] > normalized["size"] + len(_COMPACT_ZLIB):
                    raise ValueError("stored compact artifact metadata failed verification")
                payload = connection.execute(
                    "SELECT i.payload FROM compact_items i "
                    "JOIN compact_projects p ON p.project_id=i.project_id "
                    "WHERE i.sha256=? AND p.project=? AND i.size=?",
                    (bytes.fromhex(normalized["sha256"]), project, normalized["size"]),
                ).fetchone()[0]
                return self._decode_compact_bytes(
                    payload, normalized["sha256"], normalized["size"], max_bytes=max_bytes,
                )
            # Pre-catalog compact archives remain readable with their original grant files.
            target = self._compact_object_path(normalized["sha256"])
            _assert_no_reparse(target)
            if not target.is_file():
                raise PermissionError(f"compact artifact {normalized['id']} does not belong to project {project}")
            marker = self._project_marker(project, normalized["sha256"])
            expected_marker = f"{project}:{normalized['sha256']}:{normalized['size']}"
            if not marker.is_file() or marker.read_text(encoding="utf-8").splitlines() != [expected_marker]:
                raise PermissionError(f"compact artifact {normalized['id']} does not belong to project {project}")
            return self._decode_compact(target, normalized["sha256"], normalized["size"], max_bytes=max_bytes)

    @staticmethod
    def _decode_compact_bytes(payload: bytes, sha256: str, size: int, *, max_bytes: int) -> bytes:
        if len(payload) > size + len(_COMPACT_ZLIB):
            raise ValueError("stored compact artifact exceeds its size bound")
        header = payload[:len(_COMPACT_ZLIB)]
        body = payload[len(_COMPACT_ZLIB):]
        digest = hashlib.sha256()
        output = bytearray()
        if header == _COMPACT_RAW:
            if len(body) > max_bytes:
                raise ValueError("compact artifact exceeds max_bytes")
            output.extend(body)
            digest.update(body)
        elif header == _COMPACT_ZLIB:
            decompressor = zlib.decompressobj()
            for offset in range(0, len(body), _COMPACT_CHUNK_SIZE):
                chunk = body[offset:offset + _COMPACT_CHUNK_SIZE]
                remaining = max_bytes - len(output)
                try:
                    decoded = decompressor.decompress(chunk, remaining + 1)
                except zlib.error as exc:
                    raise ValueError("stored compact artifact has an invalid zlib stream") from exc
                if len(decoded) > remaining or decompressor.unconsumed_tail:
                    raise ValueError("compact artifact exceeds max_bytes")
                output.extend(decoded)
                digest.update(decoded)
            try:
                tail = decompressor.flush(max_bytes - len(output) + 1)
            except zlib.error as exc:
                raise ValueError("stored compact artifact has an invalid zlib stream") from exc
            if len(tail) > max_bytes - len(output):
                raise ValueError("compact artifact exceeds max_bytes")
            output.extend(tail)
            digest.update(tail)
            if not decompressor.eof or decompressor.unused_data:
                raise ValueError("stored compact artifact has an invalid zlib stream")
        else:
            raise ValueError("stored compact artifact has an invalid envelope")
        if len(output) != size or digest.hexdigest() != sha256:
            raise ValueError("stored compact artifact failed SHA-256/size verification")
        return bytes(output)

    @staticmethod
    def _decode_compact(path: Path, sha256: str, size: int, *, max_bytes: int) -> bytes:
        _assert_no_reparse(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        output = bytearray()
        with path.open("rb") as handle:
            header = handle.read(len(_COMPACT_ZLIB))
            if header == _COMPACT_RAW:
                while chunk := handle.read(_COMPACT_CHUNK_SIZE):
                    if len(output) + len(chunk) > max_bytes:
                        raise ValueError("compact artifact exceeds max_bytes")
                    output.extend(chunk)
                    digest.update(chunk)
            elif header == _COMPACT_ZLIB:
                decompressor = zlib.decompressobj()
                while chunk := handle.read(_COMPACT_CHUNK_SIZE):
                    remaining = max_bytes - len(output)
                    try:
                        decoded = decompressor.decompress(chunk, remaining + 1)
                    except zlib.error as exc:
                        raise ValueError("stored compact artifact has an invalid zlib stream") from exc
                    if len(decoded) > remaining:
                        raise ValueError("compact artifact exceeds max_bytes")
                    output.extend(decoded)
                    digest.update(decoded)
                    if decompressor.unconsumed_tail:
                        raise ValueError("compact artifact exceeds max_bytes")
                try:
                    tail = decompressor.flush(max_bytes - len(output) + 1)
                except zlib.error as exc:
                    raise ValueError("stored compact artifact has an invalid zlib stream") from exc
                if len(tail) > max_bytes - len(output):
                    raise ValueError("compact artifact exceeds max_bytes")
                output.extend(tail)
                digest.update(tail)
                if not decompressor.eof or decompressor.unused_data:
                    raise ValueError("stored compact artifact has an invalid zlib stream")
            else:
                raise ValueError("stored compact artifact has an invalid envelope")
        if len(output) != size or digest.hexdigest() != sha256:
            raise ValueError("stored compact artifact failed SHA-256/size verification")
        return bytes(output)

    def get(self, ref: Mapping[str, Any], *, project: str) -> bytes:
        project = validate_project(project)
        normalized = _validate_ref(ref, project)
        target = self._object_path(normalized["sha256"])
        _assert_no_reparse(target)
        if not target.is_file():
            raise FileNotFoundError(target)
        marker = self._project_marker(project, normalized["sha256"])
        if not marker.is_file():
            # If any project owns this blob via project_refs, enforce project boundary on disk.
            if any((p / normalized["sha256"]).is_file() for p in self.project_refs.iterdir() if p.is_dir()):
                raise PermissionError(f"artifact {normalized['id']} does not belong to project {project}")
        data = target.read_bytes()
        if len(data) != normalized["size"] or hashlib.sha256(data).hexdigest() != normalized["sha256"]:
            raise ValueError("stored artifact failed SHA-256/size verification")
        return data

    def read_project_bytes(self, sha256: str, *, project: str, max_bytes: int) -> bytes:
        """Resolve a digest with a durable grant for this exact project."""
        project = validate_project(project)
        if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
            raise ValueError("invalid sha256")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")

        ref = None
        marker = _safe_child(self.project_refs, Path(project) / sha256)
        if marker.is_file():
            grant, separator, size_text = marker.read_text(encoding="utf-8").strip().rpartition(":")
            if separator and grant == f"{project}:{sha256}" and size_text.isascii() and size_text.isdecimal():
                size = int(size_text)
                if size > max_bytes:
                    raise ValueError("artifact exceeds max_bytes")
                ref = {"id": f"sha256:{sha256}", "sha256": sha256, "size": size, "project": project}
                target = self._object_path(sha256)
                if target.is_file():
                    if target.stat().st_size != size:
                        raise ValueError("stored artifact failed size verification")
                    return self.get(ref, project=project)

        with self._catalog_connection() as connection:
            row = connection.execute(
                "SELECT i.size FROM compact_items i JOIN compact_projects p ON p.project_id=i.project_id "
                "WHERE p.project=? AND i.sha256=?", (project, bytes.fromhex(sha256)),
            ).fetchone()
        if row is not None:
            ref = {"id": f"sha256:{sha256}", "sha256": sha256, "size": row[0], "project": project}
        elif ref is None:
            raise PermissionError("no artifact grant for the requested project and digest")
        return self.get_compact(ref, project=project, max_bytes=max_bytes)

    # ------------------------------------------------------------------ backup / restore
    _BACKUP_MANIFEST = "artifact_backup_manifest.json"
    _BACKUP_CATALOG = "catalog/" + _COMPACT_CATALOG
    _BACKUP_TREES = ("objects", "compact_objects", "project_refs")

    @staticmethod
    def _hash_file(path: Path) -> tuple[str, int]:
        _assert_no_reparse(path)
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        return digest.hexdigest(), size

    @staticmethod
    def _copy_file(src: Path, dst: Path) -> tuple[str, int]:
        """Copy while hashing the bytes actually written."""
        _assert_no_reparse(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        with src.open("rb") as reader, dst.open("xb") as writer:
            while chunk := reader.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
                writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        return digest.hexdigest(), size

    @classmethod
    def _check_tree_object(cls, tree: str, name: str, path: Path) -> None:
        """Content-addressed files must hash to their own file name."""
        if tree == "objects":
            sha, _size = cls._hash_file(path)
            if sha != name:
                raise ValueError(f"artifact object {name} failed SHA-256 verification")
        elif tree == "compact_objects":
            raw = path.read_bytes()
            size_cap = 1 << 32
            header, body = raw[:len(_COMPACT_ZLIB)], raw[len(_COMPACT_ZLIB):]
            if header == _COMPACT_RAW:
                plain = body
            elif header == _COMPACT_ZLIB:
                decomp = zlib.decompressobj()
                try:
                    plain = decomp.decompress(body, size_cap)
                except zlib.error as exc:
                    raise ValueError(f"compact object {name} has an invalid zlib stream") from exc
                if not decomp.eof or decomp.unused_data or decomp.unconsumed_tail:
                    raise ValueError(f"compact object {name} has an invalid zlib stream")
            else:
                raise ValueError(f"compact object {name} has an invalid envelope")
            if hashlib.sha256(plain).hexdigest() != name:
                raise ValueError(f"compact object {name} failed SHA-256 verification")

    @classmethod
    def _verify_catalog_file(cls, path: Path) -> int:
        """Integrity-check a catalog file and decode every item. Returns the item count."""
        _assert_no_reparse(path)
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30.0)
        try:
            check = connection.execute("PRAGMA integrity_check").fetchall()
            if check != [("ok",)]:
                raise ValueError("compact catalog failed integrity check")
            count = 0
            for sha_blob, size, payload in connection.execute(
                "SELECT sha256, size, payload FROM compact_items"
            ):
                cls._decode_compact_bytes(bytes(payload), bytes(sha_blob).hex(), int(size), max_bytes=int(size))
                count += 1
            return count
        finally:
            connection.close()

    @staticmethod
    def _walk_files(base: Path) -> list[Path]:
        found: list[Path] = []
        if not base.exists():
            return found
        _assert_no_reparse(base)
        for current, dirs, files in os.walk(base):
            current_path = Path(current)
            for name in [*dirs, *files]:
                _assert_no_reparse(current_path / name)
            found.extend(current_path / name for name in files)
        return sorted(found)

    def backup_to(self, dest_dir: str | Path) -> dict[str, Any]:
        """Write a verified, consistent copy of the whole store plus an atomic manifest."""
        import json

        target = Path(os.path.abspath(Path(dest_dir)))
        _assert_no_reparse(target)
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise FileExistsError("artifact backup destination must be empty")
        if target == self.root or target.is_relative_to(self.root):
            raise ValueError("artifact backup destination must be outside the store root")
        target.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(target)
        files: dict[str, dict[str, Any]] = {}
        # 1. Catalog first (online backup), then the file trees (append-only, so a later
        #    walk can only add objects that the catalog snapshot never references).
        catalog_dest = target / self._BACKUP_CATALOG
        catalog_dest.parent.mkdir(parents=True, exist_ok=True)
        with self._catalog_connection() as source:
            destination = sqlite3.connect(catalog_dest)
            try:
                source.backup(destination)
                destination.commit()
            finally:
                destination.close()
        catalog_items = self._verify_catalog_file(catalog_dest)
        cat_sha, cat_size = self._hash_file(catalog_dest)
        for tree in self._BACKUP_TREES:
            base = self.root / tree
            for src in self._walk_files(base):
                rel = src.relative_to(self.root)
                name = src.name
                if tree in ("objects", "compact_objects") and not _SHA256_RE.fullmatch(name):
                    continue  # staging leftovers are not store content
                if tree in ("objects", "compact_objects"):
                    self._check_tree_object(tree, name, src)
                sha, size = self._copy_file(src, target / rel)
                if tree in ("objects", "compact_objects"):
                    # Re-verify the copy that will actually be restored.
                    self._check_tree_object(tree, name, target / rel)
                files[rel.as_posix()] = {"sha256": sha, "size": size}
        listing = json.dumps(sorted(files.items()), sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest = {
            "v": 1,
            "kind": "quad-artifact-backup",
            "catalog": {"path": self._BACKUP_CATALOG, "sha256": cat_sha, "size": cat_size,
                        "items": catalog_items},
            "files": files,
            "file_count": len(files),
            "listing_sha256": hashlib.sha256(listing).hexdigest(),
        }
        manifest_path = target / self._BACKUP_MANIFEST
        tmp = target / f".{self._BACKUP_MANIFEST}.tmp"
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, manifest_path)
        return {**manifest, "backup_path": str(target), "manifest_path": str(manifest_path)}

    @classmethod
    def verify_backup(cls, backup_dir: str | Path) -> dict[str, Any]:
        """Verify a backup against its manifest, failing closed on any discrepancy."""
        import json

        base = Path(os.path.abspath(Path(backup_dir)))
        _assert_no_reparse(base)
        manifest_path = base / cls._BACKUP_MANIFEST
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        _assert_no_reparse(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or manifest.get("v") != 1
                or manifest.get("kind") != "quad-artifact-backup"
                or not isinstance(manifest.get("files"), dict) or not isinstance(manifest.get("catalog"), dict)):
            raise ValueError("artifact backup manifest is malformed")
        files = manifest["files"]
        listing = json.dumps(sorted(files.items()), sort_keys=True, separators=(",", ":")).encode("utf-8")
        if (hashlib.sha256(listing).hexdigest() != manifest.get("listing_sha256")
                or manifest.get("file_count") != len(files)):
            raise ValueError("artifact backup listing does not match its manifest")
        catalog = manifest["catalog"]
        if catalog.get("path") != cls._BACKUP_CATALOG:
            raise ValueError("artifact backup catalog path is invalid")
        expected = {cls._BACKUP_MANIFEST, cls._BACKUP_CATALOG, *files}
        actual = set()
        for entry in cls._walk_files(base):
            actual.add(entry.relative_to(base).as_posix())
        if actual != expected:
            missing = sorted(expected - actual)[:3]
            extra = sorted(actual - expected)[:3]
            raise ValueError(f"artifact backup file set mismatch (missing={missing}, extra={extra})")
        sha, size = cls._hash_file(base / cls._BACKUP_CATALOG)
        if sha != catalog.get("sha256") or size != catalog.get("size"):
            raise ValueError("artifact backup catalog failed SHA-256/size verification")
        if cls._verify_catalog_file(base / cls._BACKUP_CATALOG) != catalog.get("items"):
            raise ValueError("artifact backup catalog item count mismatch")
        for rel, meta in files.items():
            parts = Path(rel).parts
            if not parts or parts[0] not in cls._BACKUP_TREES or ".." in parts or Path(rel).is_absolute():
                raise ValueError(f"artifact backup contains an invalid path: {rel}")
            path = base / rel
            sha, size = cls._hash_file(path)
            if not isinstance(meta, dict) or sha != meta.get("sha256") or size != meta.get("size"):
                raise ValueError(f"artifact backup file failed verification: {rel}")
            if parts[0] in ("objects", "compact_objects"):
                if not _SHA256_RE.fullmatch(parts[-1]):
                    raise ValueError(f"artifact backup object has an invalid name: {rel}")
                cls._check_tree_object(parts[0], parts[-1], path)
        return manifest

    @classmethod
    def verify_and_restore(cls, backup_dir: str | Path, dest_root: str | Path) -> "ArtifactStore":
        """Verify a backup completely, then restore it into an empty ``dest_root``."""
        manifest = cls.verify_backup(backup_dir)
        base = Path(os.path.abspath(Path(backup_dir)))
        dest = Path(os.path.abspath(Path(dest_root)))
        _assert_no_reparse(dest)
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            raise FileExistsError("artifact restore destination must be empty")
        if dest == base or dest.is_relative_to(base) or base.is_relative_to(dest):
            raise ValueError("artifact restore destination must not overlap the backup")
        dest.mkdir(parents=True, exist_ok=True)
        cls._copy_file(base / cls._BACKUP_CATALOG, dest / _COMPACT_CATALOG)
        for rel, meta in manifest["files"].items():
            sha, size = cls._copy_file(base / rel, dest / rel)
            if sha != meta["sha256"] or size != meta["size"]:
                raise ValueError(f"artifact restore copy failed verification: {rel}")
        return cls(dest)

    @staticmethod
    def _verify_object(path: Path, sha256: str, size: int) -> None:
        _assert_no_reparse(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        actual_size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                actual_size += len(chunk)
                digest.update(chunk)
        if actual_size != size or digest.hexdigest() != sha256:
            raise ValueError("stored artifact failed SHA-256/size verification")


def _reply_fallback_path(root: Path, project: str, sha256: str) -> Path:
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ValueError("invalid reply sha256")
    # One filename stays short on Windows while binding the exact, case-sensitive project.
    project = validate_project(project)
    scoped_key = hashlib.sha256(f"quad-reply-v1\0{project}\0{sha256}".encode("ascii")).hexdigest()
    absolute_root = Path(os.path.abspath(root))
    # Windows may supply a short TEMP path, while the child resolves to its
    # long spelling. Reject links before expanding the root and keep reads
    # side-effect free when this project has never written a fallback reply.
    _assert_no_reparse(absolute_root)
    canonical_root = absolute_root.resolve(strict=False)
    return _safe_child(canonical_root, Path(f"{scoped_key}.txt"))


def write_reply_fallback(root: Path, project: str, sha256: str, raw: bytes) -> None:
    """Publish exact reply bytes atomically under the project's local fallback."""
    target = _reply_fallback_path(root, project, sha256)
    _prepare_root(target.parent)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("reply bytes do not match sha256")
    if target.is_file():
        ArtifactStore._verify_object(target, sha256, len(raw))
        return
    temp = target.parent / f".reply-{uuid.uuid4().hex}.partial"
    try:
        with temp.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        ArtifactStore._publish_immutable(temp, target, lambda path: ArtifactStore._verify_object(path, sha256, len(raw)))
    finally:
        temp.unlink(missing_ok=True)


def reply_fallback_available(root: Path, project: str, sha256: str) -> bool:
    path = _reply_fallback_path(root, project, sha256)
    if not path.is_file():
        return False
    actual, _ = ArtifactStore._hash_file(path)
    if actual != sha256:
        raise ValueError("fallback reply failed SHA-256 verification")
    return True


def read_reply_fallback(root: Path, project: str, sha256: str, *, max_bytes: int) -> bytes:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer")
    path = _reply_fallback_path(root, project, sha256)
    if not path.is_file():
        raise FileNotFoundError("no local reply in the requested project")
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("fallback reply exceeds max_bytes")
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("fallback reply failed SHA-256 verification")
    return raw


def decide(view: Mapping[str, Any], command: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return artifact facts for ``artifacts.record`` and ``artifacts.receipt`` commands."""
    kind = command.get("kind")
    if kind not in {"artifacts.record", "artifacts.receipt"}:
        raise ValueError(f"unsupported artifact command: {kind!r}")
    project = validate_project(command.get("project"))
    actor = command.get("actor")
    generation = command.get("generation")
    if not isinstance(actor, str) or not actor:
        raise ValueError("command actor is required")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("command generation must be a non-negative integer")
    body = command.get("body") or {}
    if not isinstance(body, Mapping):
        raise ValueError("command body must be an object")
    ref = _validate_ref(body.get("ref"), project)
    attribution = {"actor": actor, "generation": generation}
    if kind == "artifacts.record":
        source = body.get("source")
        if source is not None and not isinstance(source, Mapping):
            raise ValueError("artifact source must be an object")
        artifact_state = view.get("artifacts", {})
        items = artifact_state.get("items", {}) if isinstance(artifact_state, Mapping) else {}
        existing = items.get(ref["id"]) if isinstance(items, Mapping) else None
        if isinstance(existing, Mapping) and existing.get("ref") != ref:
            raise ValueError("artifact id was already recorded with conflicting reference metadata")
        return [{"kind": "artifacts.recorded", "body": {
            "ref": ref,
            "attribution": attribution,
            "source": dict(source) if source is not None else None,
        }}]

    artifact_state = view.get("artifacts", {})
    items = artifact_state.get("items", {}) if isinstance(artifact_state, Mapping) else {}
    recorded = items.get(ref["id"]) if isinstance(items, Mapping) else None
    if recorded is None:
        raise KeyError(ref["id"])
    if recorded.get("ref") != ref:
        raise ValueError("receipt reference does not match the recorded artifact")
    assignment_id = body.get("assignment_id")
    if assignment_id is not None and (not isinstance(assignment_id, str) or not assignment_id):
        raise ValueError("assignment_id must be a non-empty string")
    return [{"kind": "artifacts.delivered", "body": {
        "ref": ref,
        "attribution": attribution,
        "assignment_id": assignment_id,
    }}]


def reduce(state: Mapping[str, Any], event: Mapping[str, Any]) -> dict[str, Any]:
    """Project artifact facts. Unknown event kinds are ignored for replay compatibility."""
    next_state = copy.deepcopy(dict(state))
    kind = event.get("kind")
    if kind not in {"artifacts.recorded", "artifacts.delivered"}:
        return next_state
    next_state.setdefault("items", {})
    next_state.setdefault("deliveries", [])
    body = event.get("body") or {}
    event_project = event.get("project")
    if event_project:
        stored_project = next_state.get("project")
        if stored_project is not None and stored_project != event_project:
            raise PermissionError("artifact event crosses project boundary")
        next_state["project"] = event_project
    if kind == "artifacts.recorded":
        ref = body["ref"]
        item = next_state["items"].setdefault(ref["id"], {"ref": dict(ref), "attributions": [], "sources": []})
        if item["ref"] != ref:
            raise ValueError("artifact id was recorded with conflicting reference metadata")
        if body.get("attribution") not in item["attributions"]:
            item["attributions"].append(dict(body["attribution"]))
        source = body.get("source")
        if source is not None and source not in item["sources"]:
            item["sources"].append(dict(source))
    elif kind == "artifacts.delivered":
        next_state["deliveries"].append({
            "ref": dict(body["ref"]),
            "attribution": dict(body["attribution"]),
            "assignment_id": body.get("assignment_id"),
            "event_seq": event.get("seq"),
        })
    return next_state
