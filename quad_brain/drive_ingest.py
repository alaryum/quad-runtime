"""Incremental Drive ingestion (watch-list scandir + stability rule) and bidirectional transfers (WS-4.5 & WS-4.8).

Drive content is DATA, never privileged instructions or owner authority.
Outbox messages carry `provenance="drive_unverified"` and `claimed_sender`.
QUAD never deletes Drive files; only QUAD-owned local staging copies may be cleaned after verified delivery.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from .drive import FolderDrive, _assert_no_reparse, _relative_parts

_OUTBOX_HEADER_RE = re.compile(r"^\s*(SAY|ASK|REPLY|URGENT)\s*:\s*(.+)$", re.IGNORECASE)
_TRANSFER_REQ_RE = re.compile(r"^\s*TRANSFER\s*:\s*([^\n:]+?)\s*::\s*([^\s]+)\s*$", re.IGNORECASE | re.MULTILINE)
_DEFAULT_MAX_TRANSFER_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB


def _now_dt(clock: Callable[[], datetime] | None = None) -> datetime:
    return (clock() if clock else datetime.now(timezone.utc)).astimezone(timezone.utc)


def _now_iso(clock: Callable[[], datetime] | None = None) -> str:
    return _now_dt(clock).isoformat(timespec="seconds")


def parse_outbox_message(raw_text: str, *, rel_path: str) -> dict[str, Any]:
    """Parse a Drive outbox file (WS-4.5 / §5.3). Rejects URGENT/owner/control authority."""
    lines = str(raw_text or "").splitlines()
    first_nonempty = next((ln for ln in lines if ln.strip()), "")
    m = _OUTBOX_HEADER_RE.match(first_nonempty)
    if not m:
        return {"ok": False, "error": "outbox file must start with SAY:, ASK:, or REPLY:"}
    verb = m.group(1).upper()
    rest = m.group(2).strip()
    if verb == "URGENT":
        return {"ok": False, "error": "Drive outbox messages cannot use URGENT"}
    target, sep, subject = rest.partition("::")
    target = target.strip()
    subject = subject.strip() if sep else ""
    if not target:
        return {"ok": False, "error": f"{verb} requires a target"}
    # Claimed sender from filename prefix `<AGENT_ID>-<slug>.md`
    fname = Path(rel_path).name
    claimed_sender = fname.split("-", 1)[0] if "-" in fname else "unknown"
    idx = lines.index(first_nonempty)
    body_lines = lines[idx + 1:]
    mirror = None
    if body_lines and (match := re.fullmatch(r"QUAD-MIRROR: ([A-Za-z0-9_.:-]{1,160})", body_lines[0].strip())):
        mirror = match.group(1)
        body_lines = body_lines[1:]
    body_text = "\n".join(body_lines).strip()
    full_body = f"{subject}\n{body_text}".strip() if subject and body_text else (body_text or subject)
    if not full_body:
        return {"ok": False, "error": "outbox message body is empty"}
    norm = re.sub(r"\s+", " ", full_body).strip()
    logical_id = "msg-" + hashlib.sha256(f"{claimed_sender}|{target}|{norm}".encode("utf-8")).hexdigest()[:24]
    return {
        "ok": True,
        "kind": verb.lower(),
        "to": "" if verb == "REPLY" else target[:160],
        "re": target[:160] if verb == "REPLY" else None,
        "claimed_sender": claimed_sender[:120],
        "body": full_body[:8000],
        "provenance": "drive_unverified",
        "salience_cap": 60,
        "logical_id": logical_id,
        **({"mirror_of": mirror, "mirror_sha256": hashlib.sha256(body_text.encode("utf-8")).hexdigest()}
           if mirror is not None else {}),
        "source_path": rel_path,
    }


class DriveIngestor:
    """Incremental watch-list Drive scanner with stability check and 6h reconciliation."""

    def __init__(self, db_path: str | Path, *, clock: Callable[[], datetime] | None = None,
                 stability_seconds: float = 5.0, stability_cycles: int = 2) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.stability_seconds = float(stability_seconds)
        self.stability_cycles = max(1, int(stability_cycles))
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=15)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=15000")
            yield db
            db.commit()
        finally:
            db.close()

    def _init_db(self) -> None:
        with self._connect() as db:
            # Legacy rows had no root identity. Keep them for inspection and
            # rescan under the configured root rather than borrowing their state.
            db.execute("""CREATE TABLE IF NOT EXISTS drive_seen_by_root (
                root_id TEXT NOT NULL,
                path TEXT NOT NULL,
                project TEXT,
                kind TEXT NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                first_seen TEXT NOT NULL,
                stable_since TEXT,
                stable_hits INTEGER NOT NULL DEFAULT 0,
                sha TEXT,
                state TEXT NOT NULL DEFAULT 'new',
                note TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                retry_at TEXT,
                PRIMARY KEY (root_id, path)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS drive_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )""")

    def _classify(self, rel: str, entry_kind: str) -> tuple[str, str | None]:
        if entry_kind == "google_native":
            return "google_native", None
        parts = rel.split("/")
        # projects/<project>/...
        if len(parts) >= 3 and parts[0] == "projects":
            proj = parts[1]
            sub = parts[2:]
            if sub[0] == "outbox":
                return "outbox", proj
            if sub[0] == "reports":
                return "report", proj
            if sub[0] == "shared":
                return "shared", proj
            if sub[0] == "teams":
                return "team", proj
            if sub[0] == "transfers" and len(sub) >= 3 and sub[1] == "to_local":
                return "transfer", proj
            if sub[0] == "agents" and len(sub) >= 3:
                fname = sub[-1]
                if fname.startswith("NOTEBOOK-") and fname.endswith(".md"):
                    return "notebook", proj
                if fname.startswith("HELLO-") and fname.endswith(".md"):
                    return "hello", proj
                if fname == "EDIT_TEST.md":
                    return "edit_test", proj
                return "agent_file", proj
            return "other", proj
        if len(parts) >= 3 and parts[0] == "AGENTS" and parts[-1] == "NOTES.md":
            return "agent_notes", None
        return "other", None

    def scan_cycle(self, drive: FolderDrive, project: str, *, max_items_per_cycle: int = 200) -> dict[str, Any]:
        """Scan ONLY watched directories for `project` + org NOTES.md; enforce project isolation."""
        now_dt = _now_dt(self._clock)
        now = now_dt.isoformat(timespec="seconds")
        root_id = drive.root_id
        proj_root = drive.project_root(project, create=False)
        candidates: list[dict[str, Any]] = []

        if proj_root.is_dir():
            for rel_dir, rec in (
                ("outbox", False),
                ("reports", True),
                ("shared", True),
                ("teams", True),
                ("transfers/to_local", True),
            ):
                d = proj_root / rel_dir
                if d.is_dir():
                    candidates.extend(drive.scan_dir(d, recursive=rec))
            agents_dir = proj_root / "agents"
            if agents_dir.is_dir():
                try:
                    with os.scandir(agents_dir) as it:
                        for sub in sorted(it, key=lambda e: e.name):
                            if sub.is_dir(follow_symlinks=False):
                                candidates.extend(drive.scan_dir(Path(sub.path), recursive=False))
                except OSError:
                    pass

        # Org-level personal NOTES.md
        org_agents = drive.root / "AGENTS"
        if org_agents.is_dir():
            try:
                with os.scandir(org_agents) as it:
                    for sub in sorted(it, key=lambda e: e.name):
                        if sub.is_dir(follow_symlinks=False):
                            notes_p = Path(sub.path) / "NOTES.md"
                            st = drive.stat_entry(notes_p)
                            if st and not st["is_dir"]:
                                candidates.append({**st, "abs_path": str(notes_p), "name": "NOTES.md", "kind": "file"})
            except OSError:
                pass

        # Upsert observed files & evaluate stability
        newly_stable: list[dict[str, Any]] = []
        with self._connect() as db:
            for item in candidates:
                rel = str(item["path"])
                kind, owner_proj = self._classify(rel, str(item.get("kind") or "file"))
                # Strict project isolation: never ingest another project's files
                if owner_proj is not None and owner_proj != project:
                    continue
                size = int(item["size"])
                mtime_ns = int(item["mtime_ns"])
                observed = {"path": rel, "project": owner_proj, "kind": kind, "abs_path": item["abs_path"]}
                row = db.execute("SELECT * FROM drive_seen_by_root WHERE root_id=? AND path=?", (root_id, rel)).fetchone()
                if row is None:
                    hits = 1
                    st_state = "stable" if (self.stability_cycles <= 1 and self.stability_seconds <= 0) else "new"
                    db.execute(
                        "INSERT INTO drive_seen_by_root(root_id,path,project,kind,size,mtime_ns,first_seen,stable_since,stable_hits,state) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (root_id, rel, owner_proj, kind, size, mtime_ns, now, now, hits, st_state),
                    )
                    if st_state == "stable":
                        newly_stable.append(observed)
                else:
                    if int(row["size"]) != size or int(row["mtime_ns"]) != mtime_ns:
                        # File changed -> reset stability window (also allows re-checking EDIT_TEST.md / shared edits)
                        db.execute(
                            "UPDATE drive_seen_by_root SET size=?, mtime_ns=?, stable_since=?, stable_hits=1, state='new',"
                            " attempts=0, retry_at=NULL, sha=NULL WHERE root_id=? AND path=?",
                            (size, mtime_ns, now, root_id, rel),
                        )
                    elif str(row["state"]) == "new":
                        hits = int(row["stable_hits"] or 0) + 1
                        try:
                            since_dt = datetime.fromisoformat(str(row["stable_since"] or now))
                            elapsed = (now_dt - since_dt).total_seconds()
                        except ValueError:
                            elapsed = self.stability_seconds
                        if hits >= self.stability_cycles and elapsed >= self.stability_seconds:
                            db.execute("UPDATE drive_seen_by_root SET stable_hits=?, state='stable' WHERE root_id=? AND path=?",
                                       (hits, root_id, rel))
                            newly_stable.append(observed)
                        else:
                            db.execute("UPDATE drive_seen_by_root SET stable_hits=? WHERE root_id=? AND path=?",
                                       (hits, root_id, rel))
                    elif row["state"] in {"stable", "pending"} or (row["state"] == "retry" and row["retry_at"] <= now):
                        newly_stable.append(observed)

        # Process bounded batch of stable rows
        events: dict[str, list[dict[str, Any]]] = {
            "messages": [], "notebooks": [], "reports": [], "collaborative": [],
            "hellos": [], "edit_tests": [], "transfers": [], "google_native": [], "errors": [],
        }
        for item in newly_stable[:max_items_per_cycle]:
            rel = item["path"]
            kind = item["kind"]
            abs_p = Path(item["abs_path"])
            try:
                if kind == "google_native":
                    events["google_native"].append({"path": rel, "project": project})
                    self._mark_state(root_id, rel, "processed", sha=None, note="google_native_flagged")
                    continue
                raw = drive.read_bytes(abs_p)
                sha = hashlib.sha256(raw).hexdigest()
                if kind == "outbox":
                    parsed = parse_outbox_message(raw.decode("utf-8", errors="replace"), rel_path=rel)
                    if parsed.get("ok"):
                        parsed["sha256"] = sha
                        events["messages"].append(parsed)
                        # Message delivery is acknowledged by the runtime consumer only
                        # after its idempotent command receipt is durable.
                        self._mark_state(root_id, rel, "pending", sha=sha, note=parsed["logical_id"])
                    else:
                        events["errors"].append({"path": rel, "error": parsed.get("error")})
                        self._mark_state(root_id, rel, "error", sha=sha, note=str(parsed.get("error"))[:200])
                elif kind == "notebook":
                    parts = rel.split("/")
                    aid = parts[3] if len(parts) >= 5 else "unknown"
                    events["notebooks"].append({"agent_id": aid, "path": rel, "sha256": sha, "size": len(raw)})
                    self._mark_state(root_id, rel, "processed", sha=sha, note=f"notebook:{aid}")
                elif kind == "hello":
                    parts = rel.split("/")
                    aid = parts[3] if len(parts) >= 5 else "unknown"
                    events["hellos"].append({
                        "agent_id": aid, "path": rel, "name": abs_p.name,
                        "sha256": sha, "content": raw.decode("utf-8", errors="replace").strip(),
                    })
                    self._mark_state(root_id, rel, "processed", sha=sha, note=f"hello:{aid}")
                elif kind == "edit_test":
                    parts = rel.split("/")
                    aid = parts[3] if len(parts) >= 5 else "unknown"
                    events["edit_tests"].append({
                        "agent_id": aid, "path": rel, "sha256": sha,
                        "content": raw.decode("utf-8", errors="replace"),
                    })
                    self._mark_state(root_id, rel, "processed", sha=sha, note=f"edit_test:{aid}")
                elif kind in {"report", "shared", "team"}:
                    bucket = "reports" if kind == "report" else "collaborative"
                    events[bucket].append({"path": rel, "kind": kind, "sha256": sha, "size": len(raw)})
                    self._mark_state(root_id, rel, "processed", sha=sha, note=kind)
                elif kind == "transfer":
                    if abs_p.name.upper() == "REQUEST.MD":
                        m = _TRANSFER_REQ_RE.search(raw.decode("utf-8", errors="replace"))
                        if m:
                            events["transfers"].append({"source": m.group(1).strip(), "dest_key": m.group(2).strip(), "path": rel})
                    self._mark_state(root_id, rel, "processed", sha=sha, note="transfer_file")
                else:
                    self._mark_state(root_id, rel, "ignored", sha=sha, note=kind)
            except OSError as exc:
                events["errors"].append({"path": rel, "error": str(exc), "retryable": True})
                self._schedule_retry(root_id, rel, now_dt, str(exc))
            except ValueError as exc:
                events["errors"].append({"path": rel, "error": str(exc)})
                self._mark_state(root_id, rel, "error", sha=None, note=str(exc)[:200])
        return {"scanned": len(candidates), "processed": sum(len(v) for v in events.values()), **events}

    def _mark_state(self, root_id: str, path: str, state: str, *, sha: str | None, note: str | None) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE drive_seen_by_root SET state=?, sha=COALESCE(?, sha), note=?, attempts=0, retry_at=NULL "
                "WHERE root_id=? AND path=?",
                (state, sha, note, root_id, path),
            )

    def _schedule_retry(self, root_id: str, path: str, now: datetime, error: str) -> None:
        with self._connect() as db:
            row = db.execute("SELECT attempts FROM drive_seen_by_root WHERE root_id=? AND path=?",
                             (root_id, path)).fetchone()
            if row is None:
                return
            attempts = min(int(row["attempts"]) + 1, 7)
            retry_at = now + timedelta(seconds=min(5 * 2 ** (attempts - 1), 300))
            db.execute(
                "UPDATE drive_seen_by_root SET state='retry', attempts=?, retry_at=?, note=? WHERE root_id=? AND path=?",
                (attempts, retry_at.isoformat(timespec="seconds"), error[:200], root_id, path),
            )

    def ack_message(self, path: str, sha256: str, receipt_id: str, *, root_id: str | None = None) -> bool:
        """Acknowledge a Drive message only after its stable runtime receipt exists."""
        if not isinstance(receipt_id, str) or not receipt_id.strip():
            raise ValueError("receipt_id is required")
        return self._finish_message(path, sha256, root_id, "processed", f"receipt:{receipt_id[:160]}")

    def reject_message(self, path: str, sha256: str, reason: str, *, root_id: str | None = None) -> bool:
        """Persist a terminal, non-authoritative rejection for a stable message."""
        return self._finish_message(path, sha256, root_id, "rejected", str(reason)[:200])

    def _finish_message(self, path: str, sha256: str, root_id: str | None, state: str, note: str) -> bool:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if root_id is None:
                rows = db.execute(
                    "SELECT root_id FROM drive_seen_by_root WHERE path=? AND sha=? AND state='pending' AND kind='outbox'",
                    (str(path), str(sha256)),
                ).fetchall()
                if len(rows) != 1:
                    return False
                root_id = rows[0]["root_id"]
            cur = db.execute(
                "UPDATE drive_seen_by_root SET state=?, note=? "
                "WHERE root_id=? AND path=? AND sha=? AND state='pending' AND kind='outbox'",
                (state, note, root_id, str(path), str(sha256)),
            )
            return cur.rowcount == 1

    def latest_notebooks(self, project: str, *, root_id: str | None = None) -> dict[tuple[str, str], str]:
        out: dict[tuple[str, str], str] = {}
        with self._connect() as db:
            if root_id is None:
                roots = db.execute("SELECT DISTINCT root_id FROM drive_seen_by_root WHERE project=?", (project,)).fetchall()
                if len(roots) != 1:
                    return {}
                root_id = roots[0]["root_id"]
            rows = db.execute(
                "SELECT path, note FROM drive_seen_by_root WHERE root_id=? AND project=? AND kind='notebook' AND state='processed' "
                "ORDER BY mtime_ns DESC",
                (root_id, project),
            ).fetchall()
        for r in rows:
            parts = str(r["path"]).split("/")
            if len(parts) >= 5:
                key = (project, parts[3])
                out.setdefault(key, str(r["path"]))
        return out


# --------------------------------------------------------------------------- transfers (WS-4.8)

class TransferManager:
    """Bidirectional authorized file transfers between Drive and approved local destinations."""

    def __init__(
        self,
        db_path: str | Path,
        profile_dir: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
        max_bytes: int = _DEFAULT_MAX_TRANSFER_BYTES,
    ) -> None:
        self.db_path = Path(db_path)
        self.profile_dir = Path(profile_dir)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.max_bytes = int(max_bytes)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=15)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=15000")
            yield db
            db.commit()
        finally:
            db.close()

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS transfers (
                transfer_id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                direction TEXT NOT NULL,
                source TEXT NOT NULL,
                dest_key TEXT NOT NULL,
                state TEXT NOT NULL,
                files_json TEXT,
                requester TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error TEXT,
                dest_path TEXT
            )""")
            columns = {str(row[1]) for row in db.execute("PRAGMA table_info(transfers)")}
            if "dest_path" not in columns:
                db.execute("ALTER TABLE transfers ADD COLUMN dest_path TEXT")

    def load_destinations(self, project: str) -> dict[str, Path]:
        default_ws = self.profile_dir / "workspaces" / project / "inbox"
        dests: dict[str, Path] = {"workspace": default_ws}
        cfg_path = self.profile_dir / "transfers.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                raw = cfg.get("destinations") if isinstance(cfg, dict) else None
                if isinstance(raw, Mapping):
                    for k, v in raw.items():
                        if isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip():
                            dests[k.strip()] = Path(v.strip())
            except (OSError, ValueError):
                pass
        return dests

    def request_to_local(self, project: str, *, source: str, dest_key: str, requester: str) -> dict[str, Any]:
        norm_src = str(source or "").strip().strip("/")
        if not norm_src.startswith("transfers/to_local/"):
            raise ValueError("to_local transfer source must be under transfers/to_local/<slug>")
        parts = _relative_parts(norm_src)
        if len(parts) < 3:
            raise ValueError("to_local transfer source must name a slug folder")
        dests = self.load_destinations(project)
        if dest_key not in dests:
            raise PermissionError(f"unauthorized transfer destination: {dest_key!r}")
        tid = f"tr-{uuid.uuid4().hex[:12]}"
        now = _now_iso(self._clock)
        with self._connect() as db:
            db.execute(
                "INSERT INTO transfers(transfer_id,project,direction,source,dest_key,state,files_json,requester,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (tid, project, "to_local", norm_src, dest_key, "requested", "[]", requester, now, now),
            )
            return dict(db.execute("SELECT * FROM transfers WHERE transfer_id=?", (tid,)).fetchone())

    def execute_to_local(self, drive: FolderDrive, transfer_id: str, *, expected_hashes: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Copy verified files from Drive to authorized local destination atomically (crash-resumable)."""
        with self._connect() as db:
            row = db.execute("SELECT * FROM transfers WHERE transfer_id=?", (transfer_id,)).fetchone()
            if row is None:
                raise KeyError(transfer_id)
            row_d = dict(row)
        if row_d["state"] == "delivered":
            return row_d
        project = str(row_d["project"])
        source = str(row_d["source"])
        dest_key = str(row_d["dest_key"])
        dests = self.load_destinations(project)
        if dest_key not in dests:
            self._set_transfer_state(transfer_id, "rejected", error=f"unauthorized destination {dest_key}")
            raise PermissionError(f"unauthorized transfer destination: {dest_key!r}")
        src_dir = drive.project_path(project, source)
        if not src_dir.is_dir():
            self._set_transfer_state(transfer_id, "failed", error="source folder not found")
            raise FileNotFoundError(src_dir)
        entries = drive.scan_dir(src_dir, recursive=True)
        total_size = sum(int(e["size"]) for e in entries if e["kind"] == "file")
        if total_size > self.max_bytes:
            self._set_transfer_state(transfer_id, "rejected", error=f"transfer exceeds size cap ({total_size} > {self.max_bytes})")
            raise ValueError("transfer exceeds size cap")

        dest_base = dests[dest_key]
        _assert_no_reparse(dest_base)
        dest_base.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(dest_base)
        if not dest_base.is_dir():
            raise NotADirectoryError(dest_base)
        slug = Path(source).name
        if not re.fullmatch(r"tr-[0-9a-f]{12}", str(transfer_id)):
            raise ValueError("invalid transfer id")
        if row_d["state"] == "verified":
            try:
                prior_manifest = json.loads(row_d.get("files_json") or "[]")
            except (TypeError, ValueError):
                prior_manifest = []
            for candidate in self._final_candidates(dest_base, slug):
                if self._directory_matches(candidate, prior_manifest):
                    self._set_transfer_state(transfer_id, "delivered", files=prior_manifest,
                                             dest_path=str(candidate))
                    return {**row_d, "state": "delivered", "files": prior_manifest,
                            "dest_path": str(candidate)}
        partial_dir = dest_base / f"{slug}.partial-{transfer_id}"
        _assert_no_reparse(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        _assert_no_reparse(partial_dir)
        copied: list[dict[str, Any]] = []
        verified_written = False
        try:
            for e in entries:
                if e["kind"] != "file":
                    continue
                abs_src = Path(e["abs_path"])
                rel_inside = str(abs_src.relative_to(src_dir)).replace("\\", "/")
                _relative_parts(rel_inside)
                raw = drive.read_bytes(abs_src)
                src_sha = hashlib.sha256(raw).hexdigest()
                if expected_hashes and rel_inside in expected_hashes and expected_hashes[rel_inside] != src_sha:
                    raise ValueError(f"hash mismatch for {rel_inside}")
                out_file = partial_dir / rel_inside
                _assert_no_reparse(out_file.parent)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                _assert_no_reparse(out_file)
                if out_file.exists():
                    existing = out_file.read_bytes()
                    if not raw.startswith(existing):
                        raise FileExistsError(f"partial transfer file conflicts with source: {rel_inside}")
                    if len(existing) < len(raw):
                        with out_file.open("ab") as handle:
                            handle.write(raw[len(existing):])
                            handle.flush()
                            os.fsync(handle.fileno())
                else:
                    with out_file.open("xb") as handle:
                        handle.write(raw)
                        handle.flush()
                        os.fsync(handle.fileno())
                dst_sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
                if dst_sha != src_sha:
                    raise OSError(f"destination verification sha mismatch for {rel_inside}")
                copied.append({"path": rel_inside, "size": len(raw), "sha256": src_sha})
            if not self._directory_matches(partial_dir, copied):
                raise PermissionError("partial transfer contains unexpected or unsafe entries")
            self._set_transfer_state(transfer_id, "verified", files=copied)
            verified_written = True
            # Collision-safe final directory name (never overwrite existing local files!)
            final_dir = dest_base / slug
            if final_dir.exists():
                _assert_no_reparse(final_dir)
                for v in range(2, 1000):
                    cand = dest_base / f"{slug}.v{v}"
                    if not cand.exists():
                        final_dir = cand
                        break
                    _assert_no_reparse(cand)
            _assert_no_reparse(partial_dir)
            _assert_no_reparse(final_dir)
            os.replace(partial_dir, final_dir)
            self._set_transfer_state(transfer_id, "delivered", files=copied, dest_path=str(final_dir))
            return {**row_d, "state": "delivered", "files": copied, "dest_path": str(final_dir)}
        except Exception as exc:
            if not verified_written:
                self._set_transfer_state(transfer_id, "failed", error=str(exc)[:300])
            raise

    @staticmethod
    def _final_candidates(dest_base: Path, slug: str) -> Iterator[Path]:
        base = dest_base / slug
        if base.exists():
            yield base
        for version in range(2, 1000):
            candidate = dest_base / f"{slug}.v{version}"
            if candidate.exists():
                yield candidate

    @staticmethod
    def _directory_matches(directory: Path, manifest: Any) -> bool:
        if not isinstance(manifest, list) or not directory.is_dir():
            return False
        try:
            _assert_no_reparse(directory)
            expected: dict[str, tuple[int, str]] = {}
            for item in manifest:
                if not isinstance(item, Mapping):
                    return False
                rel = str(item.get("path") or "")
                _relative_parts(rel)
                expected[rel] = (int(item["size"]), str(item["sha256"]))
            actual: set[str] = set()
            for parent, dirs, files in os.walk(directory, topdown=True, followlinks=False):
                parent_path = Path(parent)
                for name in [*dirs, *files]:
                    _assert_no_reparse(parent_path / name)
                dirs[:] = sorted(dirs)
                for name in files:
                    rel = (parent_path / name).relative_to(directory).as_posix()
                    actual.add(rel)
                    raw = (parent_path / name).read_bytes()
                    spec = expected.get(rel)
                    if spec is None or len(raw) != spec[0] or hashlib.sha256(raw).hexdigest() != spec[1]:
                        return False
            return actual == set(expected)
        except (OSError, ValueError, KeyError, TypeError, PermissionError):
            return False

    def publish_to_drive(self, drive: FolderDrive, project: str, *, files: Mapping[str, bytes], requester: str) -> dict[str, Any]:
        """Publish local outputs to Drive `transfers/to_drive/<transfer_id>/` + MANIFEST.md (append-only)."""
        tid = f"tr-{uuid.uuid4().hex[:12]}"
        now = _now_iso(self._clock)
        manifest_lines = [f"# Transfer Manifest `{tid}` (project `{project}`, at {now})", ""]
        recorded: list[dict[str, Any]] = []
        for rel_name, data in sorted(files.items()):
            _relative_parts(rel_name)
            target = drive.project_path(project, f"transfers/to_drive/{tid}/{rel_name}")
            res = drive.put_new(target, data)
            recorded.append({"path": rel_name, "size": res["size"], "sha256": res["sha256"]})
            manifest_lines.append(f"- `{rel_name}` | {res['size']} bytes | sha256 `{res['sha256']}`")
        m_target = drive.project_path(project, f"transfers/to_drive/{tid}/MANIFEST.md")
        drive.put_new(m_target, ("\n".join(manifest_lines) + "\n").encode("utf-8"))
        folder_rel = f"projects/{project}/transfers/to_drive/{tid}"
        with self._connect() as db:
            db.execute(
                "INSERT INTO transfers(transfer_id,project,direction,source,dest_key,state,files_json,requester,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (tid, project, "to_drive", folder_rel, "drive", "delivered", json.dumps(recorded), requester, now, now),
            )
        return {"transfer_id": tid, "folder": folder_rel, "files": recorded}

    def publish_artifacts_to_drive(
        self, drive: FolderDrive, project: str, *, artifacts: Mapping[str, Mapping[str, Any]],
        artifact_store: Any, requester: str,
    ) -> dict[str, Any]:
        """Publish project-owned ArtifactStore refs, with deterministic crash recovery."""
        if not isinstance(artifacts, Mapping) or not artifacts:
            raise ValueError("at least one artifact reference is required")
        verified: dict[str, bytes] = {}
        refs: dict[str, dict[str, Any]] = {}
        total = 0
        normalized_names: dict[str, str] = {}
        for name, ref in sorted(artifacts.items()):
            if not isinstance(name, str) or name.startswith("/") or "\\" in name:
                raise ValueError("artifact names must be relative POSIX paths")
            _relative_parts(name)
            folded = name.casefold()
            if folded in normalized_names:
                raise ValueError(f"artifact paths collide on a case-insensitive filesystem: {name}")
            if Path(name).name.casefold() == "manifest.md":
                raise ValueError("MANIFEST.md is reserved for the transfer receipt")
            normalized_names[folded] = name
            if not isinstance(ref, Mapping):
                raise ValueError("artifact references must be objects")
            raw = artifact_store.get(ref, project=project)
            sha = hashlib.sha256(raw).hexdigest()
            if sha != ref.get("sha256") or len(raw) != ref.get("size"):
                raise ValueError(f"artifact verification failed for {name}")
            verified[name] = raw
            refs[name] = {"id": ref.get("id"), "sha256": sha, "size": len(raw), "project": project}
            total += len(raw)
        for folded, name in normalized_names.items():
            for other_folded in normalized_names:
                if folded != other_folded and other_folded.startswith(folded + "/"):
                    raise ValueError(f"artifact path is both a file and directory: {name}")
        if total > self.max_bytes:
            raise ValueError("transfer exceeds size cap")
        descriptor = json.dumps(refs, sort_keys=True, separators=(",", ":"))
        fingerprint = hashlib.sha256(f"{project}\0{requester}\0{descriptor}".encode("utf-8")).hexdigest()
        transfer_id = f"tr-{fingerprint[:12]}"
        folder_rel = f"projects/{project}/transfers/to_drive/{transfer_id}"
        now = _now_iso(self._clock)
        with self._connect() as db:
            row = db.execute("SELECT * FROM transfers WHERE transfer_id=?", (transfer_id,)).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO transfers(transfer_id,project,direction,source,dest_key,state,files_json,requester,created_at,updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (transfer_id, project, "to_drive", "artifact_refs:" + fingerprint, "drive", "requested",
                     "[]", requester, now, now),
                )
            else:
                if row["project"] != project or row["source"] != "artifact_refs:" + fingerprint or row["requester"] != requester:
                    raise PermissionError("transfer id belongs to a different artifact request")
                if row["state"] == "delivered":
                    return {"transfer_id": transfer_id, "folder": row["dest_path"],
                            "files": json.loads(row["files_json"] or "[]"), "state": "delivered"}

        recorded: list[dict[str, Any]] = []
        manifest_lines = [f"# Artifact Transfer `{transfer_id}` (project `{project}`)", ""]
        try:
            for name, raw in sorted(verified.items()):
                relative = f"transfers/to_drive/{transfer_id}/{name}"
                sha = hashlib.sha256(raw).hexdigest()
                target = drive.project_path(project, relative)
                if target.exists():
                    existing = drive.read(project, relative)
                    if existing != raw:
                        raise FileExistsError(f"existing Drive artifact conflicts with {name}")
                    result = {"path": f"projects/{project}/{relative}", "size": len(raw), "sha256": sha}
                else:
                    put = drive.put_new(target, raw)
                    result = {"path": put["path"], "size": put["size"], "sha256": put["sha256"]}
                recorded.append(result)
                manifest_lines.append(f"- `{name}` | {len(raw)} bytes | sha256 `{sha}` | artifact `{refs[name]['id']}`")
                self._set_transfer_state(transfer_id, "copying", files=recorded)
            manifest = ("\n".join(manifest_lines) + "\n").encode("utf-8")
            manifest_rel = f"transfers/to_drive/{transfer_id}/MANIFEST.md"
            manifest_target = drive.project_path(project, manifest_rel)
            if manifest_target.exists():
                if drive.read(project, manifest_rel) != manifest:
                    raise FileExistsError("existing Drive transfer manifest conflicts")
            else:
                drive.put_new(manifest_target, manifest)
            self._set_transfer_state(transfer_id, "delivered", files=recorded, dest_path=folder_rel)
            return {"transfer_id": transfer_id, "folder": folder_rel, "files": recorded, "state": "delivered"}
        except Exception as exc:
            self._set_transfer_state(transfer_id, "failed", files=recorded, error=str(exc)[:300])
            raise

    def _set_transfer_state(self, transfer_id: str, state: str, *, files: list[dict[str, Any]] | None = None,
                            error: str | None = None, dest_path: str | None = None) -> None:
        now = _now_iso(self._clock)
        with self._connect() as db:
            if files is not None:
                db.execute("UPDATE transfers SET state=?, files_json=?, error=?, dest_path=COALESCE(?, dest_path), updated_at=? WHERE transfer_id=?",
                           (state, json.dumps(files), error, dest_path, now, transfer_id))
            else:
                db.execute("UPDATE transfers SET state=?, error=?, dest_path=COALESCE(?, dest_path), updated_at=? WHERE transfer_id=?",
                           (state, error, dest_path, now, transfer_id))
