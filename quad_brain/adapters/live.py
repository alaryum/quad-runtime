"""Persistent outbox used by the engine. Provider clients are intentionally external."""
from __future__ import annotations
import contextlib
import errno
import hashlib
import json
import os
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence


SESSION_LOCKED_PATTERNS: list[str] = [r"active writer", r"session .* in use", r"already has an active"]
CONTEXT_PATTERNS: list[str] = [r"context (length|window)", r"too many tokens", r"prompt is too long", r"maximum context"]
AUTH_PATTERNS: list[str] = [r"not logged in", r"login required", r"\b401\b", r"unauthorized", r"authentication failed"]
RATE_PATTERNS: list[str] = [r"rate limit", r"usage limit", r"\b429\b", r"quota exceeded", r"too many requests"]


def classify_cli_error(stderr: str, stdout: str = "") -> str:
    """Classify CLI process failure output into structured outcomes (provisional regexes)."""
    hay = f"{stderr or ''}\n{stdout or ''}"
    for pat in SESSION_LOCKED_PATTERNS:
        if re.search(pat, hay, re.IGNORECASE):
            return "SESSION_LOCKED"
    for pat in CONTEXT_PATTERNS:
        if re.search(pat, hay, re.IGNORECASE):
            return "CONTEXT_EXHAUSTED"
    for pat in AUTH_PATTERNS:
        if re.search(pat, hay, re.IGNORECASE):
            return "AUTH_REQUIRED"
    for pat in RATE_PATTERNS:
        if re.search(pat, hay, re.IGNORECASE):
            return "RATE_LIMITED"
    return "ERROR"


class _EndpointLock:
    """Hold an OS lock on a stable file per (provider, endpoint_ref)."""

    def __init__(self, workspace_dir: Path, provider: str, endpoint_ref: str) -> None:
        self.workspace_dir = Path(workspace_dir)
        digest = hashlib.sha256(str(endpoint_ref).encode("utf-8")).hexdigest()[:12]
        self.path = self.workspace_dir / f".{provider}-{digest}.lock"
        self.held_by_pid: int | None = None
        self._fd: int | None = None

    def acquire(self) -> tuple[bool, int | None]:
        """Try without blocking. Owner metadata is optional and never reclaims a lock."""
        if self._fd is not None:
            return False, self.held_by_pid
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o600)
        try:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                self.held_by_pid = self._read_pid(fd)
                return False, self.held_by_pid
            self._write_pid(fd)
            self._fd = fd
            self.held_by_pid = os.getpid()
            return True, None
        finally:
            if self._fd is None:
                os.close(fd)

    @staticmethod
    def _write_pid(fd: int) -> None:
        # Keep metadata outside the locked byte so Windows observers can read it.
        payload = json.dumps({"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()}).encode("utf-8")
        os.lseek(fd, 1, os.SEEK_SET)
        written = os.write(fd, payload)
        os.ftruncate(fd, written + 1)

    @staticmethod
    def _read_pid(fd: int) -> int | None:
        try:
            os.lseek(fd, 1, os.SEEK_SET)
            data = json.loads(os.read(fd, 512))
            pid = data.get("pid") if isinstance(data, dict) else None
            return pid if type(pid) is int and pid > 0 else None
        except (OSError, ValueError):
            return None

    def release(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            self.held_by_pid = None
            # Unlinking would let another process lock a different inode at the same path.
            os.close(fd)


def _load_provider_sessions(path: Path) -> dict[tuple[str, int], str]:
    """Load only provider session identifiers; credentials and conversation text are excluded."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get("version") != 1 or not isinstance(payload.get("sessions"), dict):
        return {}
    out: dict[tuple[str, int], str] = {}
    for key, value in payload["sessions"].items():
        if not isinstance(key, str) or "\0" not in key or not isinstance(value, str) or not value.strip():
            continue
        agent, raw_generation = key.rsplit("\0", 1)
        try:
            generation = int(raw_generation)
        except ValueError:
            continue
        if agent.strip() and generation > 0:
            out[(agent, generation)] = value
    return out


def _save_provider_sessions(path: Path, sessions: dict[tuple[str, int], str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "sessions": {f"{agent}\0{generation}": session
                                              for (agent, generation), session in sessions.items()}}
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


class LunaRelayBusy(RuntimeError):
    """Another packet already owns this model thread."""


class CarrierClaimRejected(PermissionError):
    """A Carrier observation no longer owns the claim it reports."""


class CarrierReportStateError(ValueError):
    """An observation was reported after its job left the in-flight states."""


LUNA_RELAY_RETRYABLE = frozenset({
    "LUNA_COMMAND_OMITTED", "LUNA_COMMAND_INVALID", "LUNA_COMMAND_TIMEOUT", "LUNA_RELAY_CHANGED",
    "LUNA_REQUEST_REFUSED", "LUNA_REQUEST_THREAD_BUSY", "LUNA_REQUEST_RATE_LIMIT_ERROR",
    "LUNA_REQUEST_NO_ROLLOUT_FOUND",
})


class LiveCarrierQueue:
    """Durable SQLite outbox. The caller supplies transport observations."""

    FIRST_RESEARCH_READ_GRACE_S = 30
    CODEX_PEER_TRANSPORT = "codex_peer"

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
        first_poll_min_s: float = 20.0,
        first_poll_max_s: float = 60.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.first_poll_min_s = float(first_poll_min_s)
        self.first_poll_max_s = float(first_poll_max_s)
        self.codex_peer_wakeup: Callable[[], None] | None = None
        self.desktop_luna_wakeup: Callable[[], None] | None = None
        self.desktop_luna_relay = False
        self._init_db()

    def notify_send_committed(self, transport: str) -> None:
        """Wake the native consumer after the outbox transaction is visible to it."""
        if transport == self.CODEX_PEER_TRANSPORT and self.codex_peer_wakeup is not None:
            self.codex_peer_wakeup()
        elif transport == "chatgpt_quadron" and self.desktop_luna_wakeup is not None:
            self.desktop_luna_wakeup()

    def _now(self) -> datetime:
        return self._clock().astimezone(timezone.utc)

    def _now_str(self) -> str:
        return self._now().isoformat(timespec="microseconds")

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # sqlite3's own context manager only ends the transaction; close the handle
        # explicitly so Windows can delete or move the queue file afterwards.
        db = sqlite3.connect(self.db_path, timeout=15, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=15000")
            db.execute("PRAGMA synchronous=FULL")
            yield db
        finally:
            db.close()

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    @staticmethod
    def _runtime_snapshot_tx(db: sqlite3.Connection, project: str, *, domains: tuple[str, ...] = (),
                             include_effects: bool = True, effect_id: str | None = None) -> dict[str, Any] | None:
        """Read Runtime's authoritative projection/effect state in the caller's transaction."""
        tables = {str(row["name"]) for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if not {"projections", "effects"}.issubset(tables):
            return None
        domain_clause = " AND domain IN (" + ",".join("?" for _ in domains) + ")" if domains else ""
        rows = db.execute("SELECT domain,state_json FROM projections WHERE project=?" + domain_clause,
                          (project, *domains)).fetchall()
        snapshot: dict[str, Any] = {}
        try:
            snapshot = {str(row["domain"]): json.loads(row["state_json"]) for row in rows}
        except (TypeError, ValueError):
            return None
        if not include_effects:
            return snapshot
        effects = db.execute("SELECT * FROM effects WHERE project=?" + (" AND effect_id=?" if effect_id else ""),
                             (project, effect_id) if effect_id else (project,)).fetchall()
        snapshot["runtime"] = {"effects": {
            str(row["effect_id"]): {
                "epoch": row["epoch"], "claimant": row["claimant"], "generation": row["generation"],
                "lease_until": row["lease_until"], "state": row["state"],
                "reserved_at": row["reserved_at"], "authorized_at": row["authorized_at"],
                "observed_at": row["observed_at"],
                "observation": json.loads(row["observation_json"]) if row["observation_json"] else None,
            } for row in effects
        }}
        return snapshot

    def _send_preflight_tx(self, db: sqlite3.Connection, row: Mapping[str, Any]) -> tuple[bool, str]:
        """Fail closed immediately before a physical send is made available to a Carrier."""
        hold = db.execute("SELECT 1 FROM carrier_provider_holds WHERE transport=? AND until_at>?",
                          (row["transport"], self._now_str())).fetchone()
        if hold:
            return False, "provider_hold"
        # These are the inputs to the send gate and harmony.check_context_freshness. Scheduling
        # history, other agents' effects and unrelated projections can be much larger than the job.
        domains = ("control", "sessions", "dispatch", "research", "artifacts", "knowledge")
        if row["transport"] == self.CODEX_PEER_TRANSPORT:
            domains += ("signals",)
        snapshot = self._runtime_snapshot_tx(db, str(row["project"]), domains=domains, effect_id=str(row["effect_id"]))
        if snapshot is None:
            return False, "runtime_state_unavailable"
        control_state = snapshot.get("control") or {}
        if row["kind"] == "registration_handshake":
            trace_id = str(row["trace_id"] or "")
            launch_intent_id = ""
            epoch_text = trace_id
            if "|launch=" in trace_id:
                epoch_text, launch_intent_id = trace_id.split("|launch=", 1)
            if control_state.get("mode") != "paused" or str(control_state.get("epoch", 0)) != epoch_text:
                return False, "registration_authorization_stale"
            registration = db.execute(
                "SELECT state, expires_at, thread_id, generation FROM registrations WHERE token=? AND project=? AND agent_id=?",
                (row["token"], row["project"], row["recipient"]),
            ).fetchone()
            if (registration is None or registration["state"] != "handshake"
                    or registration["expires_at"] <= self._now_str()
                    or registration["generation"] != row["generation"]
                    or registration["thread_id"] != row["endpoint_ref"]):
                return False, "registration_stale"
            if launch_intent_id:
                intent = control_state.get("launch_intent")
                if (not isinstance(intent, Mapping) or intent.get("id") != launch_intent_id
                        or intent.get("status") != "pending" or intent.get("participants_finalized") is not True
                        or intent.get("epoch") != int(epoch_text)
                        or intent.get("objective_revision") != control_state.get("objective_revision")):
                    return False, "launch_intent_stale"
                participant = next((item for item in intent.get("participants", [])
                                    if isinstance(item, Mapping) and item.get("agent_id") == row["recipient"]), None)
                token_sha = hashlib.sha256(str(row["token"]).encode("utf-8")).hexdigest()
                actual = (((snapshot.get("sessions") or {}).get("agents") or {}).get(str(row["recipient"])) or {})
                bound_endpoint = (
                    participant.get("endpoint_ref") == row["endpoint_ref"]
                    or (participant.get("endpoint_ref") == f"pending:{token_sha[:12]}"
                        and actual.get("endpoint_ref") == row["endpoint_ref"]
                        and (actual.get("registration") or {}).get("token_sha256") == token_sha)
                ) if isinstance(participant, Mapping) else False
                if (not isinstance(participant, Mapping)
                        or participant.get("generation") != row["generation"]
                        or not bound_endpoint
                        or participant.get("registration_token_sha256") != token_sha):
                    return False, "launch_participant_stale"
            return True, ""
        if control_state.get("mode") != "running":
            return False, "project_not_running"
        dispatch_state = snapshot.get("dispatch") or {}
        record = (dispatch_state.get("dispatches") or {}).get(str(row["delivery_id"]))
        if not isinstance(record, Mapping):
            return False, "dispatch_missing"
        if record.get("status") != "open":
            return False, "dispatch_not_open"
        if record.get("route") != "carrier_queue":
            return False, "dispatch_route_mismatch"
        context = record.get("context") or {}
        if record.get("dispatch_kind") == "context" and isinstance(context, Mapping):
            stage = (dispatch_state.get("stages") or {}).get(str(context.get("stage_id") or ""))
            if isinstance(stage, Mapping) and stage.get("status") != "open":
                return False, "stage_not_open"
        canary = record.get("canary")
        if isinstance(canary, Mapping):
            try:
                until = datetime.fromisoformat(str(canary.get("until")))
            except ValueError:
                return False, "canary_deadline_invalid"
            if until.utcoffset() is None or self._now() >= until:
                return False, "canary_deadline_expired"
        expected = {
            "effect_id": str(row["effect_id"]), "agent_id": str(row["recipient"]),
            "generation": int(row["generation"]), "marker": str(row["marker"]),
            "endpoint_ref": str(row["endpoint_ref"]),
        }
        for key, value in expected.items():
            if str(record.get(key) or "") != str(value):
                return False, f"dispatch_{key}_mismatch"
        effect = (snapshot.get("runtime") or {}).get("effects", {}).get(str(row["effect_id"]))
        if not isinstance(effect, Mapping) or effect.get("state") != "handoff_authorized":
            return False, "effect_not_authorized"
        if int(effect.get("epoch", -1)) != int(control_state.get("epoch", -2)):
            return False, "effect_epoch_stale"
        grants = control_state.get("grants") or {}
        grant = grants.get(str(row["recipient"]))
        if not isinstance(grant, Mapping) or int(grant.get("generation", -1)) != int(row["generation"]):
            return False, "recipient_authority_stale"
        session = ((snapshot.get("sessions") or {}).get("agents") or {}).get(str(row["recipient"]))
        if not isinstance(session, Mapping):
            return False, "recipient_session_missing"
        if int(session.get("generation", -1)) != int(row["generation"]):
            return False, "recipient_generation_stale"
        if str(session.get("endpoint_ref") or "") != str(row["endpoint_ref"]):
            return False, "recipient_endpoint_stale"
        if row["transport"] == self.CODEX_PEER_TRANSPORT:
            binding = self._codex_peer_binding_tx(db, row, snapshot, record)
            if binding is None:
                return False, "codex_peer_binding_stale"
            if db.execute("SELECT 1 FROM carrier_luna_commands c JOIN carrier_jobs j "
                          "ON j.project=c.project AND j.job_id=c.job_id WHERE c.relay_thread_id=? "
                          "AND j.state='in_flight_send' AND j.lease_until>? LIMIT 1",
                          (binding["thread_id"], self._now_str())).fetchone():
                return False, "codex_peer_endpoint_busy"
            if any(other.get("agent_id") == row["recipient"] and other.get("status") == "open"
                   and other.get("dispatch_id") != row["delivery_id"]
                   for other in (dispatch_state.get("dispatches") or {}).values()):
                return False, "codex_peer_endpoint_busy"
        manifest = record.get("context_manifest")
        if not isinstance(manifest, Mapping):
            return False, "context_manifest_missing"
        try:
            from .. import harmony
            freshness = harmony.check_context_freshness(
                snapshot, manifest, dispatch_kind=str(record.get("dispatch_kind") or "task"),
                context_meta=record.get("context") if isinstance(record.get("context"), Mapping) else {},
                require_manifest=True,
            )
        except Exception:
            return False, "context_manifest_check_failed"
        if not freshness.get("fresh"):
            return False, "context_stale:" + ";".join(str(x) for x in freshness.get("reasons") or [])
        return True, ""

    @staticmethod
    def _codex_peer_binding_tx(db: sqlite3.Connection, row: Mapping[str, Any],
                               snapshot: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any] | None:
        from ..agents import provider_of

        context = record.get("context") or {}
        binding = context.get("native_codex_peer")
        kind = record.get("dispatch_kind")
        if (not isinstance(binding, dict) or record.get("transport_identity") != "codex_peer"
                or kind not in {"message", "help"} or binding.get("agent_id") != row["recipient"]
                or binding.get("generation") != row["generation"] or binding.get("endpoint_ref") != row["endpoint_ref"]
                or binding.get("sender_id") == binding.get("agent_id") or binding.get("sender_thread_id") == binding.get("thread_id")):
            return None
        if kind == "message":
            signals = snapshot.get("signals") or {}
            source = (signals.get("deliveries") or {}).get(context.get("source_delivery_id")) or {}
            message = (signals.get("messages") or {}).get(source.get("message_id")) or {}
            if (source.get("recipient") != row["recipient"] or message.get("origin") != "agent_message"
                    or message.get("sender") != binding.get("sender_id")
                    or message.get("sender_generation") != binding.get("sender_generation")):
                return None
        else:
            request = ((snapshot.get("research") or {}).get("help_requests") or {}).get(context.get("help_id")) or {}
            if (request.get("requester_id") != binding.get("sender_id")
                    or request.get("requester_generation") != binding.get("sender_generation")
                    or request.get("claimant_id") != row["recipient"] or request.get("claimant_generation") != row["generation"]):
                return None
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        grants = (snapshot.get("control") or {}).get("grants") or {}
        for agent_id, generation, endpoint, thread in (
            (binding.get("agent_id"), binding.get("generation"), binding.get("endpoint_ref"), binding.get("thread_id")),
            (binding.get("sender_id"), binding.get("sender_generation"), binding.get("sender_endpoint_ref"), binding.get("sender_thread_id")),
        ):
            agent = agents.get(agent_id) or {}
            if (not isinstance(thread, str) or not re.fullmatch(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", thread)
                    or agent.get("transport") != "local" or provider_of(agent) != "codex" or not agent.get("persistent")
                    or agent.get("endpoint_ref") != endpoint or agent.get("generation") != generation
                    or (grants.get(agent_id) or {}).get("generation") != generation):
                return None
            try:
                identity = db.execute("SELECT project,agent_id,endpoint_ref,generation FROM provider_sessions_scoped_v2 "
                                      "WHERE provider='codex' AND session_id=?", (thread,)).fetchall()
            except sqlite3.OperationalError:
                return None
            if len(identity) != 1 or tuple(identity[0]) != (row["project"], agent_id, endpoint, generation):
                return None
        return binding

    def codex_peer_binding(self, job: Mapping[str, Any]) -> dict[str, Any] | None:
        """Resolve both Codex identities from the current scoped provider session mapping."""
        with self._connect() as db:
            db.execute("BEGIN")
            snapshot = self._runtime_snapshot_tx(db, str(job["project"]),
                                                 domains=("control", "sessions", "dispatch", "signals", "research"),
                                                 include_effects=False)
            if snapshot is None:
                return None
            record = ((snapshot.get("dispatch") or {}).get("dispatches") or {}).get(job["delivery_id"]) or {}
            return self._codex_peer_binding_tx(db, job, snapshot, record)

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_jobs (
                job_id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                action TEXT NOT NULL,
                effect_id TEXT NOT NULL,
                delivery_id TEXT NOT NULL,
                recipient TEXT NOT NULL,
                generation INTEGER NOT NULL,
                endpoint_ref TEXT NOT NULL,
                marker TEXT NOT NULL,
                message_text TEXT,
                message_sha256 TEXT,
                state TEXT NOT NULL,
                claimed_by TEXT,
                outcome TEXT,
                reply_text TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 50,
                lease_until TEXT,
                attempt INTEGER NOT NULL DEFAULT 0,
                trace_id TEXT,
                claim_token TEXT,
                claim_generation INTEGER NOT NULL DEFAULT 0,
                completed_by TEXT,
                completed_claim_token TEXT,
                completed_claim_generation INTEGER,
                reply_clipped INTEGER NOT NULL DEFAULT 0,
                report_fingerprint TEXT,
                transport TEXT NOT NULL DEFAULT 'chatgpt_quadron',
                outcome_recorded INTEGER NOT NULL DEFAULT 0
            )""")
            cols = {r["name"] for r in db.execute("PRAGMA table_info(carrier_jobs)").fetchall()}
            if "priority" not in cols:
                db.execute("ALTER TABLE carrier_jobs ADD COLUMN priority INTEGER NOT NULL DEFAULT 50")
            if "lease_until" not in cols:
                db.execute("ALTER TABLE carrier_jobs ADD COLUMN lease_until TEXT")
            if "attempt" not in cols:
                db.execute("ALTER TABLE carrier_jobs ADD COLUMN attempt INTEGER NOT NULL DEFAULT 0")
            if "trace_id" not in cols:
                db.execute("ALTER TABLE carrier_jobs ADD COLUMN trace_id TEXT")
            for name, declaration in (
                ("claim_token", "TEXT"),
                ("drive_reply_only", "INTEGER NOT NULL DEFAULT 0"),
                ("desktop_luna_claim", "INTEGER NOT NULL DEFAULT 0"),
                ("claim_generation", "INTEGER NOT NULL DEFAULT 0"),
                ("completed_by", "TEXT"),
                ("completed_claim_token", "TEXT"),
                ("completed_claim_generation", "INTEGER"),
                ("reply_clipped", "INTEGER NOT NULL DEFAULT 0"),
                ("report_fingerprint", "TEXT"),
                ("transport", "TEXT NOT NULL DEFAULT 'chatgpt_quadron'"),
                ("outcome_recorded", "INTEGER NOT NULL DEFAULT 0"),
                ("kind", "TEXT NOT NULL DEFAULT 'deliver'"),
                ("next_attempt_at", "TEXT"),
                ("polls", "INTEGER NOT NULL DEFAULT 0"),
                ("intake_seen", "INTEGER NOT NULL DEFAULT 0"),
                ("intake_at", "TEXT"),
                ("partial_text", "TEXT"),
                ("clip_reads", "INTEGER NOT NULL DEFAULT 0"),
                ("token", "TEXT"),
                ("found_thread", "TEXT"),
                ("evidence_path", "TEXT"),
                ("interrupt", "INTEGER NOT NULL DEFAULT 0"),
                ("eta_seconds", "INTEGER"),
                ("not_found_count", "INTEGER NOT NULL DEFAULT 0"),
                ("last_not_found_at", "TEXT"),
                ("claimed_at", "TEXT"),
                ("sent_at", "TEXT"),
                ("replied_at", "TEXT"),
                ("consumed_at", "TEXT"),
            ):
                if name not in cols:
                    db.execute(f"ALTER TABLE carrier_jobs ADD COLUMN {name} {declaration}")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS carrier_jobs_effect_unique ON carrier_jobs(project,effect_id)")
            db.execute("CREATE INDEX IF NOT EXISTS carrier_jobs_due ON carrier_jobs(project,state,transport,kind,next_attempt_at)")
            db.execute("CREATE INDEX IF NOT EXISTS carrier_jobs_lease ON carrier_jobs(state,lease_until)")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_luna_commands (
                project TEXT NOT NULL, job_id TEXT NOT NULL, relay_thread_id TEXT NOT NULL,
                relay_agent_id TEXT NOT NULL, relay_generation INTEGER NOT NULL, prompt_sha256 TEXT NOT NULL,
                requested_at TEXT NOT NULL, authorized_at TEXT, command_sha256 TEXT,
                PRIMARY KEY(project,job_id)
            )""")
            if "decision_reason" not in {col["name"] for col in db.execute("PRAGMA table_info(carrier_luna_commands)")}:
                db.execute("ALTER TABLE carrier_luna_commands ADD COLUMN decision_reason TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS carrier_luna_thread ON carrier_luna_commands(relay_thread_id,prompt_sha256)")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_luna_attempts (
                project TEXT NOT NULL, job_id TEXT NOT NULL, claim_generation INTEGER NOT NULL,
                relay_thread_id TEXT NOT NULL, relay_agent_id TEXT NOT NULL, relay_generation INTEGER NOT NULL,
                prompt_sha256 TEXT NOT NULL, requested_at TEXT NOT NULL, authorized_at TEXT, command_sha256 TEXT,
                outcome TEXT NOT NULL, finished_at TEXT NOT NULL, PRIMARY KEY(project,job_id,claim_generation)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_jobs_archive (
                job_id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                action TEXT NOT NULL,
                effect_id TEXT NOT NULL,
                delivery_id TEXT NOT NULL,
                recipient TEXT NOT NULL,
                generation INTEGER NOT NULL,
                endpoint_ref TEXT NOT NULL,
                marker TEXT NOT NULL,
                message_sha256 TEXT,
                state TEXT NOT NULL,
                outcome TEXT,
                transport TEXT NOT NULL DEFAULT 'chatgpt_quadron',
                attempt INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                claimed_at TEXT,
                sent_at TEXT,
                replied_at TEXT,
                consumed_at TEXT,
                updated_at TEXT NOT NULL,
                archived_at TEXT NOT NULL
            )""")
            archive_cols = {r["name"] for r in db.execute("PRAGMA table_info(carrier_jobs_archive)")}
            if "intake_at" not in archive_cols:
                db.execute("ALTER TABLE carrier_jobs_archive ADD COLUMN intake_at TEXT")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_workers (
                carrier_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL DEFAULT 'external',
                first_seen TEXT NOT NULL,
                last_claim_at TEXT,
                last_heartbeat_at TEXT,
                last_report_at TEXT,
                jobs_done INTEGER NOT NULL DEFAULT 0,
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL DEFAULT 'active',
                note TEXT
            )""")
            worker_cols = {r["name"] for r in db.execute("PRAGMA table_info(carrier_workers)").fetchall()}
            if "last_heartbeat_at" not in worker_cols:
                db.execute("ALTER TABLE carrier_workers ADD COLUMN last_heartbeat_at TEXT")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_dead_letters (
                job_id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                delivery_id TEXT NOT NULL,
                recipient TEXT NOT NULL,
                endpoint_ref TEXT NOT NULL,
                reason TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_authorizations (
                carrier_id TEXT PRIMARY KEY,
                token_sha256 TEXT NOT NULL,
                authorized_by TEXT NOT NULL,
                authorization_ref TEXT NOT NULL,
                probe_sha256 TEXT NOT NULL,
                evidence_kind TEXT NOT NULL DEFAULT 'codex_tools_cli_probe',
                evidence_sha256 TEXT,
                authorized_at TEXT NOT NULL,
                expires_at TEXT,
                revoked_at TEXT
            )""")
            auth_cols = {r["name"] for r in db.execute("PRAGMA table_info(carrier_authorizations)").fetchall()}
            if "evidence_kind" not in auth_cols:
                db.execute("ALTER TABLE carrier_authorizations ADD COLUMN evidence_kind TEXT NOT NULL DEFAULT 'codex_tools_cli_probe'")
            if "evidence_sha256" not in auth_cols:
                db.execute("ALTER TABLE carrier_authorizations ADD COLUMN evidence_sha256 TEXT")
            if "project" not in auth_cols:
                db.execute("ALTER TABLE carrier_authorizations ADD COLUMN project TEXT")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_queue_policy (
                policy_id INTEGER PRIMARY KEY CHECK(policy_id=1),
                require_authorized_carriers INTEGER NOT NULL DEFAULT 0
            )""")
            db.execute("INSERT OR IGNORE INTO carrier_queue_policy(policy_id,require_authorized_carriers) VALUES(1,0)")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_poll_rotation (
                project TEXT PRIMARY KEY,
                next_read TEXT NOT NULL CHECK(next_read IN ('first','regular'))
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_drive_replies (
                project TEXT NOT NULL, delivery_id TEXT NOT NULL,
                recipient TEXT NOT NULL, generation INTEGER NOT NULL, assignment_id TEXT,
                relative_path TEXT NOT NULL, file_sha256 TEXT NOT NULL,
                reply_text TEXT NOT NULL, collected_at TEXT NOT NULL,
                dispatch_status TEXT NOT NULL DEFAULT 'unknown',
                PRIMARY KEY(project,delivery_id)
            )""")
            receipt_columns = {row["name"] for row in db.execute("PRAGMA table_info(carrier_drive_replies)")}
            if "dispatch_status" not in receipt_columns:
                db.execute("ALTER TABLE carrier_drive_replies ADD COLUMN dispatch_status TEXT NOT NULL DEFAULT 'unknown'")
            for column in ("first_observed_at", "verified_at"):
                if column not in receipt_columns:
                    db.execute(f"ALTER TABLE carrier_drive_replies ADD COLUMN {column} TEXT")
            db.execute("""CREATE TABLE IF NOT EXISTS carrier_provider_holds (
                transport TEXT PRIMARY KEY, outcome TEXT NOT NULL, observed_at TEXT NOT NULL,
                until_at TEXT NOT NULL, job_id TEXT NOT NULL
            )""")
            hold_cols = {r["name"] for r in db.execute("PRAGMA table_info(carrier_provider_holds)")}
            if "send_limited" not in hold_cols:
                db.execute("ALTER TABLE carrier_provider_holds ADD COLUMN send_limited INTEGER NOT NULL DEFAULT 0")
            if "recovery_probe" not in hold_cols:
                db.execute("ALTER TABLE carrier_provider_holds ADD COLUMN recovery_probe TEXT")
            if "probe_until" not in hold_cols:
                db.execute("ALTER TABLE carrier_provider_holds ADD COLUMN probe_until TEXT")

    def provider_holds(self) -> list[dict[str, Any]]:
        """Return active outbound holds for the transports used by this profile."""
        with self._connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT transport,outcome,observed_at,until_at,job_id FROM carrier_provider_holds "
                "WHERE until_at>? ORDER BY transport", (self._now_str(),))]

    def enqueue_send(
        self,
        *,
        project: str,
        effect_id: str,
        delivery_id: str,
        recipient: str,
        generation: int,
        endpoint_ref: str,
        marker: str,
        message_text: str,
        priority: int = 50,
        trace_id: str | None = None,
        interrupt: bool = False,
        eta_seconds: int | None = None,
        transport: str = "chatgpt_quadron",
    ) -> dict[str, Any]:
        if not all(isinstance(x, str) and x.strip() for x in (project, effect_id, delivery_id, recipient, endpoint_ref, marker, message_text)):
            raise ValueError("Carrier send identity and message fields must be non-empty strings")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("generation must be a positive integer")
        with self._tx() as db:
            job = self.enqueue_send_tx(db, project=project, effect_id=effect_id, delivery_id=delivery_id,
                                        recipient=recipient, generation=generation, endpoint_ref=endpoint_ref,
                                        marker=marker, message_text=message_text, priority=priority, trace_id=trace_id,
                                        interrupt=interrupt, eta_seconds=eta_seconds, transport=transport)
        self.notify_send_committed(transport)
        return job

    def enqueue_send_tx(
        self,
        db: sqlite3.Connection,
        *,
        project: str,
        effect_id: str,
        delivery_id: str,
        recipient: str,
        generation: int,
        endpoint_ref: str,
        marker: str,
        message_text: str,
        priority: int = 50,
        trace_id: str | None = None,
        interrupt: bool = False,
        eta_seconds: int | None = None,
        transport: str = "chatgpt_quadron",
        drive_reply_only: bool = False,
    ) -> dict[str, Any]:
        """Insert/reconcile a send using a caller-owned transaction on the profile DB."""
        if not all(isinstance(x, str) and x.strip() for x in (project, effect_id, delivery_id, recipient, endpoint_ref, marker, message_text)):
            raise ValueError("Carrier send identity and message fields must be non-empty strings")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("generation must be a positive integer")
        job_id = f"cj-{effect_id}"
        sha = hashlib.sha256(message_text.encode("utf-8")).hexdigest()
        transport = str(transport or "chatgpt_quadron")
        now = self._now_str()
        existing = db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone()
        if existing is not None:
            expected = (project, effect_id, delivery_id, recipient, generation, endpoint_ref, marker, sha, trace_id, transport,
                        int(drive_reply_only))
            observed = tuple(existing[k] for k in ("project", "effect_id", "delivery_id", "recipient", "generation", "endpoint_ref",
                                                   "marker", "message_sha256", "trace_id", "transport", "drive_reply_only"))
            if observed != expected:
                raise ValueError("idempotency key reused with conflicting Carrier send metadata")
            return dict(existing)
        db.execute(
            "INSERT INTO carrier_jobs(job_id,project,action,effect_id,delivery_id,recipient,generation,"
            "endpoint_ref,marker,message_text,message_sha256,state,created_at,updated_at,priority,attempt,trace_id,"
            "transport,kind,interrupt,eta_seconds,drive_reply_only) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,'deliver',?,?,?)",
            (job_id, project, "send", effect_id, delivery_id, recipient, generation,
             endpoint_ref, marker, message_text, sha, "queued", now, now, int(priority), trace_id,
             transport, int(bool(interrupt)),
             int(eta_seconds) if eta_seconds is not None else None, int(drive_reply_only)),
        )
        return {
            "job_id": job_id, "project": project, "action": "send", "effect_id": effect_id,
            "delivery_id": delivery_id, "recipient": recipient, "generation": generation,
            "endpoint_ref": endpoint_ref, "marker": marker, "message_sha256": sha,
            "state": "queued", "priority": int(priority), "trace_id": trace_id,
            "transport": transport, "kind": "deliver",
            "interrupt": int(bool(interrupt)), "eta_seconds": eta_seconds, "drive_reply_only": int(drive_reply_only),
        }

    def enqueue_discover(
        self,
        project: str,
        *,
        agent_id: str,
        generation: int = 1,
        token: str,
        priority: int = 80,
    ) -> dict[str, Any]:
        """Enqueue a read-only Quadron thread discovery job for a QUADREG token."""
        with self._tx() as db:
            return self.enqueue_discover_tx(
                db, project, agent_id=agent_id, generation=generation, token=token, priority=priority,
            )

    def enqueue_discover_tx(
        self,
        db: sqlite3.Connection,
        project: str,
        *,
        agent_id: str,
        generation: int = 1,
        token: str,
        priority: int = 80,
    ) -> dict[str, Any]:
        """Insert a discovery job using a caller's active transaction on this profile DB."""
        if not all(isinstance(x, str) and x.strip() for x in (project, agent_id, token)):
            raise ValueError("discover job requires non-empty project, agent_id, and token")
        tok_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
        job_id = f"cj-disc-{tok_hash}"
        effect_id = f"disc-{tok_hash}"
        delivery_id = f"disc:{agent_id}:{tok_hash}"
        endpoint_ref = f"discover:{tok_hash}"
        now = self._now_str()
        existing = db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone()
        if existing is not None:
            return dict(existing)
        db.execute(
            "INSERT INTO carrier_jobs(job_id,project,action,effect_id,delivery_id,recipient,generation,"
            "endpoint_ref,marker,message_text,message_sha256,state,created_at,updated_at,priority,attempt,"
            "transport,kind,token) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,'chatgpt_quadron','discover',?)",
            (job_id, project, "discover", effect_id, delivery_id, agent_id, int(generation),
             endpoint_ref, token, "", "", "queued", now, now, int(priority), token),
        )
        return dict(db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone())

    def enqueue_registration_handshake(
        self, registration: Mapping[str, Any], *, epoch: int, marker: str, message: str,
        launch_intent_id: str | None = None,
    ) -> dict[str, Any]:
        token = str(registration["token"])
        trace_id = str(epoch)
        effect = "reg-handshake-" + hashlib.sha256(token.encode()).hexdigest()[:20] + f"-{epoch}"
        if launch_intent_id:
            suffix = hashlib.sha256(launch_intent_id.encode("utf-8")).hexdigest()[:12]
            trace_id = f"{epoch}|launch={launch_intent_id}"
            effect += f"-{suffix}"
        with self._tx() as db:
            if launch_intent_id:
                prior = db.execute("SELECT * FROM carrier_jobs WHERE kind='registration_handshake' AND token=? AND trace_id=? "
                                   "ORDER BY created_at DESC, job_id DESC LIMIT 1", (token, trace_id)).fetchone()
            else:
                prior = db.execute("SELECT * FROM carrier_jobs WHERE kind='registration_handshake' AND token=? "
                                   "ORDER BY created_at DESC, job_id DESC LIMIT 1", (token,)).fetchone()
            if prior and prior["state"] not in {"cancelled", "rejected_not_sent"}:
                return dict(prior)
            job = self.enqueue_send_tx(
                db, project=registration["project"], effect_id=effect, delivery_id=effect,
                recipient=registration["agent_id"], generation=registration["generation"],
                endpoint_ref=registration["thread_id"], marker=marker, message_text=message,
                priority=80, trace_id=trace_id,
            )
            db.execute("UPDATE carrier_jobs SET kind='registration_handshake', token=? WHERE job_id=?",
                       (token, job["job_id"]))
            return dict(db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job["job_id"],)).fetchone())

    def _renew_uncertain_startup_probe_tx(
        self, db: sqlite3.Connection, row: Mapping[str, Any], now: str,
    ) -> None:
        """Replace one ambiguous startup probe with a new challenge in the selected launch."""
        trace = str(row["trace_id"] or "")
        if row["kind"] != "registration_handshake" or "|launch=" not in trace or "-R-" in row["marker"]:
            return
        allowed, _ = self._send_preflight_tx(db, row)
        if not allowed:
            return
        from ..prompts import render_handshake

        registration = db.execute("SELECT * FROM registrations WHERE token=?", (row["token"],)).fetchone()
        if row["message_text"] != render_handshake(nonce=registration["handshake_nonce"], marker=row["marker"]):
            return
        probe_id = secrets.token_hex(6)
        marker = f"{row['marker']}-R-{probe_id.upper()}"
        effect_id = f"{row['effect_id']}-probe-{probe_id}"
        job = self.enqueue_send_tx(
            db, project=row["project"], effect_id=effect_id, delivery_id=effect_id,
            recipient=row["recipient"], generation=row["generation"], endpoint_ref=row["endpoint_ref"],
            marker=marker, message_text=render_handshake(nonce=registration["handshake_nonce"], marker=marker),
            priority=row["priority"], trace_id=trace, transport=row["transport"],
        )
        db.execute("UPDATE carrier_jobs SET kind='registration_handshake', token=? WHERE job_id=?",
                   (row["token"], job["job_id"]))
        db.execute(
            "UPDATE carrier_jobs SET state='cancelled', outcome='STARTUP_PROBE_SUPERSEDED_UNCERTAIN', "
            "next_attempt_at=NULL, outcome_recorded=1, updated_at=? WHERE job_id=?",
            (now, row["job_id"]),
        )

    def enqueue_readonly_poll(
        self,
        project: str,
        *,
        kind: str,
        agent_id: str,
        generation: int = 1,
        endpoint_ref: str,
        marker: str,
        priority: int = 75,
        effect_id: str | None = None,
        delivery_id: str | None = None,
        token: str | None = None,
    ) -> dict[str, Any]:
        """Enqueue a read-only poll job (onboarding_read or inspect) starting in awaiting_reply."""
        if kind not in {"onboarding_read", "inspect"}:
            raise ValueError("kind must be 'onboarding_read' or 'inspect'")
        if not all(isinstance(x, str) and x.strip() for x in (project, agent_id, endpoint_ref, marker)):
            raise ValueError("readonly poll requires non-empty project, agent_id, endpoint_ref, marker")
        eid = effect_id or f"{kind}-{uuid.uuid4().hex[:12]}"
        did = delivery_id or f"{kind}:{agent_id}:{eid}"
        job_id = f"cj-{eid}"
        now = self._now_str()
        with self._tx() as db:
            existing = db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone()
            if existing is not None:
                return dict(existing)
            db.execute(
                "INSERT INTO carrier_jobs(job_id,project,action,effect_id,delivery_id,recipient,generation,"
                "endpoint_ref,marker,message_text,message_sha256,state,created_at,updated_at,priority,attempt,"
                "transport,kind,token) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,'chatgpt_quadron',?,?)",
                (job_id, project, "read_reply", eid, did, agent_id, int(generation),
                 endpoint_ref, marker, "", "", "awaiting_reply", now, now, int(priority), kind, token),
            )
            return dict(db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone())

    def _touch_worker_tx(
        self, db: sqlite3.Connection, carrier_id: str, *, mode: str = "external",
        claimed: bool = False, reported: bool = False, heartbeat: bool = False,
        failed: bool = False, note: str | None = None,
    ) -> None:
        now = self._now_str()
        row = db.execute("SELECT * FROM carrier_workers WHERE carrier_id=?", (carrier_id,)).fetchone()
        if row is None:
            db.execute(
                "INSERT INTO carrier_workers(carrier_id,mode,first_seen,last_claim_at,last_heartbeat_at,last_report_at,"
                "jobs_done,consecutive_failures,state,note) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (carrier_id, mode, now, now if claimed else None, now if heartbeat else None, now if reported else None,
                 1 if (reported and not failed) else 0, 1 if failed else 0, "active", note),
            )
        else:
            jobs_done = int(row["jobs_done"] or 0) + (1 if (reported and not failed) else 0)
            fails = (int(row["consecutive_failures"] or 0) + 1) if failed else (0 if reported else int(row["consecutive_failures"] or 0))
            db.execute(
                "UPDATE carrier_workers SET mode=?, last_claim_at=COALESCE(?, last_claim_at), "
                "last_heartbeat_at=COALESCE(?, last_heartbeat_at), "
                "last_report_at=COALESCE(?, last_report_at), jobs_done=?, consecutive_failures=?, "
                "note=COALESCE(?, note) WHERE carrier_id=?",
                (mode or row["mode"], now if claimed else None, now if heartbeat else None, now if reported else None,
                 jobs_done, fails, note, carrier_id),
            )

    def heartbeat(self, carrier_id: str, *, mode: str = "external", note: str | None = None) -> str:
        """Record an explicit liveness heartbeat for an idle or active Carrier."""
        if not isinstance(carrier_id, str) or not carrier_id.strip():
            raise ValueError("Carrier identity is required")
        now = self._now_str()
        with self._tx() as db:
            self._touch_worker_tx(db, carrier_id.strip(), mode=mode, heartbeat=True, note=note)
        return now

    @staticmethod
    def _verified_tools_probe(report: Mapping[str, Any]) -> bool:
        from ..probes import is_verified_codex_tools_probe

        return is_verified_codex_tools_probe(report)

    def set_carrier_authorization_required(self, required: bool) -> None:
        """Enable/disable the owner-integrated bearer authorization gate.

        The caller must be the trusted owner control path; this low-level queue
        object does not authenticate that caller itself.
        """
        if not isinstance(required, bool):
            raise ValueError("required must be boolean")
        with self._tx() as db:
            db.execute("UPDATE carrier_queue_policy SET require_authorized_carriers=? WHERE policy_id=1",
                       (int(required),))

    def authorize_carrier(
        self,
        carrier_id: str,
        *,
        authorized_by: str,
        authorization_ref: str,
        tools_probe: Mapping[str, Any] | None = None,
        desktop_transport_proof: Mapping[str, Any] | None = None,
        expires_at: str | None = None,
        project: str | None = None,
    ) -> str:
        """Issue a one-time bearer credential for an owner-selected, probed Carrier.

        The token proves possession of an owner-issued capability, not remote
        model identity. The owner path must source `tools_probe` from its saved
        verification report and record its own authorization event reference.
        """
        if not all(isinstance(x, str) and x.strip() for x in (carrier_id, authorized_by, authorization_ref)):
            raise ValueError("carrier, owner, and authorization reference are required")
        if project is not None and not project.strip():
            raise ValueError("project scope cannot be empty")
        if (tools_probe is None) == (desktop_transport_proof is None):
            raise ValueError("supply exactly one CLI probe or independent desktop transport proof")
        if tools_probe is not None:
            if not isinstance(tools_probe, Mapping) or not self._verified_tools_probe(tools_probe):
                raise PermissionError("a verified Codex tools probe is required")
            evidence_kind = "codex_tools_cli_probe"
            evidence = dict(tools_probe)
        else:
            proof = desktop_transport_proof
            if not isinstance(proof, Mapping):
                raise PermissionError("independent desktop transport proof is required")
            actions = proof.get("observed_actions")
            try:
                observed_at = datetime.fromisoformat(str(proof.get("observed_at") or ""))
            except ValueError:
                observed_at = None
            digest = str(proof.get("proof_sha256") or "")
            valid = (
                proof.get("evidence_kind") == "independent_desktop_transport"
                and proof.get("provider") == "chatgpt_desktop"
                and str(proof.get("carrier_id") or "") == carrier_id
                and str(proof.get("proof_ref") or "") == authorization_ref
                and isinstance(proof.get("verified_by"), str) and bool(str(proof.get("verified_by")).strip())
                and isinstance(actions, (list, tuple))
                and {"discover", "send", "read_reply"}.issubset({str(a) for a in actions})
                and observed_at is not None and observed_at.utcoffset() is not None
                and bool(re.fullmatch(r"[0-9a-fA-F]{64}", digest))
            )
            if not valid:
                raise PermissionError("desktop proof must identify its distinct evidence kind, verifier, proof hash, and discovery/send/read observations")
            evidence_kind = "independent_desktop_transport"
            evidence = dict(proof)
        if expires_at is not None:
            deadline = datetime.fromisoformat(expires_at)
            if deadline.utcoffset() is None or deadline <= self._now():
                raise ValueError("authorization expiry must be a future timezone-aware timestamp")
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        evidence_hash = hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        now = self._now_str()
        with self._tx() as db:
            db.execute(
                "INSERT INTO carrier_authorizations(carrier_id,token_sha256,authorized_by,authorization_ref,"
                "probe_sha256,evidence_kind,evidence_sha256,authorized_at,expires_at,project,revoked_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,NULL) "
                "ON CONFLICT(carrier_id) DO UPDATE SET token_sha256=excluded.token_sha256,"
                "authorized_by=excluded.authorized_by,authorization_ref=excluded.authorization_ref,"
                "probe_sha256=excluded.probe_sha256,evidence_kind=excluded.evidence_kind,"
                "evidence_sha256=excluded.evidence_sha256,authorized_at=excluded.authorized_at,"
                "expires_at=excluded.expires_at,project=excluded.project,revoked_at=NULL",
                (carrier_id.strip(), token_hash, authorized_by.strip(), authorization_ref.strip(), evidence_hash,
                 evidence_kind, evidence_hash, now, expires_at, project),
            )
        return token

    def revoke_carrier(self, carrier_id: str, *, project: str | None = None) -> bool:
        now = self._now_str()
        with self._tx() as db:
            cur = db.execute(
                "UPDATE carrier_authorizations SET revoked_at=? WHERE carrier_id=? AND revoked_at IS NULL "
                "AND (? IS NULL OR project=?)", (now, carrier_id, project, project),
            )
            return bool(cur.rowcount)

    def cli_carrier_authorized(
        self, project: str, carrier_id: str, token: str, tools_probe: Mapping[str, Any],
    ) -> bool:
        """Check the owner-issued project credential and its exact saved probe."""
        digest = hashlib.sha256(json.dumps(dict(tools_probe), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        with self._connect() as db:
            try:
                self._check_carrier_authorization_tx(
                    db, carrier_id, token, self._now_str(), project, required_probe_sha256=digest,
                )
            except PermissionError:
                return False
        return True

    @staticmethod
    def _check_carrier_authorization_tx(
        db: sqlite3.Connection, carrier_id: str, authorization_token: str | None, now: str,
        project: str, *, required_probe_sha256: str | None = None,
    ) -> None:
        policy = db.execute("SELECT require_authorized_carriers FROM carrier_queue_policy WHERE policy_id=1").fetchone()
        if required_probe_sha256 is None and (not policy or not int(policy[0])):
            return
        auth = db.execute("SELECT * FROM carrier_authorizations WHERE carrier_id=?", (carrier_id,)).fetchone()
        if auth is None or auth["revoked_at"] is not None:
            raise PermissionError("Carrier is not owner-authorized")
        if auth["expires_at"] and datetime.fromisoformat(auth["expires_at"]) <= datetime.fromisoformat(now):
            raise PermissionError("Carrier authorization has expired")
        if auth["project"] is not None and auth["project"] != project:
            raise PermissionError("Carrier is not authorized for this project")
        if required_probe_sha256 is not None and (
            auth["project"] != project or auth["evidence_kind"] != "codex_tools_cli_probe"
            or auth["probe_sha256"] != required_probe_sha256
        ):
            raise PermissionError("Carrier authorization does not match this project and probe")
        observed = hashlib.sha256(str(authorization_token or "").encode("utf-8")).hexdigest()
        if not secrets.compare_digest(observed, str(auth["token_sha256"])):
            raise PermissionError("Carrier owner authorization token is invalid")

    def list_workers(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM carrier_workers ORDER BY last_claim_at DESC").fetchall()
        return [dict(r) for r in rows]

    def due_job_count(self, project: str, *, prefer_drive_replies: bool = False) -> int:
        now = self._now_str()
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) FROM carrier_jobs WHERE project=? "
                "AND state IN ('queued','awaiting_reply','uncertain') "
                "AND (drive_reply_only=0 OR state='queued') "
                "AND (?=0 OR kind<>'deliver' OR drive_reply_only=1) "
                "AND (next_attempt_at IS NULL OR next_attempt_at <= ?)",
                (project, int(prefer_drive_replies), now),
            ).fetchone()
        return int(row[0]) if row else 0

    def reclaim_expired_claims(self, project: str) -> list[str]:
        """Fence expired claims; uncertain sends require marker reconciliation before retry."""
        with self._tx() as db:
            return self._reclaim_expired_tx(db, self._now_str(), project)

    def unconfirmed_drive_sends(self, project: str, *, db: sqlite3.Connection | None = None) -> set[str]:
        """Keep an assignment pinned while its original external effect may still happen."""
        with self._connect() if db is None else contextlib.nullcontext(db) as conn:
            return {row[0] for row in conn.execute(
                "SELECT delivery_id FROM carrier_jobs WHERE project=? AND drive_reply_only=1 AND sent_at IS NULL "
                "AND state IN ('in_flight_send','uncertain','in_flight_reconcile')", (project,))}

    def has_due_luna_send(self, project: str) -> bool:
        """Avoid busy writer transactions and provider-session lookups while all work is remote."""
        now = self._now_str()
        with self._connect() as db:
            return db.execute(
                "SELECT 1 FROM carrier_jobs WHERE project=? AND drive_reply_only=1 AND transport='chatgpt_quadron' "
                "AND kind='deliver' AND ((state='queued' AND (next_attempt_at IS NULL OR next_attempt_at<=?)) "
                "OR (state='in_flight_send' AND lease_until<=?)) LIMIT 1", (project, now, now)).fetchone() is not None

    @staticmethod
    def _reclaim_expired_tx(db: sqlite3.Connection, now: str, project: str | None = None) -> list[str]:
        rows = db.execute(
            "SELECT j.job_id,j.state,j.desktop_luna_claim,c.command_sha256 FROM carrier_jobs j "
            "LEFT JOIN carrier_luna_commands c ON c.project=j.project AND c.job_id=j.job_id "
            "WHERE j.state IN ('in_flight_send','in_flight_poll','in_flight_reconcile','in_flight_discover') "
            "AND j.lease_until<=?" + (" AND j.project=?" if project is not None else ""),
            (now, project) if project is not None else (now,),
        ).fetchall()
        for row in rows:
            state = row["state"]
            preauth = state == "in_flight_send" and row["desktop_luna_claim"] and row["command_sha256"] is None
            if preauth:
                restored = "rejected_not_sent"
            elif state in {"in_flight_send", "in_flight_reconcile"}:
                restored = "uncertain"
            else:
                restored = "queued" if state == "in_flight_discover" else "awaiting_reply"
            db.execute("UPDATE carrier_jobs SET state=?,claimed_by=NULL,claim_token=NULL,lease_until=NULL,updated_at=?,"
                       "outcome=CASE WHEN ? THEN 'LUNA_PREAUTH_EXPIRED' ELSE outcome END,"
                       "outcome_recorded=CASE WHEN ? THEN 0 ELSE outcome_recorded END WHERE job_id=?",
                       (restored, now, preauth, preauth, row["job_id"]))
        return [row["job_id"] for row in rows]

    @staticmethod
    def _protected_claim_priority(row: Mapping[str, Any]) -> bool:
        return bool(row["interrupt"] or row["priority"] >= 95 or row["kind"] != "deliver")

    def _luna_endpoint_interlocks_tx(self, db: sqlite3.Connection, project: str) -> set[str]:
        """Keep uncertain and live effects fenced; ignore proven terminal legacy sends before STOP."""
        rows = db.execute("SELECT project,endpoint_ref,state,drive_reply_only,sent_at,delivery_id,effect_id "
                          "FROM carrier_jobs WHERE state IN ('awaiting_reply','uncertain','in_flight_send',"
                          "'in_flight_poll','in_flight_reconcile','in_flight_discover')").fetchall()
        if not any(row["project"] == project and row["state"] == "awaiting_reply" and not row["drive_reply_only"]
                   and row["sent_at"] for row in rows):
            return {row["endpoint_ref"] for row in rows}
        snapshot = self._runtime_snapshot_tx(db, project, domains=("control", "dispatch")) or {}
        stop_epoch = (snapshot.get("control") or {}).get("last_stop_epoch", 0)
        dispatches = (snapshot.get("dispatch") or {}).get("dispatches") or {}
        effects = (snapshot.get("runtime") or {}).get("effects") or {}
        blocked = set()
        for row in rows:
            old = dispatches.get(row["delivery_id"]) or {}
            old_effect = effects.get(row["effect_id"]) or {}
            epoch = old_effect.get("epoch")
            closed_legacy = (row["project"] == project and row["state"] == "awaiting_reply"
                             and not row["drive_reply_only"] and row["sent_at"] and old.get("status") == "timed_out"
                             and old.get("effect_id") == row["effect_id"] and type(epoch) is int and epoch < stop_epoch)
            if not closed_legacy:
                blocked.add(row["endpoint_ref"])
        return blocked

    def luna_endpoint_interlocks(self, project: str) -> set[str]:
        with self._connect() as db:
            db.execute("BEGIN")
            return self._luna_endpoint_interlocks_tx(db, project)

    def _prioritize_overdue_first_reads(
        self, db: sqlite3.Connection, project: str, rows: list[sqlite3.Row], *, now: str,
        in_flight_endpoints: set[str], kinds: set[str] | None, transports: set[str] | None,
    ) -> tuple[list[sqlite3.Row], set[str]]:
        """Rotate overdue first research reads with ordinary observations."""
        cutoff = (datetime.fromisoformat(now) - timedelta(seconds=self.FIRST_RESEARCH_READ_GRACE_S)).isoformat(timespec="microseconds")
        possible = [row for row in rows if row["kind"] == "deliver" and row["transport"] == "chatgpt_quadron"
                    and not row["drive_reply_only"]
                    and row["state"] == "awaiting_reply" and row["sent_at"]
                    and not row["polls"] and not row["intake_seen"]
                    and row["next_attempt_at"] and row["next_attempt_at"] <= cutoff
                    and row["endpoint_ref"] not in in_flight_endpoints and not self._protected_claim_priority(row)
                    and (kinds is None or row["kind"] in kinds) and (transports is None or row["transport"] in transports)]
        if not possible:
            return rows, set()
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='projections'").fetchone():
            return rows, set()
        projection = db.execute("SELECT state_json FROM projections WHERE project=? AND domain='dispatch'", (project,)).fetchone()
        try:
            dispatch_state = json.loads(projection["state_json"]) if projection is not None else {}
        except (TypeError, ValueError):
            return rows, set()
        records = dispatch_state.get("dispatches") if isinstance(dispatch_state, dict) else None
        if not isinstance(records, dict):
            return rows, set()
        first: set[str] = set()
        for row in possible:
            record = records.get(row["delivery_id"]) or {}
            if (record.get("status") == "open" and record.get("dispatch_kind") == "task" and record.get("route") == "carrier_queue"
                    and (record.get("context") or {}).get("deep_research")
                    and (record.get("effect_id"), record.get("agent_id"), record.get("generation"), record.get("endpoint_ref"), record.get("marker"))
                    == (row["effect_id"], row["recipient"], row["generation"], row["endpoint_ref"], row["marker"])):
                first.add(row["job_id"])
        if not first:
            return rows, first
        rotation = db.execute("SELECT next_read FROM carrier_poll_rotation WHERE project=?", (project,)).fetchone()
        first_turn = rotation is None or rotation["next_read"] == "first"

        def order(row: sqlite3.Row) -> tuple[int, str]:
            if self._protected_claim_priority(row):
                return 0, ""
            if row["job_id"] in first:
                return (1 if first_turn else 2), row["next_attempt_at"]
            if row["state"] in {"awaiting_reply", "uncertain"}:
                return (2 if first_turn else 1), row["next_attempt_at"] or row["created_at"]
            return 3, ""

        return sorted(rows, key=order), first

    def _claim_one_tx(
        self,
        db: sqlite3.Connection,
        project: str,
        *,
        carrier_id: str,
        now: str,
        lease_until: str,
        include_uncertain: bool,
        send_only: bool,
        kinds: set[str] | None,
        transports: set[str] | None,
        exclude_endpoints: set[str],
        mode: str,
        prefer_drive_replies: bool,
        luna_relay_agent_id: str | None = None,
    ) -> dict[str, Any] | None:
        # Cross-project physical endpoint interlock (same thread enrolled in multiple projects).
        in_flight_rows = db.execute(
            "SELECT j.endpoint_ref, j.transport, (c.job_id IS NULL OR c.authorized_at IS NOT NULL) AS provider_busy "
            "FROM carrier_jobs j LEFT JOIN carrier_luna_commands c ON j.project=c.project AND j.job_id=c.job_id "
            "WHERE j.state IN ('in_flight_send','in_flight_poll','in_flight_reconcile','in_flight_discover')"
        ).fetchall()
        in_flight_endpoints = {str(r["endpoint_ref"]) for r in in_flight_rows} | set(exclude_endpoints)
        uncertain_rows = db.execute(
            "SELECT DISTINCT endpoint_ref FROM carrier_jobs WHERE state='uncertain'"
        ).fetchall()
        uncertain_endpoints = {str(r["endpoint_ref"]) for r in uncertain_rows}
        awaiting_rows = db.execute(
            "SELECT DISTINCT endpoint_ref FROM carrier_jobs WHERE state='awaiting_reply'"
        ).fetchall()
        awaiting_endpoints = {str(r["endpoint_ref"]) for r in awaiting_rows}
        luna_blocked = self._luna_endpoint_interlocks_tx(db, project) if mode == "desktop_luna" else None
        limits = {str(row["transport"]): row for row in db.execute(
            "SELECT * FROM carrier_provider_holds WHERE outcome='RATE_LIMIT_ERROR' OR send_limited=1",
        )}
        busy_transports = {str(row["transport"]) for row in in_flight_rows if row["provider_busy"]}
        paced_sends = set()
        recent_send = (datetime.fromisoformat(now) - timedelta(seconds=8)).isoformat(timespec="microseconds")
        recent_recovery = (datetime.fromisoformat(now) - timedelta(seconds=60)).isoformat(timespec="microseconds")
        for transport, limit in limits.items():
            if limit["outcome"] == "RATE_LIMIT_RECOVERED" and limit["until_at"] >= recent_recovery:
                busy = db.execute(
                    "SELECT 1 FROM carrier_jobs WHERE transport=? AND (state='in_flight_send' OR sent_at>?) LIMIT 1",
                    (transport, recent_send),
                ).fetchone()
                if busy:
                    paced_sends.add(transport)

        states = ("queued", "awaiting_reply", "uncertain") if include_uncertain else ("queued", "awaiting_reply")
        if send_only:
            states = ("queued",)
        marks = ",".join("?" for _ in states)
        filters = []
        params = [project, *states, now]
        for column, values in (("kind", kinds), ("transport", transports)):
            if values is not None:
                if not values:
                    return None
                filters.append(" AND " + column + " IN (" + ",".join("?" for _ in values) + ")")
                params.extend(sorted(values))
        if mode == "desktop_luna":
            filters.append(" AND drive_reply_only=1")
            if luna_relay_agent_id is not None:
                filters.append(" AND NOT EXISTS (SELECT 1 FROM carrier_luna_attempts AS a "
                               "WHERE a.project=carrier_jobs.project AND a.job_id=carrier_jobs.job_id "
                               "AND a.relay_agent_id=? AND a.authorized_at IS NULL)")
                params.append(luna_relay_agent_id)
        # Order: priority DESC, reconcile > poll > discover > send, created_at ASC
        candidates = db.execute(
            f"SELECT * FROM carrier_jobs WHERE project=? AND state IN ({marks}) "
            "AND (next_attempt_at IS NULL OR next_attempt_at <= ?) " + "".join(filters) +
            " ORDER BY priority DESC, "
            "CASE state WHEN 'uncertain' THEN 0 WHEN 'awaiting_reply' THEN 1 ELSE 2 END ASC, "
            "CASE kind WHEN 'discover' THEN 0 ELSE 1 END ASC, "
            "created_at ASC, rowid ASC",
            params,
        ).fetchall()
        promoted_reads: set[str] = set()
        if not send_only:
            candidates, promoted_reads = self._prioritize_overdue_first_reads(
                db, project, candidates, now=now, in_flight_endpoints=in_flight_endpoints,
                kinds=kinds, transports=transports,
            )
        chosen = None
        for row in candidates:
            kind = str(row["kind"] or "deliver")
            if mode == "desktop_luna" and (not self.desktop_luna_relay or carrier_id != f"Desktop-{project}"
                    or not row["drive_reply_only"] or row["transport"] != "chatgpt_quadron" or kind != "deliver"):
                continue
            if prefer_drive_replies and kind == "deliver" and not row["drive_reply_only"]:
                continue
            if row["drive_reply_only"] and (mode not in {"cli", "desktop_luna"} or row["state"] != "queued"):
                continue
            if send_only and (row["state"] != "queued" or kind not in {"deliver", "registration_handshake"}):
                continue
            transport = str(row["transport"])
            if transport == self.CODEX_PEER_TRANSPORT and (transports is None or transport not in transports):
                continue
            limit = limits.get(transport)
            rate_hold = limit is not None and limit["outcome"] == "RATE_LIMIT_ERROR"
            if rate_hold and (limit["until_at"] > now or transport in busy_transports):
                continue
            if kinds is not None and kind not in kinds:
                continue
            if transports is not None and str(row["transport"] or "chatgpt_quadron") not in transports:
                continue
            if kind in {"discover", "onboarding_read", "registration_handshake"} and row["token"]:
                has_registrations = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='registrations' AND type='table'"
                ).fetchone()
                if has_registrations:
                    registration = db.execute(
                        "SELECT state, expires_at, generation FROM registrations WHERE token=? AND project=? AND agent_id=?",
                        (row["token"], project, row["recipient"]),
                    ).fetchone()
                    # A previously sent handshake or uncertain effect still needs
                    # observation/reconciliation. Only suppress work that has not
                    # sent anything (plus token-based discovery and onboarding reads).
                    unsent_handshake = kind == "registration_handshake" and row["state"] == "queued"
                    pre_send_read = kind in {"discover", "onboarding_read"}
                    if unsent_handshake or pre_send_read:
                        expected_states = {
                            "discover": {"waiting"},
                            "onboarding_read": {"bound"},
                            "registration_handshake": {"handshake"},
                        }[kind]
                        invalid = (
                            registration is None
                            or registration["expires_at"] <= now
                            or int(registration["generation"] or 0) != int(row["generation"])
                            or str(registration["state"] or "") not in expected_states
                        )
                        if invalid:
                            outcome = "REGISTRATION_STALE" if registration is not None else "REGISTRATION_MISSING"
                            db.execute(
                                "UPDATE carrier_jobs SET state='cancelled', outcome=?, updated_at=? WHERE job_id=?",
                                (outcome, now, row["job_id"]),
                            )
                            continue
            ep = str(row["endpoint_ref"])
            if ep in in_flight_endpoints:
                continue
            if row["state"] == "queued" and kind in {"deliver", "registration_handshake"}:
                if transport in paced_sends or (rate_hold and (limit["probe_until"] or "") > now):
                    continue
                if ep in uncertain_endpoints:
                    continue
                if luna_blocked is not None and ep in luna_blocked:
                    continue
                if luna_blocked is None and ep in awaiting_endpoints and not int(row["interrupt"] or 0):
                    continue
                allowed, reason = self._send_preflight_tx(db, row)
                if not allowed:
                    if reason in {"project_not_running", "provider_hold", "codex_peer_endpoint_busy"}:
                        continue
                    db.execute(
                        "UPDATE carrier_jobs SET state='rejected_not_sent', outcome=?, outcome_recorded=0, updated_at=? "
                        "WHERE job_id=? AND state='queued'",
                        (f"PRE_SEND_GATE:{reason}"[:100], now, row["job_id"]),
                    )
                    continue
            chosen = row
            break
        if chosen is None:
            return None
        kind = str(chosen["kind"] or "deliver")
        if chosen["state"] == "queued" and kind == "discover":
            next_state, action = "in_flight_discover", "discover"
        elif chosen["state"] == "queued":
            next_state, action = "in_flight_send", "send"
        elif chosen["state"] == "uncertain":
            next_state, action = "in_flight_reconcile", "reconcile_uncertain"
        else:
            next_state, action = "in_flight_poll", "read_reply"
        tok = uuid.uuid4().hex
        db.execute(
            "UPDATE carrier_jobs SET state=?, claimed_by=?, claim_token=?, claim_generation=claim_generation+1, "
            "lease_until=?, attempt=attempt+1, desktop_luna_claim=?, claimed_at=COALESCE(claimed_at, ?), updated_at=? WHERE job_id=?",
            (next_state, carrier_id, tok, lease_until, int(mode == "desktop_luna"), now, now, chosen["job_id"]),
        )
        if (promoted_reads and action in {"read_reply", "reconcile_uncertain"} and not self._protected_claim_priority(chosen)):
            next_read = "regular" if chosen["job_id"] in promoted_reads else "first"
            db.execute("INSERT INTO carrier_poll_rotation(project,next_read) VALUES(?,?) "
                       "ON CONFLICT(project) DO UPDATE SET next_read=excluded.next_read", (project, next_read))
        item = dict(chosen)
        item["action"] = action
        item["state"] = next_state
        item["claimed_by"] = carrier_id
        item["claim_token"] = tok
        item["claim_generation"] = int(chosen["claim_generation"] or 0) + 1
        item["lease_until"] = lease_until
        item["attempt"] = int(chosen["attempt"] or 0) + 1
        return item

    def claim_next(
        self,
        project: str,
        *,
        carrier_id: str,
        claim_ttl_seconds: float = 300.0,
        include_uncertain: bool = True,
        send_only: bool = False,
        kinds: set[str] | list[str] | None = None,
        transports: set[str] | list[str] | None = None,
        mode: str = "external",
        authorization_token: str | None = None,
    ) -> dict[str, Any] | None:
        batch = self.claim_batch(
            project, carrier_id=carrier_id, max_items=1, claim_ttl_seconds=claim_ttl_seconds,
            include_uncertain=include_uncertain, send_only=send_only, kinds=kinds, transports=transports, mode=mode,
            authorization_token=authorization_token,
        )
        return batch[0] if batch else None

    def claim_batch(
        self,
        project: str,
        *,
        carrier_id: str,
        max_items: int = 4,
        claim_ttl_seconds: float = 300.0,
        include_uncertain: bool = True,
        send_only: bool = False,
        kinds: set[str] | list[str] | None = None,
        transports: set[str] | list[str] | None = None,
        mode: str = "external",
        authorization_token: str | None = None,
        required_probe_sha256: str | None = None,
        prefer_drive_replies: bool = False,
        luna_relay_agent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        now_dt = self._now()
        now = now_dt.isoformat(timespec="microseconds")
        lease_until = (now_dt + timedelta(seconds=max(5.0, float(claim_ttl_seconds)))).isoformat(timespec="microseconds")
        kind_set = set(kinds) if kinds is not None else None
        transport_set = set(transports) if transports is not None else None
        if transport_set is not None and (mode != "desktop" or carrier_id != f"Desktop-{project}"
                                          or self.codex_peer_wakeup is None):
            transport_set.discard(self.CODEX_PEER_TRANSPORT)
        claimed: list[dict[str, Any]] = []
        limit = max(0, int(max_items))
        if limit == 0:
            return claimed
        with self._tx() as db:
            self._check_carrier_authorization_tx(
                db, carrier_id, authorization_token, now, project, required_probe_sha256=required_probe_sha256,
            )
            if required_probe_sha256 is not None:
                snapshot = self._runtime_snapshot_tx(db, project, domains=("control",), include_effects=False)
                if snapshot is None or (snapshot.get("control") or {}).get("mode") not in {"paused", "running"}:
                    return claimed
            self._touch_worker_tx(db, carrier_id, mode=mode, claimed=True, heartbeat=True)
            # Expire globally, not just within the requested project. Endpoint
            # interlocks are cross-project; leaving another project's dead lease
            # behind would otherwise block that thread indefinitely.
            self._reclaim_expired_tx(db, now)
            used_endpoints: set[str] = set()
            for _ in range(limit):
                item = self._claim_one_tx(
                    db, project, carrier_id=carrier_id, now=now, lease_until=lease_until,
                    include_uncertain=include_uncertain, send_only=send_only, kinds=kind_set, transports=transport_set,
                    exclude_endpoints=used_endpoints, mode=mode, prefer_drive_replies=prefer_drive_replies,
                    luna_relay_agent_id=luna_relay_agent_id,
                )
                if item is None:
                    break
                used_endpoints.add(str(item["endpoint_ref"]))
                claimed.append(item)
        return claimed

    def check_send_claim(
        self,
        project: str,
        job_id: str,
        *,
        carrier_id: str,
        claim_token: str,
        claim_generation: int,
        authorization_token: str | None = None,
        require_luna_command: bool = False,
    ) -> None:
        """Revalidate a claimed send in one read transaction before calling the provider."""
        if not isinstance(carrier_id, str) or not carrier_id.strip() or not isinstance(claim_token, str) or not claim_token.strip():
            raise PermissionError("Carrier identity and claim token are required")
        if type(claim_generation) is not int or claim_generation < 1:
            raise PermissionError("claim generation must be a positive integer")
        with self._connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM carrier_jobs WHERE project=? AND job_id=?", (project, job_id)).fetchone()
            now = self._now_str()
            self._check_carrier_authorization_tx(db, carrier_id, authorization_token, now, project)
            if (row is None or row["state"] != "in_flight_send" or row["claimed_by"] != carrier_id
                    or row["claim_generation"] != claim_generation
                    or not secrets.compare_digest(str(row["claim_token"] or "").encode(), claim_token.encode())):
                raise PermissionError("Carrier has no matching send claim in this project")
            if not row["lease_until"] or row["lease_until"] <= now:
                raise PermissionError("Carrier send claim lease expired")
            allowed, reason = self._send_preflight_tx(db, row)
            if not allowed:
                raise PermissionError(f"Carrier send claim is no longer authorized: {reason}")
            if require_luna_command or row["desktop_luna_claim"]:
                command = db.execute("SELECT relay_thread_id,relay_agent_id,relay_generation FROM carrier_luna_commands "
                                     "WHERE project=? AND job_id=? AND command_sha256 IS NOT NULL", (project, job_id)).fetchone()
                if not row["drive_reply_only"] or command is None or not self._luna_identity_current(db, project, *command):
                    raise PermissionError("Carrier send claim requires an authenticated current Luna command")

    def _luna_identity_current(self, db: sqlite3.Connection, project: str, thread_id: str,
                               agent_id: str, generation: int) -> bool:
        snapshot = self._runtime_snapshot_tx(db, project, domains=("control", "sessions"), include_effects=False) or {}
        agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        grant = ((snapshot.get("control") or {}).get("grants") or {}).get(agent_id) or {}
        if (agent.get("provider") != "codex" or agent.get("transport") != "local" or not agent.get("persistent")
                or agent.get("state") != "ready" or not (agent.get("verified") or agent.get("readiness") == "verified")
                or agent.get("generation") != generation or grant.get("generation") != generation
                or (agent.get("replacement") or {}).get("registration")
                or not str((agent.get("cli_options") or {}).get("model") or "").startswith("gpt-6-luna")):
            return False
        try:
            found = db.execute("SELECT project,agent_id,endpoint_ref,generation FROM provider_sessions_scoped_v2 "
                               "WHERE provider='codex' AND session_id=?", (thread_id,)).fetchall()
        except sqlite3.OperationalError:
            return False
        return len(found) == 1 and tuple(found[0]) == (project, agent_id, agent.get("endpoint_ref"), generation)

    def _luna_claim_current_tx(self, db: sqlite3.Connection, project: str, job: Mapping[str, Any], now: str) -> bool:
        row = db.execute("SELECT * FROM carrier_jobs WHERE project=? AND job_id=?", (project, job["job_id"])).fetchone()
        if (not self.desktop_luna_relay or row is None or not row["drive_reply_only"] or row["transport"] != "chatgpt_quadron"
                or row["state"] != "in_flight_send" or row["claimed_by"] != f"Desktop-{project}"
                or not row["lease_until"] or row["lease_until"] <= now
                or row["claim_token"] != job["claim_token"] or row["claim_generation"] != job["claim_generation"]):
            return False
        return self._send_preflight_tx(db, row)[0]

    def reserve_luna_packet(self, project: str, jobs: Sequence[Mapping[str, Any]], *, relay_thread_id: str,
                            relay_agent_id: str, relay_generation: int, prompt_sha256: str,
                            authorization_token: str | None) -> set[str]:
        """Reserve the whole packet in one transaction, or return the rows that must be removed."""
        with self._tx() as db:
            now = self._now_str()
            self._check_carrier_authorization_tx(db, f"Desktop-{project}", authorization_token, now, project)
            if not self._luna_identity_current(db, project, relay_thread_id, relay_agent_id, relay_generation):
                return {job["job_id"] for job in jobs}
            snapshot = self._runtime_snapshot_tx(db, project, domains=("dispatch",), include_effects=False) or {}
            if any(row.get("status") == "open" and row.get("agent_id") == relay_agent_id
                   and (row.get("context") or {}).get("memory_work") == "curate"
                   for row in (snapshot.get("dispatch") or {}).get("dispatches", {}).values()):
                raise LunaRelayBusy("Luna is reviewing a Quadron result")
            invalid = set()
            for job in jobs:
                exists = db.execute("SELECT 1 FROM carrier_luna_commands WHERE project=? AND job_id=?",
                                    (project, job["job_id"])).fetchone()
                if exists or not self._luna_claim_current_tx(db, project, job, now):
                    invalid.add(job["job_id"])
            if invalid:
                return invalid
            other = db.execute(
                "SELECT 1 FROM carrier_luna_commands c JOIN carrier_jobs j ON j.project=c.project AND j.job_id=c.job_id "
                "WHERE c.relay_thread_id=? AND j.state='in_flight_send' AND j.lease_until>? LIMIT 1", (relay_thread_id, now),
            ).fetchone()
            if other:
                raise LunaRelayBusy("A different request owns this Luna thread")
            if db.execute("SELECT 1 FROM carrier_jobs WHERE project=? AND recipient=? AND transport=? "
                          "AND state IN ('in_flight_send','awaiting_reply','in_flight_poll','uncertain','in_flight_reconcile') LIMIT 1",
                          (project, relay_agent_id, self.CODEX_PEER_TRANSPORT)).fetchone():
                raise LunaRelayBusy("A direct Codex conversation owns this Luna thread")
            db.executemany("INSERT INTO carrier_luna_commands (project,job_id,relay_thread_id,relay_agent_id,"
                           "relay_generation,prompt_sha256,requested_at) VALUES(?,?,?,?,?,?,?)",
                           [(project, job["job_id"], relay_thread_id, relay_agent_id, relay_generation, prompt_sha256, now)
                            for job in jobs])
        return set()

    def record_luna_relay_command(self, project: str, job: Mapping[str, Any], *, relay_thread_id: str,
                                  relay_agent_id: str, relay_generation: int, prompt_sha256: str,
                                  authorization_token: str | None, command_sha256: str | None = None) -> bool:
        """Bind the exact command to its reserved packet and current send claim."""
        if command_sha256 is None:
            rejected = self.reserve_luna_packet(project, [job], relay_thread_id=relay_thread_id,
                                                relay_agent_id=relay_agent_id, relay_generation=relay_generation,
                                                prompt_sha256=prompt_sha256, authorization_token=authorization_token)
            return not rejected
        with self._tx() as db:
            now = self._now_str()
            self._check_carrier_authorization_tx(db, f"Desktop-{project}", authorization_token, now, project)
            if (not self._luna_claim_current_tx(db, project, job, now)
                    or not self._luna_identity_current(db, project, relay_thread_id, relay_agent_id, relay_generation)):
                return False
            identity = (project, job["job_id"], relay_thread_id, relay_agent_id, relay_generation, prompt_sha256)
            updated = db.execute("UPDATE carrier_luna_commands SET authorized_at=?,command_sha256=? "
                                 "WHERE project=? AND job_id=? AND relay_thread_id=? AND relay_agent_id=? AND relay_generation=? "
                                 "AND prompt_sha256=? AND command_sha256 IS NULL", (now, command_sha256, *identity))
            return updated.rowcount == 1

    def renew_claim(
        self,
        job_id: str,
        *,
        carrier_id: str,
        claim_token: str,
        claim_generation: int,
        claim_ttl_seconds: float = 300.0,
        mode: str = "external",
    ) -> str:
        """Extend a live claim without changing its fencing identity.

        Renewal after expiry is rejected even when no replacement Carrier has
        claimed the job yet. That keeps a delayed worker from resurrecting a
        lease whose ownership window has already ended.
        """
        if not carrier_id.strip() or not claim_token.strip():
            raise PermissionError("Carrier identity and claim token are required")
        if isinstance(claim_generation, bool) or not isinstance(claim_generation, int) or claim_generation < 1:
            raise PermissionError("claim generation must be a positive integer")
        ttl = float(claim_ttl_seconds)
        if ttl < 5 or ttl > 24 * 60 * 60:
            raise ValueError("claim TTL must be between 5 seconds and 24 hours")
        now_dt = self._now()
        now = now_dt.isoformat(timespec="microseconds")
        until = (now_dt + timedelta(seconds=ttl)).isoformat(timespec="microseconds")
        with self._tx() as db:
            row = db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown carrier job: {job_id}")
            if (row["claimed_by"] != carrier_id or row["claim_token"] != claim_token
                    or row["claim_generation"] != claim_generation):
                raise PermissionError("Carrier identity or claim generation was superseded")
            if row["state"] not in {"in_flight_send", "in_flight_poll", "in_flight_reconcile", "in_flight_discover"}:
                raise ValueError(f"carrier job {job_id} has no renewable claim")
            if row["lease_until"] is None or row["lease_until"] <= now:
                raise PermissionError("Carrier claim lease expired")
            db.execute("UPDATE carrier_jobs SET lease_until=?, updated_at=? WHERE job_id=?", (until, now, job_id))
            self._touch_worker_tx(db, carrier_id, mode=mode, heartbeat=True)
        return until

    def report_done(
        self,
        job_id: str,
        *,
        outcome: str,
        carrier_id: str,
        claim_token: str,
        claim_generation: int,
        reply_text: str | None = None,
        reply_clipped: bool = False,
        found_thread: str | None = None,
        evidence_path: str | None = None,
        intake_seen: bool = False,
        fast_recheck: bool = False,
        first_reply_poll_delay_s: float | None = None,
        luna_reason: str = "",
        luna_alternates: set[str] | None = None,
    ) -> dict[str, Any]:
        outcome = outcome.upper()
        if not isinstance(carrier_id, str) or not carrier_id.strip():
            raise CarrierClaimRejected("authenticated Carrier identity is required")
        if not isinstance(claim_token, str) or not claim_token.strip():
            raise CarrierClaimRejected("claim token is required")
        if isinstance(claim_generation, bool) or not isinstance(claim_generation, int) or claim_generation < 1:
            raise CarrierClaimRejected("claim generation must be a positive integer")
        if not isinstance(reply_clipped, bool):
            raise ValueError("reply_clipped must be boolean")
        if outcome in {"REPLY_READY", "PARTIAL_CLIPPED"} and not isinstance(reply_text, str):
            raise ValueError(f"{outcome} requires reply_text")
        reply_sha = hashlib.sha256((reply_text or "").encode("utf-8")).hexdigest()
        if not isinstance(luna_reason, str) or len(luna_reason) > 300 or (luna_reason and outcome != "LUNA_COMMAND_DECLINED"):
            raise ValueError("A short decision reason belongs to a Luna decline")
        reason_field = "\0" + luna_reason if luna_reason else ""
        fingerprint = hashlib.sha256(
            f"{outcome}\0{reply_sha}\0{int(reply_clipped)}\0{found_thread or ''}\0{evidence_path or ''}\0{int(bool(intake_seen))}{reason_field}".encode()
        ).hexdigest()
        now_dt = self._now()
        now = now_dt.isoformat(timespec="microseconds")
        with self._tx() as db:
            row = db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown carrier job: {job_id}")
            if row["completed_claim_token"] == claim_token:
                if (row["completed_by"] == carrier_id and row["completed_claim_generation"] == claim_generation
                        and row["report_fingerprint"] == fingerprint):
                    return dict(row)
                raise CarrierClaimRejected("claim report conflicts with the already completed report")
            if row["claimed_by"] != carrier_id or row["claim_token"] != claim_token or row["claim_generation"] != claim_generation:
                raise CarrierClaimRejected("Carrier identity or claim generation was superseded")
            if row["state"] not in {"in_flight_send", "in_flight_poll", "in_flight_reconcile", "in_flight_discover"}:
                raise CarrierReportStateError(f"carrier job {job_id} cannot complete from state {row['state']}")
            if row["lease_until"] is None or row["lease_until"] <= now:
                raise CarrierClaimRejected("Carrier claim lease expired")

            cur_state = str(row["state"])
            stored_outcome = outcome
            outcome_recorded = 0
            next_attempt_at: str | None = None
            new_polls = int(row["polls"] or 0)
            intake_observed = cur_state in {"in_flight_poll", "in_flight_reconcile"} and (
                bool(intake_seen) or outcome == "INTAKE_CONFIRMED")
            new_intake_seen = int(row["intake_seen"] or intake_observed)
            new_partial = row["partial_text"]
            new_clip_reads = int(row["clip_reads"] or 0)
            new_reply = reply_text if reply_text is not None else row["reply_text"]
            new_clipped = int(reply_clipped)
            new_found_thread = row["found_thread"]
            new_evidence_path = row["evidence_path"]
            new_not_found_count = int(row["not_found_count"] or 0)
            new_last_not_found_at = row["last_not_found_at"]
            attempt = int(row["attempt"] or 1)
            worker_failed = False
            read_provider_fault = (
                outcome in {"PROVIDER_SYSTEM_ERROR", "RATE_LIMIT_ERROR"}
                and cur_state in {"in_flight_poll", "in_flight_reconcile"}
            ) or (outcome == "RATE_LIMIT_ERROR" and cur_state == "in_flight_discover")
            rate_limit_until = None
            hold = db.execute(
                "SELECT * FROM carrier_provider_holds WHERE transport=?",
                (row["transport"],),
            ).fetchone()
            if outcome == "RATE_LIMIT_ERROR":
                previous_rate_hold = hold and hold["outcome"] == "RATE_LIMIT_ERROR"
                if previous_rate_hold and hold["until_at"] > now:
                    rate_limit_until = hold["until_at"]
                else:
                    delay = 120 if cur_state == "in_flight_send" else 60
                    if previous_rate_hold:
                        previous_delay = (
                            datetime.fromisoformat(hold["until_at"]) - datetime.fromisoformat(hold["observed_at"])
                        ).total_seconds()
                        delay = min(300, max(delay, previous_delay * 2))
                    rate_limit_until = (now_dt + timedelta(seconds=delay)).isoformat(timespec="microseconds")

            if read_provider_fault:
                if cur_state == "in_flight_discover":
                    new_state = "queued"
                else:
                    new_state = "awaiting_reply" if new_intake_seen or cur_state == "in_flight_poll" else "uncertain"
                next_attempt_at = rate_limit_until or (now_dt + timedelta(seconds=60)).isoformat(timespec="microseconds")
            elif outcome == "READ_UNAVAILABLE" and cur_state in {"in_flight_poll", "in_flight_reconcile"}:
                # A failed per-conversation read is not a negative observation and does not
                # hold unrelated conversations. Preserve intake and retry this endpoint later.
                new_state = "awaiting_reply" if new_intake_seen or cur_state == "in_flight_poll" else "uncertain"
                new_polls += 1
                delay = min(300, 60 * 2 ** min(new_polls - 1, 3))
                next_attempt_at = (now_dt + timedelta(seconds=delay)).isoformat(timespec="microseconds")
            elif cur_state == "in_flight_send":
                if outcome == "SENT":
                    if (row["drive_reply_only"] and carrier_id == f"Desktop-{row['project']}"
                            and not db.execute("SELECT 1 FROM carrier_luna_commands WHERE project=? AND job_id=? "
                                               "AND command_sha256 IS NOT NULL", (row["project"], job_id)).fetchone()):
                        raise PermissionError("A Luna notification cannot be reported as a Quadron send")
                    new_state = "awaiting_reply"
                    eta = row["eta_seconds"]
                    minimum = 2.0 if row["transport"] == self.CODEX_PEER_TRANSPORT else self.first_poll_min_s
                    delay = max(minimum, min(self.first_poll_max_s, (float(eta) / 10.0) if eta is not None else minimum))
                    if first_reply_poll_delay_s is not None:
                        delay = max(delay, min(300.0, max(0.0, float(first_reply_poll_delay_s))))
                    next_attempt_at = (now_dt + timedelta(seconds=delay)).isoformat(timespec="microseconds") if delay > 0 else None
                elif outcome == "SEND_UNCERTAIN":
                    new_state = "uncertain"
                    next_attempt_at = (now_dt + timedelta(seconds=30)).isoformat(timespec="microseconds")
                    worker_failed = True
                elif outcome == "CODEX_PEER_PREFLIGHT_UNAVAILABLE" and row["transport"] == self.CODEX_PEER_TRANSPORT:
                    new_state = "queued" if attempt < 6 else "rejected_not_sent"
                    next_attempt_at = (now_dt + timedelta(seconds=min(90, 5 * 2 ** (attempt - 1)))).isoformat(timespec="microseconds")
                elif outcome == "THREAD_BUSY":
                    if attempt >= 6:
                        new_state = "rejected_not_sent"
                    else:
                        new_state = "queued"
                        backoff = min(60 * (2 ** (attempt - 1)), 1800)
                        next_attempt_at = (now_dt + timedelta(seconds=backoff)).isoformat(timespec="microseconds")
                elif outcome == "RATE_LIMIT_ERROR":
                    if attempt >= 6:
                        new_state = "rejected_not_sent"
                    else:
                        new_state = "queued"
                        next_attempt_at = rate_limit_until
                    worker_failed = True
                elif (outcome == "LUNA_BATCH_DEFERRED" and row["drive_reply_only"] and self.desktop_luna_relay
                      and carrier_id == f"Desktop-{row['project']}" and not db.execute(
                          "SELECT 1 FROM carrier_luna_commands WHERE project=? AND job_id=?", (row["project"], job_id),
                      ).fetchone()):
                    new_state = "queued"
                elif (outcome == "NO_ROLLOUT_FOUND" or (row["transport"] == self.CODEX_PEER_TRANSPORT
                                                       and outcome == "CODEX_PEER_PREFLIGHT_REFUSED")
                      or (row["drive_reply_only"] and self.desktop_luna_relay
                          and carrier_id == f"Desktop-{row['project']}" and outcome in {
                              "LUNA_COMMAND_UNOBSERVED", "LUNA_COMMAND_DECLINED", "LUNA_COMMAND_INVALID",
                              "LUNA_COMMAND_OMITTED", "LUNA_COMMAND_TIMEOUT", "LUNA_RELAY_CHANGED", "LUNA_REQUEST_REFUSED",
                              "LUNA_REQUEST_THREAD_BUSY", "LUNA_REQUEST_RATE_LIMIT_ERROR", "LUNA_REQUEST_NO_ROLLOUT_FOUND",
                              "LUNA_PACKET_ROW_STALE"})):
                    new_state = "rejected_not_sent"
                    if outcome.startswith("LUNA_"):
                        if outcome == "LUNA_PACKET_ROW_STALE" and db.execute(
                                "SELECT 1 FROM carrier_luna_commands WHERE project=? AND job_id=?", (row["project"], job_id)).fetchone():
                            raise CarrierClaimRejected("A different packet owns this delivery")
                        if db.execute("SELECT 1 FROM carrier_luna_commands WHERE project=? AND job_id=? AND authorized_at IS NOT NULL",
                                      (row["project"], job_id)).fetchone():
                            raise ValueError("An authorized physical send requires reconciliation")
                        if luna_reason:
                            db.execute("UPDATE carrier_luna_commands SET decision_reason=? WHERE project=? AND job_id=?",
                                       (luna_reason, row["project"], job_id))
                        if outcome in LUNA_RELAY_RETRYABLE and luna_alternates and attempt < 6:
                            attempted = {r[0] for r in db.execute(
                                "SELECT relay_agent_id FROM carrier_luna_attempts WHERE project=? AND job_id=? "
                                "AND authorized_at IS NULL UNION SELECT relay_agent_id FROM carrier_luna_commands "
                                "WHERE project=? AND job_id=?", (row["project"], job_id, row["project"], job_id))}
                            if luna_alternates - attempted:
                                new_state = "queued"
                else:
                    raise ValueError(f"outcome {outcome!r} is invalid from {cur_state}")
            elif cur_state == "in_flight_poll":
                if outcome == "REPLY_READY":
                    new_state = "reply_ready"
                elif outcome == "NO_REPLY":
                    new_state = "awaiting_reply"
                    new_polls += 1
                    schedule = (60, 120, 240, 300)
                    delay = (20 if fast_recheck and intake_seen and new_polls == 1
                             else schedule[min(new_polls - 1, len(schedule) - 1)])
                    next_attempt_at = (now_dt + timedelta(seconds=delay)).isoformat(timespec="microseconds")
                elif outcome == "INTAKE_NOT_FOUND":
                    new_state = "awaiting_reply" if new_intake_seen else "uncertain"
                    next_attempt_at = (now_dt + timedelta(seconds=30)).isoformat(timespec="microseconds")
                elif outcome == "PARTIAL_CLIPPED":
                    prev = str(row["partial_text"] or "")
                    chunk = str(reply_text or "")
                    if not prev:
                        combined = chunk
                    elif chunk in prev:
                        combined = prev
                    elif prev in chunk:
                        combined = chunk
                    else:
                        combined = prev + "\n" + chunk
                    new_partial = combined
                    new_clip_reads += 1
                    if new_clip_reads >= 3:
                        new_state = "reply_ready"
                        new_reply = combined
                        new_clipped = 1
                    else:
                        new_state = "awaiting_reply"
                        next_attempt_at = (now_dt + timedelta(seconds=30)).isoformat(timespec="microseconds")
                elif outcome in {"RESET_DETECTED", "NO_ROLLOUT_FOUND"}:
                    new_state = "failed_reset"
                else:
                    raise ValueError(f"outcome {outcome!r} is invalid from {cur_state}")
            elif cur_state == "in_flight_reconcile":
                if outcome == "INTAKE_CONFIRMED":
                    new_state = "awaiting_reply"
                    new_intake_seen = 1
                    new_not_found_count = 0
                elif outcome == "REPLY_READY":
                    new_state = "reply_ready"
                    new_not_found_count = 0
                elif outcome == "INTAKE_NOT_FOUND" and new_intake_seen:
                    new_state = "awaiting_reply"
                    new_not_found_count = 0
                    new_last_not_found_at = None
                    next_attempt_at = (now_dt + timedelta(seconds=60)).isoformat(timespec="microseconds")
                elif outcome == "INTAKE_NOT_FOUND":
                    # Repeated negative history is still not proof of non-delivery: the
                    # provider may expose the message later. Keep the send ambiguous and
                    # keep reconciling; never release the dispatch for automatic resend.
                    gap_ok = False
                    # Keep the earlier uncertainty acknowledgement idempotent once
                    # it has reached the owner ledger; repeated reads only update the
                    # Carrier's durable review evidence.
                    outcome_recorded = int(row["outcome_recorded"] or 0)
                    if new_not_found_count >= 1 and new_last_not_found_at:
                        try:
                            prev_dt = datetime.fromisoformat(str(new_last_not_found_at))
                            gap_ok = (now_dt - prev_dt).total_seconds() >= 60.0
                        except ValueError:
                            gap_ok = True
                    if gap_ok:
                        new_state = "uncertain"
                        new_not_found_count += 1
                        new_last_not_found_at = now
                    else:
                        new_state = "uncertain"
                        new_not_found_count = max(1, new_not_found_count)
                        if not new_last_not_found_at:
                            new_last_not_found_at = now
                    if new_not_found_count >= 2:
                        stored_outcome = "INTAKE_NOT_FOUND_REVIEW_REQUIRED"
                    next_attempt_at = (now_dt + timedelta(seconds=60)).isoformat(timespec="microseconds")
                else:
                    raise ValueError(f"outcome {outcome!r} is invalid from {cur_state}")
            elif cur_state == "in_flight_discover":
                if outcome == "FOUND":
                    if not isinstance(found_thread, str) or not found_thread.strip():
                        raise ValueError("discover FOUND requires non-empty found_thread")
                    if not isinstance(evidence_path, str) or not evidence_path.strip():
                        raise ValueError("discover FOUND requires non-empty evidence_path")
                    ev_file = Path(evidence_path)
                    if not ev_file.is_file():
                        raise ValueError(f"discover evidence_path does not exist: {evidence_path}")
                    ev_text = ev_file.read_text(encoding="utf-8", errors="replace")
                    tok = str(row["token"] or row["marker"] or "")
                    if tok not in ev_text or found_thread.strip() not in ev_text:
                        raise ValueError("discover evidence file must contain both the QUADREG token and the thread id")
                    new_state = "found"
                    new_found_thread = found_thread.strip()
                    new_evidence_path = str(ev_file)
                elif outcome == "NOT_FOUND":
                    new_state = "queued"
                    backoff = min(120 * (2 ** max(0, attempt - 1)), 600)
                    next_attempt_at = (now_dt + timedelta(seconds=backoff)).isoformat(timespec="microseconds")
                elif outcome == "AMBIGUOUS":
                    new_state = "failed_ambiguous"
                else:
                    raise ValueError(f"outcome {outcome!r} is invalid from {cur_state}")
            else:
                raise ValueError(f"invalid state {cur_state}")

            if cur_state == "in_flight_send" and new_state == "queued" and row["desktop_luna_claim"]:
                # Only positive proof of no Quadron send permits a new packet.
                # Keep the old proof for audit, but remove its authority before releasing the claim.
                if outcome in {"THREAD_BUSY", "RATE_LIMIT_ERROR"} or outcome in LUNA_RELAY_RETRYABLE:
                    db.execute("INSERT INTO carrier_luna_attempts "
                               "SELECT project,job_id,?,relay_thread_id,relay_agent_id,relay_generation,prompt_sha256,"
                               "requested_at,authorized_at,command_sha256,?,? FROM carrier_luna_commands "
                               "WHERE project=? AND job_id=?",
                               (claim_generation, outcome, now, row["project"], job_id))
                    db.execute("DELETE FROM carrier_luna_commands WHERE project=? AND job_id=?", (row["project"], job_id))

            # A repeated read of the same failed turn must not indefinitely extend a hold.
            # A new typed send rejection is a new provider observation.
            if ((outcome == "RATE_LIMIT_ERROR" and (read_provider_fault or cur_state == "in_flight_send"))
                    or (read_provider_fault and row["outcome"] != outcome)):
                hold_until = rate_limit_until or (now_dt + timedelta(minutes=5)).isoformat(timespec="microseconds")
                db.execute("INSERT INTO carrier_provider_holds "
                           "(transport,outcome,observed_at,until_at,job_id,send_limited) VALUES (?,?,?,?,?,?) "
                           "ON CONFLICT(transport) DO UPDATE SET outcome=excluded.outcome, "
                           "observed_at=excluded.observed_at, until_at=excluded.until_at, job_id=excluded.job_id, "
                           "send_limited=CASE WHEN carrier_provider_holds.outcome='RATE_LIMIT_ERROR' "
                           "THEN MAX(excluded.send_limited,carrier_provider_holds.send_limited) ELSE excluded.send_limited END, "
                           "recovery_probe=NULL, probe_until=NULL "
                           "WHERE excluded.until_at > carrier_provider_holds.until_at",
                           (row["transport"], outcome, now, hold_until, job_id, int(cur_state == "in_flight_send")))
            elif (hold and hold["outcome"] == "RATE_LIMIT_ERROR" and hold["send_limited"]
                  and hold["until_at"] <= row["updated_at"] and outcome == "SENT"):
                # A transport ACK can precede chat history visibility by several minutes.
                # Let readers observe this probe and delay other sends while proof is pending.
                probe_until = (now_dt + timedelta(seconds=120)).isoformat(timespec="microseconds")
                db.execute("UPDATE carrier_provider_holds SET recovery_probe=?, probe_until=? WHERE transport=?",
                           (job_id, probe_until, row["transport"]))
            elif (hold and hold["outcome"] == "RATE_LIMIT_ERROR" and hold["send_limited"]
                  and hold["recovery_probe"] == job_id and outcome in {"REPLY_READY", "INTAKE_CONFIRMED", "NO_REPLY"}
                  and intake_observed):
                db.execute(
                    "UPDATE carrier_provider_holds SET outcome='RATE_LIMIT_RECOVERED', until_at=?, "
                    "recovery_probe=NULL, probe_until=NULL WHERE transport=?", (now, row["transport"]),
                )
            elif (hold and hold["outcome"] == "RATE_LIMIT_ERROR" and hold["until_at"] <= row["updated_at"]
                  and not hold["send_limited"]
                  and outcome in {"SENT", "REPLY_READY", "NO_REPLY", "INTAKE_CONFIRMED",
                                  "INTAKE_NOT_FOUND", "FOUND", "NOT_FOUND", "AMBIGUOUS"}):
                db.execute(
                    "UPDATE carrier_provider_holds SET outcome='RATE_LIMIT_RECOVERED' WHERE transport=?",
                    (row["transport"],),
                )

            db.execute(
                "UPDATE carrier_jobs SET state=?, outcome=?, lease_until=NULL, next_attempt_at=?, "
                "polls=?, intake_seen=?, partial_text=?, clip_reads=?, reply_text=?, reply_clipped=?, "
                "found_thread=?, evidence_path=?, not_found_count=?, last_not_found_at=?, "
                "completed_by=?, completed_claim_token=?, completed_claim_generation=?, "
                "report_fingerprint=?, outcome_recorded=?, "
                "intake_at=COALESCE(intake_at, CASE WHEN ? THEN ? END), "
                "sent_at=COALESCE(sent_at, CASE WHEN ?='SENT' THEN ? ELSE NULL END), "
                "replied_at=COALESCE(replied_at, CASE WHEN ?='reply_ready' THEN ? ELSE NULL END), "
                "updated_at=? WHERE job_id=?",
                (new_state, stored_outcome, next_attempt_at, new_polls, new_intake_seen, new_partial, new_clip_reads,
                 new_reply, new_clipped, new_found_thread, new_evidence_path, new_not_found_count,
                 new_last_not_found_at, carrier_id, claim_token, claim_generation, fingerprint, outcome_recorded,
                 intake_observed, now,
                 outcome, now, new_state, now, now, job_id),
            )
            if cur_state == "in_flight_reconcile" and outcome == "INTAKE_NOT_FOUND" and not new_intake_seen and new_not_found_count >= 2:
                self._renew_uncertain_startup_probe_tx(db, row, now)
            self._touch_worker_tx(db, carrier_id, reported=True, heartbeat=True, failed=worker_failed)
            return dict(db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone())

    def move_to_dead_letter(self, job_id: str, *, reason: str) -> dict[str, Any]:
        now = self._now_str()
        with self._tx() as db:
            row = db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown carrier job: {job_id}")
            payload = dict(row)
            db.execute("UPDATE carrier_jobs SET state='dead_letter', lease_until=NULL, updated_at=? WHERE job_id=?", (now, job_id))
            db.execute(
                "INSERT OR REPLACE INTO carrier_dead_letters(job_id,project,delivery_id,recipient,endpoint_ref,reason,payload_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (job_id, row["project"], row["delivery_id"], row["recipient"], row["endpoint_ref"],
                 reason[:500], json.dumps(payload, default=str), now),
            )
            return {"job_id": job_id, "project": row["project"], "delivery_id": row["delivery_id"], "reason": reason}

    def list_dead_letters(self, project: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT job_id,project,delivery_id,recipient,endpoint_ref,reason,created_at "
                "FROM carrier_dead_letters WHERE project=? ORDER BY created_at DESC LIMIT 50",
                (project,),
            ).fetchall()
        return [dict(r) for r in rows]

    def cancel_unsent(self, project: str, *, delivery_ids: list[str] | None = None, reason: str = "cancelled") -> list[str]:
        """Withdraw queued (not yet claimed) sends: all of a project's (STOP) or specific deliveries.

        Only ``queued`` jobs are withdrawn; a job a Carrier already claimed may be in flight and
        is left for reconciliation, never silently dropped.
        """
        now = self._now_str()
        with self._tx() as db:
            if delivery_ids is None:
                rows = db.execute(
                    "SELECT job_id FROM carrier_jobs WHERE project=? AND state='queued' "
                    "AND (? != 'paused' OR kind NOT IN ('discover','registration_handshake'))",
                    (project, reason),
                ).fetchall()
            else:
                marks = ",".join("?" for _ in delivery_ids) or "''"
                rows = db.execute(
                    f"SELECT job_id FROM carrier_jobs WHERE project=? AND state='queued' AND delivery_id IN ({marks})",
                    (project, *delivery_ids),
                ).fetchall()
            ids = [r["job_id"] for r in rows]
            for job_id in ids:
                db.execute("UPDATE carrier_jobs SET state='cancelled', outcome=?, updated_at=? WHERE job_id=?",
                           (reason.upper()[:60], now, job_id))
        return ids

    def restore_launch_discovery(self, project: str, intent_id: str) -> None:
        """Restore unsent discovery jobs chosen again after an explicit owner STOP."""
        with self._tx() as db:
            snapshot = self._runtime_snapshot_tx(db, project) or {}
            control = snapshot.get("control") or {}
            intent = control.get("launch_intent") or {}
            if (control.get("mode") != "paused" or intent.get("id") != intent_id or intent.get("status") != "pending"
                    or intent.get("participants_finalized") is not True or intent.get("epoch") != control.get("epoch")
                    or intent.get("objective_revision") != control.get("objective_revision")):
                return
            chosen = {(p.get("agent_id"), p.get("generation"), p.get("registration_token_sha256"))
                      for p in intent.get("participants", []) if p.get("model_key") == "quadron"}
            if not chosen:
                return
            now = self._now_str()
            rows = db.execute(
                "SELECT j.job_id,r.agent_id,r.generation,r.token FROM carrier_jobs j JOIN registrations r ON j.token=r.token "
                "WHERE j.project=? AND r.project=j.project AND j.recipient=r.agent_id AND j.generation=r.generation "
                "AND j.kind='discover' AND j.state='cancelled' AND j.outcome='STOPPED' "
                "AND r.state='waiting' AND r.expires_at>?", (project, now),
            ).fetchall()
            for row in rows:
                identity = (row["agent_id"], row["generation"], hashlib.sha256(row["token"].encode()).hexdigest())
                if identity in chosen:
                    db.execute("UPDATE carrier_jobs SET state='queued', outcome=NULL, next_attempt_at=NULL, updated_at=? "
                               "WHERE job_id=?", (now, row["job_id"]))

    def cancel_launch_intent(self, project: str, intent_id: str, *, reason: str = "owner_cancelled") -> list[str]:
        """Withdraw only queued registration handshakes fenced to one launch intent."""
        if not intent_id:
            return []
        now = self._now_str()
        trace_suffix = f"|launch={intent_id}"
        with self._tx() as db:
            rows = db.execute(
                "SELECT job_id FROM carrier_jobs WHERE project=? AND kind='registration_handshake' "
                "AND state='queued' AND trace_id LIKE ?",
                (project, f"%{trace_suffix}"),
            ).fetchall()
            ids = [str(row["job_id"]) for row in rows]
            for job_id in ids:
                db.execute(
                    "UPDATE carrier_jobs SET state='cancelled', outcome=?, updated_at=? WHERE job_id=? AND state='queued'",
                    (reason.upper()[:60], now, job_id),
                )
        return ids

    def mark_outcome_recorded(self, job_id: str, state: str) -> None:
        with self._tx() as db:
            db.execute("UPDATE carrier_jobs SET outcome_recorded=1, updated_at=? WHERE job_id=? AND state=?",
                       (self._now_str(), job_id, state))

    def harvest_outcomes(self, project: str, *, mark: bool = True) -> list[dict[str, Any]]:
        """Return send refusals and uncertain sends for the dispatch ledger.

        With ``mark=False`` the caller marks each outcome recorded after writing it
        (``mark_outcome_recorded``), so a crash in between loses nothing."""
        now = self._now_str()
        with (self._tx() if mark else self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM carrier_jobs WHERE project=? AND outcome_recorded=0 "
                "AND (state IN ('rejected_not_sent','uncertain','failed','found','failed_reset','failed_ambiguous') "
                "OR (state='awaiting_reply' AND outcome='INTAKE_CONFIRMED')) "
                "ORDER BY updated_at", (project,),
            ).fetchall()
            items = [dict(r) for r in rows]
            for item in items if mark else []:
                db.execute("UPDATE carrier_jobs SET outcome_recorded=1, updated_at=? WHERE job_id=?",
                           (now, item["job_id"]))
            return items

    def harvest_replies(self, project: str, *, consume: bool = True) -> list[dict[str, Any]]:
        """Return completed carrier replies not yet consumed by the organization engine.

        With ``consume=False`` the caller marks each reply consumed after applying it
        (``mark_consumed``), so a crash between harvest and application loses nothing.
        """
        now = self._now_str()
        with (self._tx() if consume else self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM carrier_jobs WHERE project=? AND state='reply_ready' "
                "AND (next_attempt_at IS NULL OR next_attempt_at <= ?) ORDER BY updated_at",
                (project, now),
            ).fetchall()
            items = [dict(r) for r in rows]
            if consume:
                for item in items:
                    db.execute(
                        "UPDATE carrier_jobs SET state='consumed', consumed_at=COALESCE(consumed_at, ?), updated_at=? WHERE job_id=?",
                        (now, now, item["job_id"]),
                    )
            return items

    def defer_onboarding_reply(self, job_id: str) -> None:
        retry = (self._now() + timedelta(seconds=30)).isoformat(timespec="microseconds")
        with self._tx() as db:
            db.execute("UPDATE carrier_jobs SET next_attempt_at=? "
                       "WHERE job_id=? AND state='reply_ready' AND kind='onboarding_read'", (retry, job_id))

    def mark_consumed(self, job_id: str) -> None:
        now = self._now_str()
        with self._tx() as db:
            db.execute("UPDATE carrier_jobs SET state='consumed', consumed_at=COALESCE(consumed_at, ?), updated_at=? "
                       "WHERE job_id=? AND state IN ('reply_ready','found')",
                       (now, now, job_id))

    def pending_drive_replies(self, project: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT job_id,effect_id,delivery_id,recipient,generation,endpoint_ref,marker FROM carrier_jobs "
                "WHERE project=? AND drive_reply_only=1 AND (sent_at IS NOT NULL OR state IN ('uncertain','in_flight_reconcile')) "
                "AND state IN ('awaiting_reply','reply_ready','uncertain','in_flight_poll','in_flight_reconcile') "
                "ORDER BY sent_at", (project,),
            ).fetchall()
        return [dict(row) for row in rows]

    def consume_drive_reply(self, project: str, job_id: str, delivery_id: str, *, assignment_id: str | None, relative_path: str,
                            file_sha256: str, reply_text: str, dispatch_status: str,
                            first_observed_at: str | None = None, verified_at: str | None = None) -> None:
        now = self._now_str()
        with self._tx() as db:
            db.execute("INSERT OR IGNORE INTO carrier_drive_replies "
                       "(project,delivery_id,recipient,generation,assignment_id,relative_path,file_sha256,reply_text,collected_at,"
                       "dispatch_status,first_observed_at,verified_at) "
                       "SELECT project,delivery_id,recipient,generation,?,?,?,?,?,?,?,? FROM carrier_jobs "
                       "WHERE project=? AND job_id=? AND delivery_id=? AND drive_reply_only=1 "
                       "AND (sent_at IS NOT NULL OR state IN ('uncertain','in_flight_reconcile'))",
                       (assignment_id, relative_path, file_sha256, reply_text, now, dispatch_status,
                        first_observed_at, verified_at, project, job_id, delivery_id))
            db.execute("UPDATE carrier_jobs SET state='consumed', outcome='DRIVE_REPLY_COLLECTED', "
                       "intake_seen=1, intake_at=COALESCE(intake_at, ?), consumed_at=COALESCE(consumed_at, ?), "
                       "replied_at=COALESCE(replied_at, ?), lease_until=NULL, updated_at=? "
                       "WHERE project=? AND job_id=? AND delivery_id=? AND drive_reply_only=1 "
                       "AND state IN ('awaiting_reply','reply_ready','uncertain','in_flight_poll','in_flight_reconcile')",
                       (now, now, now, now, project, job_id, delivery_id))

    def drive_reply_receipts(self, project: str, delivery_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Verified Drive replies, ordered for a reproducible project digest."""
        if delivery_ids is not None and not delivery_ids:
            return []
        ids = tuple(dict.fromkeys(delivery_ids or ()))
        clause = " AND delivery_id IN (" + ",".join("?" for _ in ids) + ")" if ids else ""
        with self._connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM carrier_drive_replies WHERE project=?" + clause + " ORDER BY collected_at,delivery_id",
                (project, *ids))]

    _TERMINAL_ARCHIVE_STATES = (
        "consumed", "cancelled", "rejected_not_sent", "failed", "failed_reset", "failed_ambiguous", "dead_letter",
    )

    def archive_terminal_jobs(self, *, older_than_days: int = 30, project: str | None = None) -> dict[str, int]:
        """Move terminal carrier_jobs older than ``older_than_days`` to carrier_jobs_archive without text payloads.

        Never touches non-terminal rows.
        """
        now_dt = self._now()
        now_s = now_dt.isoformat(timespec="microseconds")
        cutoff = (now_dt - timedelta(days=max(0, int(older_than_days)))).isoformat(timespec="microseconds")
        marks = ",".join("?" for _ in self._TERMINAL_ARCHIVE_STATES)
        with self._tx() as db:
            if project is not None:
                rows = db.execute(
                    f"SELECT * FROM carrier_jobs WHERE project=? AND state IN ({marks}) AND updated_at < ?",
                    (project, *self._TERMINAL_ARCHIVE_STATES, cutoff),
                ).fetchall()
            else:
                rows = db.execute(
                    f"SELECT * FROM carrier_jobs WHERE state IN ({marks}) AND updated_at < ?",
                    (*self._TERMINAL_ARCHIVE_STATES, cutoff),
                ).fetchall()
            archived = 0
            for r in rows:
                db.execute(
                    """INSERT OR REPLACE INTO carrier_jobs_archive(
                        job_id,project,action,effect_id,delivery_id,recipient,generation,endpoint_ref,marker,
                        message_sha256,state,outcome,transport,attempt,created_at,claimed_at,sent_at,
                        replied_at,consumed_at,updated_at,archived_at,intake_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        r["job_id"], r["project"], r["action"], r["effect_id"], r["delivery_id"],
                        r["recipient"], r["generation"], r["endpoint_ref"], r["marker"],
                        r["message_sha256"], r["state"], r["outcome"], r["transport"], r["attempt"],
                        r["created_at"], r["claimed_at"], r["sent_at"], r["replied_at"],
                        r["consumed_at"], r["updated_at"], now_s, r["intake_at"],
                    ),
                )
                db.execute("DELETE FROM carrier_jobs WHERE job_id=?", (r["job_id"],))
                archived += 1
            remaining = int(db.execute("SELECT COUNT(*) AS c FROM carrier_jobs").fetchone()["c"])
            total_archived = int(db.execute("SELECT COUNT(*) AS c FROM carrier_jobs_archive").fetchone()["c"])
            return {"archived": archived, "remaining_active": remaining, "total_archived": total_archived}

    def latency_metrics(self, project: str) -> dict[str, Any]:
        """Compute stage latencies (seconds) from carrier_jobs timestamps."""
        from statistics import median

        def _delta(a: Any, b: Any) -> float | None:
            if not a or not b:
                return None
            try:
                da = datetime.fromisoformat(str(a).replace("Z", "+00:00"))
                db_dt = datetime.fromisoformat(str(b).replace("Z", "+00:00"))
                val = (db_dt - da).total_seconds()
                return val if val >= 0 else None
            except ValueError:
                return None

        c2cl: list[float] = []
        cl2s: list[float] = []
        s2r: list[float] = []
        sent_to_intake: list[float] = []
        intake_to_reply: list[float] = []
        r2a: list[float] = []
        with self._connect() as db:
            rows = db.execute(
                "SELECT created_at, claimed_at, sent_at, intake_at, replied_at, consumed_at "
                "FROM carrier_jobs WHERE project=? ORDER BY created_at DESC LIMIT 200",
                (project,),
            ).fetchall()
        for r in rows:
            d = _delta(r["created_at"], r["claimed_at"])
            if d is not None:
                c2cl.append(d)
            d = _delta(r["claimed_at"], r["sent_at"])
            if d is not None:
                cl2s.append(d)
            d = _delta(r["sent_at"], r["replied_at"])
            if d is not None:
                s2r.append(d)
            for start, end, samples in (("sent_at", "intake_at", sent_to_intake),
                                        ("intake_at", "replied_at", intake_to_reply)):
                elapsed = _delta(r[start], r[end])
                if elapsed is not None:
                    samples.append(elapsed)
            d = _delta(r["replied_at"], r["consumed_at"])
            if d is not None:
                r2a.append(d)

        def _stat(vals: list[float]) -> dict[str, Any]:
            return {"median_s": round(float(median(vals)), 2) if vals else None, "n": len(vals)}

        return {
            "created_to_claimed": _stat(c2cl),
            "claimed_to_sent": _stat(cl2s),
            "sent_to_reply": _stat(s2r),
            "sent_to_observed_intake": _stat(sent_to_intake),
            "observed_intake_to_reply": _stat(intake_to_reply),
            "reply_to_applied": _stat(r2a),
        }

    def open_research_activity(self, project: str, dispatches: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
        """Count distinct recipients by the strongest observed stage of open primary research."""
        stages = ("pending", "send_uncertain", "sent", "intake_observed", "reply_observed")
        ranks: dict[str, int] = {}
        research = {did: d for did, d in dispatches.items() if d.get("status") == "open"
                    and d.get("route") == "carrier_queue" and d.get("dispatch_kind") == "task"
                    and (d.get("context") or {}).get("deep_research")}
        if research:
            with self._connect() as db:
                rows = db.execute(
                    "SELECT delivery_id,effect_id,recipient,generation,endpoint_ref,state,intake_seen,sent_at "
                    "FROM carrier_jobs WHERE project=? AND transport='chatgpt_quadron' AND kind='deliver' "
                    "AND state IN ('queued','in_flight_send','uncertain','in_flight_reconcile','awaiting_reply',"
                    "'in_flight_poll','reply_ready')", (project,))
                for row in rows:
                    d = research.get(row["delivery_id"])
                    if not d or (d["effect_id"], d["agent_id"], d["generation"], d["endpoint_ref"]) != (
                            row["effect_id"], row["recipient"], row["generation"], row["endpoint_ref"]):
                        continue
                    if row["state"] == "reply_ready":
                        rank = 4
                    elif row["intake_seen"]:
                        rank = 3
                    elif row["state"] in {"uncertain", "in_flight_reconcile"}:
                        rank = 1
                    else:
                        rank = 2 if row["sent_at"] else 0
                    ranks[row["recipient"]] = max(rank, ranks.get(row["recipient"], 0))
        return {stage: sum(rank == i for rank in ranks.values()) for i, stage in enumerate(stages)}

    def list_jobs(self, project: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT job_id,action,effect_id,delivery_id,recipient,generation,endpoint_ref,marker,transport,"
                "state,claimed_by,completed_by,claim_generation,completed_claim_generation,reply_clipped,outcome_recorded,outcome,"
                "priority,attempt,lease_until,updated_at "
                "FROM carrier_jobs WHERE project=? ORDER BY created_at DESC LIMIT 50",
                (project,),
            ).fetchall()
        return [dict(r) for r in rows]

    def sent_evidence_since(self, project: str, at: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT delivery_id,recipient,sent_at,intake_at FROM carrier_jobs WHERE project=? AND sent_at>=? "
                "AND transport='chatgpt_quadron' UNION ALL "
                "SELECT delivery_id,recipient,sent_at,intake_at FROM carrier_jobs_archive WHERE project=? AND sent_at>=? "
                "AND transport='chatgpt_quadron'", (project, at, project, at)).fetchall()
        return [dict(row) for row in rows]

    def get_job_by_effect(self, project: str, effect_id: str) -> dict[str, Any] | None:
        """Return the durable outbox item for one effect, regardless of state."""
        with self._connect() as db:
            row = db.execute("SELECT * FROM carrier_jobs WHERE project=? AND effect_id=?", (project, effect_id)).fetchone()
        return dict(row) if row is not None else None

    def reconcile_dispatches(self, project: str, dispatches: Mapping[str, Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        """Describe dispatch/outbox gaps without guessing or replaying physical sends.

        Missing jobs can only be repaired by a caller that still has authoritative cargo;
        orphan jobs and uncertain sends remain evidence and must never be resent here.
        """
        with self._connect() as db:
            rows = db.execute("SELECT * FROM carrier_jobs WHERE project=? ORDER BY created_at", (project,)).fetchall()
        jobs = [dict(row) for row in rows]
        by_effect = {str(row["effect_id"]): row for row in jobs}
        dispatch_effects: dict[str, Mapping[str, Any]] = {}
        missing: list[dict[str, Any]] = []
        mismatched: list[dict[str, Any]] = []
        for did, record in dispatches.items():
            if not isinstance(record, Mapping) or record.get("route") != "carrier_queue":
                continue
            effect_id = str(record.get("effect_id") or "")
            if not effect_id:
                missing.append({"dispatch_id": str(did), "reason": "missing_effect_id"})
                continue
            dispatch_effects[effect_id] = record
            if effect_id not in by_effect:
                missing.append({"dispatch_id": str(did), "effect_id": effect_id,
                                "delivery_id": str(record.get("dispatch_id") or did),
                                "reason": "dispatch_without_outbox_job", "requires_authoritative_cargo": True})
                continue
            job = by_effect[effect_id]
            checks = {
                "delivery_id": str(record.get("dispatch_id") or did),
                "recipient": str(record.get("agent_id") or ""),
                "generation": int(record.get("generation") or 0),
                "endpoint_ref": str(record.get("endpoint_ref") or ""),
                "marker": str(record.get("marker") or ""),
                "trace_id": str(record.get("trace_id") or ""),
            }
            differences = {key: {"dispatch": expected, "carrier": job.get(key)}
                           for key, expected in checks.items()
                           if expected and str(job.get(key)) != str(expected)}
            if differences:
                mismatched.append({"dispatch_id": str(did), "effect_id": effect_id,
                                   "reason": "dispatch_outbox_identity_mismatch", "fields": differences,
                                   "physical_send_must_not_be_replayed": True})
        orphans = [{"job_id": row["job_id"], "effect_id": row["effect_id"], "delivery_id": row["delivery_id"],
                    "state": row["state"], "reason": "outbox_without_dispatch"}
                   for row in jobs if str(row["effect_id"]) not in dispatch_effects]
        uncertain = [{"job_id": row["job_id"], "effect_id": row["effect_id"], "delivery_id": row["delivery_id"],
                      "state": row["state"], "reason": "physical_delivery_uncertain"}
                     for row in jobs if row["state"] in {"uncertain", "in_flight_send", "in_flight_reconcile"}]
        return {"missing_jobs": missing, "mismatched_jobs": mismatched,
                "orphan_jobs": orphans, "uncertain_jobs": uncertain}
