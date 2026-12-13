"""Quadron QUADREG discovery/registration, readiness verification, org directory, replacement, and legacy migration (WS-5)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import secrets
import sqlite3
import tempfile
import threading
from functools import wraps
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import agents as _agents
from . import drive_memory as _drive_memory
from . import plain as _plain
from . import prompts as _prompts
from .adapters.live import LiveCarrierQueue
from .drive import FolderDrive

_DRIVE_FAIL_RE = re.compile(
    r"(?i)\b(failed|cannot|can't|unable|no access|not connected|permission denied|error|missing|unavailable)\b"
)
_REG_TTL_HOURS = 24
_FRESH_EVIDENCE_DAYS = 7
_START_LOCKS_GUARD = threading.Lock()
_START_LOCKS: dict[tuple[str, str, str], threading.RLock] = {}


def _registration_start_lock_path(db_path: str | Path, project: str, agent_id: str) -> Path:
    key = (str(Path(db_path).resolve()).casefold(), str(project), str(agent_id))
    lock_dir = Path(tempfile.gettempdir()) / "quad-registration-start-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_id = hashlib.sha256("\0".join(key).encode("utf-8")).hexdigest()
    return lock_dir / f"{lock_id}.sqlite3"


def _serialize_registration_start(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Serialize starts for the same profile/project/agent across controller instances."""
    @wraps(fn)
    def wrapped(self: "RegistrationManager", runtime: Any, owner_principal: Mapping[str, Any], project: str,
                *args: Any, **kwargs: Any) -> dict[str, Any]:
        key = (str(self.db_path.resolve()).casefold(), str(project), str(kwargs.get("agent_id", "")))
        with _START_LOCKS_GUARD:
            lock = _START_LOCKS.setdefault(key, threading.RLock())
        with lock:
            lock_db = sqlite3.connect(_registration_start_lock_path(self.db_path, project, str(kwargs.get("agent_id", ""))), timeout=30)
            try:
                lock_db.execute("PRAGMA busy_timeout=30000")
                lock_db.execute("BEGIN IMMEDIATE")
                return fn(self, runtime, owner_principal, project, *args, **kwargs)
            finally:
                # Closing rolls back/releases the lock on both normal returns and crashes.
                lock_db.close()
    return wrapped


def _now_dt(clock: Callable[[], datetime] | None = None) -> datetime:
    return (clock() if clock else datetime.now(timezone.utc)).astimezone(timezone.utc)


def _now_iso(clock: Callable[[], datetime] | None = None) -> str:
    return _now_dt(clock).isoformat(timespec="seconds")


def _parse_kv_reply(text: str) -> dict[str, str]:
    """Forgiving parser for onboarding reply lines (identity:, drive_read:, drive_write:, drive_edit:, continue:, understood:)."""
    out: dict[str, str] = {}
    keys = {"identity", "drive_read", "drive_write", "drive_edit", "continue", "understood"}
    for raw in str(text or "").splitlines():
        cleaned = _plain._clean_line(raw)
        if not cleaned or cleaned.upper().startswith("QUAD-END:"):
            continue
        k, sep, v = cleaned.partition(":")
        if not sep:
            continue
        kl = k.strip().lower().replace(r"\_", "_").replace(" ", "_")
        if kl in keys and kl not in out:
            out[kl] = v.strip()
    return out


class RegistrationManager:
    """Manages QUADREG registrations, org-level agent directory, enrollment, replacement, and legacy migration."""

    def __init__(self, db_path: str | Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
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
            db.execute("""CREATE TABLE IF NOT EXISTS registrations (
                token TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                purpose TEXT NOT NULL DEFAULT 'new',
                generation INTEGER NOT NULL DEFAULT 1,
                state TEXT NOT NULL DEFAULT 'waiting',
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                drive_read_code TEXT NOT NULL,
                hello_name TEXT NOT NULL,
                hello_code TEXT NOT NULL,
                onboard_marker TEXT NOT NULL,
                handshake_nonce TEXT NOT NULL,
                thread_id TEXT,
                allow_without_drive INTEGER NOT NULL DEFAULT 0,
                memory_verified INTEGER,
                understood TEXT,
                notes TEXT
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS org_agents (
                agent_id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                transport TEXT NOT NULL,
                endpoint_ref TEXT NOT NULL,
                generation INTEGER NOT NULL DEFAULT 1,
                capabilities_json TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                cli_options_json TEXT,
                last_verified_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ready',
                updated_at TEXT NOT NULL
            )""")

    def _submit(self, runtime: Any, owner_principal: Mapping[str, Any], project: str, cid: str, kind: str, body: dict[str, Any]) -> None:
        runtime.submit({
            "v": 1, "id": cid, "project": project, "actor": owner_principal["id"],
            "generation": int(owner_principal.get("generation") or 1),
            "kind": kind, "at": _now_iso(self._clock), "body": body,
        }, principal=dict(owner_principal))

    @_serialize_registration_start
    def start_quadron(
        self,
        runtime: Any,
        owner_principal: Mapping[str, Any],
        project: str,
        *,
        agent_id: str,
        drive: FolderDrive | None,
        publisher: _drive_memory.DriveMemoryPublisher | None = None,
        carrier_queue: LiveCarrierQueue | None = None,
        purpose: str = "new",
        allow_without_drive: bool = False,
        manual_mode: bool = False,
        drive_root_label: str = "QUAD",
        active_summary: str = "",
    ) -> dict[str, Any]:
        """Start a new or replacement Quadron registration with QUADREG token and Drive proofs."""
        queue_db = getattr(carrier_queue, "db_path", None)
        runtime_db = getattr(runtime, "db_path", None)
        if carrier_queue is not None and queue_db is not None and runtime_db is not None:
            if Path(queue_db).resolve() != Path(runtime_db).resolve():
                raise ValueError("Carrier discovery queue must use the same profile database as Runtime")
        # A second controller may share this profile while owning a different panel lock.
        # Refuse a still-live registration before touching the shared challenge files.
        now = _now_iso(self._clock)
        with self._connect() as db:
            active = db.execute(
                "SELECT token,state,expires_at FROM registrations WHERE project=? AND agent_id=? "
                "AND state IN ('waiting','bound','handshake') ORDER BY rowid DESC LIMIT 1",
                (project, agent_id),
            ).fetchone()
        if active is not None and str(active["expires_at"]) > now:
            raise ValueError(f"an active QUADREG registration already exists for {agent_id}")

        # A replacement may outlive its QUADREG row (for example after expiry). Do not
        # overwrite its shared challenge until the owner explicitly cancels it.
        if purpose == "replace":
            existing = ((runtime.snapshot(project).get("sessions") or {}).get("agents") or {}).get(agent_id)
            if isinstance(existing, Mapping) and existing.get("replacement") is not None:
                raise ValueError("a replacement challenge is already in progress")
        if not allow_without_drive:
            if drive is None:
                raise PermissionError("Drive klasörü yapılandırılmadan Quadron eklenemez (veya 'Drive olmadan ekle' seçin).")
            probe = drive.local_write_probe()
            if not probe.get("local_write_ok"):
                raise PermissionError("Drive yerel yazma testi başarısız; Quadron kaydı başlatılamadı.")
            if publisher is not None:
                publisher.publish_org_docs(drive)
            role_file = drive.root_path("ORG/ROLES/QUADRON.md")
            if not role_file.is_file():
                raise PermissionError("ORG/ROLES/QUADRON.md Drive üzerinde bulunamadı; önce ORG belgelerini yayınlayın.")

        now_dt = _now_dt(self._clock)
        now = now_dt.isoformat(timespec="seconds")
        expires = (now_dt + timedelta(hours=_REG_TTL_HOURS)).isoformat(timespec="seconds")
        token = "QUADREG-" + secrets.token_hex(8).upper()
        tok_sha = hashlib.sha256(token.encode("utf-8")).hexdigest()
        drive_read_code = "DR-" + secrets.token_hex(5).upper()
        hello_name = f"HELLO-{secrets.token_hex(4).upper()}.md"
        hello_code = "HW-" + secrets.token_hex(5).upper()
        onboard_marker = "QUAD-END-REG-" + secrets.token_hex(5).upper()
        handshake_nonce = secrets.token_hex(6).lower()

        snap = runtime.snapshot(project)
        existing_ag = ((snap.get("sessions") or {}).get("agents") or {}).get(agent_id)
        if purpose == "replace":
            if not isinstance(existing_ag, Mapping):
                raise KeyError(f"cannot replace unknown agent {agent_id}")
            generation = int(existing_ag.get("generation") or 1) + 1
            if drive is not None and publisher is not None and not allow_without_drive:
                publisher.publish_replacement_memory(drive, runtime, project, agent_id)
        else:
            generation = 1

        if drive is not None and not allow_without_drive:
            ch_path = drive.project_path(project, f"agents/{agent_id}/CHALLENGE.txt")
            ch_body = f"QUAD Drive read challenge for {agent_id} (project {project})\nCODE: {drive_read_code}\n"
            drive.write_managed(ch_path, ch_body.encode("utf-8"))
            ed_path = drive.project_path(project, f"agents/{agent_id}/EDIT_TEST.md")
            drive.write_managed(ed_path, f"# Edit test for {agent_id}\n".encode("utf-8"))

        pending_ep = f"pending:{tok_sha[:12]}"
        challenge_id = f"reg-{tok_sha[:12]}"
        challenge_resp = f"ok {handshake_nonce}"

        def command(cid: str, kind: str, body: dict[str, Any]) -> dict[str, Any]:
            return {
                "v": 1, "id": cid, "project": project, "actor": owner_principal["id"],
                "generation": int(owner_principal.get("generation") or 1),
                "kind": kind, "at": now, "body": body,
            }

        commands: list[dict[str, Any]]
        if purpose == "replace":
            commands = [command(f"reg-rep-{tok_sha[:12]}", "sessions.replace", {
                "agent_id": agent_id, "generation": generation, "endpoint_ref": pending_ep,
                "transport": "chat", "persistent": existing_ag["persistent"], "provider": "chatgpt",
                "readiness_level": "registered", "fresh_capability_proofs": True,
                "registration": {"token_sha256": tok_sha, "state": "waiting", "created_at": now, "purpose": purpose},
                "challenge_id": challenge_id, "challenge": challenge_resp,
            })]
        else:
            commands = [command(f"reg-gr-{tok_sha[:12]}", "control.grant", {
                "id": agent_id, "role": "quadron", "generation": 1,
            }), command(f"reg-add-{tok_sha[:12]}", "sessions.register", {
                "agent_id": agent_id, "generation": 1, "provider": "chatgpt", "transport": "chat",
                "persistent": True, "endpoint_ref": pending_ep, "roles": ["quadron"],
                "capabilities": _agents.default_capabilities("chatgpt"),
                "pool": "chatgpt", "challenge_id": challenge_id, "challenge": challenge_resp,
                "registration": {"token_sha256": tok_sha, "state": "waiting", "created_at": now, "purpose": purpose},
            })]

        discover_job: dict[str, Any] | None = None

        def persist_registration(
            db: sqlite3.Connection, _results: list[list[dict[str, Any]]],
        ) -> None:
            nonlocal discover_job
            db.execute(
                "INSERT INTO registrations(token,project,agent_id,purpose,generation,state,created_at,expires_at,"
                "drive_read_code,hello_name,hello_code,onboard_marker,handshake_nonce,allow_without_drive,notes) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (token, project, agent_id, purpose, generation, "waiting", now, expires,
                 drive_read_code, hello_name, hello_code, onboard_marker, handshake_nonce,
                 int(bool(allow_without_drive)), active_summary[:1500]),
            )
            if carrier_queue is not None and not manual_mode:
                discover_job = carrier_queue.enqueue_discover_tx(
                    db, project, agent_id=agent_id, generation=generation, token=token,
                )

        prompt = _prompts.render_quadron_onboarding(
            token=token, agent_id=agent_id, project=project, drive_root_label=drive_root_label,
            hello_name=hello_name, hello_code=hello_code, onboard_marker=onboard_marker,
            is_replacement=(purpose == "replace"), generation=generation, active_summary=active_summary,
        )
        runtime.submit_batch(commands, principal=dict(owner_principal), transaction_hook=persist_registration)
        return {
            "token": token,
            "agent_id": agent_id,
            "generation": generation,
            "purpose": purpose,
            "state": "waiting",
            "expires_at": expires,
            "onboard_marker": onboard_marker,
            "handshake_nonce": handshake_nonce,
            "onboarding_prompt": prompt,
            "discover_job_id": discover_job["job_id"] if discover_job else None,
            "instructions_tr": [
                "1) ChatGPT'de YENİ bir sohbet aç.",
                "2) Aşağıdaki metnin tamamını ilk mesaj olarak gönder.",
                "3) Bekle; QUAD sohbeti kendisi bulup doğrulayacak." if not manual_mode
                else "3) Quadron'un ilk yanıtını buraya yapıştır (elle taşıyıcı modu).",
            ],
        }

    def cancel_replacement(self, runtime: Any, owner_principal: Mapping[str, Any], project: str, agent_id: str) -> None:
        reg = self.find_by_agent(project, agent_id)
        if not reg or reg["purpose"] != "replace" or reg["state"] == "verified":
            raise ValueError("Bekleyen bir QUADREG yenilemesi bulunamadı.")
        command = {"v": 1, "id": f"cancel-{reg['token']}", "project": project,
                   "actor": owner_principal["id"], "generation": owner_principal["generation"],
                   "kind": "sessions.cancel_replacement", "at": _now_iso(self._clock),
                   "body": {"agent_id": agent_id}}

        def cancel(db: sqlite3.Connection, _events: list) -> None:
            db.execute("UPDATE registrations SET state='cancelled' WHERE token=?", (reg["token"],))

        runtime.submit_batch([command], principal=dict(owner_principal), transaction_hook=cancel)

    def get(self, token: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM registrations WHERE token=?", (token,)).fetchone()
        return dict(row) if row else None

    def find_by_agent(self, project: str, agent_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM registrations WHERE project=? AND agent_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (project, agent_id),
            ).fetchone()
        return dict(row) if row else None

    def project_states(self, project: str) -> dict[str, str]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT agent_id,state,expires_at FROM registrations WHERE project=? ORDER BY created_at, rowid",
                (project,),
            ).fetchall()
        now = _now_iso(self._clock)
        return {str(row["agent_id"]): (
            "expired" if row["state"] in {"waiting", "bound", "handshake"} and row["expires_at"] <= now
            else str(row["state"])
        ) for row in rows}

    def manual_discovery_slots(self, project, intent):
        from .manual_quadron import authorized_slot

        with self._connect() as db:
            rows = db.execute("SELECT * FROM registrations WHERE project=?", (project,)).fetchall()
        now = _now_iso(self._clock)
        pending = {row["token"]: dict(row) for row in rows
                   if row["state"] == "waiting" and row["expires_at"] > now
                   and authorized_slot(intent, row["agent_id"], row)}
        linked = {row["thread_id"] for row in rows if row["thread_id"] and row["state"] in {"bound", "handshake", "verified"}}
        return pending, linked

    def _check_not_expired(self, reg: Mapping[str, Any]) -> None:
        exp = datetime.fromisoformat(str(reg["expires_at"]))
        if _now_dt(self._clock) > exp:
            with self._connect() as db:
                db.execute("UPDATE registrations SET state='expired' WHERE token=?", (reg["token"],))
            raise ValueError("registration token expired (older than 24h)")

    def bind_discovered(
        self,
        runtime: Any,
        owner_principal: Mapping[str, Any],
        token: str,
        *,
        thread_id: str,
        evidence: Mapping[str, Any],
        carrier_queue: LiveCarrierQueue | None = None,
        manual_intent_id: str | None = None,
    ) -> dict[str, Any]:
        """Bind a provider-discovered thread id after uniqueness and expiry checks."""
        reg = self.get(token)
        if reg is None:
            raise KeyError(f"unknown registration token: {token}")
        self._check_not_expired(reg)
        if reg["state"] not in {"waiting", "bound"}:
            raise ValueError(f"registration {token} is in state {reg['state']}, cannot bind")
        tid = str(thread_id or "").strip()
        if not tid or _agents.is_url_like(tid):
            raise ValueError("thread_id must be a provider thread id, not a URL")
        if reg["state"] == "bound" and tid != reg["thread_id"]:
            raise ValueError("registration already bound to a different thread")
        # Check cross-org uniqueness (org_agents and other pending registrations).
        with self._connect() as db:
            dup = db.execute("SELECT agent_id FROM org_agents WHERE endpoint_ref=? AND agent_id!=?", (tid, reg["agent_id"])).fetchone()
            if dup is not None:
                raise ValueError(f"thread_id {tid} already bound in org_agents to {dup['agent_id']}")
            if db.execute("SELECT 1 FROM registrations WHERE thread_id=? AND token!=? AND state IN ('bound','handshake','verified')",
                          (tid, token)).fetchone():
                raise ValueError("thread already associated with a QUADREG registration")
        body = {
            "agent_id": reg["agent_id"], "generation": int(reg["generation"]),
            "endpoint_ref": tid, "evidence": dict(evidence),
        }
        command_id = f"bind-{token[-8:]}-{reg['generation']}"
        if manual_intent_id is None:
            self._submit(runtime, owner_principal, reg["project"], command_id, "sessions.bind_endpoint", body)
        else:
            from .manual_quadron import authorized_slot, enrollment_intent

            def check_link(db):
                control = (runtime.snapshot_tx(db, reg["project"]).get("control") or {})
                intent = enrollment_intent(control)
                current = db.execute("SELECT * FROM registrations WHERE token=?", (token,)).fetchone()
                if (not intent or intent["id"] != manual_intent_id or current is None
                        or not authorized_slot(intent, reg["agent_id"], dict(current))
                        or current["expires_at"] <= _now_iso(self._clock)
                        or current["state"] not in {"waiting", "bound"}
                        or current["thread_id"] not in (None, "", tid)
                        or db.execute("SELECT 1 FROM registrations WHERE thread_id=? AND token!=? "
                                      "AND state IN ('bound','handshake','verified')", (tid, token)).fetchone()):
                    raise PermissionError("Kayıt isteği değişti veya sohbet başka bir ajana bağlandı.")

            def save_binding(db, _results):
                db.execute("UPDATE registrations SET state='bound', thread_id=? WHERE token=?", (tid, token))
                if carrier_queue is not None:
                    db.execute("UPDATE carrier_jobs SET state='cancelled',outcome='OWNER_LINKED_CHAT',updated_at=? "
                               "WHERE project=? AND kind='discover' AND token=? AND state='queued'",
                               (_now_iso(self._clock), reg["project"], token))

            runtime.submit_batch([{
                "v": 1, "id": command_id, "project": reg["project"], "actor": owner_principal["id"],
                "generation": int(owner_principal.get("generation") or 1), "kind": "sessions.bind_endpoint",
                "at": _now_iso(self._clock), "body": body,
            }], principal=dict(owner_principal), precondition=check_link, transaction_hook=save_binding)
        if manual_intent_id is None:
            with self._connect() as db:
                db.execute("UPDATE registrations SET state='bound', thread_id=? WHERE token=?", (tid, token))
        poll_job = None
        if carrier_queue is not None:
            poll_job = carrier_queue.enqueue_readonly_poll(
                reg["project"], kind="onboarding_read", agent_id=reg["agent_id"],
                generation=int(reg["generation"]), endpoint_ref=tid, marker=reg["onboard_marker"],
                effect_id=f"onboard-{token[-16:]}", token=token,
            )
        return {**reg, "state": "bound", "thread_id": tid, "onboarding_poll_job_id": poll_job["job_id"] if poll_job else None}

    def bind_manual(
        self,
        runtime: Any,
        owner_principal: Mapping[str, Any],
        token: str,
        *,
        reply_text: str,
        drive: FolderDrive | None = None,
        checkpoint_summary: str = "",
    ) -> dict[str, Any]:
        """Manual carrier fallback: bind endpoint `manual:<agent_id>` and verify onboarding reply immediately."""
        reg = self.get(token)
        if reg is None:
            raise KeyError(token)
        self._check_not_expired(reg)
        ep = f"manual:{reg['agent_id']}"
        self._submit(runtime, owner_principal, reg["project"], f"bind-man-{token[-8:]}-{reg['generation']}", "sessions.bind_endpoint", {
            "agent_id": reg["agent_id"], "generation": int(reg["generation"]),
            "endpoint_ref": ep, "evidence": {"kind": "owner_attested_manual", "at": _now_iso(self._clock)},
        })
        with self._connect() as db:
            db.execute("UPDATE registrations SET state='bound', thread_id=? WHERE token=?", (ep, token))
        return self.verify_onboarding(runtime, owner_principal, token, reply_text, drive=drive, checkpoint_summary=checkpoint_summary)

    @staticmethod
    def onboarding_reports_write(reply_text: str) -> bool:
        return _parse_kv_reply(reply_text).get("drive_write", "").casefold() == "done"

    def verify_onboarding(
        self,
        runtime: Any,
        owner_principal: Mapping[str, Any],
        token: str,
        reply_text: str,
        *,
        drive: FolderDrive | None = None,
        checkpoint_summary: str = "",
    ) -> dict[str, Any]:
        """Deterministically verify Quadron onboarding reply and Drive read/write/edit proofs."""
        reg = self.get(token)
        if reg is None:
            raise KeyError(token)
        self._check_not_expired(reg)
        if reg["state"] not in {"bound", "handshake"}:
            return {"ok": False, "reason": "onboarding_not_bound"}
        kv = _parse_kv_reply(reply_text)
        agent_id = str(reg["agent_id"])
        project = str(reg["project"])
        now = _now_iso(self._clock)

        if kv.get("identity") != agent_id:
            with self._connect() as db:
                db.execute("UPDATE registrations SET state='failed', notes=? WHERE token=?",
                           (f"identity mismatch: got {kv.get('identity')!r}", token))
            return {"ok": False, "reason": "identity_mismatch", "got": kv.get("identity"), "expected": agent_id}

        agent = ((runtime.snapshot(project).get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        target = agent if agent.get("generation") == reg["generation"] else (agent.get("replacement") or {})
        if target.get("generation") != reg["generation"] or target.get("endpoint_ref") != reg["thread_id"]:
            return {"ok": False, "reason": "registration_generation_or_endpoint_changed"}
        verified = set(target.get("capability_evidence") or {})

        def grant(cap: str, kind: str, ref: str) -> None:
            if cap not in verified:
                self._submit(runtime, owner_principal, project, f"cap-{cap}-{token[-16:]}", "sessions.grant_capability", {
                    "agent_id": agent_id, "generation": int(reg["generation"]), "capability": cap,
                    "evidence": {"kind": kind, "ref": ref, "at": now},
                })

        granted: list[str] = []
        missing: list[str] = []

        # 1) drive_read proof
        dr_val = kv.get("drive_read", "")
        if reg["drive_read_code"] == dr_val:
            grant("drive_read", "drive_challenge", hashlib.sha256(dr_val.encode()).hexdigest()[:16])
            granted.append("drive_read")
        else:
            missing.append("drive_read")

        # 2) drive_write proof (check actual HELLO file on Drive; reject google-native)
        dw_ok = False
        if drive is not None:
            hello_p = drive.project_path(project, f"agents/{agent_id}/{reg['hello_name']}")
            if hello_p.is_file():
                raw = hello_p.read_bytes()
                if reg["hello_code"] == raw.decode("utf-8-sig", errors="replace").strip():
                    sha = hashlib.sha256(raw).hexdigest()
                    grant("drive_write", "drive_hello_file", f"{reg['hello_name']}@{sha[:12]}")
                    granted.append("drive_write")
                    dw_ok = True
        if not dw_ok:
            missing.append("drive_write")

        # 3) drive_edit proof (optional; checks EDIT_TEST.md contains edit-ok)
        if drive is not None:
            ed_p = drive.project_path(project, f"agents/{agent_id}/EDIT_TEST.md")
            if ed_p.is_file():
                ed_txt = ed_p.read_text(encoding="utf-8", errors="replace")
                if any(ln.strip().lower() == "edit-ok" for ln in ed_txt.splitlines()):
                    sha = hashlib.sha256(ed_txt.encode("utf-8")).hexdigest()
                    grant("drive_edit", "drive_edit_line", f"EDIT_TEST.md@{sha[:12]}")
                    granted.append("drive_edit")

        # 4) replacement memory check
        memory_verified: bool | None = None
        if reg["purpose"] == "replace":
            cont = kv.get("continue", "")
            checkpoint_summary = checkpoint_summary or str(reg.get("notes") or "")
            memory_verified = bool(cont and checkpoint_summary and _plain.grounding(cont, checkpoint_summary) >= 0.3)

        understood = kv.get("understood", "")[:1000]
        with self._connect() as db:
            db.execute(
                "UPDATE registrations SET state='handshake', understood=?, memory_verified=? WHERE token=?",
                (understood, None if memory_verified is None else int(memory_verified), token),
            )
        return {
            "ok": True, "state": "handshake", "granted": granted, "missing": missing,
            "understood": understood, "memory_verified": memory_verified,
            "handshake_prompt": _prompts.render_handshake(nonce=str(reg["handshake_nonce"])),
            "handshake_nonce": reg["handshake_nonce"],
        }

    def verify_handshake(
        self,
        runtime: Any,
        owner_principal: Mapping[str, Any],
        token: str,
        reply_text: str,
        *,
        job_id: str = "",
        carrier_id: str = "",
        required_caps: Sequence[str] = ("drive_read", "drive_write"),
    ) -> dict[str, Any]:
        """Verify fresh handshake reply containing `ok <nonce>` and promote to ready if required caps present."""
        reg = self.get(token)
        if reg is None:
            raise KeyError(token)
        self._check_not_expired(reg)
        nonce = str(reg["handshake_nonce"])
        expected_line = f"ok {nonce}"
        if reg["state"] != "handshake" or expected_line not in str(reply_text or "").strip().splitlines():
            return {"ok": False, "reason": "handshake_nonce_missing", "expected": expected_line}
        if reg["purpose"] == "replace" and reg.get("memory_verified") != 1:
            return {"ok": False, "state": "handshake", "reason": "replacement_memory_unverified"}

        project = str(reg["project"])
        agent_id = str(reg["agent_id"])
        gen = int(reg["generation"])
        tok_sha = hashlib.sha256(token.encode("utf-8")).hexdigest()
        now = _now_iso(self._clock)
        transport_ev = {
            "transport": "carrier_handshake",
            "job_id": job_id,
            "carrier_id": carrier_id,
            "nonce_sha256": hashlib.sha256(nonce.encode("utf-8")).hexdigest()[:16],
            "reply_sha256": hashlib.sha256(reply_text.encode("utf-8")).hexdigest()[:16],
            "at": now,
        }
        snap = runtime.snapshot(project)
        ag = ((snap.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        target = ag if int(ag.get("generation") or 0) == gen else (ag.get("replacement") or {})
        if int(target.get("generation") or 0) != gen or target.get("endpoint_ref") != reg["thread_id"]:
            return {"ok": False, "reason": "registration_generation_or_endpoint_changed"}
        if target.get("readiness_level") == "bound":
            self._submit(runtime, owner_principal, project, f"tv-{tok_sha[:12]}-{gen}", "sessions.mark_transport_verified", {
                "agent_id": agent_id, "generation": gen, "evidence": transport_ev,
            })
        have_caps = set(target.get("capabilities") or [])
        needed = set() if reg["allow_without_drive"] else set(required_caps)
        missing_caps = sorted(needed - have_caps)
        if missing_caps:
            return {"ok": False, "state": "transport_verified", "reason": "missing_required_capabilities", "missing_caps": missing_caps}

        prefix = f"{tok_sha[:12]}-{gen}"
        def command(stage: str, kind: str, body: dict[str, Any]) -> dict[str, Any]:
            return {"v": 1, "id": f"{stage}-{prefix}", "project": project, "kind": kind, "at": now,
                    "actor": owner_principal["id"], "generation": owner_principal["generation"], "body": body}

        if target.get("readiness_level") != "ready":
            commands = [command("prove", "sessions.prove", {
                "agent_id": agent_id, "generation": gen,
                "challenge_id": f"reg-{tok_sha[:12]}", "response": expected_line,
                "identity": agent_id, "understood": reg.get("understood") or "",
                "evidence": transport_ev, "memory": "1" if reg.get("memory_verified") == 1 else "",
            })]
            if reg["purpose"] == "replace":
                commands.append(command("gr-rep", "control.grant", {
                    "id": agent_id, "role": (ag.get("roles") or ["quadron"])[0], "generation": gen,
                }))
            runtime.submit_batch(commands, principal=dict(owner_principal))

        snap2 = runtime.snapshot(project)
        ag2 = ((snap2.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        self.upsert_org_agent(
            agent_id=agent_id, provider="chatgpt", transport="chat",
            endpoint_ref=str(ag2.get("endpoint_ref") or reg["thread_id"]),
            generation=gen, capabilities=list(ag2.get("capabilities") or []),
            evidence=dict(ag2.get("capability_evidence") or {}),
            cli_options=None,
        )
        with self._connect() as db:
            db.execute("UPDATE registrations SET state='verified' WHERE token=?", (token,))
        return {"ok": True, "state": "ready", "agent_id": agent_id, "generation": gen, "endpoint_ref": ag2.get("endpoint_ref")}

    def upsert_org_agent(
        self,
        *,
        agent_id: str,
        provider: str,
        transport: str,
        endpoint_ref: str,
        generation: int,
        capabilities: Sequence[str],
        evidence: Mapping[str, Any],
        cli_options: Mapping[str, Any] | None = None,
        status: str = "ready",
    ) -> None:
        now = _now_iso(self._clock)
        with self._connect() as db:
            db.execute(
                "INSERT INTO org_agents(agent_id,provider,transport,endpoint_ref,generation,capabilities_json,"
                "evidence_json,cli_options_json,last_verified_at,status,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(agent_id) DO UPDATE SET provider=excluded.provider, transport=excluded.transport, "
                "endpoint_ref=excluded.endpoint_ref, generation=excluded.generation, "
                "capabilities_json=excluded.capabilities_json, evidence_json=excluded.evidence_json, "
                "cli_options_json=excluded.cli_options_json, last_verified_at=excluded.last_verified_at, "
                "status=excluded.status, updated_at=excluded.updated_at",
                (agent_id, provider, transport, endpoint_ref, int(generation),
                 json.dumps(sorted(set(capabilities))), json.dumps(dict(evidence)),
                 json.dumps(dict(cli_options)) if isinstance(cli_options, Mapping) else None,
                 now, status, now),
            )

    def list_org_agents(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM org_agents ORDER BY agent_id ASC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["capabilities"] = json.loads(d.pop("capabilities_json") or "[]")
            d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
            d["cli_options"] = json.loads(d.pop("cli_options_json") or "null")
            out.append(d)
        return out

    def enroll_in_project(
        self,
        runtime: Any,
        owner_principal: Mapping[str, Any],
        project: str,
        agent_id: str,
        *,
        skip_handshake_if_24h: bool = False,
    ) -> dict[str, Any]:
        """Enroll an org-level verified agent into another project, keeping only fresh (<=7d) evidence."""
        with self._connect() as db:
            row = db.execute("SELECT * FROM org_agents WHERE agent_id=?", (agent_id,)).fetchone()
        if row is None:
            raise KeyError(f"org_agent not found: {agent_id}")
        now_dt = _now_dt(self._clock)
        ev_map = json.loads(row["evidence_json"] or "{}")
        fresh_ev: dict[str, Any] = {}
        for cap, ev in ev_map.items():
            try:
                at_dt = datetime.fromisoformat(str(ev.get("at", "")).replace("Z", "+00:00"))
                if (now_dt - at_dt) <= timedelta(days=_FRESH_EVIDENCE_DAYS):
                    fresh_ev[cap] = ev
            except ValueError:
                continue
        prov = str(row["provider"])
        caps = sorted(set(_agents.default_capabilities(prov)) | set(fresh_ev.keys()))
        nonce = secrets.token_hex(6).lower()
        role = "quadron" if prov == "chatgpt" else ("claude" if prov == "claude" else ("neon" if prov == "neon" else "local_luna"))
        cid_base = f"enr-{project}-{agent_id}-{nonce[:6]}"
        self._submit(runtime, owner_principal, project, f"{cid_base}-gr", "control.grant", {
            "id": agent_id, "role": role, "generation": 1,
        })
        self._submit(runtime, owner_principal, project, f"{cid_base}-reg", "sessions.register", {
            "agent_id": agent_id, "generation": 1, "provider": prov, "transport": str(row["transport"]),
            "persistent": True, "endpoint_ref": str(row["endpoint_ref"]), "roles": [role],
            "capabilities": caps, "capability_evidence": fresh_ev,
            "readiness_level": "transport_verified",
            "cli_options": json.loads(row["cli_options_json"] or "null"),
            "challenge_id": f"enr-{nonce}", "challenge": f"ok {nonce}",
        })
        can_skip = False
        if skip_handshake_if_24h:
            try:
                lv = datetime.fromisoformat(str(row["last_verified_at"]).replace("Z", "+00:00"))
                can_skip = (now_dt - lv) <= timedelta(hours=24)
            except ValueError:
                can_skip = False
        if can_skip:
            self._submit(runtime, owner_principal, project, f"{cid_base}-pr", "sessions.prove", {
                "agent_id": agent_id, "generation": 1, "challenge_id": f"enr-{nonce}",
                "response": f"ok {nonce}", "identity": agent_id,
                "evidence": {"transport": "org_enrollment_24h_fresh", "at": _now_iso(self._clock)},
            })
            return {"agent_id": agent_id, "state": "ready", "capabilities": caps, "handshake_required": False}
        return {"agent_id": agent_id, "state": "transport_verified", "capabilities": caps,
                "handshake_required": True, "handshake_nonce": nonce}

    def migrate_legacy_agents(self, runtime: Any, owner_principal: Mapping[str, Any], project: str) -> list[str]:
        """Idempotently migrate legacy URL-registered chat agents to require_reregistration (WS-5.3)."""
        snap = runtime.snapshot(project)
        sess_agents = (snap.get("sessions") or {}).get("agents") or {}
        migrated: list[str] = []
        for aid, ag in sorted(sess_agents.items()):
            if not isinstance(ag, Mapping):
                continue
            if "readiness_level" in ag:
                continue
            ep = str(ag.get("endpoint_ref") or "")
            if ag.get("transport") == "chat" and not ep.startswith(("pending:", "manual:")) and not ag.get("registration"):
                try:
                    self._submit(runtime, owner_principal, project, f"migrate-v2-{aid}", "sessions.require_reregistration", {
                        "agent_id": aid, "reason": "legacy URL registration",
                    })
                    migrated.append(f"require_reregistration:{aid}")
                except (ValueError, KeyError, PermissionError):
                    pass
        return migrated
