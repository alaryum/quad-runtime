"""SQLite event runtime for independently developed QUAD domains."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from . import control, scheduling

# Decisions are append-only audit records. Scheduling inputs use pool_starts
# and current reservations. An expression index keeps these small working
# reads transactional even when an older process updates the full projection.
_SCHEDULING_WORKING_JSON = (
    "CASE WHEN json_type(state_json,'$.plan_decisions')='array' "
    "THEN json_replace(state_json,'$.plan_decisions',json('[]')) ELSE state_json END"
)
_WORKING_SCHEDULING_ROWS = (
    f"SELECT project,{_SCHEDULING_WORKING_JSON} AS state_json FROM projections "
    "INDEXED BY scheduling_working_projection WHERE domain='scheduling'"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS commands (
    project TEXT NOT NULL,
    id TEXT NOT NULL,
    digest TEXT NOT NULL,
    response_json TEXT NOT NULL,
    PRIMARY KEY (project, id)
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL,
    command_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    generation INTEGER NOT NULL,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    body_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_project_seq ON events(project, seq);
CREATE INDEX IF NOT EXISTS events_org_role_preferences ON events(seq)
    WHERE kind IN ('control.org_role_preferences_changed','control.org_role_decision_recorded');
CREATE TABLE IF NOT EXISTS projections (
    project TEXT NOT NULL,
    domain TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_seq INTEGER NOT NULL,
    PRIMARY KEY (project, domain)
);
CREATE TABLE IF NOT EXISTS effects (
    project TEXT NOT NULL,
    effect_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    claimant TEXT NOT NULL,
    generation INTEGER NOT NULL,
    lease_until TEXT NOT NULL,
    state TEXT NOT NULL,
    reserved_at TEXT NOT NULL,
    authorized_at TEXT,
    observed_at TEXT,
    observation_json TEXT,
    PRIMARY KEY (project, effect_id)
);
CREATE TABLE IF NOT EXISTS replay_consumers (
    project TEXT NOT NULL,
    consumer_name TEXT NOT NULL,
    consumer_version TEXT NOT NULL,
    target TEXT NOT NULL,
    last_seq INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (project, consumer_name, consumer_version, target)
);
CREATE TABLE IF NOT EXISTS replay_applied (
    project TEXT NOT NULL,
    source_seq INTEGER NOT NULL,
    consumer_version TEXT NOT NULL,
    target TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    PRIMARY KEY (project, source_seq, consumer_version, target)
);
CREATE TABLE IF NOT EXISTS shared_pools (
    pool TEXT PRIMARY KEY,
    remaining_units REAL,
    observed_at TEXT NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    source TEXT NOT NULL,
    sample_version INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS shared_pool_windows (
    pool TEXT NOT NULL,
    window TEXT NOT NULL,
    remaining_units REAL NOT NULL,
    observed_at TEXT NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    source TEXT NOT NULL,
    reset_at TEXT,
    sample_version INTEGER NOT NULL,
    PRIMARY KEY (pool, window)
);
CREATE TABLE IF NOT EXISTS shared_pool_window_floor (
    pool TEXT PRIMARY KEY,
    discarded_through TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shared_pool_weekly_prior (
    pool TEXT PRIMARY KEY,
    remaining_units REAL NOT NULL,
    observed_at TEXT NOT NULL,
    reset_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shared_pool_holds (
    hold_id TEXT PRIMARY KEY,
    pool TEXT NOT NULL,
    project TEXT NOT NULL,
    units REAL NOT NULL,
    category TEXT NOT NULL DEFAULT 'main',
    state TEXT NOT NULL,
    lease_until TEXT NOT NULL,
    sample_version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    settled_at TEXT,
    evidence_json TEXT
);
"""
_COMMAND_KEYS = ("v", "id", "project", "actor", "generation", "kind", "at", "body")
_ID_RE = re.compile(r"[^\s\x00]{1,160}\Z")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decode(value: str) -> Any:
    return json.loads(value)


def _detached(value: Any) -> Any:
    """Return a fresh detached JSON copy (plain dicts/lists) so decide() cannot mutate persisted state."""
    return _decode(_json(value))


# Backwards-compatible alias retained for any external callers inspecting Runtime helpers.
_readonly = _detached


def _timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be an ISO 8601 timestamp with an explicit offset")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO 8601 timestamp with an explicit offset") from exc
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError(f"{field} must be an ISO 8601 timestamp with an explicit offset")
    return result.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("runtime clock must return a timezone-aware datetime")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _stable_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"{field} must be a non-empty stable string of at most 160 characters")
    return value


def _principal(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PermissionError("trusted principal is required")
    principal = dict(value)
    for field in ("id", "role", "project"):
        if not isinstance(principal.get(field), str) or not principal[field].strip():
            raise PermissionError(f"trusted principal is missing {field}")
        principal[field] = principal[field].strip()
    generation = principal.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise PermissionError("trusted principal generation must be a positive integer")
    return {"id": principal["id"], "generation": generation,
            "role": principal["role"], "project": principal["project"]}


class Runtime:
    """Persist commands, facts and domain projections in one SQLite transaction."""

    def __init__(
        self,
        db_path: str | Path,
        domains: Mapping[str, Any],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        registered = dict(domains)
        registered.setdefault("control", control)
        for name, domain in registered.items():
            if not isinstance(name, str) or not _ID_RE.fullmatch(name) or "." in name:
                raise ValueError("domain names must be stable names without dots")
            if not callable(getattr(domain, "decide", None)) or not callable(getattr(domain, "reduce", None)):
                raise ValueError(f"domain {name!r} must provide decide and reduce")
        self.domains = registered
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._write_lock = threading.RLock()
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(_SCHEMA)
            version = db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if version is None:
                db.execute("INSERT INTO meta(key,value) VALUES('schema_version','1')")
            elif version[0] != "1":
                raise RuntimeError(f"unsupported QUAD runtime schema {version[0]}")
            db.execute(f"CREATE INDEX IF NOT EXISTS scheduling_working_projection "
                       f"ON projections(project,{_SCHEDULING_WORKING_JSON}) WHERE domain='scheduling'")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def _now(self) -> datetime:
        value = self.clock()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("runtime clock must return a timezone-aware datetime")
        return value.astimezone(timezone.utc)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock, self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _initial_state(self, domain: str) -> dict[str, Any]:
        initial = getattr(self.domains[domain], "initial_state", None)
        value = initial() if callable(initial) else {}
        if not isinstance(value, dict):
            raise TypeError(f"{domain}.initial_state() must return a dict")
        return value

    def _load_view(self, db: sqlite3.Connection, project: str, *, working: bool = False) -> dict[str, dict[str, Any]]:
        domains = tuple(name for name in self.domains if not working or name != "scheduling")
        marks = ",".join("?" for _ in domains)
        rows = db.execute(f"SELECT domain,state_json FROM projections WHERE project=? AND domain IN ({marks})",
                          (project, *domains))
        saved = {row["domain"]: _decode(row["state_json"]) for row in rows}
        if working and "scheduling" in self.domains:
            row = db.execute(_WORKING_SCHEDULING_ROWS + " AND project=?", (project,)).fetchone()
            if row:
                saved["scheduling"] = _decode(row["state_json"])
        return {domain: saved[domain] if domain in saved else _detached(self._initial_state(domain))
                for domain in self.domains}

    @staticmethod
    def _overlay_org_roles(db: sqlite3.Connection, view: dict[str, Any]) -> None:
        """Combine reviewed team decisions with the higher-priority owner decisions."""
        merged: dict[str, dict[str, Any]] = {}
        reviewed: dict[str, Any] = {}
        for row in db.execute("SELECT kind,body_json FROM events WHERE kind IN "
                              "('control.org_role_preferences_changed','control.org_role_decision_recorded') ORDER BY seq"):
            changes = _decode(row["body_json"])
            if row["kind"] == "control.org_role_decision_recorded":
                reviewed.update(changes.get("preferences") or {})
                continue
            for field in ("preferences", "scores"):
                if field in changes:
                    merged.setdefault(field, {}).update(changes[field])
        if reviewed:
            merged["preferences"] = {**reviewed, **merged.get("preferences", {})}
        if merged:
            view["org_role_policy"] = merged

    def _authorize(self, db: sqlite3.Connection, project: str, principal: dict[str, Any]) -> None:
        if project != principal["project"]:
            raise PermissionError("principal is not authorized for this project")
        if principal["role"] == "owner":
            return
        row = db.execute(
            "SELECT state_json FROM projections WHERE project=? AND domain='control'", (project,)
        ).fetchone()
        state = _decode(row[0]) if row else self._initial_state("control")
        grant = state.get("grants", {}).get(principal["id"])
        if not grant or grant.get("role") != principal["role"] or grant.get("generation") != principal["generation"]:
            raise PermissionError("principal role and generation do not match a project grant")

    @staticmethod
    def _command(command: Any, principal: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(command, Mapping):
            raise ValueError("command must be an object")
        missing = [key for key in _COMMAND_KEYS if key not in command]
        if missing:
            raise ValueError(f"command is missing required fields: {', '.join(missing)}")
        normalized = {key: command[key] for key in _COMMAND_KEYS}
        if normalized["v"] != 1:
            raise ValueError("unsupported command version")
        normalized["id"] = _stable_id(normalized["id"], "command id")
        normalized["project"] = _stable_id(normalized["project"], "project id")
        normalized["kind"] = _stable_id(normalized["kind"], "command kind")
        if "." not in normalized["kind"]:
            raise ValueError("command kind must use the domain.action form")
        if normalized["kind"] == "scheduling.sample" and principal["role"] != "owner":
            raise PermissionError("only the owner can publish quota observations")
        if normalized["actor"] != principal["id"] or normalized["generation"] != principal["generation"]:
            raise PermissionError("command actor and generation must match the trusted principal")
        if isinstance(normalized["generation"], bool) or not isinstance(normalized["generation"], int):
            raise ValueError("command generation must be an integer")
        _timestamp(normalized["at"], "command at")
        if not isinstance(normalized["body"], Mapping):
            raise ValueError("command body must be an object")
        normalized["body"] = dict(normalized["body"])
        # Validate the public JSON protocol before starting a transaction.
        _json(normalized)
        return normalized

    def _event(
        self,
        db: sqlite3.Connection,
        *,
        project: str,
        command_id: str,
        actor: str,
        generation: int,
        kind: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        at = _iso(self.clock())
        cur = db.execute(
            "INSERT INTO events(project,command_id,actor,generation,at,kind,body_json) VALUES(?,?,?,?,?,?,?)",
            (project, command_id, actor, generation, at, kind, _json(body)),
        )
        event = {"v": 1, "seq": int(cur.lastrowid), "project": project, "command_id": command_id,
                 "actor": actor, "generation": generation, "at": at, "kind": kind, "body": body}
        return event

    def _record_fact(
        self,
        db: sqlite3.Connection,
        project: str,
        command_id: str,
        principal: dict[str, Any],
        domain: str,
        fact: Any,
    ) -> dict[str, Any]:
        if not isinstance(fact, Mapping) or not isinstance(fact.get("body"), Mapping):
            raise ValueError("domain facts must contain a kind and object body")
        kind = fact.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ValueError("domain fact kind must be a non-empty string")
        if "." not in kind:
            kind = f"{domain}.{kind}"
        elif not kind.startswith(f"{domain}."):
            raise ValueError(f"{domain} facts must use the {domain} namespace")
        event = self._event(db, project=project, command_id=command_id, actor=principal["id"],
                            generation=principal["generation"], kind=kind, body=dict(fact["body"]))
        if domain == "runtime":
            return event
        builtin_scheduler = domain == "scheduling" and self.domains[domain] is scheduling
        if builtin_scheduler:
            state_row = db.execute(_WORKING_SCHEDULING_ROWS + " AND project=?", (project,)).fetchone()
        else:
            state_row = db.execute(
                "SELECT state_json FROM projections WHERE project=? AND domain=?", (project, domain)
            ).fetchone()
        state = _decode(state_row["state_json"]) if state_row else self._initial_state(domain)
        next_state = self.domains[domain].reduce(state, event)
        if not isinstance(next_state, dict):
            raise TypeError(f"{domain}.reduce(state, event) must return a dict")
        if builtin_scheduler and state_row and isinstance(state.get("plan_decisions"), list):
            # The real array stays inside SQLite. The reducer saw an empty list,
            # so a plan fact contributes exactly the one row the reducer built.
            if kind == "scheduling.plan_decided":
                decision, = next_state["plan_decisions"]
                next_state["plan_decisions"] = []
                history = "json_insert(json_extract(state_json,'$.plan_decisions'),'$[#]',json(?))"
                args = (_json(next_state), _json(decision), event["seq"], project)
            else:
                history = "json_extract(state_json,'$.plan_decisions')"
                args = (_json(next_state), event["seq"], project)
            db.execute(f"UPDATE projections SET state_json=json_set(?,'$.plan_decisions',{history}),updated_seq=? "
                       "WHERE project=? AND domain='scheduling'", args)
            return event
        db.execute(
            "INSERT INTO projections(project,domain,state_json,updated_seq) VALUES(?,?,?,?) "
            "ON CONFLICT(project,domain) DO UPDATE SET state_json=excluded.state_json,updated_seq=excluded.updated_seq",
            (project, domain, _json(next_state), event["seq"]),
        )
        return event

    def submit(self, command: dict[str, Any], *, principal: dict[str, Any]) -> list[dict[str, Any]]:
        """Commit one idempotent command and all resulting events and projections."""
        return self.submit_batch([command], principal=principal)[0]

    def _enrich_scheduling_reserve(
        self, db: sqlite3.Connection, project: str, view: dict[str, dict[str, Any]], command: dict[str, Any]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        body = command.get("body")
        pool = body.get("pool") if isinstance(body, dict) else None
        if not isinstance(pool, str) or not pool.strip():
            return view, command
        versions = self._overlay_profile_quotas(db, view, pool=pool)
        if pool not in versions:
            return view, command
        return view, {**command, "body": {**body, "_profile_pool_sample_version": versions[pool]}}

    def _overlay_profile_quotas(
        self, db: sqlite3.Connection, view: dict[str, dict[str, Any]], *, pool: str | None = None,
    ) -> dict[str, int]:
        """Expose profile readings and reservations inside the caller's transaction."""
        if "scheduling" not in view:
            return {}
        where, args = (" WHERE pool=?", (pool,)) if pool is not None else ("", ())
        readings = db.execute("SELECT * FROM shared_pools" + where, args).fetchall()
        if not readings:
            return {}
        state = view["scheduling"]
        versions = {row["pool"]: int(row["sample_version"]) for row in readings}
        windows_by_pool: dict[str, dict[str, Any]] = {}
        for item in db.execute("SELECT * FROM shared_pool_windows" + where, args):
            windows_by_pool.setdefault(item["pool"], {})[item["window"]] = {
                "remaining_units": float(item["remaining_units"]),
                "observed_at": item["observed_at"], "ttl_seconds": int(item["ttl_seconds"]),
                "reset_at": item["reset_at"], "source": item["source"],
            }
        self._attach_weekly_pace(db, windows_by_pool, where, args)
        for row in readings:
            name = row["pool"]
            state.setdefault("pools", {})[name] = {
                "pool": name, "state": "absent" if row["remaining_units"] is None else "observed",
                "observed_at": row["observed_at"], "remaining_units": row["remaining_units"],
                "ttl_seconds": int(row["ttl_seconds"]), "windows": windows_by_pool.get(name, {}), "seq": 0,
            }
        profile_reservations: dict[str, dict[str, Any]] = {}
        projections = db.execute(_WORKING_SCHEDULING_ROWS)
        chargeable_states = {"reserved", "handoff_claimed", "ambiguous", "handed_off", "received", "completed"}
        charge_fields = ("pool", "state", "units", "lease_until", "consumed_at", "reported_at", "pool_sample_version")
        for projection in projections:
            owner_project = str(projection["project"])
            project_state = _decode(projection["state_json"])
            for effect_id, original in (project_state.get("reservations") or {}).items():
                name = original.get("pool")
                if name not in versions or original.get("state") not in chargeable_states:
                    continue
                reservation = {key: original[key] for key in charge_fields if key in original}
                if "pool_sample_version" not in reservation:
                    project_sample = (project_state.get("pools") or {}).get(name) or {}
                    project_sample_seq = int(project_sample.get("seq", 0))
                    report_seq = int(original.get("last_report_seq", original.get("seq", 0)))
                    version = versions[name]
                    reservation["pool_sample_version"] = version if report_seq > project_sample_seq else max(0, version - 1)
                profile_reservations[f"{owner_project}:{effect_id}"] = reservation
        state["profile_reservations"] = profile_reservations
        state["profile_pool_sample_versions"] = versions
        return versions


    def _sync_shared_pool_sample(self, db: sqlite3.Connection, sample: Mapping[str, Any]) -> None:
        """Mirror accepted project quota observations into profile-wide telemetry atomically."""
        pool = sample.get("pool")
        if not isinstance(pool, str) or not pool or sample.get("state") == "absent":
            return
        observed_at = sample.get("observed_at")
        ttl = sample.get("ttl_seconds", 300)
        source = str(sample.get("source") or "observed")
        if not isinstance(observed_at, str) or isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 1:
            return
        windows = sample.get("windows")
        current = db.execute("SELECT sample_version FROM shared_pools WHERE pool=?", (pool,)).fetchone()
        version = int(current["sample_version"]) + 1 if current else 1
        changed = False
        if isinstance(windows, Mapping) and windows:
            if sample.get("replace_windows") is True and "weekly" in windows:
                weekly = db.execute("SELECT observed_at FROM shared_pool_windows WHERE pool=? AND window='weekly'", (pool,)).fetchone()
                cutoff = _timestamp(observed_at, "observed_at")
                if weekly and cutoff < _timestamp(weekly["observed_at"], "weekly.observed_at"):
                    return
                db.execute(
                    "INSERT INTO shared_pool_window_floor(pool,discarded_through) VALUES(?,?) "
                    "ON CONFLICT(pool) DO UPDATE SET discarded_through=excluded.discarded_through",
                    (pool, _iso(cutoff)),
                )
                existing = db.execute("SELECT window,observed_at FROM shared_pool_windows WHERE pool=?", (pool,)).fetchall()
                for row in existing:
                    if row["window"] not in windows and _timestamp(row["observed_at"], "window.observed_at") <= cutoff:
                        db.execute("DELETE FROM shared_pool_windows WHERE pool=? AND window=?", (pool, row["window"]))
                        changed = True
            for name, reading in windows.items():
                if name not in {"5h", "weekly", "credits"} or not isinstance(reading, Mapping):
                    continue
                remaining = reading.get("remaining_units")
                reading_at = reading.get("observed_at")
                reading_ttl = reading.get("ttl_seconds", ttl)
                if (isinstance(remaining, bool) or not isinstance(remaining, (int, float)) or not 0 <= remaining <= 100
                        or not isinstance(reading_at, str) or isinstance(reading_ttl, bool)
                        or not isinstance(reading_ttl, int) or reading_ttl < 1):
                    continue
                if self._is_discarded_quota_reading(db, pool, name, reading_at):
                    continue
                old = db.execute("SELECT * FROM shared_pool_windows WHERE pool=? AND window=?", (pool, name)).fetchone()
                if old and _timestamp(reading_at, "observed_at") < _timestamp(old["observed_at"], "previous observed_at"):
                    continue
                reset_at = reading.get("reset_at")
                if reset_at is not None:
                    _timestamp(reset_at, "reset_at")
                reading_source = str(reading.get("source") or source)
                if old and (reading_at == old["observed_at"] and float(remaining) == float(old["remaining_units"])
                            and reading_ttl == int(old["ttl_seconds"]) and reset_at == old["reset_at"]
                            and reading_source == old["source"]):
                    continue
                self._remember_weekly_reading(db, pool, name, old, reading_at, reset_at)
                db.execute(
                    "INSERT INTO shared_pool_windows(pool,window,remaining_units,observed_at,ttl_seconds,source,reset_at,sample_version) "
                    "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(pool,window) DO UPDATE SET "
                    "remaining_units=excluded.remaining_units,observed_at=excluded.observed_at,ttl_seconds=excluded.ttl_seconds,"
                    "source=excluded.source,reset_at=excluded.reset_at,sample_version=excluded.sample_version",
                    (pool, name, float(remaining), reading_at, reading_ttl, reading_source, reset_at, version),
                )
                changed = True
        else:
            remaining = sample.get("remaining_units")
            if isinstance(remaining, bool) or not isinstance(remaining, (int, float)) or remaining < 0:
                return
            old = db.execute("SELECT observed_at FROM shared_pools WHERE pool=?", (pool,)).fetchone()
            if old and _timestamp(observed_at, "observed_at") < _timestamp(old["observed_at"], "previous observed_at"):
                return
            db.execute("DELETE FROM shared_pool_windows WHERE pool=?", (pool,))
            changed = True
        if not changed:
            return
        remaining = sample.get("remaining_units")
        db.execute(
            "INSERT INTO shared_pools(pool,remaining_units,observed_at,ttl_seconds,source,sample_version) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(pool) DO UPDATE SET remaining_units=excluded.remaining_units,observed_at=excluded.observed_at,"
            "ttl_seconds=excluded.ttl_seconds,source=excluded.source,sample_version=excluded.sample_version",
            (pool, float(remaining) if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) else None,
             observed_at, ttl, source, version),
        )

    @staticmethod
    def _remember_weekly_reading(
        db: sqlite3.Connection, pool: str, window: str, old: sqlite3.Row | None, observed_at: str, reset_at: str | None,
    ) -> None:
        if window != "weekly":
            return
        if not old or not reset_at or old["reset_at"] != reset_at:
            db.execute("DELETE FROM shared_pool_weekly_prior WHERE pool=?", (pool,))
            return
        if _timestamp(old["observed_at"], "old.observed_at") < _timestamp(observed_at, "observed_at"):
            db.execute(
                "INSERT INTO shared_pool_weekly_prior(pool,remaining_units,observed_at,reset_at) VALUES(?,?,?,?) "
                "ON CONFLICT(pool) DO UPDATE SET remaining_units=excluded.remaining_units, "
                "observed_at=excluded.observed_at, reset_at=excluded.reset_at",
                (pool, old["remaining_units"], old["observed_at"], reset_at),
            )

    def _attach_weekly_pace(
        self, db: sqlite3.Connection, windows_by_pool: Mapping[str, Any], where: str = "", args: tuple = (),
    ) -> None:
        from .quota import weekly_pace

        now = self._now()
        for prior in db.execute("SELECT * FROM shared_pool_weekly_prior" + where, args):
            weekly = (windows_by_pool.get(prior["pool"]) or {}).get("weekly")
            if weekly:
                pace = weekly_pace(weekly, dict(prior), now)
                if pace is not None:
                    weekly["pace"] = pace

    @staticmethod
    def _is_discarded_quota_reading(db: sqlite3.Connection, pool: str, window: str, observed_at: str) -> bool:
        if window == "weekly":
            return False
        floor = db.execute("SELECT discarded_through FROM shared_pool_window_floor WHERE pool=?", (pool,)).fetchone()
        return bool(floor and _timestamp(observed_at, "observed_at") <= _timestamp(floor["discarded_through"], "discarded_through"))

    def _control_state(self, db: sqlite3.Connection, project: str) -> dict[str, Any]:
        row = db.execute("SELECT state_json FROM projections WHERE project=? AND domain='control'", (project,)).fetchone()
        return _decode(row[0]) if row else self._initial_state("control")

    def _reserve_effect(
        self,
        db: sqlite3.Connection,
        command: dict[str, Any],
        principal: dict[str, Any],
    ) -> dict[str, Any]:
        body = command["body"]
        effect_id = _stable_id(body.get("effect_id"), "effect id")
        claimant = _stable_id(body.get("claimant"), "claimant id")
        epoch, generation = body.get("epoch"), body.get("generation")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("effect epoch must be a non-negative integer")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("effect generation must be a positive integer")
        lease_until = body.get("lease_until")
        lease_time = _timestamp(lease_until, "lease_until")
        if lease_time <= self._now():
            raise ValueError("effect lease must expire in the future")
        control_state = self._control_state(db, command["project"])
        if control_state["mode"] != "running" or control_state["epoch"] != epoch:
            raise PermissionError("project is not running at the requested effect epoch")
        if claimant == principal["id"] and generation != principal["generation"]:
            raise PermissionError("effect generation does not match the claimant")
        grant = control_state.get("grants", {}).get(claimant)
        claimant_is_owner = claimant == principal["id"] and principal["role"] == "owner"
        if not claimant_is_owner and (not grant or grant.get("generation") != generation):
            raise PermissionError("effect claimant has no matching project grant")
        if db.execute("SELECT 1 FROM effects WHERE project=? AND effect_id=?", (command["project"], effect_id)).fetchone():
            raise ValueError("effect id has already been reserved in this project")
        at = _iso(self.clock())
        db.execute(
            "INSERT INTO effects(project,effect_id,epoch,claimant,generation,lease_until,state,reserved_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (command["project"], effect_id, epoch, claimant, generation, lease_until, "reserved", at),
        )
        return {"kind": "runtime.effect_reserved", "body": {
            "effect_id": effect_id, "epoch": epoch, "claimant": claimant,
            "generation": generation, "lease_until": lease_until,
        }}

    def _observe_effect(
        self,
        db: sqlite3.Connection,
        command: dict[str, Any],
        principal: dict[str, Any],
    ) -> dict[str, Any]:
        body = command["body"]
        effect_id = _stable_id(body.get("effect_id"), "effect id")
        outcome = body.get("outcome")
        if outcome not in {"handed_off", "uncertain", "not_handed_off"}:
            raise ValueError("effect observation outcome must be handed_off, uncertain or not_handed_off")
        evidence = body.get("evidence")
        if not isinstance(evidence, Mapping) or not evidence:
            raise ValueError("effect observation requires an evidence object")
        row = db.execute("SELECT * FROM effects WHERE project=? AND effect_id=?",
                         (command["project"], effect_id)).fetchone()
        if not row:
            raise KeyError(f"unknown effect id: {effect_id}")
        is_original_claimant = row["claimant"] == principal["id"] and row["generation"] == principal["generation"]
        is_authorized_observer = principal["role"] in {"owner", "carrier", "supervisor"}
        if not is_original_claimant and not is_authorized_observer:
            raise PermissionError("only the effect claimant generation, an authorized carrier/supervisor, or owner may report an observation")
        if row["state"] not in {"handoff_authorized", "uncertain"}:
            raise ValueError(f"effect observation cannot replace state {row['state']}")
        if row["state"] == "uncertain" and outcome == "uncertain":
            raise ValueError("effect is already uncertain")
        at = _iso(self.clock())
        db.execute("UPDATE effects SET state=?,observed_at=?,observation_json=? WHERE project=? AND effect_id=?",
                   (outcome, at, _json({"actor": principal["id"], "evidence": dict(evidence)}),
                    command["project"], effect_id))
        return {"kind": "runtime.effect_observed", "body": {
            "effect_id": effect_id, "outcome": outcome, "evidence": dict(evidence),
        }}

    def claim_effect(
        self,
        project: str,
        effect_id: str,
        *,
        epoch: int,
        principal: dict[str, Any],
    ) -> dict[str, Any]:
        """Atomically consume a reservation at the local no-replay handoff boundary.

        The first call moves ``reserved`` to ``handoff_authorized`` and returns that fact.
        Any later call is denied, including after a lost response, so an adapter cannot
        accidentally replay an ambiguous external attempt.
        """
        trusted = _principal(principal)
        project = _stable_id(project, "project id")
        effect_id = _stable_id(effect_id, "effect id")
        if project != trusted["project"]:
            raise PermissionError("principal is not authorized for this project")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("effect epoch must be a non-negative integer")
        with self._transaction() as db:
            self._authorize(db, project, trusted)
            row = db.execute("SELECT * FROM effects WHERE project=? AND effect_id=?", (project, effect_id)).fetchone()
            if not row:
                raise KeyError(f"unknown effect id: {effect_id}")
            if row["state"] != "reserved":
                raise PermissionError(f"effect is already consumed with state {row['state']}")
            current = self._control_state(db, project)
            if current["mode"] != "running" or current["epoch"] != epoch or row["epoch"] != epoch:
                raise PermissionError("STOP, pause or epoch change invalidated this effect permit")
            if row["claimant"] != trusted["id"] or row["generation"] != trusted["generation"]:
                raise PermissionError("effect is reserved for a different claimant generation")
            if _timestamp(row["lease_until"], "lease_until") <= self._now():
                raise PermissionError("effect reservation lease has expired")
            at = _iso(self.clock())
            db.execute("UPDATE effects SET state='handoff_authorized',authorized_at=? WHERE project=? AND effect_id=?",
                       (at, project, effect_id))
            event = self._event(db, project=project, command_id=f"effect-claim:{effect_id}",
                                actor=trusted["id"], generation=trusted["generation"],
                                kind="runtime.effect_handoff_authorized", body={"effect_id": effect_id, "epoch": epoch})
            return {"effect_id": effect_id, "project": project, "epoch": epoch,
                    "claimant": trusted["id"], "generation": trusted["generation"],
                    "state": "handoff_authorized", "authorized_at": at, "event_seq": event["seq"]}

    def events(self, project: str, *, after: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        project = _stable_id(project, "project id")
        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise ValueError("event cursor must be a non-negative integer")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("event limit must be between 1 and 1000")
        with self._connection() as db:
            rows = db.execute("SELECT * FROM events WHERE project=? AND seq>? ORDER BY seq LIMIT ?",
                              (project, after, limit)).fetchall()
        return [{"v": 1, "seq": row["seq"], "project": row["project"], "command_id": row["command_id"],
                 "actor": row["actor"], "generation": row["generation"], "at": row["at"],
                 "kind": row["kind"], "body": _decode(row["body_json"])} for row in rows]

    def rebuild(self, project: str) -> dict[str, dict[str, Any]]:
        """Recreate registered domain projections from this project's event stream."""
        project = _stable_id(project, "project id")
        with self._transaction() as db:
            states = {domain: self._initial_state(domain) for domain in self.domains}
            updated: dict[str, int] = {domain: 0 for domain in self.domains}
            rows = db.execute("SELECT * FROM events WHERE project=? ORDER BY seq", (project,)).fetchall()
            for row in rows:
                event = {"v": 1, "seq": row["seq"], "project": row["project"],
                         "command_id": row["command_id"], "actor": row["actor"],
                         "generation": row["generation"], "at": row["at"],
                         "kind": row["kind"], "body": _decode(row["body_json"])}
                domain = event["kind"].split(".", 1)[0]
                if domain in self.domains:
                    states[domain] = self.domains[domain].reduce(states[domain], event)
                    if not isinstance(states[domain], dict):
                        raise TypeError(f"{domain}.reduce(state, event) must return a dict")
                    updated[domain] = event["seq"]
            db.execute("DELETE FROM projections WHERE project=?", (project,))
            for domain, state in states.items():
                db.execute("INSERT INTO projections(project,domain,state_json,updated_seq) VALUES(?,?,?,?)",
                           (project, domain, _json(state), updated[domain]))
        return self.snapshot(project)

    def submit_batch(
        self,
        commands: list[dict[str, Any]],
        *,
        principal: dict[str, Any] | None = None,
        transaction_hook: Callable[[sqlite3.Connection, list[list[dict[str, Any]]]], None] | None = None,
        precondition: Callable[[sqlite3.Connection], None] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Atomically commit commands and an optional deterministic SQLite outbox write.

        ``transaction_hook`` runs with the same SQLite connection after all commands
        have been applied and receives their event results. It must perform local
        database writes only; an exception rolls back both commands and hook writes.
        """
        if not isinstance(commands, list) or not commands:
            return []
        prepared: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        for item in commands:
            if isinstance(item, Mapping) and "command" in item and "principal" in item:
                cmd_raw, p_raw = item["command"], item["principal"]
            else:
                cmd_raw, p_raw = item, principal
            trusted = _principal(p_raw)
            normalized = self._command(cmd_raw, trusted)
            if normalized["project"] != trusted["project"]:
                raise PermissionError("principal is not authorized for this project")
            digest = hashlib.sha256(_json(normalized).encode("utf-8")).hexdigest()
            prepared.append((normalized, trusted, digest))

        results: list[list[dict[str, Any]]] = []
        with self._transaction() as db:
            if precondition is not None:
                precondition(db)
            for normalized, trusted, request_digest in prepared:
                project, command_id = normalized["project"], normalized["id"]
                self._authorize(db, project, trusted)
                prior = db.execute("SELECT digest,response_json FROM commands WHERE project=? AND id=?",
                                   (project, command_id)).fetchone()
                if prior:
                    if prior["digest"] != request_digest:
                        raise ValueError("command id was already used with a different digest")
                    results.append(_decode(prior["response_json"]))
                    continue
                db.execute("INSERT OR IGNORE INTO projects(id,created_at) VALUES(?,?)", (project, _iso(self.clock())))
                execution_command = {**normalized, "principal": trusted, "runtime_at": _iso(self._now())}
                if normalized["kind"] == "runtime.effect.reserve":
                    facts = [self._reserve_effect(db, normalized, trusted)]
                    events = [self._record_fact(db, project, command_id, trusted, "runtime", facts[0])]
                elif normalized["kind"] == "runtime.effect.claim":
                    facts = [self._claim_effect_tx(db, normalized, trusted)]
                    events = [self._record_fact(db, project, command_id, trusted, "runtime", facts[0])]
                elif normalized["kind"] == "runtime.effect.observe":
                    facts = [self._observe_effect(db, normalized, trusted)]
                    events = [self._record_fact(db, project, command_id, trusted, "runtime", facts[0])]
                else:
                    domain = normalized["kind"].split(".", 1)[0]
                    if domain not in self.domains:
                        raise KeyError(f"unknown command domain: {domain}")
                    # _load_view gives this command fresh JSON objects. The reducer
                    # independently reloads its persisted state inside this transaction.
                    # Extension domains can inspect any history through decide().
                    # Built-in domains only read current scheduling inputs.
                    builtin = getattr(self.domains[domain], "__name__", None) == f"{__package__}.{domain}"
                    view = self._load_view(db, project, working=builtin and self.domains.get("scheduling") is scheduling)
                    if normalized["kind"] == "scheduling.reserve":
                        view, execution_command = self._enrich_scheduling_reserve(db, project, view, execution_command)
                    elif normalized["kind"] == "scheduling.plan":
                        self._overlay_profile_quotas(db, view)
                        self._overlay_org_roles(db, view)
                    facts = self.domains[domain].decide(view, _detached(execution_command))
                    if not isinstance(facts, list):
                        raise TypeError(f"{domain}.decide(view, command) must return a list")
                    events = [self._record_fact(db, project, command_id, trusted, domain, fact) for fact in facts]
                    if domain == "scheduling":
                        for event in events:
                            if event["kind"] == "scheduling.pool_sampled":
                                self._sync_shared_pool_sample(db, event["body"])
                db.execute("INSERT INTO commands(project,id,digest,response_json) VALUES(?,?,?,?)",
                           (project, command_id, request_digest, _json(events)))
                results.append(events)
            if transaction_hook is not None:
                transaction_hook(db, results)
        return results

    def snapshot_tx(self, db: sqlite3.Connection, project: str) -> dict[str, Any]:
        """Read a consistent project snapshot using a caller's active SQLite transaction."""
        return self._snapshot_tx(db, project, working=False)

    def working_snapshot_tx(self, db: sqlite3.Connection, project: str) -> dict[str, Any]:
        """Read only the working view inside a decision fence."""
        return self._snapshot_tx(db, project, working=self.domains.get("scheduling") is scheduling)

    def _snapshot_tx(self, db: sqlite3.Connection, project: str, *, working: bool) -> dict[str, Any]:
        project = _stable_id(project, "project id")
        view = self._load_view(db, project, working=working)
        rows = db.execute("SELECT * FROM effects WHERE project=? ORDER BY effect_id", (project,)).fetchall()
        view["runtime"] = {"effects": {
            str(row["effect_id"]): {
                "epoch": row["epoch"], "claimant": row["claimant"], "generation": row["generation"],
                "lease_until": row["lease_until"], "state": row["state"],
                "reserved_at": row["reserved_at"], "authorized_at": row["authorized_at"],
                "observed_at": row["observed_at"],
                "observation": _decode(row["observation_json"]) if row["observation_json"] else None,
            } for row in rows
        }}
        return view

    def _claim_effect_tx(
        self,
        db: sqlite3.Connection,
        command: Mapping[str, Any],
        trusted: Mapping[str, Any],
    ) -> dict[str, Any]:
        body = command.get("body") or {}
        project = _stable_id(str(command.get("project", "")), "project id")
        effect_id = _stable_id(str(body.get("effect_id", "")), "effect id")
        epoch = body.get("epoch")
        if project != trusted["project"]:
            raise PermissionError("principal is not authorized for this project")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("effect epoch must be a non-negative integer")
        self._authorize(db, project, dict(trusted))
        row = db.execute("SELECT * FROM effects WHERE project=? AND effect_id=?", (project, effect_id)).fetchone()
        if not row:
            raise KeyError(f"unknown effect id: {effect_id}")
        if row["state"] != "reserved":
            raise PermissionError(f"effect is already consumed with state {row['state']}")
        current = self._control_state(db, project)
        if current["mode"] != "running" or current["epoch"] != epoch or row["epoch"] != epoch:
            raise PermissionError("STOP, pause or epoch change invalidated this effect permit")
        if row["claimant"] != trusted["id"] or row["generation"] != trusted["generation"]:
            raise PermissionError("effect is reserved for a different claimant generation")
        if _timestamp(row["lease_until"], "lease_until") <= self._now():
            raise PermissionError("effect reservation lease has expired")
        at = _iso(self.clock())
        db.execute("UPDATE effects SET state='handoff_authorized',authorized_at=? WHERE project=? AND effect_id=?",
                   (at, project, effect_id))
        return {"kind": "effect_handoff_authorized", "body": {
            "effect_id": effect_id, "project": project, "epoch": epoch,
            "claimant": trusted["id"], "generation": trusted["generation"],
            "state": "handoff_authorized", "authorized_at": at,
        }}

    def snapshot_with_quota(self, project: str) -> dict[str, dict[str, Any]]:
        """Return one coherent project view for admission and ranking."""
        return self.snapshot(project, include_profile_quota=True)

    def working_snapshot_with_quota(self, project: str) -> dict[str, dict[str, Any]]:
        """Read engine inputs with the historical plan_decisions list elided."""
        return self._snapshot(project, include_profile_quota=True, working=self.domains.get("scheduling") is scheduling)

    def snapshot_domains(self, project: str, *domains: str) -> dict[str, dict[str, Any]]:
        """Read just the committed project projections needed by a lightweight observer."""
        project = _stable_id(project, "project id")
        if not domains:
            return {}
        placeholders = ",".join("?" for _ in domains)
        with self._connection() as db:
            rows = db.execute(f"SELECT domain, state_json FROM projections WHERE project=? AND domain IN ({placeholders})",
                              (project, *domains)).fetchall()
        return {str(row["domain"]): _decode(row["state_json"]) for row in rows}

    def snapshot(self, project: str, *, include_profile_quota: bool = False) -> dict[str, dict[str, Any]]:
        """Return detached project-local projections plus runtime effect state (consistent read tx)."""
        return self._snapshot(project, include_profile_quota=include_profile_quota, working=False)

    def _snapshot(self, project: str, *, include_profile_quota: bool, working: bool) -> dict[str, dict[str, Any]]:
        project = _stable_id(project, "project id")
        with self._connection() as db:
            db.execute("BEGIN DEFERRED")
            try:
                view = self._load_view(db, project, working=working)
                if include_profile_quota:
                    self._overlay_profile_quotas(db, view)
                self._overlay_org_roles(db, view)
                rows = db.execute("SELECT * FROM effects WHERE project=? ORDER BY effect_id", (project,)).fetchall()
                view["runtime"] = {"effects": {
                    row["effect_id"]: {
                        "epoch": row["epoch"], "claimant": row["claimant"], "generation": row["generation"],
                        "lease_until": row["lease_until"], "state": row["state"],
                        "reserved_at": row["reserved_at"], "authorized_at": row["authorized_at"],
                        "observed_at": row["observed_at"],
                        "observation": _decode(row["observation_json"]) if row["observation_json"] else None,
                    } for row in rows
                }}
                return view
            finally:
                db.execute("COMMIT")

    def projects(self) -> list[str]:
        """Return all persisted project ids in deterministic order."""
        with self._connection() as db:
            rows = db.execute("SELECT id FROM projects ORDER BY id").fetchall()
        return [str(row["id"]) for row in rows]

    def apply_replay_consumer(
        self,
        project: str,
        *,
        consumer_name: str,
        consumer_version: str,
        target: str,
        source_seq: int,
        derive_fn: Callable[[dict[str, Any]], Any],
    ) -> dict[str, Any]:
        """Idempotently apply a replay consumer for one source event without emitting external effects.

        Uses the stable key ``(project, source_seq, consumer_version, target)`` and advances
        the consumer cursor only after ``derive_fn`` succeeds.
        """
        project = _stable_id(project, "project id")
        consumer_name = _stable_id(consumer_name, "consumer_name")
        consumer_version = _stable_id(consumer_version, "consumer_version")
        target = _stable_id(target, "target")
        if isinstance(source_seq, bool) or not isinstance(source_seq, int) or source_seq < 1:
            raise ValueError("source_seq must be a positive integer")
        with self._transaction() as db:
            already = db.execute(
                "SELECT applied_at FROM replay_applied WHERE project=? AND source_seq=? AND consumer_version=? AND target=?",
                (project, source_seq, consumer_version, target),
            ).fetchone()
            if already is not None:
                return {"applied": False, "duplicate": True, "source_seq": source_seq, "applied_at": already["applied_at"]}
            row = db.execute("SELECT * FROM events WHERE project=? AND seq=?", (project, source_seq)).fetchone()
            if row is None:
                raise KeyError(f"unknown event seq {source_seq} in project {project}")
            event = {
                "v": 1, "seq": row["seq"], "project": row["project"], "command_id": row["command_id"],
                "actor": row["actor"], "generation": row["generation"], "at": row["at"],
                "kind": row["kind"], "body": _decode(row["body_json"]),
            }
            derived = derive_fn(_detached(event))
            now_iso = _iso(self._now())
            db.execute(
                "INSERT INTO replay_applied(project,source_seq,consumer_version,target,applied_at) VALUES(?,?,?,?,?)",
                (project, source_seq, consumer_version, target, now_iso),
            )
            db.execute(
                "INSERT INTO replay_consumers(project,consumer_name,consumer_version,target,last_seq,updated_at) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(project,consumer_name,consumer_version,target) "
                "DO UPDATE SET last_seq=MAX(last_seq, excluded.last_seq), updated_at=excluded.updated_at",
                (project, consumer_name, consumer_version, target, source_seq, now_iso),
            )
            return {"applied": True, "duplicate": False, "source_seq": source_seq, "derived": derived, "applied_at": now_iso}

    def record_shared_pool_sample(
        self,
        pool: str,
        *,
        remaining_units: float | None,
        observed_at: str | None = None,
        ttl_seconds: int = 300,
        source: str = "observed",
        window: str | None = None,
        reset_at: str | None = None,
    ) -> dict[str, Any]:
        """Record a cross-project shared quota reading for an account pool."""
        pool = _stable_id(pool, "pool")
        if remaining_units is not None and (isinstance(remaining_units, bool) or not isinstance(remaining_units, (int, float)) or remaining_units < 0):
            raise ValueError("remaining_units must be a non-negative number or None")
        if window is not None:
            if window not in {"5h", "weekly", "credits"} or remaining_units is None or remaining_units > 100:
                raise ValueError("window samples require a supported window and remaining units from 0 to 100")
            if reset_at is not None:
                _timestamp(reset_at, "reset_at")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds < 1:
            raise ValueError("ttl_seconds must be a positive integer")
        obs = observed_at or _iso(self._now())
        _timestamp(obs, "observed_at")
        with self._transaction() as db:
            prev = db.execute("SELECT sample_version FROM shared_pools WHERE pool=?", (pool,)).fetchone()
            version = int(prev["sample_version"]) + 1 if prev else 1
            if window is not None:
                if self._is_discarded_quota_reading(db, pool, window, obs):
                    return {"pool": pool, "window": window, "observed_at": obs, "ignored": "discarded_window_observation"}
                old = db.execute("SELECT * FROM shared_pool_windows WHERE pool=? AND window=?", (pool, window)).fetchone()
                if old is not None and _timestamp(obs, "observed_at") < _timestamp(old["observed_at"], "previous observed_at"):
                    return {"pool": pool, "window": window, "remaining_units": float(remaining_units),
                            "observed_at": old["observed_at"], "ttl_seconds": ttl_seconds,
                            "source": str(source), "sample_version": int(prev["sample_version"]),
                            "ignored": "older_observation"}
                if (old is not None and obs == old["observed_at"] and float(remaining_units) == float(old["remaining_units"])
                        and ttl_seconds == int(old["ttl_seconds"]) and reset_at == old["reset_at"]
                        and str(source) == old["source"]):
                    return {"pool": pool, "window": window, "remaining_units": float(remaining_units),
                            "observed_at": obs, "ttl_seconds": ttl_seconds, "source": str(source),
                            "reset_at": reset_at, "sample_version": int(prev["sample_version"]), "duplicate": True}
                self._remember_weekly_reading(db, pool, window, old, obs, reset_at)
                db.execute(
                    "INSERT INTO shared_pool_windows(pool,window,remaining_units,observed_at,ttl_seconds,source,reset_at,sample_version) "
                    "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(pool,window) DO UPDATE SET "
                    "remaining_units=excluded.remaining_units, observed_at=excluded.observed_at, "
                    "ttl_seconds=excluded.ttl_seconds, source=excluded.source, reset_at=excluded.reset_at, "
                    "sample_version=excluded.sample_version",
                    (pool, window, float(remaining_units), obs, ttl_seconds, str(source), reset_at, version),
                )
                db.execute(
                    "INSERT INTO shared_pools(pool,remaining_units,observed_at,ttl_seconds,source,sample_version) "
                    "VALUES(?,?,?,?,?,?) ON CONFLICT(pool) DO UPDATE SET "
                    "remaining_units=excluded.remaining_units, observed_at=excluded.observed_at, "
                    "ttl_seconds=excluded.ttl_seconds, source=excluded.source, sample_version=excluded.sample_version",
                    (pool, float(remaining_units), obs, ttl_seconds, str(source), version),
                )
                return {"pool": pool, "window": window, "remaining_units": float(remaining_units),
                        "observed_at": obs, "ttl_seconds": ttl_seconds, "source": str(source),
                        "reset_at": reset_at, "sample_version": version}
            old = db.execute("SELECT observed_at FROM shared_pools WHERE pool=?", (pool,)).fetchone()
            if old is not None and _timestamp(obs, "observed_at") < _timestamp(old["observed_at"], "previous observed_at"):
                return {"pool": pool, "remaining_units": float(remaining_units) if remaining_units is not None else None,
                        "observed_at": old["observed_at"], "ttl_seconds": ttl_seconds, "source": str(source),
                        "sample_version": int(prev["sample_version"]) if prev else 0, "ignored": "older_observation"}
            db.execute("DELETE FROM shared_pool_windows WHERE pool=?", (pool,))
            db.execute(
                "INSERT INTO shared_pools(pool,remaining_units,observed_at,ttl_seconds,source,sample_version) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(pool) DO UPDATE SET "
                "remaining_units=excluded.remaining_units, observed_at=excluded.observed_at, "
                "ttl_seconds=excluded.ttl_seconds, source=excluded.source, sample_version=excluded.sample_version",
                (pool, float(remaining_units) if remaining_units is not None else None, obs, ttl_seconds, str(source), version),
            )
            return {
                "pool": pool, "remaining_units": float(remaining_units) if remaining_units is not None else None,
                "observed_at": obs, "ttl_seconds": ttl_seconds, "source": str(source), "sample_version": version,
            }

    def reserve_shared_pool(
        self,
        pool: str,
        *,
        project: str,
        hold_id: str,
        units: float,
        lease_until: str,
        category: str = "main",
        exploration_cap: float = 0.10,
        side_cap: float = 0.05,
        main_floor: float = 0.0,
    ) -> dict[str, Any]:
        """Atomically hold shared pool units across projects/profiles sharing one SQLite store.

        Idempotent on ``hold_id``. Protects main floor and enforces exploration/side-work caps.
        """
        pool = _stable_id(pool, "pool")
        project = _stable_id(project, "project")
        hold_id = _stable_id(hold_id, "hold_id")
        if category not in {"main", "exploration", "side"}:
            raise ValueError("category must be main, exploration, or side")
        if isinstance(units, bool) or not isinstance(units, (int, float)) or units <= 0:
            raise ValueError("units must be a positive number")
        lease_dt = _timestamp(lease_until, "lease_until")
        now = self._now()
        if lease_dt <= now:
            raise ValueError("hold lease_until must be in the future")
        with self._transaction() as db:
            existing = db.execute("SELECT * FROM shared_pool_holds WHERE hold_id=?", (hold_id,)).fetchone()
            if existing is not None:
                if existing["pool"] != pool or existing["project"] != project or float(existing["units"]) != float(units):
                    raise ValueError("hold_id already exists with different parameters")
                return {
                    "reserved": existing["state"] in {"active", "consumed", "uncertain"},
                    "duplicate": True, "hold_id": hold_id, "state": existing["state"],
                    "pool": pool, "project": project, "units": float(existing["units"]),
                }
            row = db.execute("SELECT * FROM shared_pools WHERE pool=?", (pool,)).fetchone()
            if row is None or row["remaining_units"] is None:
                return {"reserved": False, "reason": "pool_telemetry_absent", "telemetry_state": "absent"}
            windows = db.execute("SELECT * FROM shared_pool_windows WHERE pool=?", (pool,)).fetchall()
            if windows:
                fresh = []
                ages = []
                for item in windows:
                    age_item = (now - _timestamp(item["observed_at"], "observed_at")).total_seconds()
                    ages.append(age_item)
                    reset_expired = item["reset_at"] and now >= _timestamp(item["reset_at"], "reset_at")
                    if 0 <= age_item <= int(item["ttl_seconds"]) and not reset_expired:
                        fresh.append(item)
                if not fresh:
                    return {"reserved": False, "reason": "pool_telemetry_stale", "telemetry_state": "stale",
                            "age_seconds": min((abs(a) for a in ages), default=None)}
                remaining = min(float(item["remaining_units"]) for item in fresh)
            else:
                obs_dt = _timestamp(row["observed_at"], "observed_at")
                age = (now - obs_dt).total_seconds()
                if age < 0 or age > int(row["ttl_seconds"]):
                    return {"reserved": False, "reason": "pool_telemetry_stale", "telemetry_state": "stale", "age_seconds": age}
                remaining = float(row["remaining_units"])
            sample_version = int(row["sample_version"])
            holds = db.execute("SELECT * FROM shared_pool_holds WHERE pool=?", (pool,)).fetchall()
            charged_total = 0.0
            charged_cat = {"main": 0.0, "exploration": 0.0, "side": 0.0}
            for hold in holds:
                st = hold["state"]
                active = False
                if st == "active":
                    active = _timestamp(hold["lease_until"], "lease_until") > now
                elif st == "uncertain":
                    active = True  # Uncertain holds stay charged until reconciled!
                elif st == "consumed":
                    active = int(hold["sample_version"]) >= sample_version
                if active:
                    u = float(hold["units"])
                    charged_total += u
                    cat = hold["category"] if hold["category"] in charged_cat else "main"
                    charged_cat[cat] += u
            if charged_total + float(units) > remaining:
                return {
                    "reserved": False, "reason": "shared_pool_headroom_exhausted",
                    "telemetry_state": "fresh", "remaining_units": remaining, "charged_units": charged_total,
                }
            if category in {"exploration", "side"}:
                uncommitted = max(0.0, remaining - main_floor)
                cap_frac = exploration_cap if category == "exploration" else side_cap
                cap_units = uncommitted * cap_frac
                if charged_cat[category] + float(units) > cap_units + 1e-9:
                    return {
                        "reserved": False, "reason": f"{category}_cap_exceeded",
                        "telemetry_state": "fresh", "cap_units": cap_units, "used_in_category": charged_cat[category],
                    }
                if remaining - (charged_total + float(units)) < main_floor - 1e-9:
                    return {
                        "reserved": False, "reason": "main_floor_protected",
                        "telemetry_state": "fresh", "main_floor": main_floor,
                    }
            now_iso = _iso(now)
            db.execute(
                "INSERT INTO shared_pool_holds(hold_id,pool,project,units,category,state,lease_until,sample_version,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (hold_id, pool, project, float(units), category, "active", lease_until, sample_version, now_iso),
            )
            return {
                "reserved": True, "duplicate": False, "hold_id": hold_id, "pool": pool,
                "project": project, "units": float(units), "category": category,
                "state": "active", "remaining_after": remaining - (charged_total + float(units)),
            }

    def settle_shared_pool_hold(
        self,
        hold_id: str,
        *,
        outcome: str,
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Settle a shared pool hold: consumed, uncertain, or released_not_handed_off (requires evidence)."""
        hold_id = _stable_id(hold_id, "hold_id")
        if outcome not in {"consumed", "uncertain", "released_not_handed_off"}:
            raise ValueError("outcome must be consumed, uncertain, or released_not_handed_off")
        if outcome == "released_not_handed_off" and (not isinstance(evidence, Mapping) or not evidence):
            raise ValueError("releasing a shared pool hold requires explicit non-handoff evidence")
        with self._transaction() as db:
            row = db.execute("SELECT * FROM shared_pool_holds WHERE hold_id=?", (hold_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown shared pool hold: {hold_id}")
            if row["state"] == "consumed" and outcome == "released_not_handed_off":
                raise ValueError("cannot refund an already consumed hold")
            now_iso = _iso(self._now())
            db.execute(
                "UPDATE shared_pool_holds SET state=?, settled_at=?, evidence_json=? WHERE hold_id=?",
                (outcome, now_iso, _json(dict(evidence)) if evidence else None, hold_id),
            )
            return {"hold_id": hold_id, "pool": row["pool"], "project": row["project"], "state": outcome, "settled_at": now_iso}

    def shared_pool_snapshot(self, pool: str | None = None) -> dict[str, Any]:
        """Return cross-project shared pool status, freshness, age, and active holds."""
        now = self._now()
        with self._connection() as db:
            db.execute("BEGIN DEFERRED")
            try:
                if pool is not None:
                    rows = db.execute("SELECT * FROM shared_pools WHERE pool=?", (pool,)).fetchall()
                else:
                    rows = db.execute("SELECT * FROM shared_pools ORDER BY pool").fetchall()
                scheduler_view = {"scheduling": {}}
                self._overlay_profile_quotas(db, scheduler_view, pool=pool)
                from .scheduling import pool_headroom

                result: dict[str, Any] = {}
                for row in rows:
                    pname = row["pool"]
                    window_rows = db.execute("SELECT * FROM shared_pool_windows WHERE pool=? ORDER BY window", (pname,)).fetchall()
                    window_view: dict[str, Any] = {}
                    fresh_values = []
                    for item in window_rows:
                        age_item = (now - _timestamp(item["observed_at"], "observed_at")).total_seconds()
                        reset_expired = item["reset_at"] and now >= _timestamp(item["reset_at"], "reset_at")
                        state_item = "fresh" if 0 <= age_item <= int(item["ttl_seconds"]) and not reset_expired else "stale"
                        window_view[item["window"]] = {
                            "state": state_item, "remaining_units": float(item["remaining_units"]),
                            "observed_at": item["observed_at"], "ttl_seconds": int(item["ttl_seconds"]),
                            "reset_at": item["reset_at"], "source": item["source"],
                        }
                        if state_item == "fresh":
                            fresh_values.append(float(item["remaining_units"]))
                    if window_rows:
                        self._attach_weekly_pace(db, {pname: window_view}, " WHERE pool=?", (pname,))
                        ages = [(now - _timestamp(item["observed_at"], "observed_at")).total_seconds() for item in window_rows]
                        age = min((abs(x) for x in ages), default=0.0)
                        tstate = "fresh" if fresh_values else "stale"
                        remaining_view = min(fresh_values) if fresh_values else None
                    else:
                        obs_dt = _timestamp(row["observed_at"], "observed_at")
                        age = (now - obs_dt).total_seconds()
                        if row["remaining_units"] is None:
                            tstate = "absent"
                        elif age < 0 or age > int(row["ttl_seconds"]):
                            tstate = "stale"
                        else:
                            tstate = "fresh"
                        remaining_view = row["remaining_units"]
                    holds = db.execute("SELECT * FROM shared_pool_holds WHERE pool=?", (pname,)).fetchall()
                    charged = 0.0
                    active_holds: list[dict[str, Any]] = []
                    for h in holds:
                        st = h["state"]
                        is_live = (
                            (st == "active" and _timestamp(h["lease_until"], "lease_until") > now)
                            or st == "uncertain"
                            or (st == "consumed" and int(h["sample_version"]) >= int(row["sample_version"]))
                        )
                        if is_live:
                            charged += float(h["units"])
                            active_holds.append({
                                "hold_id": h["hold_id"], "project": h["project"],
                                "units": float(h["units"]), "category": h["category"], "state": st,
                            })
                    scheduler_available = pool_headroom(scheduler_view, pname, now)
                    legacy_available = float(remaining_view) - charged if remaining_view is not None else None
                    available = [v for v in (scheduler_available, legacy_available) if v is not None]
                    result[pname] = {
                        "pool": pname, "telemetry_state": tstate, "age_seconds": round(age, 3),
                        "observed_at": row["observed_at"], "ttl_seconds": int(row["ttl_seconds"]),
                        "source": row["source"], "remaining_units": remaining_view,
                        "windows": window_view,
                        "charged_units": charged,
                        "available_units": max(0.0, min(available)) if available else None,
                        "active_holds": active_holds,
                    }
                return result
            finally:
                db.execute("COMMIT")

    def backup_to(self, dest_dir: str | Path) -> dict[str, Any]:
        """Create a consistent SQLite backup snapshot and SHA-256 manifest atomically."""
        import os

        target_dir = Path(dest_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_db = target_dir / "runtime_backup.sqlite3"
        tmp_db = target_dir / ".runtime_backup.sqlite3.tmp"
        if tmp_db.exists():
            tmp_db.unlink()
        with self._write_lock, self._connection() as src:
            dst = sqlite3.connect(tmp_db)
            try:
                src.backup(dst)
                dst.commit()
            finally:
                dst.close()
            projects = [str(r["id"]) for r in src.execute("SELECT id FROM projects ORDER BY id").fetchall()]
        os.replace(tmp_db, dest_db)
        digest = hashlib.sha256(dest_db.read_bytes()).hexdigest()
        size = dest_db.stat().st_size
        manifest = {
            "v": 1,
            "db_file": dest_db.name,
            "sha256": digest,
            "size": size,
            "projects": projects,
            "created_at": _iso(self._now()),
        }
        manifest_path = target_dir / "backup_manifest.json"
        tmp_manifest = target_dir / ".backup_manifest.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
        return {**manifest, "backup_path": str(dest_db), "manifest_path": str(manifest_path)}

    @classmethod
    def verify_and_open_backup(
        cls,
        backup_dir: str | Path,
        restore_db_path: str | Path,
        domains: Mapping[str, Any],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> tuple["Runtime", dict[str, Any]]:
        """Verify backup manifest SHA-256 and restore into a fresh SQLite path."""
        bdir = Path(backup_dir)
        manifest = json.loads((bdir / "backup_manifest.json").read_text(encoding="utf-8"))
        src_db = bdir / manifest["db_file"]
        raw = src_db.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != manifest["sha256"] or len(raw) != manifest["size"]:
            raise ValueError("backup SHA-256 or size verification failed")
        dest = Path(restore_db_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        restored = cls(dest, domains, clock=clock)
        return restored, manifest
