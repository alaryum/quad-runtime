"""Unified Autonomous Organization Engine for QUAD Collective Brain.

Connects Runtime, Sessions, Signals, Scheduling, Research, Knowledge, Expertise,
Learning, Briefing, Cards, Drive Experiments, Carrier, and Supervision into one
continuous, event-driven + tick-driven closed loop.

Design rules:

* Memory is durable. Every dispatch is opened in the ``dispatch`` ledger before any
  outbound effect and closed with an observed outcome. Restart loses nothing: late
  replies keep their kind and context, dedup is derived from durable state, and a
  dispatch that never answers times out and is re-routed instead of blocking forever.
* Operating parameters are resolved by ``quad_brain.adaptive`` from observations with
  provenance (leases and deadlines from measured reply times, competence from learning,
  context budgets from route limits). Canaries can change them; priors only fill gaps.
* Agent choice is purpose-aware (``adaptive.rank_agents``), never alphabetical.
* Required instructions are never truncated: the briefing receives what the route
  leaves after the instruction.
* One bad reply cannot abort a tick: each reply and each dispatch is isolated.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from . import (
    adaptive,
    agents as agent_registry,
    artifacts,
    briefing,
    cards,
    dispatch as dispatch_ledger,
    drive,
    harmony,
    metrics,
    org_roles,
    plain,
    prompts,
    protocol,
    quadron_result_collection,
    quadron_results,
    result_batches,
    recovery,
    research,
    research_memory,
    router,
    scheduling,
    sessions,
    signals,
    supervision,
    sustainability,
)
from .adapters.live import LiveCarrierQueue
from .intents import normalize_task_reply


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _parse(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _short_hash(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]


def _strip_single_fence(text: str) -> str | None:
    """Strip one outer markdown code fence; return None if an opening fence is unclosed."""
    s = str(text or "").strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if len(lines) < 2 or not lines[-1].strip().startswith("```"):
        return None
    return "\n".join(lines[1:-1]).strip()


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Decode one whole top-level JSON object (optionally fenced) or a QUAD-OUT block.

    Never scans inward into nested ``{...}`` fragments after a top-level parse failure, so a
    malformed outer object can never silently promote a nested dict into a top-level decision.
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    decoder = json.JSONDecoder(object_pairs_hook=plain._unique_json_object)

    def _decode_top_dict(segment: str, *, allow_trailing: bool = False) -> dict[str, Any] | None:
        stripped = _strip_single_fence(segment)
        if not stripped or not stripped.startswith("{"):
            return None
        try:
            obj, end = decoder.raw_decode(stripped, 0)
        except ValueError:
            return None
        if not isinstance(obj, dict):
            return None
        if not allow_trailing and stripped[end:].strip():
            return None
        return obj

    segment = _quad_out_body(raw)
    if segment is None:
        return _decode_top_dict(raw)
    return _decode_top_dict(segment)


def _quad_out_body(text: str) -> str | None:
    """Return the one explicit top-level wrapper, if present."""
    lines = text.splitlines()
    fence = None
    for index, line in enumerate(lines):
        if fence is not None:
            if plain._is_closing_fence(line, *fence):
                fence = None
            continue
        opening = plain._fence_match(line)
        if opening is not None:
            fence = opening[:2]
            continue
        marker = re.fullmatch(r"QUAD-OUT(?: v1)?(?:[ 	]*:[ 	]*(.*))?", line.strip())
        if marker:
            following = lines[index + 1:]
            if following and following[-1].strip() == "---QUAD-OUT-END---":
                following = following[:-1]
            return "\n".join([marker.group(1) or "", *following]).strip()
    return None



def _fit_doc(doc: Mapping[str, Any], *, keep: tuple[str, ...], limit: int = 3000) -> str:
    """Serialize ``doc`` within ``limit`` chars by shortening its prose fields; ``keep`` fields
    (e.g. a validated recovery program) are never cut, so the record always parses."""
    out = dict(doc)
    text = json.dumps(out, ensure_ascii=False)
    budget = 1200
    while len(text) > limit and budget >= 40:
        for key, value in list(out.items()):
            if key not in keep and isinstance(value, str) and len(value) > budget:
                out[key] = value[:budget] + " [...]"
            elif key not in keep and not isinstance(value, (str, int, float, bool, type(None))):
                encoded = json.dumps(value, ensure_ascii=False)
                if len(encoded) > budget:
                    out[key] = encoded[:budget] + " [...]"
        text = json.dumps(out, ensure_ascii=False)
        budget //= 2
    return text


def _json_shaped(text: str) -> bool:
    """The WHOLE reply is one JSON object (optionally fenced) or a QUAD-OUT block.

    Only then is JSON read as the reply's structured decision. A JSON example inside prose
    (a model discussing ``{"status": "failed"}``) is text, never an organizational intention.
    """
    s = str(text or "").strip()
    if _quad_out_body(s) is not None:
        return True
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) < 2 or not lines[-1].strip().startswith("```"):
            return False
        s = "\n".join(lines[1:-1]).strip()
    if not s.startswith("{"):
        return False
    try:
        obj, end = json.JSONDecoder().raw_decode(s)
    except json.JSONDecodeError:
        return True  # an attempt at the structured form that failed: a contract error, not prose
    return isinstance(obj, dict) and not s[end:].strip()


class LateReply(Exception):
    """The reply arrived after the work lease ended; preserved, not applied."""


# Actions that mean the agent's contribution itself was recorded.
_CORE_ACTIONS = frozenset({"result_recorded", "review_recorded", "strategy_proposed", "strategy_kept", "help_replied",
                           "audit_responded", "synthesis_opened_test", "context_part_received",
                           "context_fetch_requested", "incident_diagnosis_recorded", "incident_recovery_reviewed"})


class _UncertainLaunch(Exception):
    """An experiment's launch marker exists without a result: never run it twice."""


class _OrphanProofChanged(Exception):
    """The assignment cannot be proved to be an undelivered scheduler assignment."""


class _PreflightHeld(Exception):
    """Each failed pair has a durable backoff. The planner may consider another pair."""


class StaleContext(Exception):
    """The reply's context changed inside the commit transaction; nothing further is applied.

    Deliberately not a PermissionError/ValueError so ordinary handlers cannot swallow it.
    """


class QuotaHeld(RuntimeError):
    """The agent's provider pool has no uncommitted quota left; the send waits."""


class ContractError(ValueError):
    """The reply does not satisfy its output contract; nothing is assumed in its place."""


class InstructionBudgetExceeded(ValueError):
    """A locally composed required instruction cannot be carried by this route."""

    def __init__(self, instruction: str, route: str, limit: int):
        self.input_sha256 = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
        super().__init__(f"required instruction ({len(instruction)} chars) exceeds the {route} limit ({limit}); dispatch refused")


# Output contracts per dispatch kind. They are part of the required instruction and are
# composed before the briefing so no budget decision can cut them.
_CONTRACTS: dict[str, str] = {kind: plain.contract(kind) for kind in ("task", "help", "audit")}


class QuadOrganizationEngine:
    """Autonomous orchestration loop driving an entire QUAD project lifecycle."""

    def __init__(
        self,
        runtime: Any,
        project: str,
        *,
        owner_principal: dict[str, Any],
        ports: Mapping[str, Any] | None = None,
        carrier_queue: LiveCarrierQueue | None = None,
        local_ports: Mapping[str, Any] | None = None,
        agent_responders: Mapping[str, Callable[[dict[str, Any]], str]] | None = None,
        io_dir: str | Path | None = None,
        workspace_root: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
        poll_interval_seconds: float = 2.0,
        assignment_lease_seconds: int | None = None,
        auto_approve_initial_strategy: bool = False,
        fresh_independent_context: bool = False,
        enable_workspace: bool = False,
        structure_mode: str = "off",
        canary_turn_limit: int | None = None,
        canary_until: datetime | None = None,
        max_parallel_experiments: int = 1,
    ) -> None:
        if "dispatch" not in getattr(runtime, "domains", {}):
            raise RuntimeError("the engine requires the durable 'dispatch' ledger domain")
        self.runtime = runtime
        self.project = str(project).strip()
        self.enable_workspace = enable_workspace
        if structure_mode not in {"off", "shadow", "canary"}:
            raise ValueError("structure_mode must be off, shadow or canary")
        self.structure_mode = structure_mode
        if (canary_turn_limit is None) != (canary_until is None):
            raise ValueError("canary requires both a turn limit and end time")
        if canary_turn_limit is not None and (type(canary_turn_limit) is not int or canary_turn_limit < 1
                                             or canary_until is None or canary_until.utcoffset() is None):
            raise ValueError("canary turn limit and end time are invalid")
        self.canary_turn_limit = canary_turn_limit
        self.canary_until = canary_until
        self.owner_principal = dict(owner_principal)
        self.ports = dict(ports or {})
        if carrier_queue is not None:
            # The dispatch record, effect claim and outbox row commit in ONE SQLite transaction
            # on the runtime's connection; a queue on another file would never see the job.
            qpath = getattr(carrier_queue, "db_path", None)
            if qpath is None or Path(qpath).resolve() != Path(runtime.db_path).resolve():
                raise ValueError("the Carrier queue must share the runtime's profile database "
                                 f"({runtime.db_path}); got {qpath}")
        self.carrier_queue = carrier_queue
        self.local_ports = dict(local_ports or {})
        self.agent_responders = dict(agent_responders or {})
        self.io_dir = Path(io_dir) if io_dir else Path(runtime.db_path).parent / "engine_io"
        self.io_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_root = Path(workspace_root) if workspace_root else Path(runtime.db_path).parent / "workspaces"
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self._clock = clock or _utc_now
        self.poll_interval_seconds = float(poll_interval_seconds)
        # An explicit lease is an owner constraint and overrides the adaptive estimate.
        self.assignment_lease_seconds = int(assignment_lease_seconds) if assignment_lease_seconds else None
        self.auto_approve_initial_strategy = bool(auto_approve_initial_strategy)
        self.fresh_independent_context = bool(fresh_independent_context)

        self._lock = threading.RLock()
        self._research_memory: research_memory.ResearchMemory | None = None
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._tick_count = 0
        self._last_tick_at: str | None = None
        self._perf = sustainability.TickInstrumentation()
        self._last_actions: list[str] = []
        self._last_error: str | None = None
        self._last_errors: list[str] = []
        self._error_seq = 0
        self._state_lock = threading.Lock()  # engine memory shared with Drive worker threads
        self._job_cancel = threading.Event()
        self._current_interval = self.poll_interval_seconds
        self._parameters: dict[str, Any] = {}
        # Conditions the organization cannot resolve by itself this tick (shown to the owner).
        self._blocked: dict[str, str] = {}
        self._job_threads: dict[str, threading.Thread] = {}
        self._job_executors: dict[str, str] = {}
        if type(max_parallel_experiments) is not int or max_parallel_experiments < 1:
            raise ValueError("max_parallel_experiments must be a positive integer")
        self.max_parallel_experiments = max_parallel_experiments
        self._plan_failures: dict[str, tuple[int, datetime]] = {}
        # Whole-text notes (critiques, concerns) attached to a dispatch when it closes.
        self._notes: dict[str, str] = {}
        self._quota: dict[str, dict[str, Any]] = {}
        self._job_results: list[list[str]] = []
        self._pending_local_replies: list[dict[str, Any]] = []
        self._pending_drive_replies: list[tuple[dict[str, Any], str, str]] = []
        self._drive_file_observations: dict[str, tuple[str, str, str]] = {}
        self._quadron_drive_reader: threading.Thread | None = None
        self._quadron_file_alarm: threading.Thread | None = None
        self._quadron_alarm_mode = "polling"
        self._result_batches = None
        self._quadron_drive_publisher: threading.Thread | None = None
        self._quadron_drive_wake = threading.Event()
        self._quadron_results_dirty = threading.Event()
        self._next_bulk_drive_scan = 0.0
        self._quadron_result_view: dict[str, Any] = {"location": "waiting", "count": 0}
        self._local_threads: dict[str, threading.Thread] = {}
        # Cache only: Drive result manifests are the source of truth for executed jobs.
        self._executed_jobs: set[str] = set()
        # Failed attempts per job (bounded retry), and jobs taken out of rotation for the owner.
        self._job_failures: dict[str, int] = {}
        self._quarantined_jobs: dict[str, str] = {}
        self._carrier_ingest_failures: dict[str, int] = {}
        # Incident hysteresis and recurrence bound (progress invariant under flapping detectors).
        self._incident_clear_ticks: dict[str, int] = {}
        self.incident_clear_checks = 2
        self.max_incident_occurrences = 3
        # Pages one assignment may pull through fetch_context (bounded agent-driven turns).
        self.max_context_fetches = 12
        self.max_job_attempts = 3
        # Agent supplied commands are never executed with the ordinary host subprocess API.
        # A trusted backend must enforce OS-level workspace/network/resource isolation.
        self.allowed_experiment_executables: set[str] = set()
        self._circuit_breaker = harmony.ProviderCircuitBreaker()
        # Page cursor over owner-panel deliveries; 0 restarts the bounded scan each pass.
        self._owner_message_cursor = 0
        self._owner_message_sweep_cutoff: int | None = None
        # Per-thread transactional fence used while a reply is being applied (see _submit).
        self._fence_local = threading.local()
        # Drive work (folder scan, imports, job manifests) runs off the engine lock in one worker.
        self._drive_thread: threading.Thread | None = None
        self._drive_started_at: datetime | None = None
        self._drive_actions: list[str] = []
        self._next_role_publish: datetime | None = None
        self._published_role_policy: dict[str, Any] | None = None
        self.drive_slow_after_seconds = 30.0

    # ------------------------------------------------------------------ basics

    def _now(self) -> datetime:
        return self._clock()

    def _snapshot(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        read_snapshot = (getattr(self.runtime, "working_snapshot_with_quota", None)
                         or getattr(self.runtime, "snapshot_with_quota", self.runtime.snapshot))
        snap = read_snapshot(self.project)
        self._perf.record_snapshot((time.perf_counter() - t0) * 1000.0)
        return snap

    def _working_snapshot_tx(self, db: Any) -> dict[str, Any]:
        read = getattr(self.runtime, "working_snapshot_tx", self.runtime.snapshot_tx)
        return read(db, self.project)

    def _signal_content_for_dispatch(self, delivery_id: str, dispatch_kind: str, prompt_text: str) -> dict[str, Any]:
        """WS-7.7 (F8): Store full dispatch wire text in ArtifactStore when bound; keep signals compact."""
        store = self.ports.get("artifact_store")
        if store is not None:
            fn = getattr(store, "put_compact", None) or getattr(store, "put", None)
            if callable(fn):
                try:
                    ref = fn(self.project, prompt_text.encode("utf-8"))
                    return {"text": f"dispatch {delivery_id} ({dispatch_kind})", "refs": [ref]}
                except Exception:
                    pass
        return {"text": prompt_text, "refs": []}

    def _submit(self, principal: dict[str, Any], command_id: str, kind: str, body: dict[str, Any],
                *, at: datetime | None = None) -> list[dict[str, Any]]:
        return self._submit_many(principal, [(command_id, kind, body)], at=at)[0]

    def _submit_many(self, principal: dict[str, Any], items: list[tuple[str, str, dict[str, Any]]],
                     *, at: datetime | None = None,
                     precondition: Callable[[Any], None] | None = None) -> list[list[dict[str, Any]]]:
        """Commit several commands in ONE transaction (all or nothing), under the reply fence.

        Ids are derived from the decision they record, so a crash replay re-proposes the same
        batch; a multi-command batch is treated as already applied only when EVERY command in
        the batch exists in storage with a matching body (never inferred from the first alone).
        """
        stamp = _iso(at or self._now())
        cmds = [{"v": 1, "id": cid, "project": self.project, "actor": principal["id"],
                 "generation": int(principal["generation"]), "kind": kind, "at": stamp, "body": body}
                for cid, kind, body in items]
        command_id, kind, body = items[0]
        cmd = cmds[0]
        if len(cmds) > 1 and self._batch_already_applied(items):
            return [[] for _ in cmds]
        fence = getattr(self._fence_local, "check", None)
        try:
            if fence is not None:
                # Every commit of a reply is fenced inside its own transaction. The first is judged
                # against the dispatch's context manifest. Later ones may legitimately follow the
                # reply's OWN changes (approving a strategy bumps criteria_revision), so they are
                # judged against the state right after the reply's previous commit: they fail only
                # if ANOTHER writer moved the reply's context in between. A crash replay of an
                # already-committed command/batch is not re-judged.
                baseline = getattr(self._fence_local, "baseline", None)
                batch_ids = [cid for cid, _k, _b in items]

                def reply_fence(db: Any) -> None:
                    if precondition is not None:
                        precondition(db)
                    marks = ",".join("?" for _ in batch_ids)
                    found = db.execute(f"SELECT COUNT(*) FROM commands WHERE project=? AND id IN ({marks})",
                                       (self.project, *batch_ids)).fetchone()[0]
                    if int(found) == len(batch_ids):
                        return
                    if baseline is None:
                        fence(db)
                        return
                    after_seq, own_drift = baseline
                    foreign = db.execute("SELECT 1 FROM events WHERE project=? AND seq>? LIMIT 1",
                                         (self.project, after_seq)).fetchone()
                    if foreign is not None:
                        # The full manifest check, minus the drift this reply itself caused.
                        new = reasons_fn(self._working_snapshot_tx(db)) - own_drift
                        if new:
                            raise StaleContext("context changed by another writer during the reply: " + "; ".join(sorted(new)))

                reasons_fn = self._fence_local.reasons_fn

                def rebase(db: Any, _results: Any) -> None:
                    seq = db.execute("SELECT COALESCE(MAX(seq), 0) FROM events WHERE project=?", (self.project,)).fetchone()[0]
                    self._fence_local.pending_baseline = (int(seq), reasons_fn(self._working_snapshot_tx(db)))

                results = self.runtime.submit_batch(cmds, principal=dict(principal), precondition=reply_fence,
                                                    transaction_hook=rebase)
                self._fence_local.baseline = getattr(self._fence_local, "pending_baseline", baseline)
                return results
            if len(cmds) > 1 or precondition is not None:
                return self.runtime.submit_batch(cmds, principal=dict(principal), precondition=precondition)
            return [self.runtime.submit(cmd, principal=dict(principal))]
        except ValueError as exc:
            # Every engine command id is derived from the decision it records (dispatch hash,
            # assignment, result), never from agent-supplied ids. A digest conflict therefore means
            # the same decision is being replayed after a crash or duplicate delivery with a
            # different ``at``: it is already applied. Bodies are compared to be sure.
            if "already used with a different digest" in str(exc):
                if len(cmds) == 1 and self._same_body_applied(command_id, kind, body):
                    return [[]]
                if len(cmds) > 1 and self._batch_already_applied(items):
                    return [[] for _ in cmds]
            raise

    def _batch_already_applied(self, items: list[tuple[str, str, dict[str, Any]]]) -> bool:
        """True only when EVERY command in ``items`` is already persisted with matching kind/body."""
        import contextlib
        import sqlite3

        if not items:
            return False
        try:
            with contextlib.closing(sqlite3.connect(self.runtime.db_path)) as db:
                for cid, kind, body in items:
                    if db.execute("SELECT 1 FROM commands WHERE project=? AND id=?",
                                  (self.project, cid)).fetchone() is None:
                        return False
                    row = db.execute("SELECT kind, body_json FROM events WHERE project=? AND command_id=? ORDER BY seq LIMIT 1",
                                     (self.project, cid)).fetchone()
                    if row is None:
                        resp = db.execute("SELECT response_json FROM commands WHERE project=? AND id=?",
                                          (self.project, cid)).fetchone()
                        if resp is None or str(resp[0]).strip() != "[]":
                            return False
                        continue
                    if str(row[0]).split(".", 1)[0] != kind.split(".", 1)[0]:
                        return False
                    if not self._event_body_matches(row[1], body):
                        return False
                return True
        except (sqlite3.Error, AttributeError, TypeError):
            return False

    def _command_exists(self, command_id: str) -> bool:
        import contextlib
        import sqlite3

        try:
            with contextlib.closing(sqlite3.connect(self.runtime.db_path)) as db:
                return db.execute("SELECT 1 FROM commands WHERE project=? AND id=?",
                                  (self.project, command_id)).fetchone() is not None
        except (sqlite3.Error, AttributeError, TypeError):
            return False

    def _same_body_applied(self, command_id: str, kind: str, body: Mapping[str, Any]) -> bool:
        """True when the earlier command with this id carried the same kind and body."""
        import contextlib
        import sqlite3

        try:
            with contextlib.closing(sqlite3.connect(self.runtime.db_path)) as db:
                row = db.execute("SELECT kind, body_json FROM events WHERE project=? AND command_id=? ORDER BY seq LIMIT 1",
                                 (self.project, command_id)).fetchone()
        except sqlite3.Error:
            return False
        if row is None:
            return False
        if str(row[0]).split(".", 1)[0] != kind.split(".", 1)[0]:
            return False
        return self._event_body_matches(row[1], body)

    @staticmethod
    def _event_body_matches(stored: Any, body: Mapping[str, Any]) -> bool:
        try:
            event_body = json.loads(stored) if isinstance(stored, str) else {}
        except json.JSONDecodeError:
            return False
        if not isinstance(event_body, dict):
            return False
        # Collect exact scalar key/value pairs from the stored event body (including 1-level nested payload dicts).
        flat: dict[str, set[Any]] = {}
        def _collect(mapping: Mapping[str, Any]) -> None:
            for k, v in mapping.items():
                if isinstance(v, Mapping):
                    _collect(v)
                elif isinstance(v, (str, int, float, bool)):
                    flat.setdefault(str(k), set()).add(v)
        _collect(event_body)
        for k, v in body.items():
            if isinstance(v, (str, int, float, bool)) and v != "":
                if k in flat and v not in flat[k]:
                    return False
                if k not in flat and not any(v in vals for vals in flat.values()):
                    return False
        return True

    def _note_parameter(self, key: str, resolved: Mapping[str, Any]) -> None:
        self._parameters[key] = {k: resolved.get(k) for k in ("value", "source", "n", "basis")}

    def _error(self, where: str, exc: BaseException) -> None:
        text = f"{where}: {type(exc).__name__}: {exc}"
        with self._state_lock:
            self._error_seq += 1
            self._last_errors.append(text)
            del self._last_errors[:-50]

    @property
    def _cards_index(self) -> dict[str, dict[str, Any]]:
        return dict((self._snapshot().get("dispatch") or {}).get("cards") or {})

    def _agent_principal(self, snapshot: dict[str, Any], agent_id: str) -> dict[str, Any]:
        grants = (snapshot.get("control") or {}).get("grants") or {}
        grant = grants.get(agent_id)
        if isinstance(grant, dict):
            return {"id": agent_id, "role": str(grant["role"]), "generation": int(grant["generation"]), "project": self.project}
        agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        roles = agent.get("roles") or ["researcher"]
        return {"id": agent_id, "role": str(roles[0]), "generation": int(agent.get("generation", 1)), "project": self.project}

    @staticmethod
    def _briefing_role(agent: Mapping[str, Any], preferred: str | None = None) -> str:
        roles = list(agent.get("roles") or [])
        if preferred and preferred in roles and preferred in briefing.SUPPORTED_ROLES:
            return preferred
        for role in roles:
            if role in briefing.SUPPORTED_ROLES:
                return role
        return "quadron"

    def _local_port_for(self, agent_id: str, agent: Mapping[str, Any]) -> Any:
        prov = agent_registry.provider_of(agent)
        role = (agent.get("roles") or [""])[0]
        transport = str(agent.get("transport", "chat"))
        return (
            self.local_ports.get(agent_id)
            or self.local_ports.get(prov)
            or self.local_ports.get(role)
            or (self.local_ports.get("local_luna") if prov == "codex" else None)
            or self.local_ports.get(transport)
        )

    def _route_for(self, agent_id: str, agent: Mapping[str, Any]) -> str:
        if agent_id in self.agent_responders:
            return "in_process_responder"
        transport = str(agent.get("transport", "chat"))
        prov = agent_registry.provider_of(agent)
        if transport == "local":
            if self._local_port_for(agent_id, agent) is not None:
                return "local_port"
            if prov == "neon" and agent.get("neon_mode") == "manual" and self.carrier_queue is not None:
                return "carrier_queue"
            return "unavailable"
        if transport == "chat":
            if "registration" in self.ports and agent_registry.is_url_like(str(agent.get("endpoint_ref") or "")):
                return "unavailable"
            if self.ports.get("quadron_drive_results"):
                luna_ready = self.ports.get("quadron_luna_ready")
                if ("drive_write" not in (agent.get("capabilities") or ()) or not self.ports.get("drive")
                        or (callable(luna_ready) and not luna_ready())):
                    return "unavailable"
                return "carrier_queue" if self.carrier_queue is not None else "unavailable"
            desktop_ready = self.ports.get("desktop_carrier_ready")
            if callable(desktop_ready) and not desktop_ready():
                return "unavailable"
            if self.carrier_queue is not None:
                return "carrier_queue"
            return "unavailable"
        return "unavailable"

    @staticmethod
    def _outside_launch_team(snapshot: Mapping[str, Any]) -> set[str]:
        control = snapshot.get("control") or {}
        intent = control.get("launch_intent") or {}
        if intent.get("status") != "completed" or intent.get("objective_revision") != control.get("objective_revision"):
            return set()
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        selected = {item["agent_id"] for item in intent["participants"]}
        return set(agents) - selected

    @staticmethod
    def _quadron_team_size(snapshot: Mapping[str, Any]) -> int:
        control = snapshot.get("control") or {}
        intent = control.get("launch_intent") or {}
        if intent.get("status") == "completed" and intent.get("objective_revision") == control.get("objective_revision"):
            selected = (intent.get("counts") or {}).get("quadron")
            if type(selected) is int and selected >= 0:
                return selected
            return sum(part.get("model_key") == "quadron" for part in intent.get("participants", []))
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        return sum(org_roles.agent_class(agent) == "quadron" and "research" in (agent.get("capabilities") or ())
                   and (agent.get("readiness") == "verified" or agent.get("verified") is True)
                   for agent in agents.values() if isinstance(agent, Mapping))

    def _quadron_target(self, snapshot: Mapping[str, Any]) -> int:
        selected = self._quadron_team_size(snapshot)
        minimum_active = (selected * 3 + 4) // 5
        configured = self.ports.get("quadron_parallel_target") or 0
        return min(selected, max(configured, minimum_active))

    def _quadron_capacity_instruction(self, snapshot: Mapping[str, Any]) -> str:
        selected = self._quadron_team_size(snapshot)
        if selected < 1:
            return ""
        minimum_active = (selected * 3 + 4) // 5
        return (f"Keep at least 60% of the selected Quadron team actively working on substantive research "
                f"({minimum_active} of {selected}) while feasible. Prepare distinct, unblocked follow-up work "
                "as current work finishes. Count confirmed in-progress turns and track queued, completed, and "
                "unobserved work separately. If the target cannot be met, identify the missing input, capability, "
                "quota or decision and propose independent work that can start now. Preserve evidence quality.")

    def _unroutable_agents(self, snapshot: Mapping[str, Any]) -> set[str]:
        session_agents = ((snapshot.get("sessions") or {}).get("agents") or {})
        out = self._outside_launch_team(snapshot)
        out.update(self.ports.get("codex_approval_waits", list)())
        relays = self._luna_relay_agents()
        out.update(relays)
        now = self._now()
        held_chat = self.carrier_queue is not None and any(
            hold["transport"] == "chatgpt_quadron" for hold in self.carrier_queue.provider_holds()
        )
        luna_blocked = (self.carrier_queue.luna_endpoint_interlocks(self.project)
                        if self.carrier_queue is not None and relays else set())
        for aid, a in session_agents.items():
            if not isinstance(a, Mapping):
                continue
            route = self._route_for(str(aid), a)
            if route == "unavailable" or (route == "carrier_queue" and agent_registry.provider_of(a) == "chatgpt"
                                          and (held_chat or a.get("endpoint_ref") in luna_blocked)):
                out.add(str(aid))
                continue
            pool = str(a.get("pool") or a.get("provider_pool") or "default")
            room = scheduling.pool_headroom(dict(snapshot), pool, now)
            if room is not None and room < 1:
                out.add(str(aid))
        return out

    def _luna_relay_agents(self) -> set[str]:
        relays = set(self.ports.get("quadron_luna_relay_agents") or ())
        if primary := self.ports.get("quadron_luna_relay_agent"):
            relays.add(primary)
        return relays

    def _rank(self, snapshot: Mapping[str, Any], purpose: str, *, retry: Mapping[str, Any] | None = None,
              **kw: Any) -> list[dict[str, Any]]:
        """Rank the selected team's reachable agents with quota headroom."""
        now = kw.get("now") or self._now()
        prior_transport = (retry or {}).get("transport_agents") or {}
        cooling = {aid for aid, at in prior_transport.items()
                   if (closed_at := _parse(at)) is not None
                   and (now - closed_at).total_seconds() < self.poll_interval_seconds}
        kw["exclude"] = (set(kw.get("exclude") or ()) | self._unroutable_agents(snapshot) | self._open_breaker_agents(snapshot)
                         | set((retry or {}).get("quality_agents") or ()) | cooling)
        ranked = adaptive.rank_agents(snapshot, purpose, **kw)
        role = "planning" if purpose == "strategy" else None
        if purpose in {"supervision", "audit", "help"} or (purpose == "researcher" and kw.get("family") == "recovery"):
            role = "coordination"
        preferred = self._org_role_policy(snapshot)["preferences"].get(role) if role else None
        return sorted(ranked, key=lambda row: (row["id"] in prior_transport,
                                              bool(preferred) and bool((row.get("selection") or {}).get("unresponsive")),
                                              bool(preferred) and org_roles.agent_class(row) != preferred))

    def _org_role_policy(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        return org_roles.effective_policy(snapshot, pilot=bool(self.ports.get("quadron_parallel_target")))

    def _pool_key_for(self, agent_id: str, agent: Mapping[str, Any]) -> str:
        route = self._route_for(agent_id, agent)
        if route == "unavailable":
            self._blocked[f"route:{agent_id}"] = f"no configured transport route for {agent_id} ({agent_registry.provider_of(agent)})"
            raise PermissionError("route_unavailable")
        self._blocked.pop(f"route:{agent_id}", None)
        return f"{route}:{agent.get('pool') or agent.get('provider_pool') or 'default'}"

    def _local_candidates(self, snapshot: Mapping[str, Any],
                          candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        return [entry for entry in candidates
                if self._route_for(entry["id"], agents[entry["id"]]) in self._LOCAL_ROUTES]

    def _breaker_key_for_dispatch(self, snapshot: Mapping[str, Any], dispatch_id: str) -> str:
        rec = (((snapshot.get("dispatch") or {}).get("dispatches") or {}).get(dispatch_id) or {})
        if not isinstance(rec, Mapping):
            return ""
        cb_key = str((rec.get("parameters") or {}).get("circuit_breaker_key") or "")
        if cb_key:
            return cb_key
        aid = str(rec.get("agent_id") or "")
        agent = (((snapshot.get("sessions") or {}).get("agents") or {}).get(aid) or {})
        return self._pool_key_for(aid, agent) if aid and isinstance(agent, Mapping) else ""

    def _session_metrics(self) -> dict[str, int]:
        attempts = hits = stored = 0
        seen: set[int] = set()
        for port in self.local_ports.values():
            if id(port) in seen:
                continue
            seen.add(id(port))
            fn = getattr(port, "session_metrics", None)
            if callable(fn):
                row = fn()
                if isinstance(row, Mapping):
                    attempts += int(row.get("resume_attempts") or 0)
                    hits += int(row.get("resume_hits") or 0)
                    stored += int(row.get("stored_sessions") or 0)
        return {"resume_attempts": attempts, "resume_hits": hits, "stored_sessions": stored}

    def _open_breaker_agents(self, snapshot: Mapping[str, Any]) -> set[str]:
        """Agents whose provider pool breaker is currently open (still in cooldown)."""
        open_keys = self._circuit_breaker.open_keys(self._now())
        if not open_keys:
            return set()
        agents = ((snapshot.get("sessions") or {}).get("agents") or {})
        return {str(aid) for aid, a in agents.items() if isinstance(a, Mapping)
                and f"{self._route_for(str(aid), a)}:{a.get('pool') or a.get('provider_pool') or 'default'}" in open_keys}

    def _step_reflexes(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Autonomic reflexes requiring zero model turns: release expired holds and ready cooled breakers."""
        now = self._now()
        agents = ((snapshot.get("sessions") or {}).get("agents") or {})
        for aid, agent in sorted(agents.items()):
            if not isinstance(agent, Mapping):
                continue
            hold = agent.get("hold")
            if isinstance(hold, Mapping) and hold.get("until") and not sessions.on_hold(agent, now):
                try:
                    self._submit(self.owner_principal, f"reflex-unhold-{aid}-{_short_hash(hold['until'])}",
                                 "sessions.release_hold", {"agent_id": str(aid), "reflex": True})
                    actions.append(f"reflex_hold_released:{aid}")
                except (ValueError, KeyError, PermissionError) as exc:
                    self._error(f"reflex unhold {aid}", exc)
        for key in self._circuit_breaker.advance_half_open(now):
            self._blocked.pop(f"circuit:{key}", None)
            actions.append(f"reflex_breaker_half_open:{key}")

    def _compose(self, snapshot: dict[str, Any], *, route: str, instruction: str, briefing_args: dict[str, Any] | None,
                 material: str = "", context_continuation: bool = False) -> tuple[str, dict[str, Any]]:
        """Instruction first; the briefing and material get what the route leaves. Nothing required is cut.

        When required content (the briefing core, or caller material such as findings) does not
        fit one message, ``staged_material`` carries it for staged delivery (parts, then the
        request); the instruction itself is the engine's own text and must fit.
        """
        budget = adaptive.context_budget(snapshot, route)
        route_limit = adaptive.route_message_limit(route)
        # Apply the chat wire payload cap only to routes that have a provider limit.
        # Local CLI and in-process routes use their full adaptive budget (prior 12,000 chars).
        if route_limit is not None:
            hard_payload_cap = protocol.MAX_ITEM_CHARS - 200
            limit = min(int(budget["value"]), int(route_limit), hard_payload_cap)
            budget = {**budget, "value": limit, "basis": f"{budget.get('basis', 'adaptive route budget')}; clamped below wire payload cap"}
        else:
            limit = int(budget["value"])
            budget = {**budget, "value": limit}
        if len(instruction) > limit:
            raise InstructionBudgetExceeded(instruction, route, limit)
        meta: dict[str, Any] = {"budget": budget, "briefing_chars": 0, "staged_material": None,
                                "compiled_briefing": None, "delta_info": None}
        if briefing_args and not context_continuation and not briefing_args.get("blind_peer_isolation") and "drive_library" in self.ports:
            task = ((snapshot.get("research") or {}).get("tasks") or {}).get(briefing_args.get("task_id")) or {}
            agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(briefing_args.get("agent_id")) or {}
            query = " ".join(str(task.get(key) or "") for key in ("title", "objective", "approach"))
            spare = limit - len(instruction) - len(material) - 1000
            if query.strip() and spare > 240 and "drive_read" in (agent.get("capabilities") or []):
                hits = self.ports["drive_library"].search(query, exclude_project=self.project, limit=3)
                prior_work = briefing.render_library_hits(hits)
                if prior_work and len(prior_work) + 2 <= spare:
                    material = "\n\n".join(x for x in (material, prior_work) if x)
        remaining = limit - len(instruction) - len(material) - 4
        blocks = [material] if material else []
        effective_briefing_args = dict(briefing_args) if briefing_args is not None else None
        if effective_briefing_args is not None and not effective_briefing_args.get("changed_rules"):
            agent_for_delta = str(effective_briefing_args.get("agent_id") or "")
            if agent_for_delta:
                delta_info = harmony.build_context_deltas(
                    snapshot,
                    agent_id=agent_for_delta,
                    task_id=str(effective_briefing_args.get("task_id") or "") or None,
                    blind_peer_isolation=bool(effective_briefing_args.get("blind_peer_isolation")),
                    project=self.project,
                    max_other=0 if context_continuation else 8,
                )
                if context_continuation:
                    # The continuation already carries the requested page. Keep all critical
                    # notices, without repeating unrelated changes from prior briefings.
                    rules = [d["text"] for d in delta_info["critical"]]
                    delta_info = {**delta_info, "rules": rules, "chars": sum(map(len, rules))}
                meta["delta_info"] = delta_info
                if delta_info["rules"]:
                    effective_briefing_args["changed_rules"] = delta_info["rules"]
                    effective_briefing_args["objective_in_changed_rules"] = any(
                        d["kind"] == "objective" and d["text"] in delta_info["rules"] for d in delta_info["critical"]
                    )
        if effective_briefing_args is None:
            if remaining >= 0:
                return "\n\n".join(blocks + [instruction]), meta
        elif remaining >= 100:
            compiled = briefing.compile_briefing(snapshot, project=self.project, max_chars=remaining, **effective_briefing_args)
            meta["compiled_briefing"] = compiled
            if not compiled.get("over_budget"):
                meta["briefing_chars"] = len(compiled["text"])
                return "\n\n".join([compiled["text"]] + blocks + [instruction]), meta
        # Required content exceeds one message: deliver it in parts before the request.
        if effective_briefing_args is not None:
            compiled = briefing.compile_briefing(snapshot, project=self.project, max_chars=max(100, limit - 800), **effective_briefing_args)
            meta["compiled_briefing"] = compiled
            blocks.insert(0, compiled["text"])
            meta["briefing_chars"] = len(compiled["text"])
        meta["staged_material"] = "\n\n".join(blocks)
        return instruction, meta

    def _bind_briefing_archive(self, context: dict[str, Any], compiled: Any, *, archive_id: str,
                               agent_id: str, generation: int) -> None:
        if not isinstance(compiled, Mapping) or not compiled.get("context_catalog"):
            return
        from . import context_archive
        store = self.ports.get("artifact_store")
        if store is None:
            raise PermissionError("cannot dispatch omitted context without a durable context archive")
        context["context_archive"] = context_archive.archive_context_catalog(
            store, compiled, project=self.project, dispatch_id=archive_id, agent_id=agent_id,
            generation=generation, blind_isolated=bool(compiled.get("blind_isolated")),
        )

    @staticmethod
    def _semantic_ack_contract(snapshot: Mapping[str, Any], dispatch_kind: str,
                               context_meta: Mapping[str, Any]) -> str:
        """Comprehension ACK, asked only where the risk tier requires it.

        Identifiers (objective revision, task, strategy) are bound by the dispatch record and
        the wire correlation, so ordinary replies carry no metadata at all.
        """
        if dispatch_kind not in {"task", "review", "strategy", "experiment"}:
            return ""
        # Plain lines (SCOPE/VERIFY/RISK); the parser builds semantic_ack from exactly what is written.
        if dispatch_kind == "review" and harmony.classify_risk_tier(dispatch_kind, context_meta) == "tier2_high":
            return "\n\nIf you ACCEPT: " + plain.ACK_LINES
        if dispatch_kind != "strategy" and harmony.classify_risk_tier(dispatch_kind, context_meta) == "tier2_high":
            return "\n\n" + plain.ACK_LINES
        # Ordinary tasks: the task contract already says an experiment needs these lines.
        return ""

    def _peer_binding(self, snapshot: Mapping[str, Any], sender: str, recipient: str) -> Mapping[str, Any] | None:
        resolve = self.ports.get("codex_peer_binding")
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        if not callable(resolve) or not all(
            agent_registry.provider_of(agents.get(aid) or {}) == "codex"
            and (agents.get(aid) or {}).get("transport") == "local" for aid in (sender, recipient)
        ):
            return None
        binding = resolve(snapshot, sender, recipient)
        if not binding:
            raise PermissionError(f"no verified Codex peer binding for {sender} -> {recipient}")
        return binding

    def _dispatch_to_agent(
        self,
        snapshot: dict[str, Any],
        *,
        agent_id: str,
        role: str,
        subject: str,
        instruction: str,
        dispatch_kind: str,
        context_meta: dict[str, Any],
        briefing_args: dict[str, Any] | None = None,
        family: str = "general",
        priority: int = 70,
        deadline_override_s: float | None = None,
        parameters: dict[str, Any] | None = None,
        material: str = "",
        pinned_manifest: Mapping[str, Any] | None = None,
        stage_send: tuple[str, int | None] | None = None,
    ) -> dict[str, Any]:
        """Ledger -> signal -> effect fence -> transport. Every step before the send is durable.

        ``material`` is required content (e.g. findings to synthesize). If it, with the
        briefing core, does not fit the route's message, it is staged: delivered in ordered
        parts the agent digests, then the request follows. Nothing is cut or silently dropped.
        """
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        agent = agents.get(agent_id)
        if not isinstance(agent, dict):
            raise KeyError(f"unknown agent {agent_id}")
        gen = int(agent.get("generation", 1))
        endpoint_ref = str(agent.get("endpoint_ref", f"endpoint:{agent_id}"))
        obj_rev = int((snapshot.get("control") or {}).get("objective_revision", 0))
        epoch = int((snapshot.get("control") or {}).get("epoch", 0))
        memory_work = context_meta.get("memory_work")
        if self.canary_until is not None and (
                self._now() >= self.canary_until
                or int((snapshot.get("dispatch") or {}).get("canary_turns") or 0) >= self.canary_turn_limit):
            self._blocked["canary"] = "canary dispatch budget exhausted"
            raise QuotaHeld(self._blocked["canary"])
        peer_sender = ""
        if dispatch_kind == "message":
            signals = snapshot.get("signals") or {}
            delivery = (signals.get("deliveries") or {}).get(context_meta.get("source_delivery_id")) or {}
            source = (signals.get("messages") or {}).get(delivery.get("message_id")) or {}
            if source.get("origin") == "agent_message" and delivery.get("recipient") == agent_id:
                peer_sender = str(source.get("sender") or "")
        elif dispatch_kind == "help":
            request = ((snapshot.get("research") or {}).get("help_requests") or {}).get(context_meta.get("help_id")) or {}
            peer_sender = str(request.get("requester_id") or "")
        binding = self._peer_binding(snapshot, peer_sender, agent_id) if peer_sender else None
        if binding:
            if self.carrier_queue is None:
                raise PermissionError("Codex peer carrier unavailable")
            context_meta = {**context_meta, "native_codex_peer": dict(binding)}
            priority = max(90, priority)
            instruction = f"Codex peer message from {peer_sender} to {agent_id}.\n{instruction}"
        route = "carrier_queue" if binding else self._route_for(agent_id, agent)
        if route == "unavailable":
            self._blocked[f"route:{agent_id}"] = f"no configured transport route for {agent_id} ({agent_registry.provider_of(agent)})"
            raise PermissionError("route_unavailable")
        self._blocked.pop(f"route:{agent_id}", None)
        if (route == "carrier_queue" and self.ports.get("quadron_parallel_target")
                and dispatch_kind in {"workspace", "incident_recovery", "incident_recovery_review"}):
            raise PermissionError("short coordination belongs on a local model route")
        task = ((snapshot.get("research") or {}).get("tasks") or {}).get(context_meta.get("task_id")) or {}
        agent_class = org_roles.agent_class(agent)
        if (agent_class in {"quadron", "luna", "sol"}
                and dispatch_kind in {"task", "strategy", "workspace", "experiment_exec"}
                and prompts.HOST_EXECUTION_SCOPE not in instruction):
            instruction += "\n\n" + prompts.HOST_EXECUTION_SCOPE
        if (agent_class in {"luna", "sol"} and dispatch_kind in {"strategy", "review", "task", "workspace", "synthesis"}):
            policy = self._quadron_capacity_instruction(snapshot)
            if policy and policy not in instruction:
                instruction += "\n\n" + policy
        if dispatch_kind == "task" and task:
            work_estimate = self._task_work_estimate(task, deadline_override_s)
            parameters = {**(parameters or {}), "work_estimate": work_estimate}
            if "Work scope:" not in instruction:
                show_estimate = agent_class != "quadron"
                instruction += "\n\n" + self._task_work_instruction(snapshot, task, work_estimate, show_estimate=show_estimate)
        if dispatch_kind == "task" and task.get("prerequisite") and plain.PREREQUISITE_TASK not in instruction:
            instruction += f"\nCondition to verify: {task['prerequisite']}\n" + plain.PREREQUISITE_TASK
        if (dispatch_kind == "task" and route == "carrier_queue" and agent_registry.provider_of(agent) == "chatgpt"
                and not task.get("prerequisite") and not task.get("rework") and not self.ports.get("source_improvement")):
            if plain.DEEP_RESEARCH not in instruction:
                instruction += "\n\n" + plain.DEEP_RESEARCH
            context_meta = {**context_meta, "deep_research": True}
        pool_key = f"{'codex_peer' if binding else route}:{agent.get('pool') or agent.get('provider_pool') or 'default'}"
        cb_ok, cb_state = self._circuit_breaker.can_attempt(pool_key, self._now())
        if not cb_ok:
            self._blocked[f"circuit:{pool_key}"] = f"provider circuit breaker is {cb_state}; waiting for cooldown"
            raise QuotaHeld(f"circuit breaker {cb_state} for {pool_key}")
        source_bridge = self.ports.get("source_improvement")
        if source_bridge is not None and dispatch_kind == "task" and "source_improvement_replay" not in context_meta:
            context_meta = {**context_meta, "source_improvement_replay": source_bridge.replay,
                            "source_improvement_epoch": epoch, "source_improvement_objective_revision": obj_rev,
                            "source_improvement_strategy": (snapshot.get("research") or {}).get("active_strategy_id"),
                            "source_improvement_criteria": (snapshot.get("research") or {}).get("criteria_revision")}
            instruction += source_bridge.instructions()
        ack = self._semantic_ack_contract(snapshot, dispatch_kind, context_meta)
        if ack and ack not in instruction:
            instruction += ack
        if dispatch_kind in {"task", "workspace"} and plain.PEER_MESSAGE_STYLE not in instruction:
            instruction += "\n" + plain.PEER_MESSAGE_STYLE
        if dispatch_kind in {"task", "review"} and briefing_args is not None:
            branch_task = (((snapshot.get("research") or {}).get("tasks") or {})
                           .get(str(context_meta.get("task_id") or briefing_args.get("task_id") or "")) or {})
            if branch_task.get("branch_id") or branch_task.get("blind_group"):
                briefing_args = {**briefing_args, "blind_peer_isolation": True}
        if (briefing_args or {}).get("blind_peer_isolation"):
            context_meta = {**context_meta, "blind_peer_isolation": True}
        if briefing_args is not None and dispatch_kind in {"task", "strategy", "review", "help", "audit", "synthesis"}:
            role_note = org_roles.briefing_note(self._org_role_policy(snapshot))
            if role_note and role_note not in instruction:
                instruction += "\n\n" + role_note
        if dispatch_kind == "strategy" and org_roles.can_propose(agent) and "ROLE DECISION:" not in instruction:
            instruction += ("\n\nInclude a general role proposal with `ROLE DECISION: planning=sol` if it belongs in the review. "
                            "Use coordination, planning or deep_research and luna, sol, quadron or none. "
                            "Include only the role and model class. An independent acceptance is required.")
        composed_instruction = (prompts.require_quadron_chat(instruction)
                                if agent_registry.provider_of(agent) == "chatgpt" else instruction)
        board = self.ports.get("maintenance_board")
        if board and dispatch_kind in {"task","workspace","review","incident_recovery","incident_recovery_review","owner_message"}:
            composed_instruction += ("\nIf you observed a QUAD system defect, optionally add a separate line before the end marker: "
                                     "QUAD-ISSUE: observation :: proposed fix :: test. Keep the research reply intact.")
            if dispatch_kind.startswith("incident_recovery"):
                composed_instruction += (f" Maintenance records: {board.root}. For a recorded issue use QUAD-FIX: "
                                         "issue-id :: change :: evidence or QUAD-CHECK: issue-id :: test :: observed evidence.")
                recent = board.recent(self.project)
                if recent:
                    composed_instruction += " Recent issue IDs: " + ", ".join(recent)
        drive_result = None
        if route == "carrier_queue" and agent_registry.provider_of(agent) == "chatgpt" and self.ports.get("quadron_drive_results"):
            drive_result = quadron_results.make_contract(self.project, agent_id, gen, context_meta.get("assignment_id"),
                                                        plain_text=bool(memory_work))
            composed_instruction += quadron_results.instruction(drive_result)
        context_continuation = bool(context_meta.get("context_fetch_root"))
        prompt_text, compose_meta = self._compose(snapshot, route=route, instruction=composed_instruction,
                                                  briefing_args=briefing_args, material=material,
                                                  context_continuation=context_continuation)
        self._note_parameter(f"context_budget[{route}]", compose_meta["budget"])
        compiled = compose_meta.get("compiled_briefing")
        if dispatch_kind == "task" and compiled and not compiled.get("blind_isolated") and task.get("dependencies"):
            # Only results actually rendered for this recipient may be credited by USED.
            shown = set(compiled.get("included_ids") or [])
            rs = snapshot.get("research") or {}
            peer_ids = [r["result_id"] for dep in task["dependencies"] for r in research.completed_dependency_results(rs, dep)
                        if r["result_id"] in shown and r.get("author_id") != agent_id]
            if peer_ids:
                context_meta = {**context_meta, "offered_peer_results": peer_ids}
        if compose_meta.get("staged_material"):
            if binding:
                raise ValueError("Codex peer message exceeds the delivery limit; use a project artifact reference")
            stage_context = dict(context_meta)
            self._bind_briefing_archive(stage_context, compiled, archive_id=f"stage-archive-{uuid.uuid4().hex}",
                                       agent_id=agent_id, generation=gen)
            if dispatch_kind == "task" and compiled and any(
                row["kind"] == "result" for row in compiled["context_catalog"]
            ):
                hint = "\nIf an exact dependency reference is missing, use FIND: prerequisite."
                instruction += hint
                composed_instruction += hint
            return self._start_stage(snapshot, agent_id=agent_id, route=route, limit=int(compose_meta["budget"]["value"]),
                                     material=compose_meta["staged_material"], instruction_size=len(composed_instruction), final={
                                         "dispatch_kind": dispatch_kind, "role": role, "subject": subject,
                                         "instruction": instruction, "context_meta": stage_context, "family": family,
                                         "priority": priority, "deadline_override_s": deadline_override_s,
                                         "parameters": dict(parameters or {}),
                                         "context_manifest": harmony.build_context_manifest(
                                             snapshot, agent_id=agent_id, dispatch_kind=dispatch_kind,
                                             compiled_briefing=compiled, context_meta=stage_context)})
        if not binding and not memory_work and dispatch_kind in {"task", "message", "owner_message", "workspace"}:
            task = ((snapshot.get("research") or {}).get("tasks") or {}).get(context_meta.get("task_id")) or {}
            root_archive = context_meta.get("context_fetch_root") or context_meta.get("context_archive") or {}
            blind = ((briefing_args or {}).get("blind_peer_isolation") or task.get("branch_id")
                     or task.get("blind_group") or root_archive.get("blind_isolated"))
            if not blind:
                spare = min(1400, int(compose_meta["budget"]["value"]) - len(prompt_text) - 2)
                if spare >= 180:
                    inbox = router.select_piggyback(
                        snapshot, agent_id, max_items=3, max_chars=spare, include_pending=False,
                        exclude_delivery=context_meta.get("source_delivery_id"),
                    )
                    if inbox["text"]:
                        prompt_text += "\n\n" + inbox["text"]
        if deadline_override_s is not None:
            deadline = {"value": float(deadline_override_s), "source": "lease", "n": None, "basis": "work lease of the assignment"}
        else:
            deadline = adaptive.dispatch_deadline(snapshot, kind=dispatch_kind, route=route, family=family)
        self._note_parameter(f"deadline[{dispatch_kind},{route}]", deadline)

        parent = getattr(self._fence_local, "parent", None)
        if stage_send is not None:
            stage_id, part_number = stage_send
            msg_id = f"eng-{dispatch_kind}-{_short_hash(stage_id, part_number or 'final')}"
            existing = ((self._snapshot().get("dispatch") or {}).get("dispatches") or {}).get(f"{msg_id}:{agent_id}")
            if isinstance(existing, Mapping):
                return {**dict(existing), "delivery_mode": "replayed"}
        elif parent:
            # A follow-up opened while applying a reply (review, page, recovery, ...) gets an id
            # derived from that reply: replaying the reply after a crash finds the dispatch it
            # already opened instead of sending the agent a duplicate turn.
            self._fence_local.seq = getattr(self._fence_local, "seq", 0) + 1
            # The recipient is not part of the id: on replay, ranking may pick another agent
            # (the first one is now busy with the very dispatch we are about to duplicate).
            digest = hashlib.sha256(f"{parent}|{dispatch_kind}|{self._fence_local.seq}".encode("utf-8")).hexdigest()
            msg_id = f"eng-{dispatch_kind}-{digest[:10]}"
            existing = next((rec for did, rec in (((self._snapshot().get("dispatch") or {}).get("dispatches") or {}).items())
                             if did.startswith(f"{msg_id}:") and isinstance(rec, Mapping)), None)
            if isinstance(existing, Mapping):
                return {**dict(existing), "delivery_mode": "replayed"}
        else:
            msg_id = f"eng-{dispatch_kind}-{uuid.uuid4().hex[:10]}"
        delivery_id = f"{msg_id}:{agent_id}"
        marker = f"QUAD-END-{msg_id}"
        effect_id = f"fx-{msg_id}"
        trace_id = str(context_meta.get("trace_id") or f"tr-{_short_hash(self.project, obj_rev, context_meta.get('task_id') or dispatch_kind, msg_id)}")
        limit = adaptive.route_message_limit(route)
        # Build and validate the wire envelope BEFORE consuming any quota or effect permit.
        envelope = protocol.build_envelope(
            project=self.project, objective_revision=obj_rev, sender=peer_sender if binding else self.owner_principal["id"],
            recipient=agent_id, endpoint_generation=gen, delivery_id=delivery_id, attempt_id=effect_id,
            payload_text=prompt_text, marker=marker, max_payload_chars=limit, trace_id=trace_id, lean=True,
        )
        wire_text = prompt_text if memory_work else envelope["wire_text"]
        context_meta = dict(context_meta)
        if drive_result is not None:
            parameters = {**(parameters or {}), "quadron_drive_result": drive_result}
        if not context_continuation:
            self._bind_briefing_archive(context_meta, compiled, archive_id=delivery_id, agent_id=agent_id, generation=gen)

        # 1. Durable dispatch record (what, to whom, why, with which parameters + Common Ground manifest).
        context_manifest = dict(pinned_manifest) if pinned_manifest is not None else harmony.build_context_manifest(
            snapshot,
            agent_id=agent_id,
            dispatch_kind=dispatch_kind,
            compiled_briefing=compiled,
            context_meta=context_meta,
        )
        # Fail closed if the context has already drifted before the physical handoff.
        freshness = harmony.check_context_freshness(
            self._snapshot(), context_manifest, dispatch_kind=dispatch_kind,
            context_meta=context_meta, require_manifest=True,
        )
        if not freshness["fresh"]:
            raise PermissionError("stale_context_before_dispatch: " + "; ".join(freshness["reasons"]))

        # Claim a half-open probe slot only once the dispatch passes staging, replay, and freshness.
        cb_ok, cb_state = self._circuit_breaker.allow(pool_key, self._now())
        if not cb_ok:
            self._blocked[f"circuit:{pool_key}"] = f"provider circuit breaker is {cb_state}; waiting for cooldown"
            raise QuotaHeld(f"circuit breaker {cb_state} for {pool_key}")
        half_open_probe = cb_state == "half_open"

        # Carrier quota, dispatch, effect and outbox are committed as one SQLite transaction.
        # Other routes retain the shared scheduler reservation path.
        pool = str(agent.get("pool") or agent.get("provider_pool") or "default")
        try:
            if route == "carrier_queue" and "scheduling" in self.runtime.domains:
                quota = {"pool": pool, "metered": False, "effect_id": f"q-fx-{msg_id}",
                         "reason": "profile quota checked in Carrier outbox transaction"}
            elif route == "carrier_queue":
                quota = {"pool": pool, "metered": False, "reason": "scheduling domain unavailable"}
            else:
                quota = self._reserve_quota(snapshot, agent_id, agent, effect_id)
        except Exception:
            if half_open_probe:
                self._circuit_breaker.release_probe(pool_key)
            raise
        if quota.get("effect_id"):
            self._quota[delivery_id] = quota

        delta_info = compose_meta.get("delta_info")
        fresh_context = (self.fresh_independent_context and route == "local_port"
                         and getattr(self._local_port_for(agent_id, agent), "_supports_fresh_context", False)
                         and dispatch_kind in {"review", "strategy", "synthesis"}
                         and not (parameters or {}).get("staged") and not context_meta.get("repair_of"))
        dispatch_body = {
                "dispatch_id": delivery_id,
                "dispatch_kind": dispatch_kind,
                "agent_id": agent_id,
                "generation": gen,
                "endpoint_ref": endpoint_ref,
                "role": role,
                "route": route,
                **({"transport_identity": "codex_peer"} if binding else {}),
                "family": family,
                "marker": marker,
                "effect_id": effect_id,
                "trace_id": trace_id,
                "context_manifest": context_manifest,
                **({"canary": {"until": _iso(self.canary_until), "turn_limit": self.canary_turn_limit}}
                   if self.canary_until is not None else {}),
                "prompt_chars": len(prompt_text),
                "context": dict(context_meta),
                "deadline_s": float(deadline["value"]),
                "parameters": {
                    **(parameters or {}),
                    "circuit_breaker_key": pool_key,
                    "deadline": {k: deadline.get(k) for k in ("value", "source", "n", "basis")},
                    "context_budget": {k: compose_meta["budget"].get(k) for k in ("value", "source", "basis")},
                    "briefing_chars": compose_meta["briefing_chars"],
                    **({"session_context": "fresh_independent"} if fresh_context else {}),
                    "quota": {k: v for k, v in quota.items() if k != "claim"},
                    **({"delta_chars": int(delta_info["chars"]),
                        "delta_count": len(delta_info["rules"]),
                        "critical_delta_count": len(delta_info["critical"]),
                        "delta_critical_keys": [str(c["key"]) for c in delta_info["critical"]]}
                       if isinstance(delta_info, Mapping) and delta_info.get("baseline_source") != "none" else {}),
                },
            }
        def check_slot(db: Any) -> None:
            current = self._working_snapshot_tx(db)
            if memory_work:
                self._shared_memory().check_turn(db, current, agent_id, epoch, context_meta)
            if stage_send is not None:
                staged = dispatch_ledger.open_stages(current).get(stage_send[0])
                if staged is None or not self._stage_source_is_current(current, staged):
                    raise PermissionError("source delivery changed while staging")

        if route != "carrier_queue":
            try:
                self._submit_many(self.owner_principal, [(f"dopen-{msg_id}", "dispatch.open", dispatch_body)],
                                  precondition=check_slot if memory_work else None)
            except Exception:
                if half_open_probe:
                    self._circuit_breaker.release_probe(pool_key)
                if quota.get("effect_id"):
                    self._quota.pop(delivery_id, None)
                    self._quota_report(quota, "not_received", evidence=self._quota_evidence("not_received", f"dispatch:{delivery_id}", "dispatch.open failed"))
                raise
        # Recheck immediately before effect reservation/claim: the durable record itself is
        # not authority to send after its inputs or control epoch have changed.
        freshness = harmony.check_context_freshness(
            self._snapshot(), context_manifest, dispatch_kind=dispatch_kind,
            context_meta=context_meta, require_manifest=True,
        )
        if not freshness["fresh"]:
            if half_open_probe:
                self._circuit_breaker.release_probe(pool_key)
            self._close(delivery_id, "not_handed_off", error="stale_context_before_effect: " + "; ".join(freshness["reasons"]))
            if quota.get("effect_id"):
                self._quota.pop(delivery_id, None)
                self._quota_report(quota, "not_received", evidence=self._quota_evidence("not_received", f"dispatch:{delivery_id}", "context became stale before effect claim"))
            raise PermissionError("stale_context_before_effect: " + "; ".join(freshness["reasons"]))

        # 2. Signal intent + effect fence. On the real Carrier route, commit these and
        # the durable outbox row together so a crash cannot strand a claimed effect.
        carrier_job: dict[str, Any] | None = None
        try:
            if route == "carrier_queue" and self.carrier_queue is not None:
                if not callable(getattr(self.runtime, "submit_batch", None)) or not callable(getattr(self.carrier_queue, "enqueue_send_tx", None)):
                    raise RuntimeError("Carrier route requires transactional runtime/outbox support")
                command_at = _iso(self._now())
                lease_until = _iso(self._now() + timedelta(seconds=float(deadline["value"])))
                def _cmd(cid: str, kind: str, body: dict[str, Any]) -> dict[str, Any]:
                    return {"v": 1, "id": cid, "project": self.project, "actor": self.owner_principal["id"],
                            "generation": int(self.owner_principal["generation"]), "kind": kind,
                            "at": command_at, "body": body}
                sig_content = self._signal_content_for_dispatch(delivery_id, dispatch_kind, prompt_text)
                batches = [
                    _cmd(f"dopen-{msg_id}", "dispatch.open", dispatch_body),
                    _cmd(f"pub-{msg_id}", "signals.publish", {
                        "message_id": msg_id, "recipients": [agent_id], "subject": subject[:240],
                        "content": sig_content, "priority": priority,
                        "objective_revision": obj_rev,
                    }),
                    _cmd(f"res-{effect_id}", "runtime.effect.reserve", {
                        "effect_id": effect_id, "epoch": epoch, "claimant": self.owner_principal["id"],
                        "generation": int(self.owner_principal["generation"]), "lease_until": lease_until,
                    }),
                    _cmd(f"claim-{effect_id}", "runtime.effect.claim", {"effect_id": effect_id, "epoch": epoch}),
                ]
                if quota.get("effect_id"):
                    batches.insert(0, _cmd(f"qres-{quota['effect_id']}", "scheduling.reserve", {
                        "effect_id": quota["effect_id"], "pool": quota["pool"], "units": 1,
                        "agent_id": agent_id, "capacity_managed_by_caller": True,
                    }))
                queue_result: dict[str, Any] = {}
                def _outbox_hook(db: Any, batch_results: list[list[dict[str, Any]]]) -> None:
                    for command_events in batch_results:
                        for event in command_events:
                            body = event.get("body") or {}
                            if event.get("kind") == "scheduling.reservation_deferred":
                                reason = str(body.get("reason") or "reservation deferred")
                                if reason not in {"pool_telemetry_absent", "pool_telemetry_stale"}:
                                    self._blocked[f"quota:{pool}"] = reason
                                    raise QuotaHeld(f"pool {pool}: {reason}")
                                quota["metered"] = False
                                quota["reason"] = reason
                            elif event.get("kind") == "scheduling.reserved":
                                quota["metered"] = True
                                quota["claim"] = {"effect_id": quota["effect_id"], "epoch": body["epoch"],
                                                  "claimant_generation": body["claimant_generation"],
                                                  "agent_id": body["agent_id"], "agent_generation": body["agent_generation"]}
                    queue_result.update(self.carrier_queue.enqueue_send_tx(
                        db, project=self.project, effect_id=effect_id, delivery_id=delivery_id,
                        recipient=agent_id, generation=gen, endpoint_ref=endpoint_ref, marker=marker,
                        message_text=wire_text, priority=priority, trace_id=trace_id,
                        **({"transport": "codex_peer"} if binding else {}),
                        eta_seconds=((parameters or {}).get("work_estimate") or {}).get("expected_seconds"),
                        drive_reply_only=drive_result is not None,
                    ))
                try:
                    self.runtime.submit_batch(batches, principal=dict(self.owner_principal), transaction_hook=_outbox_hook,
                                              precondition=check_slot if memory_work or stage_send is not None else None)
                except (ValueError, PermissionError):
                    existing = (self._snapshot().get("dispatch") or {}).get("dispatches", {}).get(delivery_id)
                    if stage_send is not None and existing is not None:
                        return {**existing, "delivery_mode": "replayed"}
                    raise
                carrier_job = queue_result
            else:
                self._publish_and_reserve(msg_id, agent_id, subject, prompt_text, priority, obj_rev, effect_id, epoch, deadline,
                                          delivery_id=delivery_id, dispatch_kind=dispatch_kind)
                self.runtime.claim_effect(self.project, effect_id, epoch=epoch, principal=self.owner_principal)
        except Exception as exc:
            # Nothing left the building: close dispatch cleanly and release quota/probe.
            if half_open_probe:
                self._circuit_breaker.release_probe(pool_key)
            rec = ((self._snapshot().get("dispatch") or {}).get("dispatches") or {}).get(delivery_id)
            if isinstance(rec, Mapping) and rec.get("status") == dispatch_ledger.OPEN:
                self._close(delivery_id, "not_handed_off", error=f"{type(exc).__name__}: {exc}")
            elif quota.get("effect_id"):
                self._quota.pop(delivery_id, None)
            raise
        if carrier_job is not None:
            # The queue is already committed. A failed wake must not invalidate the delivery.
            self._run_isolated("carrier_wake", lambda: self.carrier_queue.notify_send_committed(
                "codex_peer" if binding else "chatgpt_quadron"))
        if not quota.get("claim"):
            self._quota.pop(delivery_id, None)
            quota.pop("effect_id", None)
        if quota.get("effect_id"):
            # The turn is spent once the message leaves: charge it until the next quota sample.
            self._quota_report(quota, "handoff_claimed", claim=quota["claim"])
            if route != "carrier_queue":
                self._quota_report(quota, "handed_off", evidence=self._quota_evidence("sent", f"prompt:{delivery_id}", prompt_text))
        record = {
            "msg_id": msg_id, "delivery_id": delivery_id, "effect_id": effect_id, "agent_id": agent_id,
            "generation": gen, "role": role, "endpoint_ref": endpoint_ref, "marker": marker, "trace_id": trace_id,
            "dispatch_kind": dispatch_kind, "context_meta": dict(context_meta), "wire_text": wire_text,
        }

        # 4. Route to the real transport.
        if route == "in_process_responder":
            try:
                reply_raw = self.agent_responders[agent_id](record)
            except Exception as exc:
                self._circuit_breaker.record_failure(pool_key, self._now(), f"responder:{type(exc).__name__}")
                self._observe(effect_id, "uncertain", {"source": "responder", "error": type(exc).__name__})
                self._close(delivery_id, "uncertain", error=f"responder raised {type(exc).__name__}: {exc}")
                return {**record, "delivery_mode": route, "error": str(exc)}
            self._circuit_breaker.record_success(pool_key)
            self._observe(effect_id, "handed_off", {"source": "responder", "agent": agent_id})
            self.ingest_agent_reply(delivery_id=delivery_id, agent_id=agent_id, generation=gen, raw_text=reply_raw, marker=marker)
            return {**record, "delivery_mode": route}

        if route == "local_port":
            port = self._local_port_for(agent_id, agent)
            if port is None:
                self._blocked[f"route:{agent_id}"] = f"local port missing for {agent_id}"
                raise PermissionError("route_unavailable")
            is_live_subprocess = hasattr(port, "executable")
            port_scope: dict[str, Any] = {"project": self.project} if getattr(port, "_supports_project_scope", False) else {}
            if getattr(port, "_supports_cli_options", False):
                if isinstance(agent.get("cli_options"), Mapping):
                    port_scope["cli_options"] = dict(agent["cli_options"])
                if context_meta.get("exec_cwd"):
                    port_scope["cwd"] = str(context_meta["exec_cwd"])
                if agent_id in self.ports.get("codex_auto_review_agents", ()) and agent_registry.provider_of(agent) == "codex":
                    port_scope["cli_options"] = {**port_scope.get("cli_options", {}), "approvals_reviewer": "auto_review"}
            if fresh_context:
                port_scope["reuse_session"] = False
                port_scope["cli_options"] = {**port_scope.get("cli_options", {}), "sandbox": "read-only"}
            if is_live_subprocess:
                # Run live CLI subprocesses off self._lock so STOP, Carrier replies, and timeouts never stall.
                def _run_local() -> None:
                    try:
                        res_async = port.send_to_existing(
                            agent_id=agent_id, generation=gen, endpoint_ref=endpoint_ref,
                            request_id=effect_id, payload=wire_text,
                            stop_check=lambda: self._job_cancel.is_set() or (
                                self.canary_until is not None and self._now() >= self.canary_until
                            ), **port_scope,
                        )
                    except Exception as exc:
                        res_async = {"outcome": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
                    with self._state_lock:
                        self._pending_local_replies.append({
                            "delivery_id": delivery_id, "effect_id": effect_id, "agent_id": agent_id,
                            "generation": gen, "endpoint_ref": endpoint_ref, "marker": marker,
                            "res": res_async, "at": self._now(),
                            "strict_wire": is_live_subprocess,
                            "provider": str(getattr(port, "provider_name", "")),
                        })
                    self.wake()

                t = threading.Thread(target=_run_local, name=f"quad-local-{delivery_id[:24]}", daemon=True)
                self._local_threads[delivery_id] = t
                t.start()
                return {**record, "delivery_mode": route, "port_outcome": "IN_FLIGHT"}

            try:
                res = port.send_to_existing(agent_id=agent_id, generation=gen, endpoint_ref=endpoint_ref,
                                            request_id=effect_id, payload=wire_text, **port_scope)
            except Exception as exc:
                self._circuit_breaker.record_failure(pool_key, self._now(), f"local_port_exc:{type(exc).__name__}")
                raise
            outcome = str(res.get("outcome", "ERROR"))
            if outcome == "REPLY_READY":
                self._observe(effect_id, "handed_off", {"source": "local_port", "sha256": res.get("reply_sha256")})
                ingest_res = self.ingest_agent_reply(
                    delivery_id=delivery_id, agent_id=agent_id, generation=gen,
                    raw_text=str(res.get("reply_text", "")), marker=marker,
                    clipped=bool(res.get("clipped", False)), strict_wire=is_live_subprocess,
                )
                if ingest_res.get("reason") == "wire_rejected":
                    self._circuit_breaker.record_failure(pool_key, self._now(), str(ingest_res.get("error") or "wire_rejected"))
                else:
                    self._circuit_breaker.record_success(pool_key)
            elif outcome in {"BUSY", "DISCONNECTED", "SESSION_LOCKED", "AUTH_REQUIRED", "RATE_LIMITED", "CONTEXT_EXHAUSTED"} or (
                    outcome == "STOPPED" and res.get("stop_phase") != "in_flight"):
                self._observe(effect_id, "not_handed_off", {"source": "local_port", "outcome": outcome})
                self._close(delivery_id, "not_handed_off", error=outcome)
                self._handle_local_port_failure(agent_id, gen, endpoint_ref, outcome, pool_key, port)
            else:
                self._observe(effect_id, "uncertain", {"source": "local_port", "outcome": outcome})
                self._circuit_breaker.record_failure(pool_key, self._now(), f"local_port:{outcome}")
            return {**record, "delivery_mode": route, "port_outcome": outcome}

        if route == "carrier_queue" and self.carrier_queue is not None:
            if not isinstance(carrier_job, Mapping) or not carrier_job.get("job_id"):
                raise RuntimeError("transactional Carrier outbox did not return a job id")
            return {**record, "delivery_mode": route, "carrier_job_id": carrier_job["job_id"]}

        return {**record, "delivery_mode": "unavailable"}

    # ------------------------------------------------------------------ staged delivery

    @staticmethod
    def _split_material(text: str, size: int) -> list[str]:
        """Keep the exact material and avoid short messages ahead of long lines."""
        if size < 1:
            raise ValueError("material part size must be positive")
        parts: list[str] = []
        start = 0
        while len(text) - start > size:
            end = start + size
            boundary = text.rfind("\n", start + 3 * size // 4, end)
            if boundary != -1:
                end = boundary + 1
            parts.append(text[start:end])
            start = end
        if start < len(text):
            parts.append(text[start:])
        return parts

    # Where an agent can actually open a file. A local path is only reachable by an agent
    # running on this machine (a Luna with workspace/local_exec, or a file-capable agent on a
    # local route); a browser-hosted agent with Drive access (a Quadron) reaches the project's
    # shared Drive folder, never this computer's disk.
    _LOCAL_FILE_CAPABILITIES = frozenset({"workspace", "local_exec", "local_files"})
    _LOCAL_ROUTES = frozenset({"local_port", "in_process_responder"})

    def _material_stores(self, agent: Mapping[str, Any], route: str) -> tuple[Any, Any]:
        caps = set(agent.get("capabilities") or [])
        local = (self.ports.get("artifact_store") if caps & self._LOCAL_FILE_CAPABILITIES
                 or ("files" in caps and route in self._LOCAL_ROUTES) else None)
        drive = self.ports.get("drive") if caps & {"drive", "drive_read"} else None
        return local, drive

    def _reviewer_for_material(self, snapshot: dict[str, Any], reviewers: list[dict[str, Any]],
                               instruction: str, material: str, context: Mapping[str, Any]) -> dict[str, Any]:
        """Keep reviewer independence and rank, preferring a complete one-turn handoff."""
        if len(reviewers) == 1:
            return reviewers[0]
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        instruction += self._semantic_ack_contract(snapshot, "review", context)
        for candidate in reviewers:
            agent = agents[candidate["id"]]
            route = self._route_for(candidate["id"], agent)
            wire = prompts.require_quadron_chat(instruction) if agent_registry.provider_of(agent) == "chatgpt" else instruction
            try:
                _, pending = self._compose(snapshot, route=route, instruction=wire, briefing_args=None, material=material)
            except ValueError:
                continue
            if not pending.get("staged_material") or any(port is not None for port in self._material_stores(agent, route)):
                return candidate
        return reviewers[0]

    def _material_file(self, agent: Mapping[str, Any], route: str, material: str) -> dict[str, Any] | None:
        """The material as one content-addressed file in a store this agent can reach; else None."""
        store, drive = self._material_stores(agent, route)
        if store is None and drive is None:
            return None
        raw = material.encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        if store is not None:
            try:
                ref = store.put(self.project, raw, expected_sha256=sha)
                path = store._object_path(str(ref["sha256"]))  # noqa: SLF001 - same package, read-only path
                return {"where": "local", "path": str(path), "sha256": sha, "chars": len(material)}
            except Exception as exc:  # fall back to another reachable store or staged messages
                self._error("material file (local)", exc)
        if drive is not None:
            rel = f"materials/{sha}.md"
            try:
                try:
                    drive.put(self.project, rel, raw)
                except FileExistsError:
                    pass  # Read and verify before reusing a content-addressed name.
                reader = getattr(drive, "read", None)
                if not callable(reader):
                    raise IOError("Drive material cannot be verified after publication")
                stored = reader(self.project, rel)
                if not isinstance(stored, (bytes, bytearray, memoryview)):
                    raise IOError("Drive material read did not return bytes")
                stored_raw = bytes(stored)
                if stored_raw != raw or hashlib.sha256(stored_raw).hexdigest() != sha:
                    raise IOError("content-addressed Drive material failed byte/hash verification")
            except Exception as exc:
                self._error("material file (drive)", exc)
                return None
            return {"where": "drive", "drive_path": f"projects/{self.project}/{rel}", "sha256": sha, "chars": len(material)}
        return None

    def _start_stage(self, snapshot: dict[str, Any], *, agent_id: str, route: str, limit: int, material: str,
                     final: dict[str, Any], instruction_size: int | None = None) -> dict[str, Any]:
        agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        context = dict(final.get("context_meta") or {})
        recovering = context.get("material_recovery_of")
        instruction = final["instruction"]
        if agent_registry.provider_of(agent) == "chatgpt":
            instruction = prompts.require_quadron_chat(instruction)
        if instruction_size is None:
            instruction_size = len(instruction)
        store = self.ports.get("artifact_store")
        grouped_review = str(context.get("source_delivery_id") or "").startswith("quad-result-")
        ref = self._material_file(agent, route, material) if not recovering and not grouped_review and store is not None else None
        if ref is not None:
            # One activation: the request points at the file (integrity by sha256) instead of parts.
            where = (f"from the local file `{ref['path']}`" if ref["where"] == "local" else
                     f"from the shared QUAD Drive folder, file `{ref['drive_path']}`")
            pointer = (f"## REQUIRED MATERIAL (file)\nRead the complete material for this request {where} "
                       f"(sha256 {ref['sha256']}, {ref['chars']} characters) before answering; verify the hash. "
                       f"If unavailable, reply only MATERIAL_UNAVAILABLE: {ref['sha256']} and the final marker.\n\n")
            fallback = None
            if len(pointer) + instruction_size <= limit:
                try:
                    data = json.dumps({"material": material, "final": final}, ensure_ascii=False).encode("utf-8")
                    fallback = store.put(self.project, data)
                except (OSError, ValueError) as exc:
                    self._error("material fallback archive", exc)
            if fallback is not None:
                return self._dispatch_to_agent(
                    snapshot, agent_id=agent_id, role=str(final.get("role") or "quadron"), subject=str(final["subject"]),
                    instruction=pointer + final["instruction"], dispatch_kind=str(final["dispatch_kind"]),
                    context_meta=dict(final.get("context_meta") or {}), family=str(final.get("family") or "general"),
                    priority=int(final.get("priority") or 70), deadline_override_s=final.get("deadline_override_s"),
                    parameters={**dict(final.get("parameters") or {}), "material_file": ref, "material_fallback": fallback},
                    pinned_manifest=final.get("context_manifest"))
        overhead = 900  # part header, contract and subject; measured from the template below
        parts = self._split_material(material, max(400, limit - overhead))
        n = len(parts)
        # A persistent session keeps the parts in its conversation: parts are acknowledged, not
        # summarized, and the request needs no digests. A fresh session needs digests in the request.
        persistent = bool(agent.get("persistent"))
        if route == "carrier_queue" and not persistent and final["dispatch_kind"] in {"strategy", "review", "synthesis"}:
            raise ValueError("this decision requires complete material in a verified file or persistent conversation")
        digest_chars = 0 if persistent else (limit - instruction_size - 400 - 40 * n) // max(1, n)
        # A non-persistent session keeps only its digests: their total room is what fits beside the
        # request. However small, the agent still reads every part; the compression it must apply
        # is recorded so decisions can prefer agents that receive material whole (file, persistent).
        if not persistent and digest_chars < 1:
            raise ValueError(f"the request alone fills the {route} message; no room for any digest of {n} parts")
        source_id = context.get("source_delivery_id")
        if source_id:
            # A queued peer delivery has one durable staging lifecycle. A retry of
            # the drain, including after a restart, must not repeat its material.
            stage_id = f"stage-source-{_short_hash(source_id)}"
            existing = ((self._snapshot().get("dispatch") or {}).get("stages") or {}).get(stage_id)
            if existing is not None:
                return {"staged": stage_id, "parts": n, "agent_id": agent_id}
            control = snapshot.get("control") or {}
            context.update(source_stage_epoch=control.get("epoch"),
                           source_stage_objective_revision=control.get("objective_revision"),
                           source_stage_endpoint=agent.get("endpoint_ref"))
            final = {**final, "context_meta": context}
        elif recovering:
            stage_id = f"stage-file-{_short_hash(recovering)}"
            if stage_id in ((self._snapshot().get("dispatch") or {}).get("stages") or {}):
                return {"staged": stage_id, "parts": n, "agent_id": agent_id}
        else:
            stage_id = f"stage-{uuid.uuid4().hex[:10]}"
        if not persistent:
            final = {**final, "parameters": {**dict(final.get("parameters") or {}),
                                             "digest_compression": round(len(material) / max(1, digest_chars * n), 2)}}
        self._submit(self.owner_principal, f"stage-open-{stage_id}", "dispatch.open_stage", {
            "stage_id": stage_id, "agent_id": agent_id, "generation": int(agent.get("generation", 1)),
            "parts": parts, "final": final, "digest_chars": digest_chars})
        self._send_stage_part(self._snapshot(), stage_id, 1)
        return {"staged": stage_id, "parts": n, "agent_id": agent_id}

    def _send_stage_part(self, snapshot: dict[str, Any], stage_id: str, part: int) -> None:
        stage = dispatch_ledger.open_stages(snapshot)[stage_id]
        if not self._stage_source_is_current(snapshot, stage):
            raise PermissionError("source delivery changed while staging")
        final = stage["final"]
        n = len(stage["parts"])
        instruction = (
            f"## STAGED MATERIAL {part}/{n} (stage {stage_id})\n"
            f"Required reference material for a request that follows after part {n}: {final['subject']}. "
            f"Do not start that work yet.\n\n---BEGIN PART {part}/{n}---\n{stage['parts'][part - 1]}\n---END PART {part}/{n}---\n\n"
            "## REPLY\n"
            + (f"{plain.contract('context')} At most {stage['digest_chars']} characters.\n"
               if stage.get("digest_chars") else f"{plain.contract('context_ack')}\n")
        )
        context = dict(stage.get("context") or {})
        # Only the final delivery may claim the source dispatch index. Material
        # acknowledgements are not a receipt or completion of the peer message.
        context.pop("source_delivery_id", None)
        self._dispatch_to_agent(
            snapshot, agent_id=stage["agent_id"], role=str(final.get("role") or "quadron"),
            subject=f"{final['subject']} (material {part}/{n})"[:240], instruction=instruction,
            dispatch_kind="context", family=str(final.get("family") or "general"),
            context_meta={**context, "stage_id": stage_id, "part": part, "parts": n,
                          "stage_kind": stage["kind"], "digest_required": bool(stage.get("digest_chars"))},
            priority=int(final.get("priority") or 70),
            pinned_manifest=final.get("context_manifest"), stage_send=(stage_id, part),
        )

    def _recover_required_material(self, snapshot: dict[str, Any], record: Mapping[str, Any], sha: str) -> str:
        params = record.get("parameters") or {}
        reference = params.get("material_file") or {}
        backup = params.get("material_fallback")
        store = self.ports.get("artifact_store")
        control = snapshot.get("control") or {}
        if control.get("mode") != "running" or sha != reference.get("sha256") or not backup or store is None:
            raise PermissionError("this dispatch has no current material fallback for that SHA-256")
        if not self._material_recovery_is_current(snapshot, record):
            raise StaleContext("the original dispatch is no longer authorized for material recovery")
        try:
            saved = json.loads(store.get(backup, project=self.project).decode("utf-8"))
            material, final = saved["material"], saved["final"]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise PermissionError("the archived material fallback cannot be verified") from exc
        if (not isinstance(material, str) or not isinstance(final, dict)
                or hashlib.sha256(material.encode("utf-8")).hexdigest() != sha
                or final.get("dispatch_kind") != record.get("dispatch_kind")):
            raise PermissionError("material fallback does not match the original request")
        agent_id = str(record["agent_id"])
        agent = (snapshot.get("sessions") or {}).get("agents", {}).get(agent_id) or {}
        if not agent.get("persistent"):
            raise PermissionError("full material recovery requires a persistent session")
        route = self._route_for(agent_id, agent)
        if route == "unavailable":
            raise PermissionError("the original recipient no longer has a route")
        context = {**dict(final.get("context_meta") or {}), "material_recovery_of": record["dispatch_id"],
                   "material_recovery_epoch": control.get("epoch"),
                   "material_recovery_revision": control.get("objective_revision"),
                   "material_recovery_endpoint": record.get("endpoint_ref"),
                   "material_recovery_strategy": (snapshot.get("research") or {}).get("active_strategy_id")}
        staged = self._start_stage(snapshot, agent_id=agent_id, route=route, material=material,
                                   limit=int((params.get("context_budget") or {}).get("value") or protocol.MAX_ITEM_CHARS - 200),
                                   final={**final, "context_meta": context, "context_manifest": record.get("context_manifest")})
        return str(staged["staged"])

    @staticmethod
    def _material_recovery_is_current(snapshot: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
        kind = str(record.get("dispatch_kind") or "")
        manifest = record.get("context_manifest")
        context = record.get("context") or {}
        agent_id = record.get("agent_id")
        agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        source_id = context.get("source_delivery_id")
        source = ((snapshot.get("signals") or {}).get("deliveries") or {}).get(source_id) or {}
        return (record.get("status") == dispatch_ledger.OPEN
                and (snapshot.get("control") or {}).get("mode") == "running"
                and agent.get("endpoint_ref") == record.get("endpoint_ref")
                and agent.get("generation") == record.get("generation")
                and (not source_id or (source.get("state") == "pending" and source.get("recipient") == agent_id))
                and harmony.check_context_freshness(snapshot, manifest, dispatch_kind=kind, context_meta=context)["fresh"])

    @staticmethod
    def _stage_source_is_current(snapshot: Mapping[str, Any], stage: Mapping[str, Any]) -> bool:
        context = stage.get("context") or {}
        control = snapshot.get("control") or {}
        agent_id = stage.get("agent_id")
        agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        if stage.get("generation") != agent.get("generation"):
            return False
        final = stage.get("final") or {}
        manifest = final.get("context_manifest")
        if manifest and not harmony.check_context_freshness(
                snapshot, manifest, dispatch_kind=str(final.get("dispatch_kind") or ""),
                context_meta=final.get("context_meta"))["fresh"]:
            return False
        if context.get("material_recovery_of"):
            research_state = snapshot.get("research") or {}
            if (control.get("mode") != "running" or control.get("epoch") != context.get("material_recovery_epoch")
                    or control.get("objective_revision") != context.get("material_recovery_revision")
                    or context.get("material_recovery_endpoint") != agent.get("endpoint_ref")
                    or research_state.get("active_strategy_id") != context.get("material_recovery_strategy")):
                return False
        source_id = context.get("source_delivery_id")
        if not source_id:
            return True
        source = ((snapshot.get("signals") or {}).get("deliveries") or {}).get(source_id) or {}
        return ("source_stage_epoch" in context and control.get("mode") == "running"
                and context["source_stage_epoch"] == control.get("epoch")
                and context.get("source_stage_objective_revision") == control.get("objective_revision")
                and context.get("source_stage_endpoint") == agent.get("endpoint_ref")
                and stage.get("generation") == agent.get("generation")
                and source.get("recipient") == agent_id and source.get("state") == "pending")

    @staticmethod
    def _staged_source_dispatch(snapshot: Mapping[str, Any], stage_id: str, stage: Mapping[str, Any]) -> str | None:
        source_id = (stage.get("context") or {}).get("source_delivery_id")
        dispatch = snapshot.get("dispatch") or {}
        if not source_id:
            if (stage.get("context") or {}).get("material_recovery_of"):
                return next((str(row["dispatch_id"]) for row in (dispatch.get("dispatches") or {}).values()
                             if ((row.get("parameters") or {}).get("staged") or {}).get("stage_id") == stage_id), None)
            return None
        index = (dispatch.get("source_index") or {}).get(source_id) or {}
        record = (dispatch.get("dispatches") or {}).get(index.get("dispatch_id")) or {}
        if ((record.get("parameters") or {}).get("staged") or {}).get("stage_id") == stage_id:
            return str(record["dispatch_id"])
        return None

    def _step_stages(self, actions: list[str]) -> None:
        """Advance staged deliveries: next part when the previous was digested, then the request."""
        for _ in range(256):  # each pass sends at most one message per stage; in-process replies chain
            progressed = False
            snapshot = self._snapshot()
            records = ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
            for stage_id, stage in sorted(dispatch_ledger.open_stages(snapshot).items()):
                final_dispatch_id = self._staged_source_dispatch(snapshot, stage_id, stage)
                if final_dispatch_id:
                    self._submit(self.owner_principal, f"stage-done-{stage_id}", "dispatch.close_stage", {
                        "stage_id": stage_id, "status": "completed", "final_dispatch_id": final_dispatch_id})
                    actions.append(f"stage_completed:{stage_id}:{stage['kind']}")
                    continue
                if not self._stage_source_is_current(snapshot, stage):
                    self._submit(self.owner_principal, f"stage-fail-{stage_id}", "dispatch.close_stage", {
                        "stage_id": stage_id, "status": "failed", "error": "source delivery changed while staging"})
                    actions.append(f"stage_failed:{stage_id}")
                    continue
                mine = [r for r in records if isinstance(r, dict) and r.get("dispatch_kind") == "context"
                        and (r.get("context") or {}).get("stage_id") == stage_id]
                if any(r.get("status") == dispatch_ledger.OPEN for r in mine):
                    continue
                digests = stage.get("digests") or {}
                n = len(stage["parts"])
                latest = max(mine, key=lambda r: (str(r.get("sent_at")), str(r.get("dispatch_id")))) if mine else None
                if latest is not None and str((latest.get("context") or {}).get("part")) not in digests:
                    self._submit(self.owner_principal, f"stage-fail-{stage_id}", "dispatch.close_stage", {
                        "stage_id": stage_id, "status": "failed",
                        "error": f"part {(latest.get('context') or {}).get('part')}/{n} {latest.get('status')}: {latest.get('error', '')}"})
                    actions.append(f"stage_failed:{stage_id}")
                    continue
                try:
                    if len(digests) < n:
                        self._send_stage_part(snapshot, stage_id, len(digests) + 1)
                        actions.append(f"stage_part_sent:{stage_id}:{len(digests) + 1}/{n}")
                    else:
                        self._send_stage_final(snapshot, stage_id, stage, actions)
                    progressed = True
                except Exception as exc:
                    self._error(f"stage {stage_id}", exc)
                    self._submit(self.owner_principal, f"stage-fail-{stage_id}", "dispatch.close_stage", {
                        "stage_id": stage_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                    actions.append(f"stage_failed:{stage_id}")
            if not progressed:
                return

    def _send_stage_final(self, snapshot: dict[str, Any], stage_id: str, stage: Mapping[str, Any], actions: list[str]) -> None:
        if not self._stage_source_is_current(snapshot, stage):
            raise PermissionError("source delivery changed while staging")
        final = dict(stage["final"])
        n = len(stage["parts"])
        digests = stage.get("digests") or {}
        ctx = dict(final.get("context_meta") or {})
        deadline = final.get("deadline_override_s")
        if final["dispatch_kind"] == "task" and ctx.get("assignment_id"):
            # The work starts now: the lease covers the work, not the reading of its material.
            asgn = ((snapshot.get("research") or {}).get("assignments") or {}).get(str(ctx["assignment_id"]))
            if not isinstance(asgn, dict) or asgn.get("status") != "active":
                raise ValueError("the staged task's assignment is no longer active")
            granted = float(asgn.get("lease_granted_s") or deadline or 0) or None
            if granted:
                new_until = self._now() + timedelta(seconds=granted)
                current = _parse(asgn.get("lease_until"))
                if current is None or new_until > current:
                    self._submit(self.owner_principal, f"renew-stage-{stage_id}", "research.renew_assignment", {
                        "assignment_id": ctx["assignment_id"], "lease_until": _iso(new_until),
                        "reason": f"work starts after staged material ({n} parts)", "granted_s": granted})
                deadline = granted
        if stage.get("digest_chars"):
            listing = "\n".join(f"- part {i}/{n}: {digests.get(str(i), '')}" for i in range(1, n + 1))
            instruction = (f"## STAGED MATERIAL RECEIVED (stage {stage_id})\n"
                           f"The required material for this request was delivered above in {n} parts; your digests of it:\n"
                           f"{listing}\n\n{final['instruction']}")
        else:
            instruction = (f"## STAGED MATERIAL RECEIVED (stage {stage_id})\n"
                           f"The required material for this request is parts 1-{n} above in this conversation.\n\n"
                           f"{final['instruction']}")
        current_snapshot = self._snapshot()
        if not self._stage_source_is_current(current_snapshot, stage):
            raise PermissionError("source delivery changed while staging")
        record = self._dispatch_to_agent(
            current_snapshot, agent_id=str(stage["agent_id"]), role=str(final.get("role") or "quadron"),
            subject=str(final["subject"]), instruction=instruction, dispatch_kind=str(final["dispatch_kind"]),
            context_meta=ctx, family=str(final.get("family") or "general"), priority=int(final.get("priority") or 70),
            deadline_override_s=deadline,
            parameters={**dict(final.get("parameters") or {}), "staged": {"stage_id": stage_id, "parts": n,
                                                                          "material_chars": stage.get("material_chars")}},
            pinned_manifest=final.get("context_manifest"), stage_send=(stage_id, None),
        )
        self._submit(self.owner_principal, f"stage-done-{stage_id}", "dispatch.close_stage", {
            "stage_id": stage_id, "status": "completed", "final_dispatch_id": str(record.get("delivery_id", ""))})
        actions.append(f"stage_completed:{stage_id}:{final['dispatch_kind']}")

    def _publish_and_reserve(self, msg_id: str, agent_id: str, subject: str, prompt_text: str, priority: int,
                             obj_rev: int, effect_id: str, epoch: int, deadline: Mapping[str, Any], *,
                             delivery_id: str | None = None, dispatch_kind: str = "task") -> None:
        sig_content = self._signal_content_for_dispatch(delivery_id or f"{msg_id}:{agent_id}", dispatch_kind, prompt_text)
        self._submit(self.owner_principal, f"pub-{msg_id}", "signals.publish", {
            "message_id": msg_id,
            "recipients": [agent_id],
            "subject": subject[:240],
            "content": sig_content,
            "priority": priority,
            "objective_revision": obj_rev,
        })
        # Reserve + atomically claim the effect BEFORE any outbound delivery (STOP fence).
        lease_until = _iso(self._now() + timedelta(seconds=float(deadline["value"])))
        self._submit(self.owner_principal, f"res-{effect_id}", "runtime.effect.reserve", {
            "effect_id": effect_id, "epoch": epoch, "claimant": self.owner_principal["id"],
            "generation": int(self.owner_principal["generation"]), "lease_until": lease_until,
        })

    def _reserve_quota(self, snapshot: dict[str, Any], agent_id: str, agent: Mapping[str, Any], effect_id: str) -> dict[str, Any]:
        """Reserve one unit of the agent's provider pool in the shared Scheduling budget.

        With fresh quota telemetry the reservation is binding: when committed units already
        reach what remains, the send is held (``QuotaHeld``). Without telemetry the quota is
        unknown; the send proceeds unmetered and says so (planning already prices unknown
        quota as scarce)."""
        pool = str(agent.get("pool") or agent.get("provider_pool") or "default")
        if "scheduling" not in self.runtime.domains:
            return {"pool": pool, "metered": False, "reason": "scheduling domain unavailable"}
        qid = f"q-{effect_id}"
        events = self._submit(self.owner_principal, f"qres-{qid}", "scheduling.reserve", {
            "effect_id": qid, "pool": pool, "units": 1, "agent_id": agent_id, "capacity_managed_by_caller": True})
        for ev in events:
            body = ev.get("body") or {}
            if ev.get("kind") == "scheduling.reserved":
                return {"pool": pool, "metered": True, "effect_id": qid,
                        "claim": {"effect_id": qid, "epoch": body["epoch"], "claimant_generation": body["claimant_generation"],
                                  "agent_id": body["agent_id"], "agent_generation": body["agent_generation"]}}
            if ev.get("kind") == "scheduling.reservation_deferred":
                if body.get("reason") == "shared_pool_headroom_reserved":
                    self._blocked[f"quota:{pool}"] = "the pool's remaining quota is already committed; waiting for capacity"
                    raise QuotaHeld(f"pool {pool}: remaining quota already committed")
                return {"pool": pool, "metered": False, "reason": str(body.get("reason"))}
        return {"pool": pool, "metered": False, "reason": "reservation not recorded"}

    def _quota_evidence(self, outcome: str, ref_id: str, text: str) -> dict[str, Any]:
        raw = (text or ref_id).encode("utf-8")
        return {"source": "provider", "outcome": outcome,
                "reference": {"project": self.project, "id": ref_id, "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}}

    def _quota_report(self, quota: Mapping[str, Any], outcome: str, *, claim: Mapping[str, Any] | None = None,
                      evidence: Mapping[str, Any] | None = None) -> None:
        body: dict[str, Any] = {"effect_id": quota["effect_id"], "outcome": outcome}
        if claim is not None:
            body["claim"] = dict(claim)
        if evidence is not None:
            body["evidence"] = dict(evidence)
        try:
            self._submit(self.owner_principal, f"qrep-{quota['effect_id']}-{outcome}", "scheduling.report", body)
        except Exception as exc:  # accounting must not break delivery; the error is visible
            self._error(f"quota report {quota['effect_id']} {outcome}", exc)

    def _observe(self, effect_id: str, outcome: str, evidence: dict[str, Any]) -> None:
        try:
            self._submit(self.owner_principal, f"obs-{effect_id}-{outcome}", "runtime.effect.observe",
                         {"effect_id": effect_id, "outcome": outcome, "evidence": evidence})
        except ValueError as exc:
            # Already observed in a terminal/identical state (e.g. idempotent reconciliation).
            if "already uncertain" not in str(exc) and "cannot replace state" not in str(exc):
                raise

    def _close(self, dispatch_id: str, outcome: str, *, raw_text: str = "", summary: str = "",
               actions: list[str] | None = None, error: str = "", replied_at: datetime | None = None,
               reply_artifact_sha256: str | None = None, reply_well_formed: bool | None = None,
               comprehended: list[dict[str, Any]] | None = None) -> None:
        reply_bytes = len(raw_text.encode("utf-8")) if raw_text else 0
        body = {
            "dispatch_id": dispatch_id, "outcome": outcome, "reply_chars": len(raw_text),
            "reply_bytes": reply_bytes,
            **({"replied_at": _iso(replied_at)} if replied_at else {}),
            "reply_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest() if raw_text else "",
            **({"reply_artifact_sha256": reply_artifact_sha256} if reply_artifact_sha256 else {}),
            **({"reply_artifact_uri": self._reply_archive_uri(reply_artifact_sha256)} if reply_artifact_sha256 else {}),
            **({"reply_well_formed": bool(reply_well_formed)} if reply_well_formed is not None else {}),
            **({"comprehended": list(comprehended)} if comprehended else {}),
            "summary": summary, "actions": actions or [], "error": error,
            **({"note": self._notes.pop(dispatch_id)} if dispatch_id in self._notes else {}),
        }
        self._submit(self.owner_principal, f"dclose-{_short_hash(dispatch_id, outcome)}", "dispatch.close", body)
        quota = self._quota.pop(dispatch_id, None)
        if quota is None:
            snapshot = self._snapshot()
            rec = ((snapshot.get("dispatch") or {}).get("dispatches") or {}).get(dispatch_id) or {}
            q = (rec.get("parameters") or {}).get("quota") or {}
            reservations = (snapshot.get("scheduling") or {}).get("reservations") or {}
            if q.get("effect_id") in reservations:
                quota = q
        if quota is not None:
            # Free the agent's slot; the spent unit stays charged until the next quota sample.
            if outcome == "not_handed_off":
                self._quota_report(quota, "not_received", evidence=self._quota_evidence("not_received", f"dispatch:{dispatch_id}", error))
            else:
                self._quota_report(quota, "completed", evidence=self._quota_evidence("completed", f"reply:{dispatch_id}", raw_text))

    def _fit(self, text: str, limit: int, where: str) -> str:
        """Fit text into a bounded record field without silent loss.

        Record fields (knowledge claims, checkpoints) have storage limits. Overflow is stored
        whole in the artifact store when one is bound and the field says where it is;
        otherwise the field names the record that holds the full text.
        """
        text = str(text)
        if len(text) <= limit:
            return text
        sha = self._preserve_reply(text)
        locator = self._reply_archive_uri(sha) if sha else where
        if locator.startswith("sha256:"):
            locator = f"artifact {locator}"
        pointer = f" [+{len(text) - limit} chars; full text: {locator}]"
        return text[: max(0, limit - len(pointer))] + pointer

    def _preserve_reply(self, raw_text: str | bytes, *, required: bool = False) -> str | None:
        """Archive exact source bytes by content hash; consequential mutations require success."""
        store = self.ports.get("artifact_store")
        if not raw_text:
            if required:
                raise PermissionError("empty reply cannot be archived")
            return None
        raw = raw_text.encode("utf-8") if isinstance(raw_text, str) else raw_text
        expected = hashlib.sha256(raw).hexdigest()
        # Both ArtifactStore writers verify the bytes before returning their project
        # grant. The raw writer also works independently of the compact catalog.
        if store is not None:
            for compact in (True, False):
                try:
                    put = store.put_compact if compact else store.put
                    ref = put(self.project, raw, expected_sha256=expected)
                    if (ref.get("id") != f"sha256:{expected}" or ref.get("sha256") != expected
                            or ref.get("project") != self.project or ref.get("size") != len(raw)):
                        raise IOError("artifact store returned a mismatched reply grant")
                    return expected
                except Exception as exc:
                    if required:
                        self._error("reply archive (artifact store)", exc)
        try:
            artifacts.write_reply_fallback(self.io_dir / "replies", self.project, expected, raw)
            return expected
        except Exception as exc:
            if required:
                raise PermissionError(f"could not archive original reply before mutation: {exc}") from exc
            self._error("reply archive", exc)
            return None

    def _plain_context(self, snapshot: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
        """What the plain-reply parser may consult: the dispatch context plus known check titles."""
        ctx = dict(record.get("context") or {})
        ctx["_project"] = self.project
        if record.get("dispatch_kind") == "context" and ctx.get("stage_id"):
            # The part itself, so a digest is judged against what it was asked to reflect.
            stage = (((snapshot.get("dispatch") or {}).get("stages") or {}).get(str(ctx["stage_id"])) or {})
            parts = stage.get("parts") if isinstance(stage.get("parts"), list) else []
            part = ctx.get("part")
            if isinstance(part, int) and 1 <= part <= len(parts):
                ctx["_part_text"] = str(parts[part - 1])
            ctx.setdefault("digest_required", bool(stage.get("digest_chars")))
        if record.get("dispatch_kind") == "strategy":
            checks = ((snapshot.get("research") or {}).get("progress_checks") or {})
            ctx["_known_checks"] = {str(c.get("title")): str(cid) for cid, c in checks.items()
                                    if isinstance(c, Mapping) and c.get("title")}
        return ctx

    def _reply_archive_uri(self, sha256: str) -> str:
        try:
            if artifacts.reply_fallback_available(self.io_dir / "replies", self.project, sha256):
                return f"archive://replies/{self.project}/{sha256}"
        except (OSError, ValueError) as exc:
            self._error("reply archive lookup", exc)
        return f"sha256:{sha256}"

    def read_reply_archive(self, uri: str, *, max_bytes: int) -> bytes:
        """Resolve verified reply bytes for trusted local callers in this engine's project."""
        if not isinstance(uri, str):
            raise ValueError("reply archive URI must be a string")
        local_prefix = f"archive://replies/{self.project}/"
        if uri.startswith(local_prefix):
            return artifacts.read_reply_fallback(self.io_dir / "replies", self.project, uri[len(local_prefix):],
                                                 max_bytes=max_bytes)
        if uri.startswith("sha256:"):
            sha256 = uri.removeprefix("sha256:")
            store = self.ports.get("artifact_store")
            if store is not None:
                return store.read_project_bytes(sha256, project=self.project, max_bytes=max_bytes)
        raise PermissionError("reply archive URI is unavailable for this project")

    # ------------------------------------------------------------------ replies

    def _shared_memory(self) -> research_memory.ResearchMemory:
        if self._research_memory is None:
            self._research_memory = research_memory.ResearchMemory(self)
        return self._research_memory

    def ingest_agent_reply(self, *, delivery_id: str, agent_id: str, generation: int, raw_text: str,
                           marker: str | None = None, replied_at: datetime | None = None,
                           clipped: bool = False, strict_wire: bool = False) -> dict[str, Any]:
        """Apply an agent reply using the durable dispatch record; isolate and preserve failures.

        ``replied_at`` is when the transport observed the reply (e.g. the Carrier), so harvest
        delay is never charged to the agent or mistaken for a late reply.
        """
        with self._lock:
            snapshot = self._snapshot()
            record = ((snapshot.get("dispatch") or {}).get("dispatches") or {}).get(delivery_id)
            if not isinstance(record, dict):
                self._preserve_reply(raw_text)
                return {"applied": False, "reason": "unknown_dispatch", "actions": []}
            if str(record.get("agent_id") or "") != str(agent_id):
                self._preserve_reply(raw_text)
                return {"applied": False, "reason": "dispatch_agent_mismatch", "actions": []}
            agent_p = self._agent_principal(snapshot, agent_id)
            live_generation = int(agent_p["generation"])
            dispatched_generation = int(record.get("generation", 0))
            if live_generation != int(generation) or dispatched_generation != int(generation):
                preserved = self._preserve_reply(raw_text)
                actions = []
                context = record.get("context") or {}
                wire_ok = not strict_wire or raw_text.rstrip().endswith(f"QUAD-END:{record.get('marker')}")
                if (preserved and self.ports.get("artifact_store") and wire_ok and not clipped
                        and int(generation) == dispatched_generation < live_generation
                        and context.get("task_id") and context.get("assignment_id")):
                    from .rotation import archive_stale_reply

                    try:
                        archive_stale_reply(self.runtime, self.project, agent_id=agent_id,
                            stale_generation=dispatched_generation, task_id=context["task_id"],
                            assignment_id=context["assignment_id"], content_text=raw_text,
                            owner_principal=self.owner_principal)
                        actions.append(f"stale_reply_archived:{delivery_id}")
                    except (ValueError, KeyError, PermissionError) as exc:
                        self._error("stale reply provenance", exc)
                if dispatched_generation != live_generation:
                    self._close(delivery_id, "stale_generation", raw_text=raw_text, summary=raw_text[:300], replied_at=replied_at)
                return {"applied": False, "reason": "stale_generation_ignored", "actions": actions}
            # The durable dispatch record is authoritative. A transport adapter or caller may
            # provide a marker for validation, but cannot replace the one QUAD issued.
            record_marker = str(record.get("marker") or "")
            if strict_wire and marker is not None and str(marker) != record_marker:
                self._preserve_reply(raw_text)
                reason = "transport_marker_mismatch"
                self._close(delivery_id, "rejected", raw_text=raw_text, summary=raw_text[:300], error=reason, replied_at=replied_at)
                return {"applied": False, "reason": reason, "actions": []}
            if (record.get("context") or {}).get("memory_work"):
                return self._shared_memory().record_reply(record, raw_text, replied_at, clipped=clipped)
            expected_marker = record_marker if strict_wire else str(marker or record_marker)
            raw_str = str(raw_text or "")
            has_wire_framing = any(tok in raw_str for tok in ("QUAD-END:", "QUAD-ENVELOPE v1", "QUAD-BATCH v1", "REPLY-INSTRUCTION:",
                                                             protocol._LEAN_INSTRUCTION))
            body_for_json = raw_str
            parsed_wire = None
            if expected_marker and (strict_wire or clipped or has_wire_framing):
                parsed_wire = protocol.parse_reply(
                    raw_str,
                    expected_project=self.project,
                    expected_generation=int(generation),
                    expected_delivery_id=delivery_id,
                    expected_marker=expected_marker,
                    clipped=clipped,
                )
                if not parsed_wire["valid"]:
                    self._preserve_reply(raw_str)
                    reason = str(parsed_wire.get("reason") or "wire_verification_failed")
                    self._close(delivery_id, "rejected", raw_text=raw_str, summary=raw_str[:300], error=reason, replied_at=replied_at)
                    mode = (snapshot.get("control") or {}).get("mode", "paused")
                    follow = self._after_rejection(record, agent_p, reason) if mode == "running" else []
                    return {"applied": False, "reason": "wire_rejected", "error": reason, "actions": follow}
                body_for_json = parsed_wire["body_text"]
            kind_name = str(record.get("dispatch_kind") or "")
            if _json_shaped(body_for_json):
                payload = _extract_json_block(body_for_json)
            else:
                # The model answered in its own words: the organization builds the structure.
                payload = plain.parse(kind_name, body_for_json, self._plain_context(snapshot, record))
            if payload is None and parsed_wire and parsed_wire["has_quad_out"] and parsed_wire.get("summary"):
                # The protocol also owns a key-value QUAD-OUT format. Its validated fields
                # carry results, but a completion status never substitutes for a review verdict.
                summary_text = parsed_wire["summary"]
                status_value = parsed_wire.get("status")
                if kind_name == "task" and status_value:
                    payload = {"status": "complete" if status_value == "done" else status_value,
                               "summary": summary_text, "evidence": list(parsed_wire["evidence_refs"])}
                    for key in ("next_action", "help_request", "card"):
                        if parsed_wire.get(key) is not None:
                            payload[key] = parsed_wire[key]
                elif kind_name in {"message", "owner_message"}:
                    payload = {"summary": summary_text}
                    source = (record.get("context") or {}).get("source_delivery_id")
                    if status_value == "done" and source and source in parsed_wire["ack_deliveries"]:
                        payload["messages"] = [{"kind": "reply", "re": source, "body": summary_text,
                                                 "resolution": "resolved"}]
            if parsed_wire:
                unavailable = re.fullmatch(r"MATERIAL_UNAVAILABLE:\s*([0-9a-f]{64})", body_for_json.strip())
                if unavailable:
                    payload = {"material_unavailable": unavailable[1]}
            # The result keeps the agent's whole summary; the ledger closure bounds its own copy.
            summary = (str(payload.get("summary", "")) if isinstance(payload, dict) and payload.get("summary")
                       else self._fit(body_for_json, 2000, f"reply sha256 of dispatch {delivery_id}"))
            status = record.get("status")
            if status not in {dispatch_ledger.OPEN, "timed_out"}:
                self._preserve_reply(raw_text)
                return {"applied": False, "reason": f"dispatch_already_{status}", "actions": []}
            late = status == "timed_out"
            if not raw_str.strip():
                # Nothing to archive or apply: a recorded rejection, never an exception that
                # leaves the dispatch open until its deadline.
                self._close(delivery_id, "rejected", raw_text="", summary="", error="empty_reply", replied_at=replied_at)
                mode = (snapshot.get("control") or {}).get("mode", "paused")
                # Silence is not a fixable reply: a task gets its one repair, other kinds a fresh attempt.
                follow = (self._after_rejection(record, agent_p, "empty reply")
                          if (not late and mode == "running" and record.get("dispatch_kind") == "task") else [])
                return {"applied": False, "reason": "empty_reply", "actions": follow}
            well_formed_late = isinstance(payload, dict) and not payload.get("_issues") and bool(raw_str.strip())
            if kind_name == "strategy" and self._strategy_slate_closed(snapshot, record.get("context") or {}):
                self._preserve_late_result(snapshot, record, agent_p, payload, summary, raw_text)
                self._close(delivery_id, "late", raw_text=raw_text, summary=summary, error="strategy review slate already fixed",
                            replied_at=replied_at, reply_well_formed=well_formed_late)
                return {"applied": False, "reason": "strategy_slate_closed", "actions": ["late_result_preserved"]}
            # Pre-apply Common Ground staleness guard (Invariant H2: zero stale-context mutations).
            manifest = record.get("context_manifest")
            if record.get("dispatch_kind") in {"strategy", "task", "review", "synthesis", "help", "incident_recovery", "incident_recovery_review", "workspace"}:
                freshness = harmony.check_context_freshness(
                    snapshot,
                    manifest,
                    dispatch_kind=str(record.get("dispatch_kind")),
                    context_meta=record.get("context"),
                    require_manifest=True, enforce_control_epoch=False,
                )
                # A crash replay of a reply whose first commit already passed the fence must not be
                # judged against state that the reply itself moved (e.g. its strategy approval);
                # each remaining command is still fenced against foreign writes.
                if not freshness["fresh"] and self._command_exists(f"sig-done-{delivery_id}"):
                    freshness = {"fresh": True, "reasons": []}
                if not freshness["fresh"]:
                    reason_str = "stale_context: " + "; ".join(freshness["reasons"])
                    self._preserve_late_result(snapshot, record, agent_p, payload, summary, raw_text)
                    self._close(delivery_id, "late", raw_text=raw_text, summary=summary, error=reason_str,
                                replied_at=replied_at, reply_well_formed=well_formed_late)
                    return {"applied": False, "reason": "stale_context_preserved", "error": reason_str, "actions": ["stale_context_preserved"]}
            control = snapshot.get("control") or {}
            dispatch_epoch = (manifest or {}).get("control_epoch") if isinstance(manifest, Mapping) else None
            cancelled = control.get("mode") == "stopped" or (
                isinstance(dispatch_epoch, int) and dispatch_epoch < int(control.get("last_stop_epoch") or 0)
            )
            if (cancelled or late) and record.get("dispatch_kind") != "owner_message":
                # The work lease ended and the task may be with someone else: preserve the late
                # result as knowledge awaiting explicit adoption, never apply it to the task.
                self._preserve_late_result(snapshot, record, agent_p, payload, summary, raw_text)
                self._close(delivery_id, "late", raw_text=raw_text, summary=summary, replied_at=replied_at,
                            reply_well_formed=well_formed_late)
                return {"applied": False, "reason": "cancelled" if cancelled else "late_after_timeout", "actions": ["late_result_preserved"]}
            mode = (snapshot.get("control") or {}).get("mode", "paused")
            actions: list[str] = []
            # Preserve the exact source bytes before any consequential runtime command.
            reply_archive_sha = self._preserve_reply(raw_str, required=True)
            fenced = (record.get("dispatch_kind") in {"strategy", "task", "review", "synthesis", "help", "incident_recovery", "incident_recovery_review", "workspace"}
                      and callable(getattr(self.runtime, "submit_batch", None))
                      and callable(getattr(self.runtime, "snapshot_tx", None)))
            if fenced:
                self._fence_local.check = self._freshness_fence(record)
                self._fence_local.reasons_fn = self._freshness_reasons(record)
            if isinstance(payload, dict) and payload.get("material_unavailable"):
                def recovery_reasons(live: Mapping[str, Any]) -> frozenset[str]:
                    return (frozenset() if self._material_recovery_is_current(live, record)
                            else frozenset({"material_recovery_authorization_changed"}))

                def check_recovery(db: Any) -> None:
                    if recovery_reasons(self._working_snapshot_tx(db)):
                        raise StaleContext("material recovery authorization changed")
                self._fence_local.check = check_recovery
                self._fence_local.reasons_fn = recovery_reasons
            self._fence_local.parent, self._fence_local.seq = delivery_id, 0
            self._fence_local.baseline = self._fence_local.pending_baseline = None
            batch_key = str((record.get("context") or {}).get("source_delivery_id") or "").partition(":")[0].removesuffix("-format")
            batch_review = str(record.get("dispatch_kind")) == "owner_message" and batch_key.startswith("quad-result-")
            if batch_review and self._result_batches is None:
                self._result_batches = result_batches.ResultBatches(Path(self.runtime.db_path))
            try:
                try:
                    if batch_review and (cancelled or late or mode != "running"):
                        raise result_batches.ReviewNoLongerCurrent("group review closed after its run")
                    if batch_review and not self._result_batches.record(
                            self.project, batch_key, agent_id, body_for_json, validate_only=True):
                        raise ContractError("Give a PLAN line first, then DONE or FOLLOWUP for each assigned delivery ID.")
                    self._apply_reply(snapshot, record, agent_p, payload, summary, replied_at=replied_at, actions_out=actions)
                    if batch_review:
                        if not self._result_batches.record(self.project, batch_key, agent_id, body_for_json,
                                dispatch_guard=(control.get("epoch"), delivery_id, generation)):
                            self._close(delivery_id, "rejected", raw_text=raw_text, summary=summary, replied_at=replied_at,
                                        error="group review conflicts with its saved decision or current owner",
                                        reply_artifact_sha256=reply_archive_sha, reply_well_formed=False)
                            return {"applied": False, "reason": "group_review_conflict", "actions": actions}
                        self._quadron_results_dirty.set()
                except result_batches.ReviewNoLongerCurrent as exc:
                    self._close(delivery_id, "late", raw_text=raw_text, summary=summary, error=str(exc), replied_at=replied_at,
                                reply_artifact_sha256=reply_archive_sha, reply_well_formed=False)
                    return {"applied": False, "reason": "group_review_stale", "actions": actions}
                except LateReply as exc:
                    self._preserve_late_result(snapshot, record, agent_p, payload, summary, raw_text)
                    self._close(delivery_id, "late", raw_text=raw_text, summary=summary, error=str(exc), replied_at=replied_at,
                                reply_artifact_sha256=reply_archive_sha, reply_well_formed=well_formed_late)
                    return {"applied": False, "reason": "late_lease_expired", "actions": ["late_result_preserved"]}
                except (ValueError, KeyError, PermissionError) as exc:
                    self._preserve_reply(raw_text)
                    core = any(a.split(":", 1)[0] in _CORE_ACTIONS for a in actions)
                    self._close(delivery_id, "late" if late else ("replied" if core else "rejected"), raw_text=raw_text,
                                summary=summary, error=f"{type(exc).__name__}: {exc}", replied_at=replied_at, actions=actions,
                                reply_artifact_sha256=reply_archive_sha, reply_well_formed=core)
                    if core:  # the agent did its part; a later step of ours failed
                        self._error(f"reply {delivery_id} (partly applied)", exc)
                        return {"applied": True, "partial_error": str(exc), "actions": actions}
                    self._error(f"reply {delivery_id}", exc)
                    # Repair what the model can fix (its reply); our own policy refusals are not its to fix.
                    fixable = isinstance(exc, ContractError) or record.get("dispatch_kind") == "task"
                    follow = (self._after_rejection(record, agent_p, str(exc), previous=body_for_json)
                              if (fixable and not late and mode == "running") else [])
                    return {"applied": False, "reason": "rejected", "error": str(exc), "actions": actions + follow}
            except StaleContext as exc:
                reason_str = f"stale_context_at_commit: {exc}"
                self._fence_local.check = None
                self._preserve_late_result(self._snapshot(), record, agent_p, payload, summary, raw_text)
                self._close(delivery_id, "late", raw_text=raw_text, summary=summary, error=reason_str, replied_at=replied_at,
                            actions=actions, reply_artifact_sha256=reply_archive_sha, reply_well_formed=well_formed_late)
                return {"applied": bool(actions), "reason": "stale_context_preserved", "error": reason_str,
                        "actions": actions + ["stale_context_preserved"]}
            finally:
                self._fence_local.check = None
                self._fence_local.parent = None
                self._fence_local.baseline = self._fence_local.pending_baseline = None
            # An owner-message receipt may still reconcile delivery after timeout.
            comp = ([] if late else self._comprehended_from_reply(record, payload))
            outcome = "late" if late else "material_unavailable" if payload and payload.get("material_unavailable") else "replied"
            board = self.ports.get("maintenance_board")
            if board and "QUAD-" in body_for_json and not late:
                for key in board.record(self.project, agent_id, generation, delivery_id, reply_archive_sha, body_for_json):
                    if key.startswith("issue-") and not self._command_exists("board-propose-" + key):
                        self._submit(self.owner_principal, "board-propose-" + key, "research.open", {
                            "task_id":"maintenance-" + key,"title":"Investigate QUAD maintenance report " + key,
                            "objective":f"Use the project record {key} in {board.root}. Reproduce the observation, "
                                "test a candidate fix against the baseline, and record the exact evidence.",
                            "proposed":True,"proposed_by":agent_id,"is_side_work":True,"require_independent_review":True})
                    actions.append("maintenance_recorded:" + key)
            self._close(delivery_id, outcome, raw_text=raw_text, summary=summary,
                        actions=actions, replied_at=replied_at, reply_artifact_sha256=reply_archive_sha,
                        reply_well_formed=True, comprehended=comp)
            if mode == "running" and any(action.startswith("result_recorded:") and action.endswith(":complete") for action in actions):
                self.wake()
            if mode == "running" and self.ports.get("codex_peer_binding") and any(
                action.startswith(("peer_message_published:", "help_requested:")) for action in actions
            ):
                self._run_isolated("codex_peer_delivery", lambda: self._route_new_peer_messages(actions))
                self.wake()
            return {"applied": True, "actions": actions, "payload": payload, "late": late}

    @staticmethod
    def _comprehended_from_reply(record: Mapping[str, Any], payload: Any) -> list[dict[str, str]]:
        """Keep dispatch-bound commitments separate from citations and review evidence."""
        manifest = record.get("context_manifest")
        if not isinstance(manifest, Mapping):
            return []
        found: list[dict[str, str]] = []

        def add(key: str, basis: str) -> None:
            found.append({"key": key, "basis": basis})

        obj_rev = int(manifest.get("objective_revision", 0) or 0)
        crit_rev = int(manifest.get("criteria_revision", 0) or 0)
        strat_id = str(manifest.get("active_strategy_id") or "")
        ahash = str(manifest.get("assumptions_hash") or "")

        # 2. Validated Tier-2 semantic_ack / commitment (already verified against manifest).
        if isinstance(payload, Mapping):
            ack = payload.get("semantic_ack") if isinstance(payload.get("semantic_ack"), Mapping) else None
            commit = payload.get("commitment") if isinstance(payload.get("commitment"), Mapping) else None
            if ack and ack.get("constraints_acknowledged") and str(ack.get("scope") or "").strip():
                if obj_rev > 0:
                    add(f"objective:rev{obj_rev}", "semantic_commitment")
                if crit_rev > 0:
                    add(f"criteria:rev{crit_rev}", "semantic_commitment")
                if strat_id:
                    add(f"strategy:{strat_id}", "semantic_commitment")
                if ahash:
                    add(f"assumptions:{ahash}", "semantic_commitment")
            elif commit:
                if obj_rev > 0 and commit.get("objective_revision") == obj_rev:
                    add(f"objective:rev{obj_rev}", "semantic_commitment")
                if strat_id and commit.get("strategy_id") == strat_id:
                    add(f"strategy:{strat_id}", "semantic_commitment")
                    if ahash:
                        add(f"assumptions:{ahash}", "semantic_commitment")
        return found

    def _freshness_reasons(self, record: Mapping[str, Any]) -> Callable[[Mapping[str, Any]], frozenset[str]]:
        """Every way a live snapshot differs from the reply's context manifest (empty = fresh)."""
        manifest = record.get("context_manifest")
        kind = str(record.get("dispatch_kind") or "task")
        ctx = record.get("context") or {}

        def reasons(live: Mapping[str, Any]) -> frozenset[str]:
            control = live.get("control") or {}
            epoch = (manifest or {}).get("control_epoch")
            if control.get("mode") == "stopped" or (isinstance(epoch, int)
                                                      and epoch < int(control.get("last_stop_epoch") or 0)):
                return frozenset({"dispatch_cancelled_by_stop"})
            if kind == "incident_recovery_review":
                incident = (control.get("incidents") or {}).get(str(ctx.get("incident_id"))) or {}
                last = next((entry.get("action") for entry in reversed(incident.get("history") or [])
                             if entry.get("status") == "verifying"), None)
                try:
                    pinned = json.loads(last) if last else {}
                except (TypeError, ValueError):
                    pinned = {}
                if not isinstance(pinned, dict) or pinned.get("dispatch_id") != ctx.get("diagnosis_dispatch_id"):
                    return frozenset({"recovery_diagnosis_changed"})
            return frozenset(harmony.check_context_freshness(
                live, manifest, dispatch_kind=kind, context_meta=ctx,
                require_manifest=True, enforce_control_epoch=False)["reasons"])
        return reasons

    def _freshness_fence(self, record: Mapping[str, Any]) -> Callable[[Any], None]:
        reasons = self._freshness_reasons(record)

        def check(db: Any) -> None:
            blockers = reasons(self._working_snapshot_tx(db))
            if blockers:
                raise StaleContext("; ".join(sorted(blockers)))
        return check

    def _preserve_late_result(self, snapshot: dict[str, Any], record: Mapping[str, Any], agent_p: dict[str, Any],
                              payload: Any, summary: str, raw_text: str) -> None:
        sha = self._preserve_reply(raw_text)
        ctx = record.get("context") or {}
        research = snapshot.get("research") or {}
        reviewed = (research.get("results") or {}).get(ctx.get("result_id")) or {}
        task_id = ctx.get("task_id") or reviewed.get("task_id")
        task = (research.get("tasks") or {}).get(task_id) or {}
        scope = {key: value for key, value in (
            ("task_id", task_id), ("assignment_id", ctx.get("assignment_id") or reviewed.get("assignment_id")),
            ("branch_id", task.get("branch_id")), ("opportunity_id", task.get("opportunity_id")),
        ) if value}
        claim = payload.get("claim") if isinstance(payload, dict) else None
        text = str(claim or summary or raw_text[:500])
        claim_id = f"late-{_short_hash(record.get('dispatch_id'))}"
        try:
            self._submit(self.owner_principal, f"kclaim-{claim_id}", "knowledge.claim", {
                "claim_id": claim_id, "revision": 1, "claim_kind": "claim", "status": "proposed",
                **scope,
                "text": self._fit(f"[late result from {agent_p['id']} for task {task_id}] {text}", 3000,
                                  f"reply sha256 {sha}" if sha else f"dispatch {record.get('dispatch_id')}"),
                "uncertainty": {"level": "unknown", "basis": "Archived from an inactive or superseded dispatch; requires explicit adoption"
                                + (f"; full reply sha256 {sha}" if sha else "")},
            })
        except (ValueError, KeyError, PermissionError) as exc:
            self._error("preserve late result", exc)

    @staticmethod
    def _kind_contract(kind: str, ctx: Mapping[str, Any]) -> str:
        """The short plain contract for a dispatch kind (one source for first turns and repairs)."""
        if kind == "strategy":
            base = plain.contract("strategy")
            return plain.contract("strategy_reassess") + "\n" + base if ctx.get("current_strategy_id") else base
        if kind == "review" and ctx.get("strategy_ids") is not None:
            return (
                "Compare checks, branch fit and testable assumptions. Require feasible checks for unresolved "
                "prerequisites and dependencies for affected work. Give one decision line: ACCEPT: <option id>, "
                "REVISE: <one concrete fix>, or CHALLENGE: <one concrete defect>. Keep reasons under 160 characters. "
                "ACCEPT also needs short SCOPE/VERIFY/RISK lines."
            )
        text = plain.contract(kind)
        if kind == "task" and ctx.get("deep_research"):
            text += "\n" + plain.DEEP_RESEARCH
        if kind == "review" and ctx.get("deep_research_review"):
            text += "\n" + plain.DEEP_REVIEW
        if kind == "review" and ctx.get("prerequisite_outcome"):
            text += "\n" + plain.PREREQUISITE_REVIEW
        if kind == "review" and ctx.get("unmet_checks"):
            text += " If this result alone establishes an unmet check, add CHECK: <check id>."
        return text

    # A repair turn is worth it where the reply carries a decision; staged material and
    # owner-message receipts are simply re-sent by their own routines.
    _REPAIRABLE = frozenset({"task", "review", "strategy", "help", "audit", "synthesis",
                             "incident_recovery", "incident_recovery_review"})

    def _after_rejection(self, record: Mapping[str, Any], agent_p: dict[str, Any], error: str,
                         previous: str = "") -> list[str]:
        """One short repair turn for a reply that could not be used; a second failure is a failure.

        The repair names the problem and points at the previous reply in the same ChatGPT
        conversation. Other routes keep the bounded quote because a new turn may lack the history.
        """
        kind = str(record.get("dispatch_kind") or "")
        if kind not in self._REPAIRABLE:
            return []
        if (record.get("parameters") or {}).get("session_context") == "fresh_independent":
            # This isolated turn was never saved in the worker's persistent chat.
            # The scheduler can make another full independent attempt with its evidence.
            return []
        ctx = dict(record.get("context") or {})
        snapshot = self._snapshot()
        if kind == "strategy" and self._strategy_slate_closed(snapshot, ctx):
            return []
        rstate = snapshot.get("research") or {}
        task = (rstate.get("tasks") or {}).get(str(ctx.get("task_id"))) or {}
        if ctx.get("repair_of"):
            if kind != "task":
                return []
            note = self._record_learning(snapshot, record_id=f"contract-{_short_hash(record.get('dispatch_id'))}",
                                         agent_id=agent_p["id"], task=task, assignment_id=ctx.get("assignment_id"),
                                         accepted=False, error=True)
            return [note] if note else []
        remaining = None
        if kind == "task":
            asgn = (rstate.get("assignments") or {}).get(str(ctx.get("assignment_id")))
            until = _parse((asgn or {}).get("lease_until"))
            if not isinstance(asgn, dict) or asgn.get("status") != "active" or (until is not None and until <= self._now()):
                return []
            remaining = (until - self._now()).total_seconds() if until else None
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        agent = agents.get(agent_p["id"]) or {}
        role = self._briefing_role(agent)
        same_chat = (record.get("route") == "carrier_queue" and agent.get("transport") == "chat"
                     and record.get("generation") == agent.get("generation") and bool(agent.get("endpoint_ref"))
                     and record.get("endpoint_ref") == agent.get("endpoint_ref") and bool(record.get("marker")))
        quoted = str(previous or "").strip()
        quoted = quoted if len(quoted) <= 3000 else quoted[:1500] + "\n[...]\n" + quoted[-1400:]
        if same_chat:
            reference = f"Revise your earlier reply in this conversation ending with `QUAD-END:{record['marker']}`.\n"
        else:
            reference = f"Your reply was:\n<<<\n{quoted}\n>>>\n" if quoted else ""
        instruction = (f"## FIX YOUR REPLY\nYour reply could not be used: {error[:400]}\n"
                       + reference + "Send the corrected reply.\n\n" + self._kind_contract(kind, ctx) + "\n")
        family = str(ctx.get("task_family") or (adaptive.task_family(task) if task else "") or ctx.get("family") or "general")
        self._dispatch_to_agent(
            snapshot, agent_id=agent_p["id"], role=role,
            subject=f"Fix reply ({kind}{' ' + str(ctx['task_id']) if ctx.get('task_id') else ''})",
            instruction=instruction, dispatch_kind=kind, family=family,
            context_meta={**{k: v for k, v in ctx.items() if k not in {"context_archive", "repair_of"}},
                          "repair_of": record.get("dispatch_id")},
            deadline_override_s=remaining, parameters=dict(record.get("parameters") or {}),
        )
        return [f"repair_dispatched:{kind}:{ctx.get('task_id') or record.get('dispatch_id')}->{agent_p['id']}"]

    def _complete_signal(self, snapshot: dict[str, Any], agent_p: dict[str, Any], delivery_id: str, summary: str) -> None:
        deliveries = (snapshot.get("signals") or {}).get("deliveries") or {}
        if delivery_id in deliveries and deliveries[delivery_id].get("state") != "completed":
            preview = self._fit(summary or "Completed", signals.MAX_SUMMARY_CHARS, f"reply of dispatch {delivery_id}")
            self._submit(agent_p, f"sig-done-{delivery_id}", "signals.complete",
                         {"delivery_id": delivery_id, "ack_with_result": True, "summary": preview})

    def _task_dispatch_for_assignment(self, snapshot: dict[str, Any], assignment_id: str | None) -> dict[str, Any] | None:
        if not assignment_id:
            return None
        for rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values():
            if isinstance(rec, dict) and rec.get("dispatch_kind") == "task" and rec.get("context", {}).get("assignment_id") == assignment_id:
                return rec
        return None

    def _record_learning(self, snapshot: dict[str, Any], *, record_id: str, agent_id: str, task: Mapping[str, Any] | None,
                         assignment_id: str | None, accepted: bool, timeout: bool = False, error: bool = False,
                         rework: bool = False, reviewer: str | None = None,
                         work_dispatch: Mapping[str, Any] | None = None) -> str | None:
        """One writer for learning outcomes, keyed exactly as the Scheduler reads them."""
        if "learning" not in self.runtime.domains or not agent_id:
            return None
        work_id = str(assignment_id or record_id)
        outcomes = ((snapshot.get("learning") or {}).get("outcomes") or [])
        if any(isinstance(o, dict) and o.get("work_id") == work_id and o.get("agent_id") == agent_id for o in outcomes):
            return None  # one verdict per unit of work (late or duplicate reviews add no evidence about the author)
        task = task or {}
        task_dispatch = work_dispatch or self._task_dispatch_for_assignment(snapshot, assignment_id) or {}
        params = task_dispatch.get("parameters") or {}
        body: dict[str, Any] = {
            "agent_id": agent_id,
            "task_family": adaptive.task_family(task),
            "difficulty": str(task.get("difficulty", "standard")),
            "tools": list(task.get("required_capabilities") or []),
            "method_revision": str(task.get("method_revision", "v1")),
            "accepted": bool(accepted),
            "error": bool(error),
            "rework": bool(rework),
            "timeout": bool(timeout),
            # Measured: wall time from dispatch to reply (or to timeout), and characters moved.
            "duration_s": float(task_dispatch.get("duration_s") or 0.0),
            "spend": float(int(task_dispatch.get("prompt_chars") or 0) + int(task_dispatch.get("reply_chars") or 0)),
            "work_id": work_id,
        }
        if isinstance(params.get("p_pred"), (int, float)) and 0.0 <= float(params["p_pred"]) <= 1.0:
            body["pre_estimate"] = float(params["p_pred"])
        if reviewer:
            body["reviewer"] = reviewer
        self._submit(self.owner_principal, f"learn-{record_id}", "learning.record_outcome", body)
        return f"learning_updated:{agent_id}:{accepted}"

    def _context_page_bytes(self, record: Mapping[str, Any]) -> int:
        """Byte budget of one fetched page: half the route's message limit, 1-16 KiB."""
        limit = adaptive.route_message_limit(str(record.get("route") or "carrier_queue"))
        return min(16_384, max(1024, int(limit or 32_768) // 2))

    def _request_context_page(self, snapshot: dict[str, Any], record: Mapping[str, Any], agent_p: Mapping[str, Any],
                              request: Mapping[str, Any]) -> list[str]:
        """Serve one exact, current, authorized context page and resume the same assignment."""
        did = str(record.get("dispatch_id") or "")
        agent_id = str(record.get("agent_id") or "")
        generation = int(record.get("generation", 0))
        ctx = record.get("context") or {}
        root = ctx.get("context_fetch_root") if isinstance(ctx.get("context_fetch_root"), Mapping) else None
        archive = root or ctx.get("context_archive") or {}
        pinned_dispatch = str((archive.get("dispatch_id") if isinstance(archive, Mapping) else None) or did)
        blind_isolated = bool(archive.get("blind_isolated")) if isinstance(archive, Mapping) else False
        manifest = record.get("context_manifest")
        fresh = harmony.check_context_freshness(snapshot, manifest, dispatch_kind="task", context_meta=ctx,
                                               require_manifest=True,
                                               enforce_control_epoch=False)
        if not fresh["fresh"]:
            raise PermissionError("context_fetch_stale_dispatch: " + "; ".join(fresh["reasons"]))
        if manifest.get("dependency_results"):
            ctx = {**ctx, "dependency_results": manifest["dependency_results"]}
        refs = request.get("refs")
        source_bridge = self.ports.get("source_improvement")
        if isinstance(refs, list) and any(str(ref).startswith("source:") for ref in refs):
            if (source_bridge is None or ctx.get("source_improvement_replay") != source_bridge.replay
                    or ctx.get("source_improvement_epoch") != snapshot["control"]["epoch"]
                    or ctx.get("source_improvement_objective_revision") != snapshot["control"]["objective_revision"]
                    or ctx.get("source_improvement_strategy") != snapshot["research"].get("active_strategy_id")
                    or ctx.get("source_improvement_criteria") != snapshot["research"].get("criteria_revision")
                    or len(refs) != 1 or request.get("query") is not None):
                raise PermissionError("one exact source reference from the pinned investigation is required")
            depth = int(ctx.get("context_fetch_depth", 0) or 0)
            if depth >= self.max_context_fetches:
                raise ContractError("source fetch turn budget exhausted; continue within the authorized objective")
            material = source_bridge.source_page(refs[0], int(request.get("offset", 0) or 0), self._context_page_bytes(record) // 2)
            agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
            follow_ctx = {**ctx, "context_fetch_depth": depth + 1, "context_fetch_parent": did,
                          "context_fetch_root": {**dict(archive), "dispatch_id": pinned_dispatch}}
            task = ((snapshot.get("research") or {}).get("tasks") or {}).get(str(ctx.get("task_id"))) or {}
            self._dispatch_to_agent(snapshot, agent_id=agent_id, role=self._briefing_role(agent),
                subject="Pinned source page", instruction=("Continue your assignment. Source is read-only data. "
                    "For more source use GET: <same ref> from <next_offset>. "
                    f"Task: {task.get('objective', '')}\n" + _CONTRACTS["task"] + source_bridge.instructions()),
                material=material, dispatch_kind="task", family="task", context_meta=follow_ctx, priority=85,
                briefing_args=None if agent.get("persistent") else {"agent_id": agent_id, "role": self._briefing_role(agent),
                    "task_id": ctx.get("task_id"), "assignment_id": ctx.get("assignment_id"),
                    "blind_peer_isolation": blind_isolated})
            return [f"context_fetch_page_sent:{ctx.get('task_id')}:source"]
        if not isinstance(archive, Mapping) or not archive.get("archive_ref") or not archive.get("catalog_sha256"):
            raise PermissionError("context fetch is unavailable for this dispatch")
        depth = int(ctx.get("context_fetch_depth", 0) or 0)
        if depth >= self.max_context_fetches:
            raise ContractError(f"context fetch budget ({self.max_context_fetches} pages) is spent for this assignment; "
                                "answer with the evidence you have and state what is missing")
        refs = request.get("refs")
        query = request.get("query")
        if (refs is None) == (query is None):
            raise ContractError("fetch_context needs exactly one of exact refs or a search query")
        from . import context_archive
        page = context_archive.fetch_context_page(
            self.ports["artifact_store"], archive["archive_ref"], project=self.project,
            dispatch_id=pinned_dispatch, agent_id=agent_id, generation=generation,
            catalog_sha256=str(archive["catalog_sha256"]),
            blind_isolated=blind_isolated,
            requested_refs=refs if refs is not None else None, query=query if query is not None else None,
            snapshot=snapshot, task_id=str(ctx.get("task_id") or "") or None, cursor=int(request.get("cursor", 0)),
            limit=min(8, max(1, int(request.get("limit", 8)))),
            offset=int(request.get("offset", 0) or 0),
            max_bytes=self._context_page_bytes(record),
        )
        if not page.get("items"):
            raise ContractError("authorized context query returned no current matching records")
        material = json.dumps(page, ensure_ascii=False, separators=(",", ":"))
        instruction = (
            f"Continue assignment `{ctx.get('assignment_id')}` for task `{ctx.get('task_id')}`. Cite exact refs from the page. "
            "For another page, use the same query or refs with next_cursor, or `GET: <ref> from <next_offset>`."
            f"\n\nREPLY\n{_CONTRACTS['task']}"
        )
        follow_ctx = {k: v for k, v in dict(ctx).items() if k != "context_archive"}
        follow_ctx["context_fetch_parent"] = did
        follow_ctx["context_fetch_root"] = {**dict(archive), "dispatch_id": pinned_dispatch}
        follow_ctx["context_fetch_cursor"] = page.get("next_cursor")
        follow_ctx["context_fetch_depth"] = depth + 1
        follow_ctx["task_id"] = str(ctx.get("task_id") or "")
        route_agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
        role = self._briefing_role(route_agent)
        # A persistent session still holds its briefing: send only the page (no recap tokens).
        # A stateless one gets its briefing again, under the same blind scope.
        follow_briefing = None if route_agent.get("persistent") else {
            "agent_id": agent_id, "role": role, "task_id": ctx.get("task_id"),
            "assignment_id": ctx.get("assignment_id"), "blind_peer_isolation": blind_isolated}
        self._dispatch_to_agent(
            snapshot, agent_id=agent_id, role=role, subject=f"Retrieved context for {ctx.get('task_id')}",
            instruction=instruction, material=material, dispatch_kind="task", context_meta=follow_ctx,
            family="task", priority=85, briefing_args=follow_briefing,
        )
        return [f"context_fetch_page_sent:{ctx.get('task_id')}:items={len(page['items'])}"]

    def _apply_reply(self, snapshot: dict[str, Any], record: dict[str, Any], agent_p: dict[str, Any],
                     payload: dict[str, Any] | None, summary: str, *, replied_at: datetime | None = None,
                     actions_out: list[str] | None = None) -> list[str]:
        delivery_id = str(record["dispatch_id"])
        kind = record.get("dispatch_kind")
        # Context parts carry their own text so comprehension is judged the same for JSON and plain.
        ctx = self._plain_context(snapshot, record) if kind == "context" else dict(record.get("context") or {})
        agent_id = agent_p["id"]
        actions: list[str] = actions_out if actions_out is not None else []
        if isinstance(payload, dict) and payload.get("material_unavailable"):
            stage_id = self._recover_required_material(snapshot, record, payload["material_unavailable"])
            actions.append(f"material_fallback_staged:{stage_id}")
            return actions
        if kind == "owner_message" and not isinstance(payload, dict):
            if not str(summary or "").strip():
                raise ContractError("owner message receipt is empty")
            payload = {"receipt": str(summary)}
        if not isinstance(payload, dict):
            raise ContractError("the reply could not be read")
        payload = dict(payload)
        if kind == "task" and ctx.get("blind_peer_isolation") and (payload.get("influenced_by") or payload.get("peer_uses")):
            raise ContractError("Independent work cited peer influence. Report only independently derived findings.")
        issues = [str(i) for i in (payload.pop("_issues", None) or [])]
        inferred = [str(i) for i in (payload.pop("_inferred", None) or [])]
        cited = [str(r) for r in (payload.pop("_cited_refs", None) or [])]
        if kind == "owner_message" and not str(payload.get("receipt") or payload.get("summary") or "").strip():
            issues.append("owner message receipt is empty")
        if issues:
            # Formatting is forgiven, meaning is not guessed: one short repair turn asks for it.
            raise ContractError("; ".join(issues))
        if cited and kind == "task":
            # Refs the model wrote in its prose count as evidence only when they resolve.
            ok = [r for r in cited if harmony.validate_evidence_entries(snapshot, [r], require_nonempty=False)[0]]
            if ok:
                payload["evidence"] = list(dict.fromkeys(list(payload.get("evidence") or []) + ok))
            dropped = [r for r in cited if r not in ok]
        else:
            dropped = []
        # Visible, never silent: what the organization filled in, and cited refs that name
        # nothing in project state (both are Harmony metrics).
        note_parts = (["inferred: " + "; ".join(inferred)] if inferred else []) + (
            ["unresolved citation not used as evidence: " + ", ".join(dropped[:8])] if dropped else [])
        if note_parts:
            self._notes[delivery_id] = " | ".join(note_parts)
        optional_intent_error = None
        conversational_reply = kind in {"message", "owner_message"}
        if kind == "task" or conversational_reply:
            try:
                payload = normalize_task_reply(payload)
            except (TypeError, ValueError) as exc:
                optional_intent_error = f"optional task action rejected: {exc}"
                payload = dict(payload)
                payload.pop("actions", None)
                payload.pop("fetch_context", None)
                payload["uncertainty"] = str(payload.get("uncertainty") or "") + ("; " if payload.get("uncertainty") else "") + optional_intent_error
        if kind == "task" and "improvement_patch" in payload and (payload.get("fetch_context") or payload.get("experiment_job")):
            raise ContractError("source proposal must be a completed result, separate from context requests and direct experiments")
        if (kind == "task" and isinstance(payload.get("experiment_job"), Mapping)
                and not (ctx.get("team_size") and int(ctx.get("team_size") or 1) >= 2)):
            # The experiment is optional: a missing/insufficient ACK costs the experiment only,
            # never the task result it rides on (no repair turn is spent).
            ok, issues = harmony.verify_semantic_commitment("task", payload, ctx, record.get("context_manifest"))
            if not ok:
                trimmed = {k: v for k, v in payload.items() if k != "experiment_job"}
                if harmony.verify_semantic_commitment("task", trimmed, ctx, record.get("context_manifest"))[0]:
                    payload = trimmed
                    optional_intent_error = "experiment not launched: " + "; ".join(issues)
        if optional_intent_error:
            self._notes[delivery_id] = "; ".join(filter(None, [self._notes.get(delivery_id), optional_intent_error]))
            actions.append("optional_task_action_rejected")
        self._validate_contract(kind, payload, ctx, snapshot=snapshot, manifest=record.get("context_manifest"))
        if kind == "task" and ctx.get("deep_research") and payload["status"] == "complete":
            summary = "\n".join(part for part in (
                summary, f"Comparison: {payload['comparison']}", f"Falsification: {payload['falsifier']}",
            ) if part)
        if kind == "workspace":
            self._apply_workspace_reply(snapshot, record, agent_p, payload, actions)
            self._complete_signal(snapshot, agent_p, delivery_id, summary)
            self._apply_peer_messages(snapshot, agent_p, delivery_id, payload, actions)
            return actions
        self._complete_signal(snapshot, agent_p, delivery_id, summary)
        self._apply_peer_messages(snapshot, agent_p, delivery_id, payload, actions)
        if kind == "message" and ctx.get("source_delivery_id"):
            source_id = str(ctx["source_delivery_id"])
            self._submit(agent_p, f"sig-receipt-{source_id}", "signals.receipt",
                         {"delivery_id": source_id, "state": "received"})

        if kind == "strategy":
            current = ctx.get("current_strategy_id")
            if payload.get("keep_current") and current:
                self._notes[delivery_id] = str(payload.get("rationale") or summary)
                actions.append(f"strategy_kept:{current}")
            else:
                # Engine-owned id: two leads (or two attempts) can never overwrite each other.
                obj_rev = int(ctx.get("objective_revision", 1) or 1)
                round_no = int(ctx.get("strategy_round", 0) or 0)
                strat_id = f"strat-o{obj_rev}-r{round_no}-{_short_hash(delivery_id)}"
                branches = list(payload.get("branches") or [])
                tasks = ((snapshot.get("research") or {}).get("tasks") or {})
                try:
                    retire = set(payload.get("retire_task_ids") or [])
                    self._ordered_strategy_branches(strat_id, branches, tasks, retire)
                    if self._quadron_target(snapshot):
                        self._validate_parallel_branches(branches, tasks, retire)
                except ValueError as exc:
                    raise ContractError(f"invalid strategy branches: {exc}") from exc
                self._submit(agent_p, f"prop-strat-{strat_id}", "research.propose_strategy", {
                    "strategy_id": strat_id,
                    "bottleneck": str(payload.get("bottleneck", "Primary bottleneck")),
                    "baseline": str(payload.get("baseline", "Initial baseline")),
                    "solution_layers": list(payload.get("solution_layers") or []),
                    "acceptance_checks": payload.get("acceptance_checks") or [],
                    "branches": branches,
                    "assumptions": [str(a) for a in (payload.get("assumptions") or [])],
                    "owner_questions": [str(q) for q in (payload.get("owner_questions") or [])],
                    "retire_task_ids": [str(t) for t in (payload.get("retire_task_ids") or [])],
                    "activate_task_ids": [str(t) for t in (payload.get("activate_task_ids") or [])],
                    "strategy_round": round_no, "objective_revision": obj_rev,
                    **({"revises": str(current)} if current else {}),
                    **({"rationale": str(payload["rationale"])} if payload.get("rationale") else {}),
                    **({"role_decisions": payload["role_decisions"]} if payload.get("role_decisions")
                       and org_roles.can_propose(((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_p["id"]) or {}) else {}),
                })
                actions.append(f"strategy_proposed:{strat_id}")

        if kind == "review" and ctx.get("strategy_ids") is not None:
            actions.extend(self._apply_strategy_review(snapshot, ctx, agent_p, payload, summary, delivery_id))

        if kind == "context" and ctx.get("stage_id"):
            self._submit(self.owner_principal, f"stage-dig-{ctx['stage_id']}-{ctx['part']}", "dispatch.stage_digest", {
                "stage_id": ctx["stage_id"], "part": int(ctx["part"]),
                "digest": str(payload.get("digest") or "").strip() or "(acknowledged)"})
            actions.append(f"context_part_received:{ctx['stage_id']}:{ctx['part']}")

        if kind == "task" and ctx.get("assignment_id"):
            fetch_req = payload.get("fetch_context")
            if isinstance(fetch_req, Mapping):
                actions.extend(self._request_context_page(snapshot, record, agent_p, fetch_req))
            else:
                actions.extend(self._apply_task_result(snapshot, ctx, agent_p, payload, summary, delivery_id, replied_at=replied_at))
                actions.extend(self._apply_initiative(agent_p, payload, delivery_id, parent_task_id=ctx.get("task_id")))

        help_req = payload.get("help_request")
        if isinstance(help_req, dict) and help_req.get("question"):
            hid = f"help-{_short_hash(delivery_id, help_req.get('question'))}"  # engine-owned id
            tid = str(help_req.get("task_id") or ctx.get("task_id") or "")
            if tid or conversational_reply:
                try:
                    self._submit(agent_p, f"hreq-{hid}", "research.request_help", {
                        "help_id": hid, "task_id": tid or None,
                        "capabilities": list(help_req.get("capabilities") or []),
                        "question": str(help_req["question"]),
                        **({"target_agent": help_req["target_agent"]} if help_req.get("target_agent") else {}),
                    })
                    actions.append(f"help_requested:{hid}")
                except (ValueError, KeyError) as exc:
                    actions.append(f"help_request_rejected:{hid}:{exc}")

        if kind == "help" and ctx.get("help_id"):
            hid = str(ctx["help_id"])
            outcome = str(payload["outcome"])
            updates = [(f"hrep-{hid}-{_short_hash(delivery_id)}", "research.reply_help", {
                "help_id": hid, "outcome": outcome, "text": summary or "Help reply provided.",
                "evidence": list(payload.get("evidence") or []),
            })]
            request = ((snapshot.get("research") or {}).get("help_requests") or {}).get(hid) or {}
            if outcome == "answered" and (request.get("scope") == "general" or record.get("transport_identity") == "codex_peer"):
                recipient = str(request.get("requester_id") or "")
                if recipient in ((snapshot.get("sessions") or {}).get("agents") or {}):
                    answer_id = f"help-answer-{_short_hash(delivery_id)}"
                    updates.append((answer_id, "signals.publish", {
                        "message_id": answer_id, "recipients": [recipient],
                        "subject": f"Answer to {hid}", "kind": "say", "origin": "agent_message", "priority": 70,
                        "content": {"text": f"{summary or 'Help reply provided.'}\n"
                                            f"After checking the answer, reply RESOLVED: {hid} or UNRESOLVED: {hid}."},
                    }))
            self._submit_many(agent_p, updates)
            actions.append(f"help_replied:{hid}:{outcome}")
            if len(updates) > 1:
                actions.append(f"peer_message_published:{answer_id}")
        if conversational_reply:
            for item in payload.get("help_resolutions") or []:
                if not isinstance(item, dict) or not item.get("help_id") or item.get("resolution") not in {"resolved", "unresolved"}:
                    continue
                try:
                    self._resolve_help(self._snapshot(), agent_p, item, actions)
                except (KeyError, ValueError, PermissionError) as exc:
                    actions.append(f"help_resolution_rejected:{item['help_id']}:{exc}")

        if kind == "review" and ctx.get("result_id"):
            actions.extend(self._apply_review(snapshot, ctx, agent_p, payload, summary, delivery_id))

        if kind == "review" and ctx.get("final_check_id"):
            decision = str(payload.get("decision", "revise"))
            check_id = str(ctx["final_check_id"])
            if decision == "accept" and any(gap["severity"] == "high" for gap in harmony.detect_epistemic_gaps(self._snapshot())):
                actions.append(f"final_review_acceptance_blocked:{check_id}:open_epistemic_gap")
            elif decision == "accept":
                prior_accepts = [r for r in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
                                 if isinstance(r, Mapping) and r.get("dispatch_kind") == "review"
                                 and r.get("dispatch_id") != delivery_id and r.get("status") == "replied"
                                 and (r.get("context") or {}).get("final_check_id") == check_id
                                 and (r.get("context") or {}).get("final_basis") == ctx.get("final_basis")
                                 and any(str(a).startswith(("final_review_positive_pending:", f"final_review_accepted:{check_id}"))
                                         for a in r.get("actions") or [])]
                required = 2 if harmony.classify_risk_tier("review", ctx, payload) == "tier2_high" else 1
                if len({str(r.get("agent_id")) for r in prior_accepts} | {agent_id}) >= required:
                    self._submit(agent_p, f"vchk-{check_id}-{_short_hash(delivery_id)}", "research.verify_check", {
                        "check_id": check_id,
                        "evidence_refs": [f"final_review:{delivery_id}"] + [f"check:{c}" for c in ctx.get("verified_checks") or []],
                        "note": str(payload.get("critique") or summary),
                    })
                    actions.append(f"final_review_accepted:{check_id}")
                else:
                    actions.append(f"final_review_positive_pending:{check_id}")
            else:
                actions.append(f"final_review_{decision}:{check_id}")
                actions += self._open_final_followup(ctx, payload, check_id)

        if kind == "synthesis":
            syn_id = f"syn-{_short_hash(delivery_id)}"
            hyp = str(payload["hypothesis"])
            pred = str(payload.get("discriminating_prediction", "Test combined hypothesis"))
            self._submit(agent_p, f"kclaim-{syn_id}", "knowledge.claim", {
                "claim_id": f"claim-{syn_id}", "revision": 1, "claim_kind": "hypothesis", "status": "proposed",
                "text": self._fit(f"{hyp} | Rival: {payload.get('rival_explanation', 'none')} | Prediction: {pred}", 3000,
                                  f"task T-test-{syn_id} and synthesis dispatch {delivery_id}"),
                "uncertainty": {"level": "moderate", "basis": "Cross-domain synthesis awaiting discriminating test."},
            })
            self._submit(self.owner_principal, f"open-syntest-{syn_id}", "research.open", {
                "task_id": f"T-test-{syn_id}", "title": f"Discriminating test for {syn_id}",
                "objective": f"{payload.get('cheapest_test', pred)}\nHypothesis: {hyp}\nDiscriminating prediction: {pred}",
                "required_capabilities": list(payload.get("required_capabilities") or []),
                "require_independent_review": True,
            })
            actions.append(f"synthesis_opened_test:T-test-{syn_id}")
        if kind == "synthesis" and ctx.get("link_keys") is not None:
            # Only an answered synthesis marks its inputs as covered; a timeout re-triggers it.
            self._submit(self.owner_principal, f"dsyn-{_short_hash(delivery_id)}", "dispatch.record_synthesis",
                         {"dispatch_id": delivery_id, "link_keys": list(ctx.get("link_keys") or [])})

        if kind == "audit" and ctx.get("case_id"):
            case_id = str(ctx["case_id"])
            resp_type = str(payload["response_type"])
            self._submit(agent_p, f"audresp-{case_id}-{_short_hash(delivery_id)}", "supervision.audit_respond", {
                "case_id": case_id, "response_type": resp_type,
                "text": summary or "Audit response submitted.",
                "evidence_refs": list(payload.get("evidence_refs") or []),
            })
            actions.append(f"audit_responded:{case_id}:{resp_type}")

        if kind == "owner_message" and ctx.get("source_delivery_id"):
            source_id = str(ctx["source_delivery_id"])
            receipt = str(payload.get("receipt") or payload.get("summary") or summary or "").strip()
            self._submit(self.owner_principal, f"owner-receipt-{_short_hash(delivery_id)}", "signals.outbound_record", {
                "source_delivery_id": source_id, "status": "receipt", "dispatch_id": delivery_id,
                "detail": receipt[:500],
            })
            self._submit(agent_p, f"sig-receipt-{source_id}", "signals.receipt",
                         {"delivery_id": source_id, "state": "received"})
            actions.append(f"owner_message_receipt:{source_id}")

        if kind in {"incident_recovery", "incident_recovery_review"} and ctx.get("incident_id"):
            live = (((snapshot.get("control") or {}).get("incidents") or {}).get(str(ctx["incident_id"])) or {})
            if str(live.get("status") or "") in {"resolved", "escalated"}:
                # The condition cleared (or the owner took it) while this reply was in flight.
                actions.append(f"incident_reply_superseded:{ctx['incident_id']}:{live.get('status')}")
                return actions

        if kind == "incident_recovery" and ctx.get("incident_id"):
            incident_id = str(ctx["incident_id"])
            proposal = payload.get("recovery_proposal")
            if not isinstance(proposal, (str, dict)) or not proposal:
                raise ContractError("incident diagnosis must include a concrete recovery_proposal")
            live_incident = (((snapshot.get("control") or {}).get("incidents") or {}).get(incident_id) or {})
            subject_task = str(live_incident.get("subject_id")) if live_incident.get("subject_type") == "task" else None
            recovery_actions = self._validate_recovery_actions(snapshot, payload.get("actions"), subject_task=subject_task)
            evidence_refs = list(payload.get("evidence_refs") or [])
            self._submit(self.owner_principal, f"incident-verify-{incident_id}-{_short_hash(delivery_id)}", "control.incident_transition", {
                "incident_id": incident_id, "status": "verifying",
                "action": _fit_doc({"diagnosis": payload.get("diagnosis"), "recovery_proposal": proposal,
                                    "verification_plan": payload.get("verification_plan"), "dispatch_id": delivery_id,
                                    "actions": recovery_actions}, keep=("actions", "dispatch_id")),
                "evidence_refs": evidence_refs,
            })
            reviewers = self._rank(snapshot, "review", now=self._now(), family="recovery",
                                             exclude={agent_id, str(ctx.get("owner_id") or "")},
                                             seed_key=f"incident:{incident_id}:{delivery_id}")
            if self.ports.get("quadron_parallel_target"):
                reviewers = self._local_candidates(snapshot, reviewers)
            if not reviewers:
                self._submit(self.owner_principal, f"incident-wait-reviewer-{incident_id}-{_short_hash(delivery_id)}", "control.incident_transition", {
                    "incident_id": incident_id, "status": "waiting", "action": "no independent recovery reviewer available",
                })
                self._blocked[f"incident:{incident_id}"] = "diagnosis recorded; waiting for an independent recovery reviewer"
            else:
                reviewer = reviewers[0]
                instruction = (
                    f"Independently review this proposed incident recovery. Check the diagnosis against evidence, "
                    f"safety boundaries, and whether the verification plan can establish success. "
                    f"{plain.contract('incident_recovery_review')}\n"
                    f"Incident {incident_id}\nDiagnosis: {payload.get('diagnosis')}\nRecovery: {proposal}\n"
                    f"Verification: {payload.get('verification_plan')}\n"
                    + (f"Steps (run in order, all or nothing):\n{recovery.describe(recovery_actions)}\n" if recovery_actions else "")
                    + (f"Evidence: {', '.join(map(str, evidence_refs))}\n" if evidence_refs else "")
                )
                self._dispatch_to_agent(
                    snapshot, agent_id=str(reviewer["id"]), role=self._briefing_role(reviewer, preferred="independent_critic"),
                    subject=f"Independent recovery review {incident_id}", instruction=instruction,
                    dispatch_kind="incident_recovery_review", context_meta={"incident_id": incident_id,
                    "diagnosis_dispatch_id": delivery_id, "diagnoser_id": agent_id},
                    family="recovery", priority=95,
                    briefing_args={"agent_id": reviewer["id"], "role": self._briefing_role(reviewer, preferred="independent_critic")},
                )
                actions.append(f"incident_recovery_review_dispatched:{incident_id}->{reviewer['id']}")
            actions.append(f"incident_diagnosis_recorded:{incident_id}")

        if kind == "incident_recovery_review" and ctx.get("incident_id"):
            incident_id = str(ctx["incident_id"])
            decision = str(payload.get("decision") or "challenge")
            if decision not in {"accept", "challenge"}:
                raise ContractError("incident recovery review decision must be accept or challenge")
            next_status = "recovering" if decision == "accept" else "waiting"
            live = (((snapshot.get("control") or {}).get("incidents") or {}).get(incident_id) or {})
            last_action = next((h.get("action") for h in reversed(live.get("history") or [])
                                if isinstance(h, Mapping) and h.get("status") == "verifying"), "")
            try:
                proposal_doc = json.loads(last_action) if last_action else {}
            except ValueError:
                proposal_doc = {}
            if proposal_doc.get("dispatch_id") != ctx.get("diagnosis_dispatch_id"):
                raise StaleContext("the recovery review refers to a superseded diagnosis")
            reviewed_actions = [op for op in (proposal_doc.get("actions") or []) if isinstance(op, Mapping)]
            has_actions = bool(reviewed_actions)
            if decision == "accept" and (snapshot.get("control") or {}).get("mode") != "running":
                # Never act on the organization while it is paused or stopped; the accepted
                # proposal is recorded and the incident is reconsidered after resume.
                decision, next_status = "deferred", "waiting"
            review_tag = _short_hash(incident_id, delivery_id)
            subject_task = str(live.get("subject_id")) if live.get("subject_type") == "task" else None
            evidence_refs = list(payload.get("evidence_refs") or [])
            review_cmd_id = f"incident-reviewed-{incident_id}-{_short_hash(delivery_id)}"
            if decision == "accept" and has_actions:
                # Approval transition AND every compiled ledger step commit in ONE SQLite transaction:
                # a crash or state drift can never leave the incident "recovering" without its program.
                try:
                    compiled_cmds, opened_ids, labels = recovery.compile_program(
                        self._snapshot(), reviewed_actions, tag=review_tag, incident_id=incident_id,
                        subject_task=subject_task,
                    )
                    replan = [str(op.get("concern")) for op in reviewed_actions if op.get("op") == "revise_strategy"]
                    prog_digest = recovery.program_digest(compiled_cmds)
                    transition_doc = {
                        "decision": decision, "critique": payload.get("critique"),
                        "review_dispatch_id": delivery_id, "program_id": review_tag,
                        "program_digest": prog_digest, "execution_state": "applied",
                        "steps": [str(op.get("op")) for op in reviewed_actions],
                        "labels": labels, "recovery_task_id": None, "recovery_task_ids": opened_ids,
                        **({"replan": replan} if replan else {}),
                    }
                    batch: list[tuple[str, str, dict[str, Any]]] = [
                        (review_cmd_id, "control.incident_transition", {
                            "incident_id": incident_id, "status": "recovering",
                            "action": _fit_doc(transition_doc, keep=(
                                "decision", "review_dispatch_id", "program_id", "program_digest",
                                "execution_state", "steps", "labels", "recovery_task_ids", "replan",
                            )),
                            "evidence_refs": evidence_refs,
                        }),
                        *compiled_cmds,
                    ]
                    self._submit_many(self.owner_principal, batch)
                    actions.extend(f"incident_action:{incident_id}:{label}" for label in labels)
                except (recovery.ProgramError, ValueError, KeyError, PermissionError) as exc:
                    self._error(f"incident {incident_id} recovery program", exc)
                    fail_doc = {
                        "decision": decision, "critique": payload.get("critique"),
                        "review_dispatch_id": delivery_id, "program_id": review_tag,
                        "execution_state": "failed",
                        "steps": [str(op.get("op")) for op in reviewed_actions],
                        "error": f"{type(exc).__name__}: {exc}"[:400],
                    }
                    self._submit(self.owner_principal, f"incident-failed-{incident_id}-{_short_hash(delivery_id)}",
                                 "control.incident_transition", {
                                     "incident_id": incident_id, "status": "waiting",
                                     "action": _fit_doc(fail_doc, keep=(
                                         "decision", "review_dispatch_id", "program_id",
                                         "execution_state", "steps", "error",
                                     )),
                                     "evidence_refs": evidence_refs,
                                 })
                    actions.append(f"incident_program_failed:{incident_id}:{type(exc).__name__}")
            elif decision == "accept":
                recovery_task_id = f"T-rec-{review_tag}"
                proposal = proposal_doc.get("recovery_proposal") or live.get("summary") or "Recover the organization from this incident"
                plan = proposal_doc.get("verification_plan") or "the incident detector no longer fires"
                transition_doc = {
                    "decision": decision, "critique": payload.get("critique"),
                    "review_dispatch_id": delivery_id, "program_id": review_tag,
                    "execution_state": "applied", "recovery_task_id": recovery_task_id, "recovery_task_ids": [],
                }
                batch = [
                    (review_cmd_id, "control.incident_transition", {
                        "incident_id": incident_id, "status": "recovering",
                        "action": _fit_doc(transition_doc, keep=(
                            "decision", "review_dispatch_id", "program_id", "execution_state",
                            "recovery_task_id", "recovery_task_ids",
                        )),
                        "evidence_refs": evidence_refs,
                    }),
                    (f"open-{recovery_task_id}", "research.open", {
                        "task_id": recovery_task_id,
                        "title": f"Recovery for incident {incident_id}"[:200],
                        "objective": self._fit(
                            f"Carry out this independently reviewed recovery for incident {incident_id} "
                            f"({live.get('issue_kind')}): {json.dumps(proposal, ensure_ascii=False) if not isinstance(proposal, str) else proposal}\n"
                            f"Verification: {plan}. Do not alter QUAD policy, credentials or protected runtime files.",
                            3000, f"incident {incident_id} history"),
                    }),
                ]
                self._submit_many(self.owner_principal, batch)
                actions.append(f"incident_recovery_task_opened:{incident_id}:{recovery_task_id}")
            else:
                self._submit(self.owner_principal, review_cmd_id, "control.incident_transition", {
                    "incident_id": incident_id, "status": next_status,
                    "action": json.dumps({"decision": decision, "critique": payload.get("critique"),
                                          "review_dispatch_id": delivery_id, "recovery_task_id": None,
                                          "recovery_task_ids": []}, ensure_ascii=False)[:3000],
                    "evidence_refs": evidence_refs,
                })
                if decision == "deferred":
                    self._blocked[f"incident:{incident_id}"] = "accepted recovery deferred: project not running"
                else:
                    self._blocked[f"incident:{incident_id}"] = "recovery proposal challenged; a new bounded diagnosis follows"
            actions.append(f"incident_recovery_reviewed:{incident_id}:{decision}")
        return actions

    @staticmethod
    def _validate_contract(kind: Any, payload: Mapping[str, Any], ctx: Mapping[str, Any],
                           *, snapshot: Mapping[str, Any] | None = None,
                           manifest: Mapping[str, Any] | None = None) -> None:
        """Required fields, evidence integrity, and deterministic semantic commitment checks."""
        if kind == "strategy" and not payload.get("acceptance_checks") and not (payload.get("keep_current") and ctx.get("current_strategy_id")):
            raise ContractError("strategy reply lacks acceptance_checks (or `keep_current` for a reassessment)")
        if kind == "review" and ctx.get("strategy_ids") is not None and payload.get("decision") == "accept":
            options = set(ctx.get("strategy_ids") or []) | ({ctx["current_strategy_id"]} if ctx.get("current_strategy_id") else set())
            if (payload.get("strategy_id") and str(payload.get("strategy_id")) not in options) or (len(options) != 1 and str(payload.get("strategy_id") or "") not in options):
                raise ContractError(f"an accepting strategy review must name `strategy_id`, one of {sorted(options)}")
        if kind == "task" and payload.get("status") not in {"complete", "partial", "failed", "blocked"}:
            raise ContractError("task reply lacks a valid status (complete|partial|failed|blocked)")
        if kind == "review" and payload.get("decision") not in {"accept", "revise", "challenge"}:
            raise ContractError("review reply lacks a valid decision (accept|revise|challenge)")
        rstate = (snapshot or {}).get("research") or {}
        task = (rstate.get("tasks") or {}).get(ctx.get("task_id")) or {}
        reviewed = (rstate.get("results") or {}).get(ctx.get("result_id")) or {}
        try:
            if kind == "task" and task.get("prerequisite"):
                research.validate_prerequisite_outcome(snapshot or {}, payload["status"], payload.get("prerequisite_outcome"),
                                                       payload.get("evidence", []))
            if kind == "review" and payload["decision"] == "accept" and reviewed.get("prerequisite_outcome"):
                ack = payload.get("semantic_ack")
                verification = ack.get("verification_plan") if isinstance(ack, Mapping) else None
                research.validate_prerequisite_review(snapshot or {}, reviewed["prerequisite_outcome"], verification,
                                                      payload.get("evidence", []))
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
        if kind == "help" and payload.get("outcome") not in {"answered", "failed"}:
            raise ContractError("help reply lacks a valid outcome (answered|failed)")
        if kind == "synthesis" and not payload.get("hypothesis"):
            raise ContractError("synthesis reply lacks a hypothesis")
        if kind == "audit" and payload.get("response_type") not in {"evidence_ref", "reproduction", "justified_method_change", "honest_blocker"}:
            raise ContractError("audit reply lacks a valid response_type")
        if kind == "context":
            part = payload.get("part")
            if isinstance(part, bool) or not isinstance(part, int) or part != ctx.get("part"):
                raise ContractError(f"context reply must acknowledge part {ctx.get('part')}")
            if ctx.get("digest_required") and (not isinstance(payload.get("digest"), str) or not payload["digest"].strip()):
                raise ContractError("context reply lacks a digest")
            if (ctx.get("digest_required") and ctx.get("_part_text")
                    and not plain.digest_grounded(str(payload.get("digest") or ""), str(ctx["_part_text"]))):
                raise ContractError(plain.DIGEST_UNGROUNDED)
        deep_completion = kind == "task" and ctx.get("deep_research") and payload["status"] == "complete"
        deep_acceptance = kind == "review" and ctx.get("deep_research_review") and payload["decision"] == "accept"
        if deep_completion:
            for field, verb in (("comparison", "COMPARE"), ("falsifier", "FALSIFY")):
                value = payload.get(field)
                if not isinstance(value, str) or not 0 < len(value.strip()) <= 480:
                    raise ContractError(f"DONE requires one substantive {verb} line within 480 characters")
        if deep_acceptance:
            ack = payload.get("semantic_ack")
            checked = ack.get("verification_plan") if isinstance(ack, Mapping) else None
            if not isinstance(checked, str) or not checked.strip():
                raise ContractError("ACCEPT requires VERIFY: <what was independently checked and observed>")
        if ((kind == "task" and payload.get("evidence") is not None) or deep_completion or deep_acceptance):
            ev_ok, ev_issues = harmony.validate_evidence_entries(
                snapshot or {}, payload.get("evidence", []), require_nonempty=bool(deep_completion or deep_acceptance),
            )
            if not ev_ok:
                raise ContractError("invalid evidence: " + "; ".join(ev_issues))
        if kind == "task" and ("influenced_by" in payload or payload.get("revision_reason") is not None):
            research_state = (snapshot or {}).get("research") or {}
            try:
                sources = research._influences(research_state, payload.get("influenced_by"),
                                               str((manifest or {}).get("agent_id") or ""))
                if sources or payload.get("revision_reason") is not None:
                    research._required_text(payload.get("revision_reason"), "revision_reason")
            except (ValueError, KeyError) as exc:
                raise ContractError(f"invalid peer influence: {exc}") from exc
        sem_ok, sem_issues = harmony.verify_semantic_commitment(str(kind or ""), payload, ctx, manifest)
        if not sem_ok:
            raise ContractError("semantic commitment check failed: " + "; ".join(sem_issues))

    def _apply_task_result(self, snapshot: dict[str, Any], ctx: dict[str, Any], agent_p: dict[str, Any],
                           payload: dict[str, Any], summary: str, delivery_id: str,
                           *, replied_at: datetime | None = None) -> list[str]:
        actions: list[str] = []
        agent_id = agent_p["id"]
        assignment_id = str(ctx["assignment_id"])
        task_id = str(ctx["task_id"])
        result_id = f"res-{task_id}-{_short_hash(delivery_id)}"  # engine-owned: agents cannot collide ids
        status = str(payload["status"])
        # Evidence is what the agent cites; the engine never invents it (an empty list is
        # exactly what the completion audit must see).
        evidence_list = list(payload.get("evidence") or [])
        peer_uses = payload.get("peer_uses")
        if isinstance(peer_uses, list) and "influenced_by" not in payload:
            allowed = set(ctx.get("offered_peer_results") or ())
            results = (snapshot.get("research") or {}).get("results") or {}
            uses = {}
            for use in peer_uses:
                if not isinstance(use, dict):
                    continue
                rid, reason = use.get("result_id"), use.get("reason")
                if (isinstance(rid, str) and rid in allowed and rid in results
                        and results[rid].get("author_id") != agent_id and isinstance(reason, str) and reason.strip()):
                    uses[rid] = reason.strip()
            if uses:
                payload = {**payload, "influenced_by": list(uses),
                           "revision_reason": "\n".join(f"{rid}: {reason}" for rid, reason in uses.items())}
        source_meta = {}
        if "improvement_patch" in payload:
            bridge = self.ports.get("source_improvement")
            if (bridge is None or ctx.get("source_improvement_replay") != bridge.replay
                    or ctx.get("source_improvement_epoch") != snapshot["control"]["epoch"]
                    or ctx.get("source_improvement_objective_revision") != snapshot["control"]["objective_revision"]
                    or ctx.get("source_improvement_strategy") != snapshot["research"].get("active_strategy_id")
                    or ctx.get("source_improvement_criteria") != snapshot["research"].get("criteria_revision")):
                raise ContractError("protected source improvement is not configured for this dispatch")
            source_meta = {"source_improvement": {**bridge.result_metadata(payload, snapshot), "dispatch_id": delivery_id}}
            evidence_list.append(source_meta["source_improvement"]["artifact"]["id"])
        result_body = {
            "assignment_id": assignment_id, "result_id": result_id, "status": status,
            "summary": summary or f"Result for {task_id}", "evidence": evidence_list,
            **{key: payload[key] for key in ("influenced_by", "revision_reason", "prerequisite_outcome") if key in payload},
            **source_meta,
        }
        try:
            self._submit(agent_p, f"rres-{result_id}", "research.result", result_body, at=replied_at)
        except PermissionError as exc:
            if "lease has expired" not in str(exc):
                raise
            if not self._renew_for_running_time(snapshot, assignment_id, replied_at or self._now()):
                raise LateReply(str(exc)) from exc
            self._submit(agent_p, f"rres-{result_id}", "research.result", result_body)
            actions.append(f"assignment_renewed:{assignment_id}")
        actions.append(f"result_recorded:{result_id}:{status}")
        task = ((snapshot.get("research") or {}).get("tasks") or {}).get(task_id) or {}

        def _part(name: str, fn: Callable[[], None]) -> None:
            # The result is recorded; a malformed optional part must not discard the others.
            try:
                fn()
            except (ValueError, KeyError, OSError) as exc:  # OSError covers PermissionError and Drive I/O
                actions.append(f"part_rejected:{name}:{type(exc).__name__}")
                self._error(f"{name} for {result_id}", exc)

        claim_text = str(payload.get("claim") or summary or f"Finding on {task_id}")
        claim_id = f"claim-{result_id}"
        k_recorded = False
        def _do_knowledge() -> None:
            nonlocal k_recorded
            self._record_claim_and_checkpoint(
                agent_p, claim_id, claim_text, payload, summary,
                task_id, assignment_id, result_id,
                branch_id=task.get("branch_id"), opportunity_id=task.get("opportunity_id"),
            )
            k_recorded = True
        _part("knowledge", _do_knowledge)
        if k_recorded:
            actions.append(f"knowledge_recorded:{claim_id}")

        # A failed attempt is evidence about competence too (failures stay in the denominator).
        # Blocked/partial are not verdicts on the agent and await help or continuation.
        if status == "failed":
            note = self._record_learning(snapshot, record_id=f"fail-{result_id}", agent_id=agent_id, task=task,
                                         assignment_id=assignment_id, accepted=False)
            if note:
                actions.append(note)

        # Answered help for this task: the requester says whether it resolved the blocker,
        # which closes the help loop and is the helper's outcome.
        for item in list(payload.get("help_resolutions") or []):
            if isinstance(item, dict) and item.get("help_id") and item.get("resolution") in {"resolved", "unresolved"}:
                _part(f"help_resolution:{item['help_id']}", lambda item=item: self._resolve_help(snapshot, agent_p, item, actions))

        raw_card = payload.get("card")
        if isinstance(raw_card, dict):
            try:
                # Namespace by result: agent-chosen ids must not collide across results.
                card_id = f"card-{result_id}" + (f"-{raw_card['card_id']}" if raw_card.get("card_id") else "")
                norm = cards.normalize_card({**raw_card, "card_id": card_id, "project": self.project, "author": agent_id})
                lineage = self._synthesis_lineage(snapshot, task_id)
                if lineage:
                    norm["lineage"] = lineage
                self._submit(self.owner_principal, f"dcard-{_short_hash(norm['card_id'])}", "dispatch.record_card", {"card": norm})
                actions.append(f"card_indexed:{norm['card_id']}")
            except ValueError:
                actions.append("card_rejected:invalid")

        for cited_lesson in list(payload.get("applied_lessons") or []):
            try:
                self._submit(self.owner_principal, f"xfr-{result_id}-{cited_lesson}", "expertise.record_transfer", {
                    "agent_id": agent_id, "lesson_id": str(cited_lesson), "target_task_id": task_id,
                    "outcome": "improved" if status == "complete" else "ineffective",
                    "note": f"Applied during {task_id} ({result_id})",
                })
                actions.append(f"expertise_transfer:{cited_lesson}")
            except (KeyError, ValueError):
                actions.append(f"expertise_transfer_rejected:{cited_lesson}")

        exp_job = payload.get("experiment_job")
        mode = (snapshot.get("control") or {}).get("mode", "paused")
        if mode == "running" and isinstance(exp_job, dict) and self.ports.get("drive") and self.ports.get("artifact_store"):
            _part("experiment_job", lambda: self._submit_experiment(exp_job, agent_id, task_id, result_id, actions))
        return actions

    def _renew_for_running_time(self, snapshot: dict[str, Any], assignment_id: str, replied_at: datetime) -> bool:
        """Renew a wall-clock-expired lease when the reply came within its running-time grant."""
        asgn = ((snapshot.get("research") or {}).get("assignments") or {}).get(assignment_id)
        if not isinstance(asgn, dict) or asgn.get("status") != "active":
            return False
        until, assigned = _parse(asgn.get("lease_until")), _parse(asgn.get("assigned_at"))
        if until is None or assigned is None:
            return False
        granted = float(asgn.get("lease_granted_s") or (until - assigned).total_seconds())
        used = adaptive.running_elapsed(snapshot, _iso(assigned), replied_at)
        if used >= granted:
            return False
        now = self._now()
        new_until = now + timedelta(seconds=max(60.0, granted - used))
        self._submit(self.owner_principal, f"renew-{assignment_id}-{_short_hash(_iso(new_until))}", "research.renew_assignment",
                     {"assignment_id": assignment_id, "lease_until": _iso(new_until), "reason": "reply within running-time lease",
                      "granted_s": granted})
        return True

    def _record_claim_and_checkpoint(self, agent_p: dict[str, Any], claim_id: str, claim_text: str, payload: Mapping[str, Any],
                                     summary: str, task_id: str, assignment_id: str, result_id: str,
                                     *, branch_id: str | None = None, opportunity_id: str | None = None) -> None:
        scope_meta = {
            "task_id": task_id,
            "assignment_id": assignment_id,
            **({"branch_id": str(branch_id)} if branch_id else {}),
            **({"opportunity_id": str(opportunity_id)} if opportunity_id else {}),
        }
        uncertainty = payload.get("uncertainty")
        if isinstance(uncertainty, str):
            uncertainty = {"level": "unknown", "basis": uncertainty.strip()[:500]} if uncertainty.strip() else None
        self._submit(agent_p, f"kclaim-{claim_id}", "knowledge.claim", {
            "claim_id": claim_id, "revision": 1, "claim_kind": "claim", "status": "proposed",
            "text": self._fit(claim_text, 3000, f"research result {result_id}"),
            "uncertainty": uncertainty or {"level": "moderate", "basis": "Single branch report pending independent review."},
            **scope_meta,
        })
        self._submit(agent_p, f"kcp-{result_id}", "knowledge.checkpoint", {
            "checkpoint_id": f"cp-{result_id}", "title": f"Checkpoint for {task_id}",
            "summary": self._fit(summary, 1200, f"research result {result_id}") or f"Completed {task_id}",
            "next_action": str(payload.get("next_action") or "Await independent review or synthesis."),
            "researcher_id": agent_p["id"],
            "failed_methods": list(payload.get("failed_methods") or []),
            **scope_meta,
        })

    def _resolve_help(self, snapshot: dict[str, Any], agent_p: dict[str, Any], item: Mapping[str, Any], actions: list[str]) -> None:
        hid = str(item["help_id"])
        req = ((snapshot.get("research") or {}).get("help_requests") or {}).get(hid) or {}
        self._submit(agent_p, f"hres-{hid}-{len(req.get('resolutions') or [])}", "research.resolve_help", {
            "help_id": hid, "resolution": item["resolution"], **({"note": str(item["note"])} if item.get("note") else {}),
        })
        actions.append(f"help_resolved:{hid}:{item['resolution']}")
        helper = str(((req.get("replies") or [{}])[-1]).get("agent_id") or ((req.get("claims") or [{}])[-1]).get("agent_id") or "")
        task = ((snapshot.get("research") or {}).get("tasks") or {}).get(str(req.get("task_id"))) or {}
        if helper:
            note = self._record_learning(snapshot, record_id=f"help-{hid}-{len(req.get('resolutions') or [])}", agent_id=helper,
                                         task={**task, "task_family": f"help:{adaptive.task_family(task)}"},
                                         assignment_id=None, accepted=item["resolution"] == "resolved")
            if note:
                actions.append(note)

    def _submit_experiment(self, exp_job: Mapping[str, Any], agent_id: str, task_id: str, result_id: str, actions: list[str]) -> None:
        if True:  # noqa: SIM108 - keeps the original block's indentation
            bridge = drive.DriveExperimentBridge(self.ports["drive"], self.ports["artifact_store"])
            inputs_bytes = {str(k): (v.encode("utf-8") if isinstance(v, str) else bytes(v)) for k, v in (exp_job.get("inputs") or {}).items()}
            # The engine owns the job id and derives it from the task and the exact experiment:
            # agent-chosen ids can never collide, and the same experiment repeated in a later
            # turn of the same task collapses into the job already queued (it never runs twice).
            jid = "exp-" + _short_hash(self.project, task_id, json.dumps({
                "command": [str(c) for c in (exp_job.get("command") or [])],
                "outputs": sorted(str(o) for o in (exp_job.get("expected_outputs") or [])),
                "inputs": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(inputs_bytes.items())},
            }, sort_keys=True))
            rev = 1
            inputs_bytes["_quad_origin.json"] = json.dumps({"origin_agent": agent_id, "task_id": task_id, "result_id": result_id}).encode("utf-8")
            try:
                bridge.submit_job(self.project, job_id=jid, revision=rev, inputs=inputs_bytes,
                                  command=list(exp_job.get("command") or []),
                                  expected_outputs=list(exp_job.get("expected_outputs") or []))
            except FileExistsError:
                # Same result replayed after a crash: the job id is deterministic. If the manifest
                # was written the job is queued; otherwise the submit stopped half-way (Drive never
                # overwrites), which the owner must see rather than lose.
                manifest_path = f"jobs/{jid}/r{rev}/job_manifest.json"
                if any(e.get("path") == manifest_path for e in self.ports["drive"].scan(self.project)):
                    actions.append(f"drive_experiment_already_submitted:{jid}@r{rev}")
                    return
                raise PermissionError(f"experiment {jid} has partial inputs on Drive and no manifest")
            actions.append(f"drive_experiment_submitted:{jid}@r{rev}")

    @staticmethod
    def _synthesis_dispatch_for_task(snapshot: dict[str, Any], task_id: str) -> dict[str, Any] | None:
        prefix = "T-test-syn-"
        if not task_id.startswith(prefix):
            return None
        token = task_id[len(prefix):]
        for rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values():
            if isinstance(rec, dict) and rec.get("dispatch_kind") == "synthesis" and _short_hash(rec.get("dispatch_id")) == token:
                return rec
        return None

    def _synthesizer_of(self, snapshot: dict[str, Any], task_id: str) -> str | None:
        rec = self._synthesis_dispatch_for_task(snapshot, task_id)
        return str(rec.get("agent_id")) if rec else None

    def _synthesis_lineage(self, snapshot: dict[str, Any], task_id: str) -> list[str]:
        """Cards a synthesis test task descends from (transitively).

        A test result linking back to its own sources is the outcome of that synthesis, not
        new cross-source information; without lineage, synthesis -> test -> card -> synthesis
        would loop indefinitely.
        """
        prefix = "T-test-syn-"
        if not task_id.startswith(prefix):
            return []
        token = task_id[len(prefix):]
        state = snapshot.get("dispatch") or {}
        ancestors: set[str] = set()
        for rec in (state.get("dispatches") or {}).values():
            if isinstance(rec, dict) and rec.get("dispatch_kind") == "synthesis" and _short_hash(rec.get("dispatch_id")) == token:
                ancestors |= {str(c) for c in (rec.get("context") or {}).get("card_ids") or []}
        for cid in list(ancestors):
            card = (state.get("cards") or {}).get(cid) or {}
            ancestors |= {str(c) for c in card.get("lineage") or []}
        return sorted(ancestors)

    @staticmethod
    def _open_hard_audit(snapshot: dict[str, Any], *, task_id: str = "", assignment_id: str = "") -> bool:
        """A missing-proof audit still open blocks acceptance credit (plan: hard conflicts block)."""
        for audit in ((snapshot.get("supervision") or {}).get("audits") or {}).values():
            if (isinstance(audit, dict) and audit.get("issue_kind") == "unsupported_completion"
                    and audit.get("status") in {"open", "intervened"}
                    and (not task_id and not assignment_id or audit.get("assignment_id") in {task_id, assignment_id})):
                return True
        return False

    def _request_rework(self, snapshot: dict[str, Any], task: Mapping[str, Any], review_id: str, author_id: str) -> list[str]:
        """A non-accepting independent review reopens the work with its critique attached."""
        task_id = str(task.get("id") or "")
        if not task_id or task.get("status") != "awaiting_review":
            return []
        base = adaptive.family_baseline(snapshot, adaptive.task_family(task))["value"]
        cap = adaptive.attempt_cap(snapshot, "task", success_rate=base)
        if len(task.get("rework") or []) >= int(cap["value"]):
            self._blocked[f"rework:{task_id}"] = (f"{len(task.get('rework') or [])} reworks without acceptance; "
                                                 f"needs an owner or strategy decision ({cap['basis']})")
            return [f"rework_exhausted:{task_id}"]
        try:
            self._submit(self.owner_principal, f"rework-{task_id}-{review_id}", "research.request_rework",
                         {"task_id": task_id, "review_id": review_id})
        except ValueError as exc:
            return [f"rework_deferred:{task_id}:{exc}"]
        return [f"rework_requested:{task_id}"]

    def _apply_review(self, snapshot: dict[str, Any], ctx: dict[str, Any], agent_p: dict[str, Any],
                      payload: dict[str, Any], summary: str, delivery_id: str) -> list[str]:
        actions: list[str] = []
        res_id = str(ctx["result_id"])
        rev_id = f"rev-{res_id}-{_short_hash(delivery_id)}"  # engine-owned: agent ids cannot collide
        decision = str(payload.get("decision", "accept"))
        if decision not in {"accept", "revise", "challenge"}:
            decision = "revise"
        critique = str(payload.get("critique") or summary or "Independent review recorded.")
        result = ((snapshot.get("research") or {}).get("results") or {}).get(res_id) or {}
        source_meta = result.get("source_improvement")
        source_binding = {}
        if source_meta:
            from .fingerprint import digest
            if ctx.get("improvement_binding") != digest(source_meta):
                raise ContractError("independent review did not receive the exact source candidate")
            source_binding = {"improvement_binding": ctx["improvement_binding"], "improvement_review_dispatch": delivery_id}
        prerequisite = result.get("prerequisite_outcome")
        ack = payload.get("semantic_ack")
        verification = ack.get("verification_plan") if isinstance(ack, Mapping) else None
        self._submit(agent_p, f"rrev-{rev_id}", "research.review", {
            "review_id": rev_id, "result_id": res_id, "decision": decision, "critique": critique,
            "evidence": list(payload.get("evidence") or ([] if prerequisite else [f"review:{rev_id}"])),
            **({"verification": verification} if prerequisite and verification else {}),
            **source_binding,
        })
        actions.append(f"review_recorded:{rev_id}:{decision}")
        if source_meta:
            # The review authorizes evaluation; it is not objective performance evidence.
            return actions
        rstate = snapshot.get("research") or {}
        result = (rstate.get("results") or {}).get(res_id) or {}
        author_id = str(ctx.get("author_id") or result.get("author_id") or "")
        task = (rstate.get("tasks") or {}).get(str(result.get("task_id") or ctx.get("task_id") or "")) or {}
        accepted = decision == "accept"
        earlier = [rv for rv in (rstate.get("reviews") or {}).values() if isinstance(rv, dict) and rv.get("result_id") == res_id]
        if earlier:
            # Another independent verdict already decided this result: keep this one as a recorded
            # second opinion, but it is not new evidence about the author and changes no state.
            actions.append(f"second_opinion_recorded:{res_id}")
            return actions
        if not accepted:
            current_assignment = (rstate.get("assignments") or {}).get(result.get("assignment_id")) or {}
            if (current_assignment.get("assignment_id") in (task.get("assignment_ids") or [])
                    and current_assignment.get("status") == "completed" and current_assignment.get("last_result_id") == res_id):
                actions += self._request_rework(snapshot, task, rev_id, author_id)
        elif author_id and isinstance(payload.get("context_checks"), dict):
            task_disp = self._task_dispatch_for_assignment(snapshot, result.get("assignment_id"))
            if isinstance(task_disp, Mapping):
                shown = set((task_disp.get("parameters") or {}).get("delta_critical_keys") or [])
                checks = payload["context_checks"]
                confirm_keys = [key for key in sorted(shown & checks.keys())
                                if isinstance(checks[key], str) and checks[key].strip()]
                if confirm_keys:
                    self._submit(
                        self.owner_principal, f"cg-rev-{rev_id}", "dispatch.record_comprehension",
                        {"agent_id": author_id, "keys": confirm_keys,
                         "basis": f"reviewer_confirmed:{rev_id}",
                         "dispatch_id": str(task_disp.get("dispatch_id") or "")},
                    )
                    actions.append(f"comprehension_confirmed:{author_id}:{len(confirm_keys)}")
        note = self._record_learning(snapshot, record_id=rev_id, agent_id=author_id, task=task,
                                     assignment_id=result.get("assignment_id"), accepted=accepted,
                                     rework=not accepted, reviewer=agent_p["id"])
        if note:
            actions.append(note)

        # A synthesis is judged by its discriminating test: credit the synthesizer with the
        # independent verdict on that test's result (a proxy until hypotheses get verdicts).
        test_task = str(result.get("task_id") or "")
        if test_task.startswith("T-test-syn-"):
            token = test_task[len("T-test-syn-"):]
            for rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values():
                if isinstance(rec, dict) and rec.get("dispatch_kind") == "synthesis" and _short_hash(rec.get("dispatch_id")) == token:
                    syn_note = self._record_learning(snapshot, record_id=f"syn-{rev_id}", agent_id=str(rec.get("agent_id")),
                                                     task={"task_family": "synthesis"}, assignment_id=None,
                                                     accepted=accepted, reviewer=agent_p["id"])
                    if syn_note:
                        actions.append(syn_note)
                    break

        family = adaptive.task_family(task)
        if author_id and "expertise" in self.runtime.domains:
            lesson_kind = "proven_method" if accepted else "verified_pitfall"
            title = str(payload.get("lesson_title") or f"{'Verified method' if accepted else 'Pitfall'} on {ctx.get('task_id', res_id)}")
            self._submit(agent_p, f"exp-{rev_id}", "expertise.record_lesson", {
                "agent_id": author_id, "lesson_id": f"les-{rev_id}", "lesson_kind": lesson_kind,
                "task_family": family, "title": self._fit(title, 240, f"review {rev_id}"),
                "guidance": self._fit(str(payload.get("lesson_guidance") or critique), 1200, f"review {rev_id}"),
                "conditions": str(payload.get("conditions", family)),
                "keywords": list(payload.get("keywords") or [family]),
                "evidence_refs": [f"review:{rev_id}", f"result:{res_id}"],
                "verified_by": agent_p["id"],
            })
            actions.append(f"expertise_recorded:{author_id}:{lesson_kind}")

        check_id = ctx.get("check_id") or payload.get("verified_check_id")
        check_evidence = [f"review:{rev_id}", f"result:{res_id}"]
        if accepted and check_id and prerequisite and not research.completed_dependency_results(self._snapshot()["research"], task["id"]):
            actions.append(f"progress_check_waiting_for_prerequisite:{check_id}")
            check_id = None
        if accepted and check_id and ctx.get("check_id"):
            fresh_research = self._snapshot()["research"]
            fresh_task = fresh_research["tasks"].get(task.get("id")) or {}
            team_reviews = research.team_required_reviews(fresh_research, fresh_task)
            if team_reviews is not None:
                if fresh_task.get("status") != "completed" or not any(row.get("result_id") == res_id for row, _ in team_reviews):
                    actions.append(f"progress_check_waiting_for_team:{check_id}")
                    check_id = None
                else:
                    check_evidence = [link for row, verdict in team_reviews
                                      for link in ([f"review:{verdict['review_id']}"] if verdict else [])
                                      + [f"result:{row['result_id']}"]]
        if accepted and check_id and self._open_hard_audit(snapshot, task_id=str(result.get("task_id") or ""),
                                                           assignment_id=str(result.get("assignment_id") or "")):
            actions.append(f"progress_check_held_by_audit:{check_id}")
            check_id = None
        if accepted and check_id and not (result.get("evidence") or []):
            # A completion its author never evidenced cannot carry acceptance credit, whatever
            # the audit concluded about the author's honesty.
            actions.append(f"progress_check_requires_evidence:{check_id}")
            check_id = None
        non_final_unmet = {cid for cid, _c in self._unmet_checks(self._snapshot(), final=False)}
        if accepted and check_id and str(check_id) not in non_final_unmet:
            actions.append(f"progress_check_not_credited:{check_id}")
            check_id = None
        if accepted and check_id:
            fresh = self._snapshot()["research"]
            if check_id in (fresh.get("progress_checks") or {}) and not fresh["progress_checks"][check_id].get("verified"):
                try:
                    self._submit(agent_p, f"vchk-{check_id}-{rev_id}", "research.verify_check", {
                        "check_id": str(check_id), "author_id": author_id,
                        "evidence_refs": check_evidence, "note": critique,
                    })
                    actions.append(f"progress_check_verified:{check_id}")
                except ValueError as exc:
                    actions.append(f"progress_check_rejected:{check_id}:{exc}")
        return actions

    # ------------------------------------------------------------------ tick steps

    def _timeout_dispatch(self, snapshot: dict[str, Any], record: Mapping[str, Any], reason: str) -> str:
        did = str(record["dispatch_id"])
        if record.get("route") == "carrier_queue" and self.carrier_queue is not None:
            effect_id = str(record["effect_id"])
            cancelled = self.carrier_queue.cancel_unsent(self.project, delivery_ids=[did], reason=reason)
            previous = {} if cancelled else (self.carrier_queue.get_job_by_effect(self.project, effect_id) or {})
            if (previous.get("drive_reply_only") and not previous.get("sent_at") and previous.get("state") in
                    {"in_flight_send", "uncertain", "in_flight_reconcile"}):
                self._blocked[f"reconcile:{did}"] = "Awaiting evidence for the original delivery before retry"
                return "awaiting_reconciliation"
            if cancelled or (previous.get("state") == "cancelled" and not previous.get("sent_at")):
                self._observe(effect_id, "not_handed_off", {"source": "engine", "reason": reason})
                self._close(did, "not_handed_off", error=f"{dispatch_ledger.QUEUE_DEADLINE_ERROR}: {reason}")
                return "not_handed_off"
        self._close(did, "timed_out", error=reason)
        cb_key = self._breaker_key_for_dispatch(snapshot, did)
        if cb_key:
            self._circuit_breaker.record_failure(cb_key, self._now(), f"dispatch_timed_out:{record.get('dispatch_kind')}")
        return "timed_out"

    def _close_overdue_dispatches(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Censor unanswered dispatches at their adaptive deadline so work is re-routed, not stuck."""
        now = self._now()
        for did, rec in sorted(dispatch_ledger.open_dispatches(snapshot).items()):
            if rec.get("dispatch_kind") == "task":
                continue  # task dispatches end with their assignment lease (see _reclaim_expired_assignments)
            # Deadlines count running time only: a pause is not agent latency.
            if adaptive.running_elapsed(snapshot, str(rec.get("sent_at")), now) < float(rec.get("deadline_s", 0)):
                continue
            outcome = self._timeout_dispatch(snapshot, rec, f"no reply within {float(rec.get('deadline_s', 0)):.0f}s of running time")
            actions.append(f"dispatch_{outcome}:{rec.get('dispatch_kind')}:{did}")

    def _step_drive(self, actions: list[str], *, background: bool = False) -> None:
        """Start (at most) one Drive worker and wait a bounded moment for it.

        A quick scan reports in the same tick. A slow or hung mount only delays Drive work:
        scheduling, replies, timeouts and STOP continue, and the owner sees why Drive is quiet.
        """
        if (self.ports.get("drive_importer") is None and self.ports.get("drive") is None
                and not self.ports.get("quadron_drive_results")):
            return
        with self._state_lock:
            done, self._drive_actions = self._drive_actions, []
        actions.extend(done)
        thread = self._drive_thread
        if thread is not None and thread.is_alive():
            started = self._drive_started_at
            age = (self._now() - started).total_seconds() if started else 0.0
            if age >= self.drive_slow_after_seconds:
                self._blocked["drive_scan"] = (f"Drive folder work running for {age:.0f}s (slow or unreachable mount); "
                                               "other work continues")
            return
        if background and time.monotonic() < self._next_bulk_drive_scan:
            return
        if background:
            self._next_bulk_drive_scan = time.monotonic() + max(2.0, self.poll_interval_seconds)

        def work() -> None:
            out: list[str] = []
            try:
                if not background:
                    self._run_isolated("quadron_result_collection", lambda: self._publish_quadron_result_collection(out))
                    self._run_isolated("quadron_drive_results", self._read_quadron_drive_replies)
                self._run_isolated("drive_publication", lambda: self._publish_drive_memory(out))
                self._run_isolated("drive_pump", lambda: self._pump_drive(out))
                if self.ports.get("drive_ingestor") is not None:
                    from .drive_runtime import pump_drive_ingest

                    self._run_isolated("drive_outbox", lambda: pump_drive_ingest(self, out))
                self._run_isolated("drive_experiments", lambda: self._run_pending_drive_experiments(self._snapshot(), out))
            finally:
                with self._state_lock:
                    self._drive_actions.extend(out)

        self._drive_started_at = self._now()
        thread = threading.Thread(target=work, name="quad-drive", daemon=True)
        self._drive_thread = thread
        thread.start()
        if background:
            return
        # Jobs inside wait up to 1 s for short experiments; allow that plus scan time, bounded.
        thread.join(timeout=max(0.0, min(2.5, self.poll_interval_seconds + 0.5)))
        if not thread.is_alive():
            with self._state_lock:
                done, self._drive_actions = self._drive_actions, []
            actions.extend(done)

    def _publish_quadron_result_collection(self, actions: list[str]) -> None:
        if not self.ports.get("quadron_drive_results") or self.carrier_queue is None:
            return
        receipts = getattr(self.carrier_queue, "drive_reply_receipts", None)
        if not callable(receipts):
            return

        def report(view: dict[str, Any]) -> None:
            with self._state_lock:
                self._quadron_result_view = view

        published = []
        def load_receipts(project):
            rows = receipts(project)
            published.extend({"delivery_id": r["delivery_id"], "collected_at": r["collected_at"]} for r in rows)
            return rows
        notified = False
        def local_ready(view: dict[str, Any]) -> None:
            nonlocal notified
            report(view)
            try:
                self._notify_quadron_reader(view, published)
                notified = True
            except Exception as exc:
                self._error("local Quadron reader notification", exc)

        previous = self._quadron_result_view
        view = quadron_result_collection.publish_result_collection(
            Path(self.runtime.db_path).parent, self.project, load_receipts, drive=self.ports.get("drive"), on_local=local_ready,
        )
        report(view)
        if not notified and view.get("count") and view.get("path"):
            self._notify_quadron_reader(view, published)
        if view.get("changed") or view.get("location") != previous.get("location"):
            actions.append(f"quadron_result_collection:{view['location']}:{view['count']}")

    def _notify_quadron_reader(self, view: Mapping[str, Any], published: list[dict]) -> None:
        if self.ports.get("shared_research"):
            return
        snapshot = self._snapshot()
        control_state = snapshot.get("control") or {}
        if control_state.get("mode") != "running":
            return
        signals = snapshot.get("signals") or {}
        roster = (snapshot.get("sessions") or {}).get("agents") or {}
        unavailable = self._luna_relay_agents() | self._outside_launch_team(snapshot)
        approval_waits = set(self.ports.get("codex_approval_waits", list)())
        unavailable.update(approval_waits)
        unavailable.update(row.get("agent_id") for row in dispatch_ledger.open_dispatches(snapshot).values())
        unavailable.update(row.get("agent_id") for row in dispatch_ledger.open_stages(snapshot).values())
        candidates = [aid for aid, agent in roster.items() if org_roles.agent_class(agent) in {"luna","sol"} and aid not in unavailable
                      and sessions.is_eligible(agent, now=self._now(), require_endpoint=True)[0]]
        if not candidates:
            return
        preferred = self.ports.get("quadron_result_reader_agent")
        candidates.sort(key=lambda aid:(aid != preferred, org_roles.agent_class(roster[aid]) != "sol", aid))
        if self._result_batches is None:
            self._result_batches = result_batches.ResultBatches(Path(self.runtime.db_path))

        busy, repair, inactive, confirmed_unsent, completed_without_review = set(), set(), set(), set(), set()
        source_index = (snapshot.get("dispatch") or {}).get("source_index") or {}
        outbound = signals.get("outbound") or {}
        staged_sources = {(row.get("context") or {}).get("source_delivery_id")
                          for row in ((snapshot.get("dispatch") or {}).get("stages") or {}).values()}
        for source_id, delivery in (signals.get("deliveries") or {}).items():
            message_id = str(delivery.get("message_id") or "")
            if not message_id.startswith("quad-result-"):
                continue
            group = message_id.removesuffix("-format")
            entry = source_index.get(source_id) or {}
            status = entry.get("status")
            outbound_status = (outbound.get(source_id) or {}).get("status")
            if (message_id == group and source_id not in staged_sources and group + "-format" not in signals.get("messages", {})
                    and ((entry.get("queue_deadline") and status == "not_handed_off")
                         or (not entry and outbound_status == "invalid_recipient"))):
                confirmed_unsent.add(group)
            elif status in {"rejected", "replied"}:
                # Invalid decisions are rejected before an owner-message receipt can be committed.
                (repair if message_id == group else completed_without_review).add(group)
            elif (status in {"uncertain", "timed_out", "late", "stale_generation"} or entry.get("queue_deadline")
                  or (outbound.get(source_id) or {}).get("status") in {"uncertain", "undelivered", "invalid_recipient"}):
                # Preserve the unresolved group and its member IDs. Other groups can use the reader.
                inactive.add(group)
            elif delivery.get("state") == "pending" or status == "open":
                busy.add(delivery.get("recipient"))
        batches = self._result_batches.prepare(self.project, published, candidates, now=self._now(),
                                              finished=self._objective_closed(snapshot), inactive=inactive,
                                              confirmed_unsent=confirmed_unsent,
                                              completed_without_review=completed_without_review)
        def still_running(db: Any) -> None:
            current = self._working_snapshot_tx(db).get("control") or {}
            if current.get("mode") != "running" or current.get("epoch") != control_state.get("epoch"):
                raise PermissionError("Project changed before result notification")
        for identifier, reader, deliveries in batches:
            if self._command_exists(identifier):
                if identifier not in repair:
                    continue
                identifier += "-format"
            if reader in busy or reader not in candidates or self._command_exists(identifier):
                continue
            self._submit_many(self.owner_principal, [(identifier, "signals.publish", {
                "message_id": identifier, "recipients": [reader], "origin": "owner_panel",
                "kind": "say", "priority": 90, "subject": "QUAD grouped result review",
                "content": {"text": "Review the attached records for these delivery IDs: "
                    + ", ".join(deliveries) + ". Start with PLAN: in one sentence give the order and evidence checks. "
                    "Finish easy checks first. Spend the remaining effort on difficult or conflicting results. "
                    "For each assigned ID write DONE <delivery ID> :: <finding and evidence>, or FOLLOWUP <delivery ID> "
                    ":: <remaining question and next test>. Keep those lines separate from the receipt."},
            })], precondition=still_running)
            busy.add(reader)
            self.wake()

    def _read_quadron_drive_replies(self) -> bool:
        drive = self.ports.get("drive")
        if not self.ports.get("quadron_drive_results") or drive is None or self.carrier_queue is None:
            return False
        jobs = self.carrier_queue.pending_drive_replies(self.project)
        pending_ids = {job["delivery_id"] for job in jobs}
        self._drive_file_observations = {did: obs for did, obs in self._drive_file_observations.items() if did in pending_ids}
        if not jobs:
            return False
        read_domains = getattr(self.runtime, "snapshot_domains", None)
        snapshot = read_domains(self.project, "control", "dispatch", "sessions", "research") if callable(read_domains) else self._snapshot()
        if (snapshot.get("control") or {}).get("mode") != "running":
            return False
        records = ((snapshot.get("dispatch") or {}).get("dispatches") or {})
        agents = ((snapshot.get("sessions") or {}).get("agents") or {})
        assignments = ((snapshot.get("research") or {}).get("assignments") or {})
        with self._state_lock:
            queued = {job["delivery_id"] for job, _, _ in self._pending_drive_replies}
        found = []
        for job in jobs:
            if job["delivery_id"] in queued:
                continue
            record = records.get(job["delivery_id"]) or {}
            contract = (record.get("parameters") or {}).get("quadron_drive_result")
            if not contract or (job["effect_id"], job["recipient"], job["generation"], job["endpoint_ref"], job["marker"]) != (
                    record.get("effect_id"), record.get("agent_id"), record.get("generation"), record.get("endpoint_ref"), record.get("marker")):
                continue
            recipient = agents.get(job["recipient"]) or {}
            if recipient.get("generation") != job["generation"]:
                continue
            assignment = assignments.get(contract.get("assignment_id")) or {}
            if contract.get("assignment_id"):
                task_id = (record.get("context") or {}).get("task_id")
                if (assignment.get("agent_id"), assignment.get("generation")) != (job["recipient"], job["generation"]):
                    continue
                if task_id and assignment.get("task_id") != task_id:
                    continue
            try:
                raw = drive.read_bounded(self.project, contract["path"], max_bytes=quadron_results.MAX_RESULT_BYTES)
            except FileNotFoundError:
                continue
            except (ValueError, OSError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                last = self._drive_file_observations.get(job["delivery_id"])
                if not last or last[2] != error:
                    self._error(f"Drive file {job['delivery_id']}", exc)
                    self._drive_file_observations[job["delivery_id"]] = ("", _iso(self._now()), error)
                continue
            sha = hashlib.sha256(raw).hexdigest()
            last = self._drive_file_observations.get(job["delivery_id"])
            if last and last[0] == sha and last[2]:
                continue
            seen = last[1] if last and last[0] == sha else _iso(self._now())
            if contract.get("plain_text") and (self._now() - datetime.fromisoformat(seen)).total_seconds() < 0.5:
                self._drive_file_observations[job["delivery_id"]] = (sha, seen, "")
                continue
            try:
                reply = quadron_results.parse(raw, self.project, record)
            except ValueError as exc:
                self._drive_file_observations[job["delivery_id"]] = (sha, seen, str(exc))
                self._error(f"Drive file {job['delivery_id']} sha256={sha}", exc)
                continue
            try:
                self._preserve_reply(raw, required=True)
            except PermissionError as exc:
                self._error(f"Drive file archive {job['delivery_id']}", exc)
                continue
            self._drive_file_observations[job["delivery_id"]] = (sha, seen, "")
            found.append(({**job, "relative_path": contract["path"], "assignment_id": contract["assignment_id"],
                           "first_observed_at": seen, "verified_at": _iso(self._now())}, reply, sha))
        if found:
            with self._state_lock:
                self._pending_drive_replies.extend(found)
            self._wake_event.set()
        return True

    def _harvest_quadron_drive_replies(self, actions: list[str]) -> None:
        if self.carrier_queue is None:
            return
        with self._state_lock:
            found, self._pending_drive_replies = self._pending_drive_replies, []
        for job, reply, sha in found:
            delivery_id = job["delivery_id"]
            self._observe(str(job["effect_id"]), "handed_off", {"source": "quadron_drive_reply", "file_sha256": sha})
            result = self.ingest_agent_reply(delivery_id=delivery_id, agent_id=job["recipient"], generation=job["generation"],
                                             raw_text=reply, marker=job["marker"], strict_wire=True,
                                             replied_at=datetime.fromisoformat(job["verified_at"]))
            if result.get("reason") in {"wire_rejected", "transport_marker_mismatch", "stale_generation_ignored"}:
                continue
            record = (((self._snapshot().get("dispatch") or {}).get("dispatches") or {}).get(delivery_id) or {})
            if record.get("reply_sha256") != hashlib.sha256(reply.encode("utf-8")).hexdigest():
                continue
            self.carrier_queue.consume_drive_reply(self.project, job["job_id"], delivery_id, assignment_id=job["assignment_id"],
                                                  relative_path=job["relative_path"], file_sha256=sha, reply_text=reply,
                                                  dispatch_status=str(record.get("status") or "unknown"),
                                                  first_observed_at=job.get("first_observed_at"), verified_at=job.get("verified_at"))
            self._quadron_results_dirty.set()
            actions.append(f"quadron_drive_reply_collected:{delivery_id}:{sha}")

    def _publish_drive_memory(self, actions: list[str]) -> None:
        publisher = self.ports.get("drive_memory")
        drive = self.ports.get("drive")
        if publisher is None or drive is None:
            return
        now = self._now()
        snapshot = self._snapshot()
        # Publish only owner-approved profile-wide values. Pilot defaults stay in pilot prompts.
        role_policy = org_roles.effective_policy(snapshot) if snapshot.get("org_role_policy") else None
        if (self._next_role_publish is None or now >= self._next_role_publish
                or role_policy != self._published_role_policy):
            self._next_role_publish = now + timedelta(minutes=1)
            roles = publisher.publish_org_docs(drive, role_policy=role_policy)
            if roles["errors"]:
                self._error("Drive role publication", OSError(roles["errors"][0]))
            else:
                self._published_role_policy = role_policy
                self._next_role_publish = now + timedelta(hours=1)

        library = self.ports["drive_library"]

        def render_library(snapshots: Mapping[str, Mapping[str, Any]]) -> str:
            library.sync_from_snapshots(snapshots)
            return library.render_index_md()

        result = publisher.publish_cycle(drive, self.runtime, self.runtime.projects(), library_renderer=render_library)
        if result["written"] or result["failed"]:
            actions.append(f"drive_memory:written={result['written']}:failed={result['failed']}")

    def _pump_drive(self, actions: list[str]) -> None:
        importer = self.ports.get("drive_importer")
        if importer is None:
            return
        publisher = self.ports.get("drive_memory")
        exclusion = {"exclude_paths": publisher.published_paths(self.project)} if publisher else {}
        for item in importer.next_batch(self.project, limit=25, **exclusion):
            self._submit(self.owner_principal, item["command_id"], "artifacts.record", {"ref": item["reference"], "source": item["source"]})
            importer.ack(self.project, item["import_id"])
            actions.append(f"drive_ingested:{item['source']['path']}")

    def _validate_experiment_command(self, command: list[str]) -> list[str]:
        """Validate shape only; the trusted restricted backend supplies the security boundary."""
        if not command or any(not isinstance(arg, str) or not arg.strip() for arg in command):
            raise ValueError("experiment command must be a non-empty list of strings")
        return list(command)

    def _run_pending_drive_experiments(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Run Drive jobs in bounded worker slots, with one job per executor.

        Jobs never run under the engine lock for their full duration: replies, timeouts and
        STOP keep being handled while an experiment runs. The tick waits at most one poll
        interval so short jobs report in the same tick.
        """
        fdrive = self.ports.get("drive")
        store = self.ports.get("artifact_store")
        if fdrive is None or store is None:
            return
        entries = fdrive.scan(self.project)
        manifests = [e for e in entries if e["path"].startswith("jobs/") and e["path"].endswith("/job_manifest.json")]
        started: list[threading.Thread] = []
        for job_key, thread in list(self._job_threads.items()):
            if not thread.is_alive():
                self._job_threads.pop(job_key)
                self._job_executors.pop(job_key, None)
        if manifests:
            backend = self.ports.get("experiment_backend")
            if not getattr(backend, "trusted_restricted", False):
                self._blocked["drive_experiments"] = "no trusted restricted experiment backend is configured"
                executors = []
            else:
                # OCI runs containers directly, without the executor's chat or CLI transport.
                busy = set(self._job_executors.values())
                executors = adaptive.rank_agents(snapshot, "executor", now=self._now(),
                                                exclude=busy | self._outside_launch_team(snapshot))
            slots = min(len(executors), self.max_parallel_experiments - len(self._job_threads))
            if not executors and not self._job_threads and getattr(backend, "trusted_restricted", False):
                self._blocked["drive_experiments"] = "no verified agent with workspace/local_exec capability to run queued jobs"
            if slots > 0:
                self._blocked.pop("drive_experiments", None)
                for entry in manifests:
                    parts = entry["path"].split("/")
                    if len(parts) < 4 or not parts[2].startswith("r") or not parts[2][1:].isdigit():
                        continue
                    job_id, revision = parts[1], int(parts[2][1:])
                    job_key = f"{job_id}@r{revision}"
                    with self._state_lock:
                        already = job_key in self._executed_jobs or job_key in self._quarantined_jobs
                    if already or job_key in self._job_threads:
                        continue
                    if any(e["path"].startswith(f"jobs/{job_id}/r{revision}/result_manifest") for e in entries):
                        with self._state_lock:
                            self._executed_jobs.add(job_key)
                        continue
                    executor_id = str(executors[len(started)]["id"])
                    thread = threading.Thread(target=self._execute_drive_job, args=(executor_id, job_id, revision),
                                              name=f"quad-job-{job_key}", daemon=True)
                    self._job_threads[job_key] = thread
                    self._job_executors[job_key] = executor_id
                    thread.start()
                    started.append(thread)
                    if len(started) >= slots:
                        break
        wait_until = time.monotonic() + min(1.0, max(0.0, self.poll_interval_seconds))
        for thread in started:
            thread.join(timeout=max(0.0, wait_until - time.monotonic()))
        for job_key, thread in list(self._job_threads.items()):
            if not thread.is_alive():
                self._job_threads.pop(job_key, None)
                self._job_executors.pop(job_key, None)
        with self._state_lock:
            finished, self._job_results = self._job_results, []
        for items in finished:
            actions.extend(items)

    def _drive_launch_attempt(self, job_id: str, revision: int) -> int:
        prefix = f"jobs/{job_id}/r{revision}/closed_"
        closed = [e for e in self.ports["drive"].scan(self.project) if str(e.get("path", "")).startswith(prefix)]
        return len(closed) + 1

    def _close_drive_attempt(self, job_id: str, revision: int, attempt: int, reason: str) -> None:
        try:
            self.ports["drive"].put(self.project, f"jobs/{job_id}/r{revision}/closed_{attempt}.json",
                                    json.dumps({"reason": reason, "at": _iso(self._now())}).encode("utf-8"))
        except FileExistsError:
            pass  # already closed

    def release_drive_job(self, job_key: str, *, reason: str) -> dict[str, Any]:
        """Owner decision: re-run a quarantined job, accepting that an earlier attempt may have run."""
        job_id, sep, rev = str(job_key).rpartition("@r")
        if not sep or not job_id or not rev.isdigit():
            raise ValueError("job_key must look like <job_id>@r<revision>")
        if len(str(reason or "").strip()) < 8:
            raise ValueError("a release needs a reason (at least 8 characters)")
        with self._state_lock:
            if job_key not in self._quarantined_jobs:
                raise KeyError(f"drive job {job_key} is not quarantined")
        attempt = self._drive_launch_attempt(job_id, int(rev))
        launched = any(str(e.get("path", "")) == f"jobs/{job_id}/r{rev}/launch_{attempt}.json"
                       for e in self.ports["drive"].scan(self.project))
        if launched:
            self._close_drive_attempt(job_id, int(rev), attempt, f"released by owner: {reason.strip()[:300]}")
        with self._state_lock:
            self._quarantined_jobs.pop(job_key, None)
            self._job_failures.pop(job_key, None)
        return {"ok": True, "job": job_key, "next_attempt": attempt + 1 if launched else attempt}

    def _execute_drive_job(self, executor_id: str, job_id: str, revision: int) -> None:
        job_key = f"{job_id}@r{revision}"
        out: list[str] = []
        try:
            fresh_snap = self._snapshot()
            if (fresh_snap.get("control") or {}).get("mode") != "running" or self._job_cancel.is_set():
                out.append(f"drive_experiment_cancelled:{job_key}:not_running")
                return
            bridge = drive.DriveExperimentBridge(self.ports["drive"], self.ports["artifact_store"])
            executor_p = self._agent_principal(fresh_snap, executor_id)
            ws = self.workspace_root / f"{self.project}-{job_id}-r{revision}"
            staged = bridge.stage_job(self.project, job_id=job_id, revision=revision, workspace_dir=ws)
            origin_file = ws / "_quad_origin.json"
            if not origin_file.is_file():
                raise PermissionError("experiment origin context is missing")
            origin = json.loads(origin_file.read_text(encoding="utf-8"))
            origin_agent = str(origin.get("origin_agent") or "")
            task_id = str(origin.get("task_id") or "")
            origin_dispatch = next((rec for rec in ((fresh_snap.get("dispatch") or {}).get("dispatches") or {}).values()
                                    if isinstance(rec, dict) and rec.get("agent_id") == origin_agent
                                    and (rec.get("context") or {}).get("task_id") == task_id
                                    and isinstance(rec.get("context_manifest"), Mapping)), None)
            if not isinstance(origin_dispatch, Mapping):
                raise PermissionError("experiment has no verified originating context manifest")
            freshness = harmony.check_context_freshness(
                fresh_snap, origin_dispatch.get("context_manifest"),
                dispatch_kind=str(origin_dispatch.get("dispatch_kind") or "task"),
                context_meta=origin_dispatch.get("context"), require_manifest=True, enforce_control_epoch=False,
            )
            if not freshness["fresh"]:
                raise PermissionError("stale_experiment_context: " + "; ".join(freshness["reasons"]))
            command = list(staged["manifest"].get("command") or [])
            if not command:
                out.append(f"drive_experiment_skipped:{job_key}:no_command")
                return
            command = self._validate_experiment_command(command)
            backend = self.ports.get("experiment_backend")
            if backend is None or not bool(getattr(backend, "trusted_restricted", False)):
                raise PermissionError("no trusted restricted experiment backend is configured")
            timeout_s = float(staged["manifest"].get("timeout_s") or 3600)
            expected = [str(n) for n in (staged["manifest"].get("expected_outputs") or []) if isinstance(n, str) and n.strip()]
            # Last fence before the external action: the project must still be running.
            if (self._snapshot().get("control") or {}).get("mode") != "running" or self._job_cancel.is_set():
                raise PermissionError("experiment cancelled before launch: project is not running")
            # Durable at-most-once launch. Each attempt writes launch_<k>; an attempt whose outcome
            # is KNOWN not to have completed (cancelled by pause/stop, or released by the owner)
            # is closed with closed_<k>, which opens attempt k+1. Drive never overwrites, so an
            # attempt that was launched but never closed (crash, unknown outcome) stops for the owner.
            attempt = self._drive_launch_attempt(job_id, revision)
            try:
                self.ports["drive"].put(self.project, f"jobs/{job_id}/r{revision}/launch_{attempt}.json",
                                        json.dumps({"executor": executor_id, "at": _iso(self._now())}).encode("utf-8"))
            except FileExistsError as exc:
                raise _UncertainLaunch("experiment was launched before and its outcome is unknown; the owner can "
                                       f"release it (release_drive_job {job_key}) to run it again") from exc
            try:
                run_result = backend.execute(command, cwd=ws, timeout_s=timeout_s, cancel_event=self._job_cancel,
                                             expected_outputs=expected)
            except BaseException:
                if self._job_cancel.is_set():
                    self._close_drive_attempt(job_id, revision, attempt, "cancelled: project paused or stopped")
                    out.append(f"drive_experiment_cancelled:{job_key}:paused")
                    return
                raise
            cancelled_now = self._job_cancel.is_set() or (self._snapshot().get("control") or {}).get("mode") != "running"
            completed_result = (
                isinstance(run_result, Mapping)
                and isinstance(run_result.get("exit_code"), int)
                and not isinstance(run_result.get("exit_code"), bool)
                and not bool(run_result.get("cancelled"))
                and int(run_result["exit_code"]) >= 0
                and int(run_result["exit_code"]) not in {130, 137, 143}
                and "[experiment cancelled]" not in str(run_result.get("stderr") or "")
            )
            if cancelled_now and not completed_result:
                # Killed/stopped mid-run: the result is not a completed run; retry after resume.
                self._close_drive_attempt(job_id, revision, attempt, "cancelled: project paused or stopped")
                out.append(f"drive_experiment_cancelled:{job_key}:paused")
                return
            if not isinstance(run_result, Mapping) or not isinstance(run_result.get("exit_code"), int):
                raise TypeError("trusted experiment backend returned an invalid result")
            exit_code = int(run_result["exit_code"])
            stdout = str(run_result.get("stdout") or "")
            stderr = str(run_result.get("stderr") or "")
            outputs: dict[str, bytes] = {}
            returned = run_result.get("outputs")
            if isinstance(returned, Mapping):
                # An isolated backend exports the files itself; only requested names are accepted.
                for out_name, data in returned.items():
                    if out_name not in expected or not isinstance(data, (bytes, bytearray)):
                        raise PermissionError(f"backend returned an unrequested or invalid output: {out_name!r}")
                    outputs[str(out_name)] = bytes(data)
            else:
                ws_resolved = ws.resolve()
                for out_name in expected:
                    out_path = (ws / out_name).resolve()
                    if not out_path.is_relative_to(ws_resolved):
                        raise PermissionError(f"expected_output path escapes workspace: {out_name!r}")
                    if out_path.is_file():
                        outputs[out_name] = out_path.read_bytes()
            missing = sorted(set(expected) - set(outputs))
            if missing:
                note = f"[missing expected outputs: {', '.join(missing)}]"
                stderr = f"{stderr}\n{note}" if stderr else note
            # Re-check cancellation right before publishing: a run that completed while cancelled
            # is preserved as historical knowledge (Drive manifest + proposed claim), never mutates
            # active state, never notifies the origin agent into active work, and never reruns.
            cancelled_now = cancelled_now or self._job_cancel.is_set() or (self._snapshot().get("control") or {}).get("mode") != "running"
            env_meta: dict[str, Any] = {"executor": executor_id}
            if cancelled_now:
                env_meta["completed_while_cancelled"] = True
            published = bridge.publish_result(self.project, job_id=job_id, revision=revision, exit_code=exit_code,
                                              stdout=stdout, stderr=stderr, outputs=outputs,
                                              environment=env_meta)
            verified = bridge.verify_result_access(self.project, manifest_path=published["manifest_record"]["path"])
            art_principal = self.owner_principal if cancelled_now else executor_p
            for item in published["result_manifest"]["outputs"]:
                self._submit(art_principal, f"art-exp-{job_id}-r{revision}-{item['name']}", "artifacts.record",
                             {"ref": item["artifact_ref"], "source": {"kind": "drive_experiment", "job_id": job_id, "path": item["drive_path"]}})
            with self._state_lock:
                self._executed_jobs.add(job_key)
            if cancelled_now:
                claim_id = f"exp-cancelled-{_short_hash(job_key)}"
                out_names = sorted(
                    str(item.get("name") or "")
                    for item in (published["result_manifest"].get("outputs") or [])
                    if isinstance(item, Mapping)
                )
                summary_text = (
                    f"[completed-while-cancelled experiment {job_key} from {origin_agent or executor_id} "
                    f"for task {task_id or 'unknown'}, exit={exit_code}] "
                    f"manifest={published['manifest_record']['path']} "
                    f"outputs={out_names}"
                    + (f" stdout={stdout[:400]}" if stdout else "")
                )
                try:
                    self._submit(self.owner_principal, f"kclaim-{claim_id}", "knowledge.claim", {
                        "claim_id": claim_id, "revision": 1, "claim_kind": "claim", "status": "proposed",
                        "text": self._fit(summary_text, 3000, published["manifest_record"]["path"]),
                        "uncertainty": {
                            "level": "unknown",
                            "basis": "Experiment completed while project was paused/stopped; preserved as historical knowledge and requires explicit adoption.",
                        },
                        **({"task_id": task_id} if task_id else {}),
                    })
                except (ValueError, KeyError, PermissionError) as exc:
                    self._error(f"preserve cancelled experiment {job_key}", exc)
                out.append(f"drive_experiment_preserved_cancelled:{job_key}:exit={exit_code}"
                           + (f":missing={','.join(missing)}" if missing else ""))
                return
            out.append(f"drive_experiment_executed:{job_key}:exit={exit_code}"
                       + (f":missing={','.join(missing)}" if missing else ""))
            if origin_file.is_file():
                if origin_agent and origin_agent in ((fresh_snap.get("sessions") or {}).get("agents") or {}):
                    self._submit(executor_p, f"wake-exp-{job_id}-r{revision}", "signals.publish", {
                        "recipients": [origin_agent],
                        "subject": f"Experiment {job_id} r{revision} completed (exit={exit_code})",
                        "content": {"text": json.dumps({
                            "job_id": job_id, "revision": revision, "exit_code": exit_code,
                            "missing_outputs": missing,
                            "result_manifest": published["manifest_record"]["path"],
                            "verified_outputs": verified["outputs"],
                        }, ensure_ascii=False), "refs": []},
                        "priority": 90,
                    })
                    out.append(f"drive_experiment_notified:{origin_agent}:{job_key}")
        except Exception as exc:
            self._error(f"drive job {job_key}", exc)
            with self._state_lock:
                attempts = self._job_failures.get(job_key, 0) + 1
                self._job_failures[job_key] = attempts
                if isinstance(exc, _UncertainLaunch) or attempts >= self.max_job_attempts:
                    reason = str(exc) if isinstance(exc, _UncertainLaunch) else f"failed {attempts} times; last: {type(exc).__name__}: {exc}"
                    self._quarantined_jobs[job_key] = reason[:300]
                    out.append(f"drive_experiment_quarantined:{job_key}")
                else:
                    out.append(f"drive_experiment_failed:{job_key}:attempt={attempts}")
        finally:
            with self._state_lock:
                self._job_results.append(out)

    def _reclaim_expired_assignments(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Expire timed-out or lost-agent assignments; record a timeout only for work actually delivered.

        Leases count running time: when the project was paused, the lease is renewed by the
        paused time instead of expiring.
        """
        now = self._now()
        rstate = snapshot.get("research") or {}
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        for aid, asgn in sorted((rstate.get("assignments") or {}).items()):
            if not isinstance(asgn, dict) or asgn.get("status") != "active":
                continue
            try:
                self._reclaim_one(snapshot, rstate, agents, aid, asgn, now, actions)
            except Exception as exc:
                self._error(f"reclaim {aid}", exc)

    def _reclaim_one(self, snapshot: dict[str, Any], rstate: Mapping[str, Any], agents: Mapping[str, Any], aid: str,
                     asgn: Mapping[str, Any], now: datetime, actions: list[str]) -> None:
        until = _parse(asgn.get("lease_until")) if asgn.get("lease_until") else None
        assigned = _parse(asgn.get("assigned_at"))
        lease_expired = until is not None and now >= until
        if lease_expired and assigned is not None:
            # The grant is fixed at assignment; renewals only move the end by non-running time.
            granted = float(asgn.get("lease_granted_s") or (until - assigned).total_seconds())
            used = adaptive.running_elapsed(snapshot, _iso(assigned), now)
            if used < granted:
                new_until = now + timedelta(seconds=granted - used)
                self._submit(self.owner_principal, f"renew-{aid}-{_short_hash(_iso(new_until))}", "research.renew_assignment",
                             {"assignment_id": aid, "lease_until": _iso(new_until), "reason": "project was not running",
                              "granted_s": granted})
                actions.append(f"assignment_renewed:{aid}")
                return
        agent = agents.get(asgn.get("agent_id", ""))
        agent_lost = isinstance(agent, dict) and (
            str(agent.get("state", "")).casefold() == "disconnected"
            or str(agent.get("reachability", "")).casefold() == "disconnected"
            or (isinstance(agent.get("generation"), int) and agent["generation"] != asgn.get("generation"))
        )
        if not (lease_expired or agent_lost):
            return
        reason = "lease_expired" if lease_expired else "agent_lost_or_rotated"
        possibly_sent = getattr(self.carrier_queue, "unconfirmed_drive_sends", None)
        task_deliveries = {did for did, rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).items()
                           if (rec.get("context") or {}).get("assignment_id") == aid}

        def check_handoff(db: Any) -> None:
            if task_deliveries.intersection(possibly_sent(self.project, db=db)):
                raise _OrphanProofChanged()
        try:
            self._submit_many(self.owner_principal, [(f"exp-asgn-{aid}", "research.expire_assignment",
                              {"assignment_id": aid, "reason": reason})],
                              precondition=check_handoff if possibly_sent and task_deliveries else None)
        except _OrphanProofChanged:
            self._blocked[f"reconcile:{aid}"] = "Awaiting evidence for the original delivery before reassignment"
            return
        actions.append(f"assignment_expired:{aid}")
        timed_out = False
        for rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values():
            if (not isinstance(rec, dict) or rec.get("dispatch_kind") != "task"
                    or (rec.get("context") or {}).get("assignment_id") != aid):
                continue
            outcome = rec.get("status")
            if outcome == dispatch_ledger.OPEN:
                outcome = self._timeout_dispatch(snapshot, rec, reason)
            timed_out |= outcome == "timed_out"
        if lease_expired and timed_out:
            # Keep lease timeouts as availability telemetry for historical dashboards.
            task = (rstate.get("tasks") or {}).get(str(asgn.get("task_id"))) or {}
            note = self._record_learning(self._snapshot(), record_id=f"timeout-{aid}", agent_id=str(asgn.get("agent_id", "")),
                                         task=task, assignment_id=aid, accepted=False, timeout=True)
            if note:
                actions.append(note)

    @staticmethod
    def _ordered_strategy_branches(strat_id: str, branches: list[Any], existing_tasks: Mapping[str, Any],
                                   retire: set[str] | None = None,
                                   ) -> list[tuple[str, int, Mapping[str, Any], list[str]]]:
        """Resolve branch references and order dependent tasks before any mutation."""
        if any(not isinstance(branch, Mapping) for branch in branches):
            raise ValueError("every strategy branch must be an object")
        ids = [str(branch.get("task_id") or f"T-{strat_id}-{index}") for index, branch in enumerate(branches, 1)]
        if len(set(ids)) != len(ids):
            raise ValueError("strategy repeats a branch task id")
        known = set(existing_tasks) | set(ids)
        pending = {}
        for index, (task_id, branch) in enumerate(zip(ids, branches), 1):
            if "prerequisite" in branch:
                prerequisite = research._required_text(branch["prerequisite"], f"branch {task_id} prerequisite condition")
                if task_id in existing_tasks and existing_tasks[task_id].get("prerequisite") != prerequisite:
                    raise ValueError(f"branch {task_id} is existing work; open a new task to change its prerequisite condition")
            raw_dependencies = branch.get("dependencies")
            if raw_dependencies is None:
                raw_dependencies = []
            if not isinstance(raw_dependencies, list) or any(not isinstance(dep, str) or not dep.strip() for dep in raw_dependencies):
                raise ValueError(f"branch {task_id} dependencies must be a list of non-empty task references")
            dependencies = []
            for dep in raw_dependencies:
                dep = dep.strip()
                if dep not in known and dep.isascii() and dep.isdecimal() and len(dep) <= len(str(len(ids))):
                    position = int(dep)
                    if 1 <= position <= len(ids):
                        dep = ids[position - 1]
                if dep not in known or dep == task_id:
                    raise ValueError(f"branch {task_id} has an unknown or self dependency: {dep}")
                if dep in (retire or ()) or (existing_tasks.get(dep) or {}).get("status") == "retired":
                    raise ValueError(f"branch {task_id} depends on a retired task: {dep}")
                dependencies.append(dep)
            if task_id not in existing_tasks:
                pending[task_id] = (task_id, index, branch, list(dict.fromkeys(dependencies)))
        ordered = []
        available = set(existing_tasks)
        while pending:
            ready = [tid for tid, (_, _, _, deps) in pending.items() if available.issuperset(deps)]
            if not ready:
                raise ValueError(f"strategy branches have a dependency cycle: {', '.join(pending)}")
            for tid in ready:
                ordered.append(pending.pop(tid))
                available.add(tid)
        return ordered

    @staticmethod
    def _workstream_key(task: Mapping[str, Any]) -> tuple[str, str]:
        title = " ".join(str(task.get("title") or "").casefold().split())
        # A branch ID alone is bookkeeping. A declared, different approach is actual work.
        approach = " ".join(str(task.get("approach") or "").casefold().split()) if task.get("branch_id") else ""
        return title, approach

    @staticmethod
    def _validate_parallel_branches(branches: list[Mapping[str, Any]], tasks: Mapping[str, Any],
                                    retire: set[str]) -> None:
        """Reject duplicate workstream names and approaches while equivalent work is pending."""
        existing = {
            QuadOrganizationEngine._workstream_key(task): task_id for task_id, task in tasks.items()
            if isinstance(task, Mapping) and task.get("status") in {"open", "active", "awaiting_review"}
            and not (task.get("status") == "open" and task_id in retire)
        }
        seen: set[tuple[str, str]] = set()
        for branch in branches:
            key = QuadOrganizationEngine._workstream_key(branch)
            if key in existing:
                raise ValueError(f"keep existing task {existing[key]} for {branch.get('title')}; "
                                 "give any distinct follow-up a specific title or independently testable approach")
            if key in seen:
                raise ValueError(f"the strategy repeats branch title and approach for {branch.get('title')}")
            seen.add(key)

    def _open_strategy_branches(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Open tasks declared in a frozen strategy (idempotent by stable command ids)."""
        rstate = snapshot.get("research") or {}
        strat_id = rstate.get("active_strategy_id")
        strat = (rstate.get("strategies") or {}).get(strat_id) if strat_id else None
        if not isinstance(strat, dict) or strat.get("status") != "frozen":
            return
        branches = list(strat.get("branches") or [])
        block_key = f"strategy_branches:{strat_id}"
        try:
            ordered = self._ordered_strategy_branches(strat_id, branches, rstate.get("tasks") or {},
                                                      set(strat.get("retire_task_ids") or []))
        except ValueError as exc:
            self._blocked[block_key] = str(exc)
            return
        opp_id = f"opp-{strat_id}"
        commands = []
        if branches and opp_id not in (rstate.get("opportunities") or {}):
            commands.append((f"open-opp-{strat_id}", "research.open", {
                "record_type": "opportunity", "opportunity_id": opp_id,
                "title": f"Strategy {strat_id} branches", "objective": strat.get("bottleneck", "Execute strategy"),
            }))
        for tid, idx, br, dependencies in ordered:
            body: dict[str, Any] = {
                "task_id": tid,
                "title": str(br.get("title") or f"Branch {idx}"),
                "objective": str(br.get("objective") or br.get("question") or strat.get("bottleneck")),
                "required_capabilities": list(br.get("required_capabilities") or []),
                "dependencies": dependencies,
                "require_independent_review": bool(br.get("require_independent_review", True)),
                **{key: br[key] for key in ("team_hint", "delegate_to", "prerequisite", "expected_minutes") if br.get(key)},
            }
            if br.get("branch_id") and br.get("approach"):
                body.update({"opportunity_id": opp_id, "branch_id": str(br["branch_id"]), "approach": str(br["approach"])})
            commands.append((f"open-task-{tid}", "research.open", body))

        def approved_strategy_is_current(db: Any) -> None:
            live = self._working_snapshot_tx(db)
            control = snapshot.get("control") or {}
            current = live.get("control") or {}
            if (current.get("mode") != "running" or current.get("epoch") != control.get("epoch")
                    or current.get("objective_revision") != control.get("objective_revision")
                    or (live.get("research") or {}).get("active_strategy_id") != strat_id):
                raise StaleContext("approved strategy changed before opening its branches")

        if commands:
            try:
                self._submit_many(self.owner_principal, commands, precondition=approved_strategy_is_current)
            except (ValueError, KeyError, PermissionError, StaleContext) as exc:
                self._blocked[block_key] = str(exc)
                return
        self._blocked.pop(block_key, None)
        actions.extend(f"strategy_task_opened:{tid}" for tid, _, _, _ in ordered)

    def _attempt_gate(self, snapshot: dict[str, Any], *, kind: str, key: str, value: Any, label: str,
                      success_rate: float | None = None) -> dict[str, Any] | None:
        """Return retry history, or report the exhausted context to the owner."""
        tried = adaptive.context_attempts(snapshot, kind=kind, key=key, value_=value)
        cap = adaptive.attempt_cap(snapshot, kind, success_rate=success_rate)
        ceiling = int(adaptive.value(snapshot, "attempt_ceiling"))
        if tried["quality_failures"] >= max(2, int(cap["value"])) or tried["failures"] >= ceiling:
            self._blocked[label] = (f"{tried['quality_failures']} contract failures, {tried['transport_failures']} transport failures "
                                    f"({', '.join(sorted(tried['agents']))}); stopped by attempt policy: {cap['basis']}")
            return None
        return tried

    # ------------------------------------------------------------------ strategy

    def _strategy_rounds(self, snapshot: dict[str, Any]) -> dict[int, dict[str, Any]]:
        """Strategy rounds from the ledger: proposals and reviews per round, open or settled."""
        rounds: dict[int, dict[str, Any]] = {}

        def slot(ctx: Mapping[str, Any], params: Mapping[str, Any] | None = None) -> dict[str, Any]:
            item = rounds.setdefault(int(ctx["strategy_round"]), {
                "proposals": [], "reviews": [], "stages": [], "candidates": {}, "basis": ctx.get("strategy_basis"),
                "objective_revision": ctx.get("objective_revision"), "current": ctx.get("current_strategy_id"), "reasons": []})
            if params and params.get("reasons") and not item["reasons"]:
                item["reasons"] = list(params["reasons"])
            return item

        for rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values():
            ctx = (rec or {}).get("context") or {}
            if not isinstance(rec, dict) or ctx.get("strategy_round") is None:
                continue
            kind = ctx.get("stage_kind") if rec.get("dispatch_kind") == "context" else rec.get("dispatch_kind")
            if kind in {"strategy", "review"}:
                item = slot(ctx, rec.get("parameters"))
                (item["proposals"] if kind == "strategy" else item["reviews"]).append(rec)
        for stage in (((snapshot.get("dispatch") or {}).get("stages")) or {}).values():
            if stage.get("kind") in {"strategy", "review"} and (stage.get("context") or {}).get("strategy_round") is not None:
                slot(stage["context"])["stages"].append(stage)
        for sid, strategy in ((snapshot.get("research") or {}).get("strategies") or {}).items():
            item = rounds.get(strategy.get("strategy_round"))
            if item and strategy.get("objective_revision") == item["objective_revision"]:
                item["candidates"][sid] = strategy
        for item in rounds.values():
            review_turns = item["reviews"] + [s for s in item["stages"] if s.get("kind") == "review"]
            review_turns = [r for r in review_turns if (r.get("context") or {}).get("strategy_ids")]
            first_review = min(review_turns, key=lambda r: str(r.get("sent_at") or r.get("created_at") or ""), default=None)
            item["slate"] = list(first_review["context"]["strategy_ids"]) if first_review else None
            item["review_open"] = any(r.get("status") == dispatch_ledger.OPEN for r in review_turns)
            pending = [r for r in item["proposals"] + [s for s in item["stages"] if s.get("kind") == "strategy"]
                       if r.get("status") == dispatch_ledger.OPEN]
            item["pending_proposals"] = pending
            item["open"] = self._strategy_proposals_need_wait(snapshot, item, pending)
        return rounds

    def _strategy_proposals_need_wait(self, snapshot: dict[str, Any], item: Mapping[str, Any],
                                      pending: list[dict[str, Any]]) -> bool:
        if not item["candidates"]:
            return bool(pending)
        represented = {(st.get("recovered_reply") or {}).get("dispatch_id") for st in item["candidates"].values()} - {None}
        for turn in pending:
            ctx = turn.get("context") or {}
            original = ctx.get("repair_of")
            if original and (original in represented or any(sid.endswith("-" + _short_hash(original)) for sid in item["candidates"])):
                continue
            started = turn.get("sent_at") or turn.get("created_at")
            grace_s = min(180.0, max(60.0, float(turn.get("deadline_s") or 720.0) / 4.0))
            if not started or adaptive.running_elapsed(snapshot, str(started), self._now()) < grace_s:
                return True
        return False

    @staticmethod
    def _round_status(item: Mapping[str, Any]) -> tuple[str, str | None]:
        for rv in sorted(item["reviews"], key=lambda r: str(r.get("sent_at")), reverse=True):
            if rv.get("dispatch_kind") != "review" or rv.get("status") not in {"replied", "late"}:
                continue
            for act in rv.get("actions") or []:
                if act.startswith("strategy_selected:"):
                    return "accepted", act.split(":", 1)[1]
                if act.startswith("strategy_kept_by_review:"):
                    return "kept", act.split(":", 1)[1]
                if act.startswith("strategy_not_selected:"):
                    return "rejected", None
        frozen = next((sid for sid, st in item["candidates"].items() if st.get("status") == "frozen"), None)
        if frozen:
            return "accepted", frozen
        if item["review_open"] or (item["slate"] is None and item["open"]):
            return "open", None
        if item["candidates"]:
            return "needs_review", None
        replied = [p for p in item["proposals"] if p.get("dispatch_kind") == "strategy" and p.get("status") in {"replied", "late"}]
        if not replied:
            return "failed", None
        if all(any(a.startswith("strategy_kept:") for a in (p.get("actions") or [])) for p in replied):
            return "kept", item.get("current")
        return "failed", None

    def _strategy_slate_closed(self, snapshot: dict[str, Any], context: Mapping[str, Any]) -> bool:
        round_no = context.get("strategy_round")
        if not isinstance(round_no, int):
            return False
        item = self._strategy_rounds(snapshot).get(round_no)
        return bool(item and item["objective_revision"] == context.get("objective_revision")
                    and (item["slate"] is not None or self._round_status(item)[0] in {"accepted", "kept", "rejected"}))

    def _spread_strategy_candidates(self, candidates: list[dict[str, Any]], count: int, *,
                                    used_routes: set[str] | None = None,
                                    prior_transport: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """Use another route when its eligible candidate has a comparable rank."""
        left = list(candidates)
        chosen = []
        routes = set(used_routes or ())
        retried = prior_transport or {}
        while left and len(chosen) < count:
            top = left[0]
            top_score = top.get("selection") or {}
            selected = top
            if self._route_for(top["id"], top) in routes:
                for alternative in left[1:]:
                    score = alternative.get("selection") or {}
                    comparable = (score.get("unresponsive") == top_score.get("unresponsive")
                                  and ((alternative["id"] in retried) == (top["id"] in retried))
                                  and float(score.get("score", 0)) >= 0.85 * float(top_score.get("score", 0)))
                    if comparable and self._route_for(alternative["id"], alternative) not in routes:
                        selected = alternative
                        break
            left.remove(selected)
            chosen.append(selected)
            routes.add(self._route_for(selected["id"], selected))
        return chosen + left

    def _release_unneeded_strategy_turns(self, item: Mapping[str, Any]) -> None:
        """Withdraw only unsent alternatives. Preserve any possible delivery for reconciliation."""
        for turn in item["pending_proposals"]:
            stage_id = turn.get("stage_id")
            did = turn.get("dispatch_id")
            if stage_id and not did:
                self._submit(self.owner_principal, f"stage-fail-{stage_id}", "dispatch.close_stage",
                             {"stage_id": stage_id, "status": "failed", "error": "strategy review slate already fixed"})
            if (did and turn.get("route") == "carrier_queue" and self.carrier_queue is not None
                    and self.carrier_queue.cancel_unsent(self.project, delivery_ids=[did], reason="strategy_review_opened")):
                self._observe(str(turn["effect_id"]), "not_handed_off", {"source": "engine", "reason": "strategy_review_opened"})
                self._close(str(did), "not_handed_off", error="withdrawn: strategy review slate already fixed")

    def _reassessment_reasons(self, snapshot: dict[str, Any]) -> list[str]:
        """Evidence that the active strategy should be reconsidered (deterministic, no model call)."""
        rstate = snapshot.get("research") or {}
        tasks = rstate.get("tasks") or {}
        active = (rstate.get("strategies") or {}).get(rstate.get("active_strategy_id") or "") or {}
        since = str(active.get("approved_at") or "")
        branches_opened = (not active.get("branches")
                           or f"opp-{active.get('strategy_id')}" in (rstate.get("opportunities") or {}))
        reasons = [f"prerequisite_route_unavailable:{tid}:{','.join(missing)}"
                   for tid, missing in self._prerequisites_without_routes(snapshot).items()]
        for tid, task in sorted(tasks.items()):
            if not isinstance(task, dict):
                continue
            status = task.get("status")
            latest = (rstate.get("results") or {}).get(str(task.get("latest_result_id") or "")) or {}
            if status == "open" and adaptive.task_attempts(snapshot, tid, task)["exhausted"]:
                reasons.append(f"exhausted:{tid}")
            elif status == "proposed":
                reasons.append(f"proposal:{tid}")
            elif status in {"open", "active"} and latest.get("status") == "blocked" and str(latest.get("recorded_at") or "") > since:
                reasons.append(f"blocked:{tid}")
            elif status == "awaiting_review" and task.get("rework"):
                cap = adaptive.attempt_cap(snapshot, "task", success_rate=adaptive.family_baseline(snapshot, adaptive.task_family(task))["value"])
                if len(task.get("rework") or []) >= int(cap["value"]):
                    reasons.append(f"rework_exhausted:{tid}")
            if status == "open":
                for dependency_id in research.unmet_dependencies(rstate, task):
                    dependency = tasks.get(dependency_id) or {}
                    if dependency.get("prerequisite") and dependency.get("status") == "completed":
                        reasons.append(f"prerequisite_unverified:{tid}:{dependency_id}")
        unmet = [cid for cid, _c in self._unmet_checks(snapshot, final=False)]
        if unmet and branches_opened and not any(
            isinstance(t, dict) and t.get("status") in {"open", "active", "awaiting_review"} for t in tasks.values()
        ):
            reasons.append("unmet_checks_without_work:" + ",".join(unmet))
        for rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values():
            if (isinstance(rec, dict) and rec.get("dispatch_kind") == "task" and str(rec.get("closed_at", "")) > since
                    and any(a.startswith("strategy_concern:") and a.endswith(":counted") for a in (rec.get("actions") or []))):
                reasons.append(f"concern:{rec['dispatch_id']}")
        for inc_id, inc in sorted((((snapshot.get("control") or {}).get("incidents")) or {}).items()):
            for h in (inc.get("history") or []) if isinstance(inc, Mapping) else []:
                if isinstance(h, Mapping) and h.get("status") == "recovering" and str(h.get("at", "")) > since:
                    try:
                        if json.loads(str(h.get("action") or "{}")).get("replan"):
                            reasons.append(f"incident:{inc_id}")
                    except ValueError:
                        pass
        # Forecasts that outcomes contradict, with no alternative formula explaining them, are
        # evidence that the plan's assumptions (decomposition, value, who can do what) are wrong.
        calib = adaptive.calibration(snapshot)
        for name, row in sorted(calib.items()):
            if row.get("miscalibrated"):
                reasons.append(f"miscalibrated:{name}")
        target = self._quadron_target(snapshot)
        if target and branches_opened:
            supply = self._quadron_work_supply(snapshot, target, exhausted={
                reason.removeprefix("exhausted:") for reason in reasons if reason.startswith("exhausted:")
            })
            reason = f"quadron_work_supply:{target}:{supply['fingerprint']}"
            rev = (snapshot.get("control") or {}).get("objective_revision")
            if (supply["quadron"] < supply["effective_target"]
                    and not any(round_["objective_revision"] == rev and reason in round_["reasons"]
                                and self._round_status(round_)[0] in {"accepted", "kept"}
                                for round_ in self._strategy_rounds(snapshot).values())):
                reasons.append(reason)
        return sorted(reasons)

    def _quadron_work_supply(self, snapshot: Mapping[str, Any], target: int, *,
                             exhausted: set[str] | None = None) -> dict[str, Any]:
        """Measure distinct runnable work against routed research capacity."""
        now = self._now()
        roster = {}
        excluded = self._outside_launch_team(snapshot)
        for aid, agent in ((snapshot.get("sessions") or {}).get("agents") or {}).items():
            if aid in excluded or not sessions.is_eligible(agent, now=now, require_endpoint=True)[0]:
                continue
            route = self._route_for(aid, agent)
            caps = set(agent.get("capabilities") or [])
            quadron = route == "carrier_queue" and agent_registry.provider_of(agent) == "chatgpt" and "research" in caps
            if quadron or route in {"local_port", "in_process_responder"}:
                roster[aid] = (2 if quadron else 1, agent.get("generation"), caps)
        rstate = snapshot.get("research") or {}
        assignments: dict[str, set[str]] = {}
        for assignment in (rstate.get("assignments") or {}).values():
            expiry = _parse(assignment.get("lease_until"))
            if assignment.get("status") == "active" and (expiry is None or expiry > now):
                assignments.setdefault(str(assignment.get("task_id")), set()).add(str(assignment.get("agent_id")))

        # Higher ranks win when an equivalent workstream exists in both lanes.
        lanes: dict[tuple[str, str], int] = {}
        progress = set()
        for tid, task in (rstate.get("tasks") or {}).items():
            if not isinstance(task, dict) or task.get("is_side_work"):
                continue
            status = task.get("status")
            key = self._workstream_key(task)
            if status in {"awaiting_review", "completed"}:
                progress.add((key, status))
                continue
            if status not in {"open", "active"}:
                continue
            rank = 0
            spent = status == "open" and (tid in exhausted if exhausted is not None
                                           else adaptive.task_attempts(snapshot, tid, task)["exhausted"])
            if not spent and not research.unmet_dependencies(rstate, task):
                assigned = assignments.get(tid) if status == "active" else None
                required = set(task.get("required_capabilities") or [])
                rank = max((lane for aid, (lane, _generation, caps) in roster.items()
                            if (aid in assigned if assigned else required <= caps)), default=0)
            lanes[key] = max(rank, lanes.get(key, 0))

        ready_quadron = sum(lane == 2 for lane, _generation, _caps in roster.values())
        fingerprints = (
            sorted((aid, lane, generation, sorted(caps)) for aid, (lane, generation, caps) in roster.items()),
            sorted(lanes.items()), sorted(progress),
            sorted(cid for cid, check in (rstate.get("progress_checks") or {}).items() if check.get("verified")),
        )
        return {"ready_quadron": ready_quadron, "effective_target": min(target, ready_quadron),
                "quadron": sum(lane == 2 for lane in lanes.values()), "local": sum(lane == 1 for lane in lanes.values()),
                "blocked": sum(lane == 0 for lane in lanes.values()), "fingerprint": _short_hash(*fingerprints)}

    def _strategy_route_capabilities(self, snapshot: Mapping[str, Any]) -> dict[str, dict[str, int]]:
        available: dict[str, dict[str, int]] = {}
        now = self._now()
        for aid, agent in ((snapshot.get("sessions") or {}).get("agents") or {}).items():
            if not sessions.is_eligible(agent, now=now, require_endpoint=True)[0]:
                continue
            route = self._route_for(aid, agent)
            if route == "unavailable":
                continue
            lane = available.setdefault(route, {})
            for capability in agent.get("capabilities") or []:
                lane[capability] = lane.get(capability, 0) + 1
        return available

    def _prerequisites_without_routes(self, snapshot: Mapping[str, Any]) -> dict[str, list[str]]:
        rstate = snapshot.get("research") or {}
        probes = {tid: task for tid, task in (rstate.get("tasks") or {}).items()
                  if isinstance(task, dict) and task.get("status") == "open" and task.get("prerequisite")
                  and not research.unmet_dependencies(rstate, task)}
        if not probes:
            return {}
        routed = {cap for counts in self._strategy_route_capabilities(snapshot).values() for cap in counts}
        missing = {tid: sorted(set(task.get("required_capabilities") or []) - routed) for tid, task in probes.items()}
        return {tid: caps for tid, caps in missing.items() if caps}

    def _strategy_material(self, snapshot: dict[str, Any], *, reasons: list[str], same_rounds: list[dict[str, Any]],
                           current_id: str | None) -> str:
        """What a strategist needs to (re)decide: current strategy, state of the work, reasons, critiques."""
        rstate = snapshot.get("research") or {}
        strategies = rstate.get("strategies") or {}
        results = rstate.get("results") or {}
        dispatches = (snapshot.get("dispatch") or {}).get("dispatches") or {}
        out: list[str] = []
        available = self._strategy_route_capabilities(snapshot)
        if available:
            out.append("Ready routes and declared capabilities: " + json.dumps(available, ensure_ascii=False))
            out.append("Use the current work list. Keep any delivered assignment in place and avoid duplicate investigations.")
        if target := self._quadron_target(snapshot):
            supply = self._quadron_work_supply(snapshot, target)
            out.append(f"Independent workstreams: {supply['quadron']} Quadron, {supply['local']} local, "
                       f"{supply['blocked']} blocked. Quadron capacity {supply['ready_quadron']}, "
                       f"owner target {target}, achievable roster target {supply['effective_target']}.")
            out.append("Distinct replicas need a specific title or a declared branch approach with a different source, method, or condition.")
            if not current_id:
                for tid, task in (rstate.get("tasks") or {}).items():
                    if tid == f"initial-evidence-o{snapshot['control'].get('objective_revision')}":
                        out.append(f"Already assigned or queued: {tid}. {task['objective']} Do not repeat this baseline.")
                        result = results.get(task.get("latest_result_id")) or {}
                        if result and not self.fresh_independent_context:
                            out.append(f"Baseline report {result['result_id']} ({result['status']}): {result['summary'][:1000]}")
        if current_id and isinstance(strategies.get(current_id), dict):
            cur = strategies[current_id]
            checks = rstate.get("progress_checks") or {}
            tasks = rstate.get("tasks") or {}
            branch_checks = {}
            unopened = []
            for index, branch in enumerate(cur.get("branches") or [], 1):
                if not isinstance(branch, Mapping):
                    unopened.append(branch)
                    continue
                task_id = str(branch.get("task_id") or f"T-{current_id}-{index}")
                if task_id in tasks:
                    branch_checks[task_id] = branch.get("check_id")
                else:
                    unopened.append(branch)
            out.append(f"## CURRENT STRATEGY {current_id}")
            header = {k: cur.get(k) for k in ("bottleneck", "baseline", "solution_layers", "assumptions")}
            if unopened:
                header["unopened_branches"] = unopened
            out.append(json.dumps(header, ensure_ascii=False, separators=(",", ":")))
            out.append("Acceptance checks: " + "; ".join(
                f"{cid} ({c.get('weight')}%, {'VERIFIED' if c.get('verified') else 'open'}): {c.get('title')}" for cid, c in sorted(checks.items())))
            out.append("\n## STATE OF THE WORK")
            for tid, task in sorted(tasks.items()):
                if not isinstance(task, dict):
                    continue
                last = results.get(str(task.get("latest_result_id") or "")) or {}
                tried = adaptive.task_attempts(snapshot, tid, task)
                line = (f"- {tid} [{task.get('status')}] {task.get('title')}: {task.get('objective')}"
                        f" | failures {tried['failures']}, rounds {tried['rounds']}")
                if check_id := branch_checks.get(tid) or task.get("check_id"):
                    line += f" | check: {check_id}"
                if task.get("approach"):
                    line += f" | approach: {task['approach']}"
                if task.get("dependencies"):
                    line += f" | dependencies: {', '.join(task['dependencies'])}"
                if task.get("proposed_by"):
                    line += f" | proposed by {task['proposed_by']}: {task.get('rationale', '')}"
                if last:
                    line += f" | latest result ({last.get('status')}): {last.get('summary', '')}"
                if task.get("prerequisite"):
                    line += f" | prerequisite condition: {task['prerequisite']} | outcome: {last.get('prerequisite_outcome', 'pending')}"
                if pending := research.unmet_dependencies(rstate, task):
                    line += f" | waiting for: {', '.join(pending)}"
                if task.get("rework"):
                    line += " | review critiques: " + " / ".join(str(r.get("critique", "")) for r in task["rework"])
                out.append(line)
        if reasons and reasons != ["initial"]:
            out.append("\n## WHY THE STRATEGY IS BEING REASSESSED")
            out += [f"- {r}" for r in reasons]
            incidents = ((snapshot.get("control") or {}).get("incidents")) or {}
            for r in reasons:
                if r.startswith("concern:") and isinstance(dispatches.get(r[8:]), dict):
                    out.append(f"  concern from {dispatches[r[8:]].get('agent_id')}: {dispatches[r[8:]].get('note', '')}")
                if r.startswith("incident:") and isinstance(incidents.get(r[9:]), Mapping):
                    for h in incidents[r[9:]].get("history") or []:
                        try:
                            doc = json.loads(str(h.get("action") or "{}")) if h.get("status") == "recovering" else {}
                        except ValueError:
                            doc = {}
                        out += [f"  reviewed recovery asks to replan: {c}" for c in doc.get("replan") or []]
        if any(r.startswith("miscalibrated:") for r in reasons) or current_id:
            calib = adaptive.calibration(snapshot)
            model = adaptive.team_model(snapshot)
            if any(row.get("n") for row in calib.values()):
                out.append("\n## FORECASTS VS OUTCOMES (how well the organization predicts its own work)")
                out += [f"- {name}: {row['basis']}" for name, row in sorted(calib.items())]
                out.append(f"- team formula in use: {model['value']} ({model['basis']})")
        critiques = [str(rv.get("summary") or rv.get("note") or "").strip() for item in same_rounds for rv in item["reviews"]
                     if rv.get("dispatch_kind") == "review"
                     and any(action.startswith("strategy_not_selected:") for action in rv.get("actions") or [])]
        critiques = list(dict.fromkeys(filter(None, critiques)))[-8:]
        if critiques:
            out.append("\n## INDEPENDENT REVIEW REQUIREMENTS TO CARRY FORWARD")
            out += [f"- {c[:450]}" for c in critiques]
            out.append("Address every applicable point in the revised plan, retaining checks that already worked. "
                       "Turn unknown prerequisites into explicit branches with clear success and stop criteria.")
        return "\n".join(out)

    def _step_goal_to_strategy(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Initial strategy and continuous reassessment through one mechanism.

        A round asks one or more independent strategists (as many as the measured strategy
        acceptance rate calls for) for a proposal, then an independent reviewer chooses among
        them (or keeps the current strategy). Nothing is approved without that review; the
        owner's delegation (``auto_approve_initial_strategy``) only lets the engine apply the
        reviewer's choice. Reassessment is triggered by evidence: exhausted or repeatedly
        rejected work, unmet checks with no work left, proposals and concerns from agents.
        """
        control = snapshot.get("control") or {}
        obj_rev = int(control.get("objective_revision", 0))
        objective = str(control.get("objective") or "").strip()
        if not objective or obj_rev <= 0:
            return
        rstate = snapshot.get("research") or {}
        strategies = rstate.get("strategies") or {}
        active_id = rstate.get("active_strategy_id")
        active = strategies.get(active_id) if active_id else None
        self._apply_strategy_decisions(snapshot, actions)
        rounds = self._strategy_rounds(snapshot)
        mine = {r: item for r, item in rounds.items() if item["objective_revision"] == obj_rev}
        if mine:
            latest = max(mine)
            latest_round = mine[latest]
            status, chosen = self._round_status(latest_round)
            if latest_round["slate"] is not None or status in {"accepted", "kept", "rejected"}:
                self._release_unneeded_strategy_turns(latest_round)
            if status == "open":
                return
            if status == "needs_review":
                self._dispatch_strategy_review(self._snapshot(), latest, latest_round, actions)
                return
            if status == "accepted" and chosen and (strategies.get(chosen) or {}).get("status") != "frozen":
                if self.auto_approve_initial_strategy:
                    actions.extend(self._approve_selected_strategy(chosen))
                else:
                    self._blocked["strategy"] = f"strategy {chosen} selected by independent review; awaiting owner approval"
                return
        current_ok = isinstance(active, dict) and active.get("objective_revision", obj_rev) == obj_rev
        if current_ok:
            reasons = self._reassessment_reasons(snapshot)
            if not reasons:
                return
            basis = f"o{obj_rev}:revise:{_short_hash(*reasons)}"
        else:
            if any(isinstance(st, dict) and st.get("status") == "proposed" and "strategy_round" not in st for st in strategies.values()):
                return  # a strategy the owner (or an agent directly) proposed awaits the owner
            reasons, basis = ["initial"], f"o{obj_rev}:initial-reviewed-revision"
        same = [mine[r] for r in sorted(mine) if mine[r]["basis"] == basis]
        if any(self._round_status(item)[0] in {"accepted", "kept"} for item in same):
            return
        cap = adaptive.attempt_cap(snapshot, "strategy", success_rate=adaptive.family_baseline(snapshot, "strategy")["value"])
        proposal_attempts = adaptive.context_attempts(snapshot, kind="strategy", key="strategy_basis", value_=basis)
        quality_rounds = sum(self._round_status(item)[0] == "rejected" for item in same)
        quality_attempts = quality_rounds + proposal_attempts["quality_failures"]
        attempt_limit = int(adaptive.value(snapshot, "attempt_ceiling"))
        max_total_rounds = max(attempt_limit, int(cap["value"]) * 2)
        spent_rounds = sum(any(p.get("status") in {"replied", "late", "rejected"} or adaptive.transport_failure(p)
                               for p in item["proposals"]) for item in mine.values())
        if spent_rounds >= max_total_rounds:
            self._blocked[f"strategy:cap:o{obj_rev}"] = (
                f"{spent_rounds} strategy rounds reached hard safety cap ({max_total_rounds}) under objective rev {obj_rev}; "
                "owner decision needed"
            )
            return
        if quality_attempts >= max(2, int(cap["value"])):
            self._blocked[f"strategy:{basis}"] = (f"{quality_attempts} strategy quality failures. "
                                                  f"owner decision needed ({cap['basis']})")
            return
        remaining_attempts = attempt_limit - proposal_attempts["failures"] - quality_rounds
        if remaining_attempts <= 0:
            self._blocked[f"strategy:{basis}"] = (f"Strategy retry limit reached after {quality_attempts} quality failures "
                                                   f"and {proposal_attempts['transport_failures']} transport failures. Owner decision needed")
            return
        leads = self._rank(snapshot, "strategy", now=self._now(), family="strategy", retry=proposal_attempts,
                           seed_key=f"strategy|{basis}|{len(same)}")
        if not leads:
            self._blocked["strategy"] = "no available agent qualified to draft a strategy"
            return
        incumbent_author = {str(active["proposed_by"])} if current_ok and active.get("proposed_by") else set()
        reviewers = self._rank(snapshot, "review", now=self._now(), family="strategy_review", exclude=incumbent_author)
        lead_ids = {agent["id"] for agent in leads}
        if len(leads) > 1 and not any(agent["id"] not in lead_ids for agent in reviewers):
            # Keep one independent reviewer free when every qualified reviewer could
            # also propose. Any strategist can review if no review specialist is free.
            fallback_reviewer = next((agent["id"] for agent in reversed(leads) if agent["id"] not in incumbent_author), None)
            reviewer_id = next((agent["id"] for agent in reversed(leads)
                                if any(row["id"] == agent["id"] for row in reviewers)), fallback_reviewer)
            leads = [agent for agent in leads if agent["id"] != reviewer_id]
        breadth = adaptive.strategy_breadth(snapshot, len(leads))
        round_limit = min(3, remaining_attempts)
        if breadth["value"] > round_limit:
            breadth = {**breadth, "value": round_limit, "basis": breadth["basis"] + f"; {round_limit} remaining proposal slots this round"}
        self._note_parameter("strategy_breadth", breadth)
        round_no = (max(rounds) if rounds else 0) + 1
        feedback = same if current_ok else [item for item in mine.values()
                                             if item["basis"] in {basis, f"o{obj_rev}:initial"}]
        material = self._strategy_material(snapshot, reasons=reasons, same_rounds=feedback,
                                           current_id=active_id if current_ok else None)
        if current_ok:
            instruction = (
                f"## STRATEGY REASSESSMENT (round {round_no})\n"
                "Reassess the strategy against the evidence above. If a prerequisite remains unverified, propose a feasible "
                "new check or a branch that can proceed independently. RETIRE affected open work when replacing it.\n"
                + self._kind_contract("strategy", {"current_strategy_id": active_id}) + "\n")
        else:
            instruction = (
                f"## STRATEGY TASK (round {round_no})\n"
                "Draft a testable strategy for the current objective, independently of any other strategist. "
                "Use the ready routes and capabilities shown below to choose feasible checks. If a required observation "
                "is unavailable, surface the blocker and pursue work that does not depend on it.\n" + plain.contract("strategy") + "\n")
        if target := self._quadron_target(snapshot):
            instruction += plain.RESEARCH_WORK_SCOPE + "\n"
            instruction += (f"Owner's target: {target} distinct Quadron research turns in parallel when evidence and quota allow. "
                            "Retain in-flight assignments. In a revision add only novel, independently runnable branches "
                            "whose outputs change a decision. Keep existing tasks by ID without re-listing them as new branches; "
                            "a distinct follow-up needs a specific title or declared, independently testable branch approach. "
                            "Never fill slots with administrative checks. If the target "
                            "is infeasible, name the limiting prerequisite.\n")
        proposer_count = int(breadth["value"])
        ordered_leads = self._spread_strategy_candidates(leads, proposer_count, prior_transport=proposal_attempts["transport_agents"])
        for lead in ordered_leads[:proposer_count]:
            role = self._briefing_role(lead)
            try:
                self._dispatch_to_agent(
                    snapshot, agent_id=lead["id"], role=role, subject=f"Strategy round {round_no} (objective rev {obj_rev})",
                    instruction=instruction, material=material, dispatch_kind="strategy", family="strategy",
                    context_meta={"objective_revision": obj_rev, "strategy_round": round_no, "strategy_basis": basis,
                                  "current_strategy_id": active_id if current_ok else None},
                    briefing_args={"agent_id": lead["id"], "role": role}, priority=90,
                    parameters={"selection": lead.get("selection"), "breadth": breadth, "reasons": reasons},
                )
                actions.append(f"strategy_dispatched:{lead['id']}:r{round_no}")
            except Exception as exc:
                self._error(f"strategy {lead['id']}", exc)
            snapshot = self._snapshot()

    def _dispatch_strategy_review(self, snapshot: dict[str, Any], round_no: int, item: Mapping[str, Any], actions: list[str]) -> None:
        rstate = snapshot.get("research") or {}
        strategies = rstate.get("strategies") or {}
        ids = item["slate"] if item["slate"] is not None else sorted(item["candidates"])
        current = item.get("current")
        if not ids:
            return
        retry = self._attempt_gate(snapshot, kind="review", key="strategy_round", value=round_no, label=f"strategy_review:r{round_no}")
        if retry is None:
            return
        authors = {str(strategies[sid].get("proposed_by")) for sid in ids}
        if current and (current_author := (strategies.get(current) or {}).get("proposed_by")):
            authors.add(str(current_author))
        reviewers = self._rank(snapshot, "review", now=self._now(), family="strategy_review",
                               exclude=authors, retry=retry, seed_key=f"strategy-review|{round_no}")
        if not reviewers:  # any independent strategist can judge strategies
            reviewers = self._rank(snapshot, "strategy", now=self._now(), family="strategy_review",
                                   exclude=authors, retry=retry, seed_key=f"strategy-review|{round_no}")
        if not reviewers:
            self._blocked["strategy_review"] = (f"no agent independent of the authors of round {round_no} can review it; "
                                                "the owner can approve a proposal directly")
            return
        blocks = []
        if current and isinstance(strategies.get(current), dict):
            cur = strategies[current]
            blocks.append(f"## OPTION `{current}` (keep the current strategy)\n" + json.dumps(
                {k: cur.get(k) for k in ("bottleneck", "baseline", "acceptance_checks", "branches", "assumptions")},
                ensure_ascii=False, separators=(",", ":")))
        for sid in ids:
            st = strategies[sid]
            blocks.append(f"## OPTION `{sid}` (proposed by {st.get('proposed_by')})\n" + json.dumps(
                {k: st.get(k) for k in ("bottleneck", "baseline", "solution_layers", "acceptance_checks", "branches", "assumptions", "role_decisions",
                                        "retire_task_ids", "activate_task_ids", "rationale") if k != "role_decisions" or st.get(k)},
                ensure_ascii=False, separators=(",", ":")))
        material = "\n\n".join(blocks)
        instruction = (
            f"## INDEPENDENT STRATEGY REVIEW (round {round_no})\n"
            + self._kind_contract("review", {"strategy_ids": ids, "current_strategy_id": current}) + "\n")
        if self._quadron_target(snapshot):
            instruction += ("Check that proposed Quadron branches require substantial investigation or computation, "
                            "have the inputs and tools they need, and produce individually verifiable outputs. "
                            "Use REVISE to combine superficial branches or replace inaccessible work.\n")
        if any(strategies[sid].get("role_decisions") for sid in ids):
            instruction += ("ACCEPT also approves any general role decisions in the selected option for future projects. "
                            "Give REVISE if a role change should be dropped or needs different evidence.\n")
        context = {"strategy_round": round_no, "strategy_ids": ids, "current_strategy_id": current,
                   "objective_revision": item.get("objective_revision"), "strategy_basis": item.get("basis")}
        proposer_routes = {r.get("route") for r in item["proposals"] if r.get("route") and r.get("agent_id") in authors}
        reviewers = self._spread_strategy_candidates(reviewers, 1, used_routes=proposer_routes,
                                                     prior_transport=retry["transport_agents"])
        reviewer = self._reviewer_for_material(
            snapshot, reviewers, instruction, material, context,
        )
        self._dispatch_to_agent(
            snapshot, agent_id=reviewer["id"], role=self._briefing_role(reviewer, preferred="independent_critic"),
            subject=f"Strategy review round {round_no}", instruction=instruction, material=material,
            dispatch_kind="review", family="strategy_review",
            context_meta=context,
            priority=88, parameters={"selection": reviewer.get("selection")},
        )
        self._release_unneeded_strategy_turns(item)
        actions.append(f"strategy_review_dispatched:r{round_no}->{reviewer['id']}")

    def _apply_strategy_review(self, snapshot: dict[str, Any], ctx: Mapping[str, Any], agent_p: dict[str, Any],
                               payload: Mapping[str, Any], summary: str, delivery_id: str) -> list[str]:
        decision = str(payload["decision"])
        ids = [str(x) for x in ctx.get("strategy_ids") or []]
        current = ctx.get("current_strategy_id")
        chosen = str(payload.get("strategy_id") or "")
        if not chosen and len(ids) == 1 and not current:
            chosen = ids[0]
        strategies = (snapshot.get("research") or {}).get("strategies") or {}
        self._notes[delivery_id] = str(payload.get("critique") or summary)
        acts = [f"review_recorded:strategy-r{ctx.get('strategy_round')}:{decision}"]
        if decision == "accept" and current and chosen == current:
            acts.append(f"strategy_kept_by_review:{current}")
        elif decision == "accept" and chosen in ids:
            acts.append(f"strategy_selected:{chosen}")
            if self.auto_approve_initial_strategy:
                acts += self._approve_selected_strategy(chosen)
        else:
            acts.append(f"strategy_not_selected:r{ctx.get('strategy_round')}")
        # Strategy authorship is learned like any competence: selected or not, by an independent reviewer.
        proposals = {action.removeprefix("strategy_proposed:"): row
                     for row in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
                     if row.get("dispatch_kind") == "strategy" and row.get("status") == "replied"
                     for action in row.get("actions") or [] if action.startswith("strategy_proposed:")}
        for sid in ids:
            author = str((strategies.get(sid) or {}).get("proposed_by") or "")
            note = self._record_learning(self._snapshot(), record_id=f"strat-{sid}", agent_id=author,
                                         task={"task_family": "strategy"}, assignment_id=None,
                                         accepted=decision == "accept" and sid == chosen, reviewer=agent_p["id"],
                                         work_dispatch=proposals.get(sid))
            if note:
                acts.append(note)
        return acts

    def _approve_selected_strategy(self, strat_id: str) -> list[str]:
        self._submit(self.owner_principal, f"appr-strat-{strat_id}", "research.approve_strategy", {"strategy_id": strat_id})
        acts = [f"strategy_approved:{strat_id}"]
        self._apply_strategy_decisions(self._snapshot(), acts)
        return acts

    def _apply_strategy_decisions(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Carry out the active strategy's task decisions (idempotent; also after owner approval)."""
        rstate = snapshot.get("research") or {}
        strat = (rstate.get("strategies") or {}).get(rstate.get("active_strategy_id") or "")
        if not isinstance(strat, dict) or strat.get("strategy_round") is None:
            return
        if strat.get("role_decisions") and strat["strategy_id"] not in (snapshot.get("control") or {}).get("recorded_org_role_strategies", []):
            proposer = self._agent_principal(snapshot, strat["proposed_by"])
            try:
                changes = org_roles.reviewed_role_decision(snapshot, strat["strategy_id"], proposer)
            except PermissionError:
                changes = {}
            if changes:
                events = self._submit(proposer, f"org-role-{_short_hash(strat['strategy_id'])}",
                                      "control.record_org_role_decision", {"strategy_id": strat["strategy_id"]})
                if events:
                    actions.append("org_role_decision_recorded")
        tasks = rstate.get("tasks") or {}
        activate = set(strat.get("activate_task_ids") or [])
        for tid in sorted(activate):
            if (tasks.get(tid) or {}).get("status") == "proposed":
                self._submit(self.owner_principal, f"activate-{tid}-{strat['strategy_id']}", "research.activate_task",
                             {"task_id": tid, "reason": f"adopted by strategy {strat['strategy_id']}"})
                actions.append(f"task_activated:{tid}")
        decided_at = str(strat.get("proposed_at") or "")
        for tid, task in sorted(tasks.items()):
            if not isinstance(task, dict):
                continue
            retire = tid in set(strat.get("retire_task_ids") or []) and task.get("status") == "open"
            # A proposal the strategy saw and did not adopt has been decided on.
            retire = retire or (task.get("status") == "proposed" and tid not in activate and str(task.get("created_at", "")) < decided_at)
            if not retire:
                continue
            try:
                self._submit(self.owner_principal, f"retire-{tid}-{strat['strategy_id']}", "research.retire_task",
                             {"task_id": tid, "reason": f"decided by strategy {strat['strategy_id']}"})
                actions.append(f"task_retired:{tid}")
            except ValueError:
                pass  # held by an active assignment: it finishes first

    def _apply_initiative(self, agent_p: dict[str, Any], payload: Mapping[str, Any], delivery_id: str,
                          *, parent_task_id: str | None = None) -> list[str]:
        """New work and strategy concerns raised by an agent; authority follows its verified record."""
        acts: list[str] = []
        snapshot = self._snapshot()
        authority = adaptive.delegated_authority(snapshot, agent_p["id"])
        checks = (snapshot.get("research") or {}).get("progress_checks") or {}
        proposals = payload.get("proposals")
        for prop in proposals[:4] if isinstance(proposals, list) else []:
            if not isinstance(prop, dict) or not str(prop.get("title") or "").strip() or not str(prop.get("objective") or "").strip():
                continue
            # Same proposal (by content) is one task: repeated initiatives do not multiply work.
            tid = f"T-prop-{_short_hash(' '.join(str(prop['title']).lower().split()), ' '.join(str(prop['objective']).lower().split()))}"
            if tid in ((snapshot.get("research") or {}).get("tasks") or {}):
                continue
            recipient = str(prop.get("delegate_to") or "").strip()
            if recipient == agent_p["id"] or recipient not in ((snapshot.get("sessions") or {}).get("agents") or {}):
                if recipient:
                    acts.append("delegation_recipient_unavailable")
                recipient = ""
            body: dict[str, Any] = {
                "task_id": tid, "title": str(prop["title"]), "objective": str(prop["objective"]),
                "required_capabilities": [str(c) for c in (prop.get("required_capabilities") or [])],
                "require_independent_review": True, "proposed_by": agent_p["id"],
                "proposed": not authority["value"],
                **({"parent_task_id": parent_task_id} if parent_task_id else {}),
                **({"delegate_to": recipient} if recipient else {}),
                **({"team_hint": prop["team_hint"]} if prop.get("team_hint") else {}),
                **({"rationale": str(prop["rationale"])} if prop.get("rationale") else {}),
                **({"check_id": str(prop["check_id"])} if str(prop.get("check_id") or "") in checks else {}),
            }
            try:
                self._submit(self.owner_principal, f"open-prop-{tid}", "research.open", body)
            except (KeyError, ValueError) as exc:
                acts.append(f"task_proposal_rejected:{tid}:{exc}")
                continue
            snapshot = self._snapshot()
            acts.append(f"task_proposed:{tid}:{'opened' if authority['value'] else 'awaiting_strategy'}")
        formula = payload.get("team_formula")
        if isinstance(formula, dict) and str(formula.get("expression") or "").strip():
            expr = " ".join(str(formula["expression"]).split())
            fid = f"F-{_short_hash(expr)}"
            if fid not in ((snapshot.get("research") or {}).get("formulas") or {}):
                try:
                    self._submit(self.owner_principal, f"formula-{fid}", "research.propose_formula", {
                        "formula_id": fid, "expression": expr, "proposed_by": agent_p["id"],
                        "rationale": str(formula.get("rationale") or "")})
                    acts.append(f"team_formula_proposed:{fid}")
                except (ValueError, PermissionError) as exc:
                    acts.append(f"team_formula_rejected:{_short_hash(expr)}:{exc}")
        concern = payload.get("strategy_concern")
        if isinstance(concern, dict):
            text = str(concern.get("text") or concern.get("summary") or "").strip()
            evidence = [e for e in (concern.get("evidence") or []) if e]
        else:
            text, evidence = (str(concern).strip() if isinstance(concern, str) else ""), []
        if text:
            # A concern triggers reassessment when it carries evidence, whoever raises it; an
            # agent with a verified record is trusted to raise one without attaching evidence.
            self._notes[delivery_id] = text + (f"\nEvidence: {json.dumps(evidence, ensure_ascii=False)}" if evidence else "")
            counted = bool(evidence) or bool(authority["value"])
            acts.append(f"strategy_concern:{agent_p['id']}:{'counted' if counted else 'noted'}")
        return acts

    def _step_workspace(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Offer distinct, bounded work to idle agents when workspace content changes."""
        control = snapshot.get("control") or {}
        revision = int(control.get("objective_revision") or 0)
        research_state = snapshot.get("research") or {}
        strategy_id = research_state.get("active_strategy_id")
        if not revision:
            return
        tasks = research_state.get("tasks") or {}
        ready = {key: task for key, task in sorted(tasks.items())
                 if task.get("status") == "open" and not task.get("branch_id")
                 and not task.get("is_side_work") and not task.get("is_exploration")
                 and not research.unmet_dependencies(research_state, task)
                 and not adaptive.task_attempts(snapshot, key, task)["exhausted"]}
        if strategy_id and not ready:
            return
        items = [(tid, (task.get("assignment_ids") or [None])[-1], task.get("title"), task.get("objective"),
                  task.get("delegate_to"), sorted(task.get("required_capabilities") or []),
                  sorted(task.get("dependencies") or [])) for tid, task in ready.items()]
        key = _short_hash(revision, strategy_id, "workspace-actions-v2", str(control.get("objective") or ""), json.dumps(items))
        ledger = snapshot.get("dispatch") or {}
        offered = dispatch_ledger.workspace_offers(ledger)
        active = [r for r in dispatch_ledger.open_dispatches(snapshot).values() if r.get("dispatch_kind") == "workspace"]
        active.extend(r for r in dispatch_ledger.open_stages(snapshot).values() if r.get("kind") == "workspace")
        if any((r.get("context") or {}).get("workspace_key") != key for r in active):
            return
        occupied = {r["agent_id"] for r in active}
        slots = min(4, 8 - len(occupied))
        if slots <= 0:
            return
        allocated = {task_id for r in active for task_id in (r.get("context") or {}).get("claim_options", [])}
        for record in (ledger.get("dispatches") or {}).values():
            context = record.get("context") or {}
            if record.get("dispatch_kind") == "workspace" and context.get("workspace_key") == key:
                allocated.update(context.get("claim_options") or [])
        ranked = self._rank(snapshot, "research", now=self._now(), family="general",
                            exclude=self._open_breaker_agents(snapshot) | occupied, seed_key=f"workspace:{key}")
        if not strategy_id and len(ranked) > 4:
            strategists = self._rank(snapshot, "strategy", now=self._now(), family="strategy")
            reserved = {agent["id"] for agent in strategists[:2]}
            ranked = [agent for agent in ranked if agent["id"] not in reserved]
        candidates = []
        for agent in ranked:
            agent_id = str(agent["id"])
            if self._route_for(agent_id, agent) not in self._LOCAL_ROUTES:
                continue
            caps = set(agent.get("capabilities") or [])
            options = [(task_id, task) for task_id, task in ready.items()
                       if (not task.get("delegate_to") or task.get("delegate_to") == agent_id)
                       and set(task.get("required_capabilities") or []) <= caps]
            options.sort(key=lambda item: item[1].get("delegate_to") != agent_id)
            if offered.get(agent_id) != key:
                candidates.append((agent, options))
        lenses = (
            "a reproducible baseline", "a distinct implementation approach", "an assumption that could invalidate the plan",
            "a discriminating test", "a resource bottleneck", "a quality regression check", "a failure mode and a cheap check",
            "a dependency that can be verified now", "an option that can be eliminated cheaply",
        )
        offer_number = sum(value == key for value in offered.values()) + len(occupied)
        for agent, options in sorted(candidates, key=lambda item: (
                not any(task.get("delegate_to") == item[0]["id"] for _, task in item[1]), not item[1])):
            options = [(task_id, task) for task_id, task in options if task_id not in allocated][:1]
            if ready and not options:
                continue
            agent_id = str(agent["id"])
            room = scheduling.pool_headroom(snapshot, str(agent.get("pool") or "default"), self._now())
            if room is not None and room < 1:
                continue
            objective = str(control.get("objective") or "")[:700]
            listing = "\n".join(f"{task_id}  {str(task.get('title') or '')[:150]}"
                                for task_id, task in options)
            if options:
                prompt = ("Use an exact task ID from the list. Reply CLAIM: <listed task ID>, "
                          "HELP: <listed task ID> :: <question>, or PASS.")
            else:
                prompt = (
                    "There are no claimable task IDs in this offer. "
                    f"Find {lenses[offer_number % len(lenses)]}. "
                    "Reply PROPOSE: title :: one falsifiable test, FINDING: observation, or PASS."
                )
            prompt += " If a specific finding or question is useful to a peer, add one SAY: <agent> :: <message> line."
            try:
                self._dispatch_to_agent(
                    snapshot, agent_id=agent_id, role=self._briefing_role(agent),
                    subject="Workspace", instruction=prompt, material=f"{objective}\n{listing}",
                    dispatch_kind="workspace", family="general", priority=45, deadline_override_s=90,
                    context_meta={"workspace_key": key, "claim_options": [tid for tid, _ in options],
                                  "objective_revision": revision, "strategy_id": strategy_id,
                                  "epoch": control.get("epoch")},
                )
            except (PermissionError, QuotaHeld) as exc:
                self._blocked[f"workspace:{agent_id}"] = str(exc)
                continue
            actions.append(f"workspace_offered:{agent_id}")
            allocated.update(task_id for task_id, _ in options)
            offer_number += 1
            slots -= 1
            if slots <= 0:
                break
            snapshot = self._snapshot()

    def _apply_workspace_reply(self, snapshot: dict[str, Any], record: dict[str, Any],
                               agent: dict[str, Any], payload: dict[str, Any], actions: list[str]) -> list[str]:
        context = record["context"]
        delivery = record["dispatch_id"]
        if len({key for key in ("claim", "proposals", "finding", "help", "pass") if payload.get(key)}) != 1:
            raise ContractError("Choose one workspace action.")
        if (snapshot.get("control") or {}).get("mode") != "running":
            raise PermissionError("workspace paused")
        if payload.get("claim"):
            task_id = str(payload["claim"]).strip()
            if task_id not in context["claim_options"]:
                raise ContractError("Claim a task from this offer.")
            assignment_id = f"claim-{_short_hash(delivery, task_id)}"
            task = snapshot["research"]["tasks"][task_id]
            session = snapshot["sessions"]["agents"][agent["id"]]
            lease = adaptive.assignment_lease(snapshot, route=self._route_for(agent["id"], session),
                                              family=adaptive.task_family(task))
            pool = str(session.get("pool") or session.get("provider_pool") or "default")
            room = scheduling.pool_headroom(snapshot, pool, self._now())
            if room is not None and room < 1:
                raise QuotaHeld("workspace claim is waiting for quota")
            self._submit(agent, f"claim-{delivery}", "research.claim", {
                "task_id": task_id, "assignment_id": assignment_id, "epoch": context["epoch"],
                "objective_revision": context["objective_revision"], "strategy_id": context["strategy_id"],
                "lease_until": _iso(self._now() + timedelta(seconds=float(lease["value"]))),
            })
            actions.append(f"workspace_claimed:{task_id}:{agent['id']}")
        elif payload.get("proposals"):
            actions.extend(self._apply_initiative(agent, payload, delivery))
        elif payload.get("help"):
            task_id, sep, question = str(payload["help"]).partition("::")
            if not sep or task_id.strip() not in context["claim_options"] or not question.strip():
                raise ContractError("Name an offered task and a concrete question.")
            self._submit(agent, f"workspace-help-{delivery}", "research.request_help", {
                "help_id": f"help-{_short_hash(delivery)}", "task_id": task_id.strip(), "question": question.strip(),
            })
            actions.append("workspace_help_requested")
        elif payload.get("finding"):
            self._submit(agent, f"workspace-finding-{delivery}", "knowledge.claim", {
                "claim_id": f"workspace-{_short_hash(delivery)}", "revision": 1, "text": str(payload["finding"]),
                "status": "proposed", "uncertainty": {"level": "unknown", "basis": "Unverified agent observation."},
            })
            actions.append("workspace_finding_recorded")
        return actions

    def _step_schedule_and_dispatch(self, actions: list[str]) -> None:
        """Dispatch ready work while capacity exists; never write a plan when nothing is ready."""
        snapshot = self._snapshot()
        rstate = snapshot.get("research") or {}
        for aid, assignment in (rstate.get("assignments") or {}).items():
            task = (rstate.get("tasks") or {}).get(assignment.get("task_id")) or {}
            if task.get("status") == "open" and assignment.get("cancelled_reason") == "no_progress":
                self._blocked[f"no_progress:{aid}"] = "Released the assignment for a fresh approach after repeated partial reports"
        for task_id, task in sorted((rstate.get("tasks") or {}).items()):
            if isinstance(task, dict) and task.get("status") == "open":
                tried = adaptive.task_attempts(snapshot, task_id, task)
                if tried["exhausted"]:
                    self._blocked[f"task:{task_id}"] = (f"{tried['failures']} quality failures, "
                                                        f"{tried['transport_failures']} transport failures, {tried['rounds']} partial/blocked rounds; "
                                                        f"held for strategy reassessment ({tried['cap']['basis']})")
                elif unmet := research.unmet_dependencies(rstate, task):
                    self._blocked[f"task:{task_id}"] = f"waiting for prerequisites: {', '.join(unmet)}"
        now = self._now()
        # Tasks whose last plan could not be applied wait (exponential back-off) so one bad task
        # neither blocks the others nor writes a plan event every tick.
        excluded = {t for t, (_n, until) in self._plan_failures.items() if until > now}
        for rec in self._unconfirmed_external_records(snapshot):
            if rec.get("dispatch_kind") == "task" and (tid := (rec.get("context") or {}).get("task_id")):
                excluded.add(tid)
                self._blocked[f"reconcile:{tid}"] = "Original delivery is awaiting reconciliation"
        for offer in dispatch_ledger.open_dispatches(snapshot).values():
            if offer.get("dispatch_kind") == "workspace":
                excluded.update((offer.get("context") or {}).get("claim_options") or [])
        try:
            self._schedule_loop(now, excluded, actions)
        finally:
            # Work held because a provider pool's quota is committed is visible, not silent.
            snapshot = self._snapshot()
            agents = (snapshot.get("sessions") or {}).get("agents") or {}
            for pool in sorted({str(a.get("pool") or a.get("provider_pool") or "default") for a in agents.values() if isinstance(a, dict)}):
                room = scheduling.pool_headroom(snapshot, pool, now)
                if room is not None and room < 1:
                    self._blocked[f"quota:{pool}"] = f"pool {pool}: remaining quota already committed ({room:g} units free); work waits"

    def _open_initial_evidence(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """In a newly delegated parallel project, start one scoped baseline while strategy is prepared."""
        control = snapshot.get("control") or {}
        research_state = snapshot.get("research") or {}
        objective = str(control.get("objective") or "").strip()
        if (not self.auto_approve_initial_strategy or not objective or control.get("mode") != "running"
                or research_state.get("tasks") or research_state.get("strategies") or self.ports.get("source_improvement")):
            return
        unavailable = self._unroutable_agents(snapshot)
        candidates = [aid for aid, agent in (snapshot.get("sessions") or {}).get("agents", {}).items()
                      if aid not in unavailable and self._route_for(aid, agent) == "carrier_queue"
                      and agent_registry.provider_of(agent) == "chatgpt" and "research" in (agent.get("capabilities") or ())
                      and sessions.is_eligible(agent, now=self._now(), require_endpoint=True)[0]
                      and adaptive.agent_load(snapshot, aid, self._now()) < adaptive.capacity(agent)]
        if not candidates:
            return
        tid = f"initial-evidence-o{control['objective_revision']}"

        def still_new(db: Any) -> None:
            live = self._working_snapshot_tx(db)
            current = live.get("control") or {}
            rs = live.get("research") or {}
            if (current.get("mode") != "running" or current.get("epoch") != control.get("epoch")
                    or current.get("objective_revision") != control["objective_revision"] or rs.get("tasks") or rs.get("strategies")):
                raise StaleContext("initial research scope changed")

        try:
            self._submit_many(self.owner_principal, [(f"open-{tid}", "research.open", {
                "task_id": tid, "title": "Establish the starting evidence for the project objective",
                "objective": f"For the objective below, identify and check one specific baseline claim using the available "
                             f"project material or an attributable source. Return the observation, reference, and its "
                             f"consequence for the first comparison. Report missing evidence explicitly.\n{objective}",
                "expected_minutes": 5, "required_capabilities": ["research"], "require_independent_review": True,
                "delegate_to": min(candidates, key=lambda aid: (adaptive.last_dispatch_at(snapshot, aid), aid)),
            })], precondition=still_new)
        except StaleContext:
            return
        actions.append(f"initial_evidence_opened:{tid}")

    def _schedule_loop(self, now: datetime, excluded: set[str], actions: list[str]) -> None:
        pilot_role_preferences = bool(self.ports.get("quadron_parallel_target"))
        for _ in range(64):  # loop guard only; each pass assigns at least one agent or stops
            snapshot = self._snapshot()
            rs = snapshot.get("research") or {}
            ready = {tid for tid, task in (rs.get("tasks") or {}).items() if task.get("status") == "open" and tid not in excluded}
            if not ready or snapshot.get("control", {}).get("mode") != "running":
                return
            excluded_agents = sorted(self._unroutable_agents(snapshot) | self._open_breaker_agents(snapshot))
            held_pairs = {}
            for assignment in (rs.get("assignments") or {}).values():
                failure = assignment.get("dispatch_failure") or {}
                tid, aid = assignment.get("task_id"), assignment.get("agent_id")
                until = _parse(failure.get("retry_after"))
                if tid not in ready or until is None or now >= until:
                    continue
                agent = (snapshot.get("sessions") or {}).get("agents", {}).get(aid) or {}
                route = self._route_for(aid, agent)
                if failure.get("scope") == self._task_dispatch_scope(snapshot, rs["tasks"][tid], aid, route):
                    held_pairs.setdefault(tid, set()).add(aid)
                    self._blocked[f"preflight:{tid}:{aid}"] = f"{failure['detail']} (next probe {failure['retry_after']})"
            plan_id = f"sched-plan-{uuid.uuid4().hex[:12]}"
            plan_body: dict[str, Any] = {
                "pool": "default", "auto_from_view": True, "require_ready": True,
                **({"exclude_task_agents": {tid: sorted(aids) for tid, aids in held_pairs.items()}} if held_pairs else {}),
                "exclude_tasks": sorted(excluded),
                "exclude_agents": excluded_agents,
                "prefer_distinct_work": pilot_role_preferences or (len(ready) > 1 and bool(self._quadron_target(snapshot))),
                "pilot_role_preferences": pilot_role_preferences,
            }
            if self.structure_mode != "off":
                plan_body["plan_id"] = plan_id
                plan_body["structure_experiment"] = {
                    "enabled": True, "shadow": self.structure_mode == "shadow",
                    "canary_enabled": self.structure_mode == "canary",
                }
            try:
                plan_ev = self._submit(self.owner_principal, plan_id, "scheduling.plan", plan_body)
            except scheduling.NoReadyWork:
                return
            chosen = (plan_ev[0]["body"] or {}).get("chosen") if plan_ev else None
            if not isinstance(chosen, dict):
                return
            task_id = str(chosen.get("task_id"))
            try:
                selection = chosen.get("structure_experiment")
                if selection is not None:
                    self._submit(self.owner_principal, f"structure-{plan_id}", "learning.structure_selection",
                                 {"selection": {**selection, "task_id": task_id}})
                applied = self._assign_and_dispatch(snapshot, chosen, actions)
            except _PreflightHeld:
                continue
            except (ValueError, PermissionError, KeyError) as exc:
                count = self._plan_failures.get(task_id, (0, now))[0] + 1
                wait = min(3600.0, max(1.0, self.poll_interval_seconds) * (2 ** min(count, 12)))
                self._plan_failures[task_id] = (count, now + timedelta(seconds=wait))
                self._blocked[f"plan:{task_id}"] = f"plan could not be applied ({exc}); retry in {wait:.0f}s"
                self._error(f"plan {task_id}", exc)
                excluded.add(task_id)
                continue
            self._plan_failures.pop(task_id, None)
            excluded.add(task_id)
            if not applied:
                return

    @staticmethod
    def _task_work_estimate(task: Mapping[str, Any], available_seconds: float | None = None) -> dict[str, Any]:
        """A planning estimate, separate from time spent waiting for delivery or results."""
        minutes = task.get("expected_minutes")
        if type(minutes) is int and minutes > 0:
            max_seconds = int(adaptive.PARAMETER_BOUNDS["assignment_lease_s"][1])
            expected = min(minutes, max_seconds // 60) * 60
            source = "declared_estimate"
        else:
            expected = 480 if task.get("prerequisite") or task.get("rework") else 900
            source = "scope_prior"
        if available_seconds is not None and 0 < available_seconds < expected:
            return {"expected_seconds": max(1, int(available_seconds)), "source": source, "limited_by_lease": True}
        return {"expected_seconds": expected, "source": source}

    def _task_work_instruction(self, snapshot: dict[str, Any], task: Mapping[str, Any], estimate: Mapping[str, Any], *,
                               show_estimate: bool = True) -> str:
        seconds = int(estimate["expected_seconds"])
        duration = f"{seconds} seconds" if seconds < 60 else f"{seconds / 60:g} minutes"
        task_id = str(task.get("id") or task.get("task_id") or "")
        check_id = self._declared_check(snapshot, task_id)
        check = ((snapshot.get("research") or {}).get("progress_checks") or {}).get(check_id) or {}
        scope = " ".join(str(task.get("objective") or task.get("title") or "").split())
        check_title = " ".join(str(check.get("title") or "").split())
        scope_preview = scope if len(scope) <= 240 else scope[:237] + "…"
        criterion = f" Verify {check_id} ({check_title[:140]})." if check_id else " Give evidence a reviewer can reproduce."
        estimate_line = f"Estimated useful work is about {duration}. Report when the evidence is ready.\n" if show_estimate else ""
        return (f"{estimate_line}"
                f"Work scope: {scope_preview}.{criterion}\n"
                "DONE when the deliverable is supported. For PARTIAL, give findings and NEXT. "
                "For BLOCKED, name the missing prerequisite and what you tried. For FAILED, state what the evidence ruled out.")

    def _assign_and_dispatch(self, snapshot: dict[str, Any], chosen: dict[str, Any], actions: list[str]) -> bool:
        task_id = str(chosen["task_id"])
        team = chosen.get("chosen_team") or {}
        members = list(team.get("members") or [])
        rstate = snapshot.get("research") or {}
        task = (rstate.get("tasks") or {}).get(task_id)
        if not members or not isinstance(task, dict) or task.get("status") != "open":
            return False
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        family = adaptive.task_family(task)
        now = self._now()
        leases: dict[str, dict[str, Any]] = {}
        for member in members:
            route = self._route_for(member, agents.get(member) or {})
            if self.assignment_lease_seconds:
                lease = {"value": self.assignment_lease_seconds, "source": "owner_config", "n": None, "basis": "engine assignment_lease_seconds"}
            else:
                lease = adaptive.assignment_lease(snapshot, route=route, family=family)
                expected_seconds = self._task_work_estimate(task)["expected_seconds"]
                max_seconds = adaptive.PARAMETER_BOUNDS["assignment_lease_s"][1]
                scoped_lease = min(max_seconds, expected_seconds + max(120, expected_seconds // 5))
                if float(lease["value"]) < scoped_lease:
                    lease = {**lease, "value": scoped_lease, "source": "scope_adjusted",
                             "basis": lease["basis"] + ". Includes scope estimate with reporting margin"}
                if route == "carrier_queue" and not task.get("rework") and float(lease["value"]) < 1200:
                    lease = {**lease, "value": 1200, "basis": lease["basis"] + "; primary Quadron research window"}
            leases[member] = lease
            self._note_parameter(f"assignment_lease[{route},{family}]", lease)
        assigned: list[tuple[str, str]] = []
        basis = team.get("basis") or {}
        # The forecast the choice was made on, kept with the assignment so outcomes can test it.
        prediction = {"p_team": round(min(1.0, max(0.0, float(team.get("p_low", 0.0)))), 6),
                      "member_p": {str(k): float(v) for k, v in (basis.get("member_p") or {}).items()},
                      "c": {str(k): float(v) for k, v in (basis.get("complementarity") or {}).items()}
                      if isinstance(basis.get("complementarity"), Mapping) else {},
                      "model": str(basis.get("team_model") or "pairwise"),
                      **({"best": str(basis["best_member"])} if basis.get("best_member") else {})} if basis.get("member_p") else None
        if len(members) == 1:
            aid = f"asgn-{task_id}-{members[0]}-{uuid.uuid4().hex[:6]}"
            lease_until = _iso(now + timedelta(seconds=float(leases[members[0]]["value"])))
            self._submit(self.owner_principal, f"assign-{aid}", "research.assign",
                         {"task_id": task_id, "assignment_id": aid, "agent_id": members[0], "lease_until": lease_until,
                          **({"prediction": prediction} if prediction else {})})
            assigned.append((aid, members[0]))
        else:
            team_id = f"team-{task_id}-{uuid.uuid4().hex[:6]}"
            team_lease = max(float(lease["value"]) for lease in leases.values())
            ev = self._submit(self.owner_principal, f"team-{team_id}", "research.propose_team", {
                "team_id": team_id, "task_id": task_id,
                "required_capabilities": task.get("required_capabilities") or ["research"],
                "require_independent_review": bool(task.get("require_independent_review", True)),
                "members": members,  # the Scheduler's choice, validated by Research
                **({"prediction": prediction} if prediction else {}),
                "lease_until": _iso(now + timedelta(seconds=team_lease)),
            })
            for a in ev[0]["body"].get("assignments", []):
                assigned.append((a["assignment_id"], a["agent_id"]))
        if not assigned:
            return False
        fresh = self._snapshot()
        agents = (fresh.get("sessions") or {}).get("agents") or {}
        blind = bool(task.get("branch_id"))
        dispatched = False
        failures = []
        recorded_failures = 0
        for aid, member in assigned:
            agent = agents.get(member) or {}
            role = self._briefing_role(agent)
            try:
                self._dispatch_to_agent(
                    self._snapshot(), agent_id=member, role=role, subject=f"Task {task_id}: {task.get('title', '')}"[:240],
                    material=self._rework_text(task) + self._help_answers_text(fresh, task_id) + self._team_text(fresh, member, members, task),
                    instruction=f"## REPLY\n{_CONTRACTS['task']}\n",
                    dispatch_kind="task", family=family,
                    context_meta={"task_id": task_id, "assignment_id": aid, "task_family": family},
                    briefing_args={"agent_id": member, "role": role, "task_id": task_id, "assignment_id": aid,
                                   "blind_peer_isolation": blind},
                    deadline_override_s=float(leases.get(member, {"value": 0})["value"]) or None,
                    # Calibration needs a prediction, not a lower bound: the member's posterior mean.
                    parameters={"p_pred": round(adaptive.competence(fresh, agent_id=member, family=family)["mean"], 6),
                                "team_p_low": float(team.get("p_low", 0.0)), "team_size": len(members),
                                "lease": leases.get(member)},
                )
                actions.append(f"task_dispatched:{task_id}->{member}")
                dispatched = True
            except Exception as exc:  # one failed dispatch must not hide the others
                self._error(f"dispatch task {task_id}->{member}", exc)
                actions.append(f"task_dispatch_failed:{task_id}->{member}")
                live = self._snapshot()
                current = (live["research"].get("assignments") or {}).get(aid) or {}
                # A sender may commit its dispatch before a later hook raises. Closed or
                # uncertain attempts still belong to reconciliation, including after restart.
                history = live.get("dispatch") or {}
                has_attempt = any((row.get("context") or {}).get("assignment_id") == aid
                                  for name in ("dispatches", "stages") for row in (history.get(name) or {}).values())
                if current.get("status") == "active" and not has_attempt:
                    route = self._route_for(member, agents.get(member) or {})
                    deterministic = isinstance(exc, InstructionBudgetExceeded)
                    frame = exc.__traceback__
                    while frame and frame.tb_next:
                        frame = frame.tb_next
                    failure = {"stage": frame.tb_frame.f_code.co_name if frame else "dispatch",
                               "error_type": type(exc).__name__, "detail": str(exc)[:500], "route": route,
                               "retry": "scope_change_or_backoff",
                               "retry_after": _iso(self._now() + timedelta(seconds=300 if deterministic else max(5, self.poll_interval_seconds))),
                               "scope": self._task_dispatch_scope(live, task, member, route),
                               **({"input_sha256": exc.input_sha256} if deterministic else {})}
                    self._release_assignment(aid, "dispatch_preflight_failed", actions, dispatch_failure=failure)
                    recorded_failures += 1
                failures.append(exc)
        if not dispatched and failures:
            if recorded_failures == len(failures):
                raise _PreflightHeld() from failures[-1]
            raise ValueError(str(failures[-1])) from failures[-1]
        return True

    def _task_dispatch_scope(self, snapshot: Mapping[str, Any], task: Mapping[str, Any], member: str, route: str) -> str:
        agent = (snapshot.get("sessions") or {}).get("agents", {}).get(member) or {}
        control_state = snapshot.get("control") or {}
        research_state = snapshot.get("research") or {}
        shape = {k: v for k, v in task.items() if k not in {
            "assignment_ids", "status", "team_id", "created_at", "assigned_at", "latest_assignment_id"}}
        return _short_hash(json.dumps(shape, sort_keys=True), control_state.get("epoch"), control_state.get("objective_revision"),
                           research_state.get("active_strategy_id"), research_state.get("criteria_revision"),
                           agent.get("generation"), agent.get("endpoint_ref"), route, adaptive.context_budget(snapshot, route)["value"],
                           bool(self.ports.get("quadron_drive_results")), bool(self.ports.get("maintenance_board")))

    def _release_assignment(self, assignment_id: str, reason: str, actions: list[str],
                            *, dispatch_failure: dict[str, Any] | None = None) -> None:
        self._submit(self.owner_principal, f"cancel-asgn-{assignment_id}-{reason}", "research.cancel_assignment",
                     {"assignment_id": assignment_id, "reason": reason,
                      **({"dispatch_failure": dispatch_failure} if dispatch_failure else {})})
        actions.append(f"assignment_released:{assignment_id}:{reason}")

    @staticmethod
    def _team_text(snapshot: dict[str, Any], member: str, members: list[str], task: Mapping[str, Any]) -> str:
        """Members of a team see explicit capability-partitioned sub-commitments to prevent duplicate work."""
        if len(members) < 2:
            return ""
        subs = harmony.build_team_subcommitments(snapshot, task=task, members=members)
        lines = []
        own_sub: dict[str, Any] | None = None
        for sub in subs:
            tag = " (you)" if sub["agent_id"] == member else ""
            if sub["agent_id"] == member:
                own_sub = sub
            lines.append(f"- {sub['agent_id']}{tag}: owns [{', '.join(sub['owned_capabilities']) or 'general'}] -> {sub['deliverable']}")
        triggers = ", ".join((own_sub or {}).get("invalidation_triggers") or [])
        return (
            "## TEAM JOINT COMMITMENT\nThis task is worked by a team with partitioned sub-commitments:\n"
            + "\n".join(lines)
            + f"\nYour sub-commitment is invalidated if: {triggers}. "
            + "Take ONLY your owned part, cite what you contributed, and use `help_request` naming a capability to coordinate.\n\n"
        )

    @staticmethod
    def _help_answers_text(snapshot: dict[str, Any], task_id: str) -> str:
        """Answered help for this task, so whoever works it next actually receives the answer."""
        lines = []
        for hid, req in sorted(((snapshot.get("research") or {}).get("help_requests") or {}).items()):
            if not isinstance(req, dict) or req.get("task_id") != task_id or req.get("status") != "awaiting_requester":
                continue
            reply = (req.get("replies") or [{}])[-1]
            lines.append(f"- `{hid}` (asked: {req.get('question', '')}): {reply.get('text', '')}")
        if not lines:
            return ""
        # Keep room for the contract on chat routes; extra answers are named, never dropped silently.
        kept: list[str] = []
        used = 0
        for line in lines:
            if used + len(line) > 2400 and kept:
                break
            kept.append(line)
            used += len(line)
        if len(kept) < len(lines):
            kept.append(f"- [{len(lines) - len(kept)} further help answers are recorded on the task's help requests]")
        lines = kept
        return "## HELP ANSWERS FOR THIS TASK\n" + "\n".join(lines) + "\nFor each, add a line RESOLVED: <id> or UNRESOLVED: <id>.\n\n"

    def _step_continuations(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Resume work that reported progress or is unblocked.

        An active assignment whose holder has nothing outstanding gets a continuation turn
        when its last result was ``partial`` (keep going), or ``blocked`` and an answer to
        its help request is waiting. The work lease bounds how long this can continue.
        """
        rstate = snapshot.get("research") or {}
        results = rstate.get("results") or {}
        now = self._now()
        for aid, asgn in sorted((rstate.get("assignments") or {}).items()):
            if not isinstance(asgn, dict) or asgn.get("status") != "active":
                continue
            until = _parse(asgn.get("lease_until"))
            if until is not None and until <= now:
                continue
            last = results.get(str(asgn.get("last_result_id") or "")) or {}
            status = last.get("status")
            task_id = str(asgn.get("task_id"))
            if dispatch_ledger.find_open(snapshot, kind="task", key="assignment_id", value=aid):
                continue
            if status is None:
                try:
                    self._resend_undelivered(snapshot, aid, asgn, until, now, actions)
                except Exception as exc:
                    self._error(f"resend {aid}", exc)
                snapshot = self._snapshot()
                continue
            if status not in {"partial", "blocked"}:
                continue
            tried = adaptive.task_attempts(snapshot, task_id, (rstate.get("tasks") or {}).get(task_id))
            if tried["exhausted"]:
                self._blocked[f"task:{task_id}"] = (f"{tried['failures']} quality failures, "
                                                    f"{tried['transport_failures']} transport failures, {tried['rounds']} partial/blocked rounds; "
                                                    f"held for strategy reassessment ({tried['cap']['basis']}, "
                                                    f"continuation ceiling {tried['continuation_ceiling']['value']})")
                self._release_assignment(aid, "attempt_budget_exhausted", actions)
                continue
            help_text = self._help_answers_text(snapshot, task_id)
            if status == "blocked" and not help_text:
                pending_help = any(req.get("task_id") == task_id and req.get("status") in {"open", "claimed"}
                                   for req in (rstate.get("help_requests") or {}).values())
                if not pending_help:
                    self._release_assignment(aid, "blocked_without_help", actions)
                continue
            if status == "partial" and not self._made_progress(results, aid, last):
                self._blocked[f"no_progress:{aid}"] = "Released the assignment for a fresh approach after repeated partial reports"
                self._release_assignment(aid, "no_progress", actions)
                continue
            marker = f"{aid}|{last.get('result_id')}"
            retries = adaptive.context_attempts(snapshot, kind="task", key="continues", value_=marker)
            if retries["quality_failures"] or retries["transport_failures"] >= int(adaptive.attempt_cap(snapshot, "task")["value"]):
                self._release_assignment(aid, "continuation_attempt_failed", actions)
                snapshot = self._snapshot()
                continue
            try:
                agents = (snapshot.get("sessions") or {}).get("agents") or {}
                agent_id = str(asgn.get("agent_id"))
                if status == "blocked" and adaptive.agent_load(snapshot, agent_id, now) >= adaptive.capacity(agents.get(agent_id) or {}):
                    continue  # waiting for help released the slot; reacquire one before continuing
                if agent_id in self._unroutable_agents(snapshot) | self._open_breaker_agents(snapshot):
                    continue
                last_failure = _parse(retries["transport_agents"].get(agent_id))
                if last_failure and (now - last_failure).total_seconds() < self.poll_interval_seconds:
                    continue
                task = (rstate.get("tasks") or {}).get(task_id) or {}
                role = self._briefing_role(agents.get(agent_id) or {})
                self._dispatch_to_agent(
                    snapshot, agent_id=agent_id, role=role, subject=f"Continue task {task_id}",
                    material=help_text + f"## YOUR LAST REPORT ON TASK {task_id} ({status})\n{last.get('summary', '')}\n",
                    instruction=(f"## CONTINUE TASK {task_id}\nContinue from your last report.\n\n"
                                 f"## REPLY\n{_CONTRACTS['task']}\n"),
                    dispatch_kind="task", family=adaptive.task_family(task),
                    context_meta={"task_id": task_id, "assignment_id": aid, "task_family": adaptive.task_family(task),
                                  "continues": marker},
                    briefing_args={"agent_id": agent_id, "role": role, "task_id": task_id, "assignment_id": aid},
                    deadline_override_s=(until - now).total_seconds() if until else None,
                )
                actions.append(f"task_continued:{task_id}->{agent_id}:{status}")
                snapshot = self._snapshot()
            except Exception as exc:
                self._error(f"continue {aid}", exc)

    @staticmethod
    def _made_progress(results: Mapping[str, Any], aid: str, last: Mapping[str, Any]) -> bool:
        """A partial report counts as progress when it differs from the previous one in summary or evidence."""
        def signature(r: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
            return str(r.get("summary")), tuple(sorted(map(str, r.get("evidence") or [])))

        earlier = [r for r in results.values() if isinstance(r, dict) and r.get("assignment_id") == aid
                   and r.get("result_id") != last.get("result_id")]
        # Progress = this report differs from every earlier report of the assignment.
        return all(signature(r) != signature(last) for r in earlier)

    def _resend_undelivered(self, snapshot: dict[str, Any], aid: str, asgn: Mapping[str, Any], until: datetime | None,
                            now: datetime, actions: list[str]) -> None:
        """Task work that never reached its agent (withdrawn at STOP, refused by the route) is sent again."""
        ledger = snapshot.get("dispatch") or {}
        sent = [r for r in (ledger.get("dispatches") or {}).values()
                if isinstance(r, dict) and r.get("dispatch_kind") == "task" and (r.get("context") or {}).get("assignment_id") == aid]
        failed_stages = [stage for stage in (ledger.get("stages") or {}).values()
                         if stage.get("kind") == "task" and stage.get("status") == "failed"
                         and (stage.get("context") or {}).get("assignment_id") == aid]
        if any(stage.get("kind") == "task" and stage.get("status") == dispatch_ledger.OPEN
               and (stage.get("context") or {}).get("assignment_id") == aid
               for stage in (ledger.get("stages") or {}).values()):
            return
        if not sent and any("withdrawn: project" not in str(stage.get("error") or "") for stage in failed_stages):
            self._release_assignment(aid, "staged_task_dispatch_failed", actions)
            return
        if any(r.get("status") in {"rejected", "uncertain"} for r in sent):
            self._release_assignment(aid, "unusable_task_reply", actions)
            return
        if not sent and not failed_stages and asgn.get("origin") != "workspace":
            self._release_proven_orphan(aid, asgn, now, actions)
            return
        if any(r.get("status") != "not_handed_off" for r in sent):
            return  # delivered or possibly delivered: nothing to re-send
        cap = adaptive.attempt_cap(snapshot, "task")
        refusals = [r for r in sent if adaptive.transport_failure(r)]
        if len(refusals) >= int(cap["value"]) + 1:
            self._blocked[f"task_delivery:{aid}"] = f"{len(refusals)} deliveries refused by the route; {cap['basis']}"
            self._release_assignment(aid, "delivery_attempts_exhausted", actions)
            return
        rstate = snapshot.get("research") or {}
        task_id = str(asgn.get("task_id"))
        task = (rstate.get("tasks") or {}).get(task_id) or {}
        agent_id = str(asgn.get("agent_id"))
        if agent_id in self._unroutable_agents(snapshot) | self._open_breaker_agents(snapshot):
            self._release_assignment(aid, "task_route_unavailable", actions)
            return
        latest = max((_parse(r.get("closed_at")) or now for r in refusals), default=None)
        if latest and (now - latest).total_seconds() < self.poll_interval_seconds:
            return
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        role = self._briefing_role(agents.get(agent_id) or {})
        family = adaptive.task_family(task)
        self._dispatch_to_agent(
            snapshot, agent_id=agent_id, role=role, subject=f"Task {task_id}: {task.get('title', '')}",
            instruction=f"## REPLY\n{_CONTRACTS['task']}\n",
            material=self._rework_text(task) + self._help_answers_text(snapshot, task_id),
            dispatch_kind="task", family=family,
            context_meta={"task_id": task_id, "assignment_id": aid, "task_family": family},
            briefing_args={"agent_id": agent_id, "role": role, "task_id": task_id, "assignment_id": aid},
            deadline_override_s=(until - now).total_seconds() if until else None,
            parameters=dict(sent[-1].get("parameters") or {}) if sent else {"team_size": 1},
        )
        actions.append(f"task_resent:{task_id}->{agent_id}")

    def _release_proven_orphan(self, aid: str, asgn: Mapping[str, Any], now: datetime, actions: list[str]) -> None:
        """Return a scheduler lease to the queue after proving no task handoff began."""
        assigned = _parse(asgn.get("assigned_at"))
        if (not aid.startswith("asgn-") or assigned is None
                or (now - assigned).total_seconds() < max(30, 2 * self.poll_interval_seconds)
                or not callable(getattr(self.runtime, "snapshot_tx", None))):
            return
        since = _iso(assigned)

        def still_orphaned(db: Any) -> None:
            live = self._working_snapshot_tx(db)
            current = ((live.get("research") or {}).get("assignments") or {}).get(aid)
            if current != asgn or current.get("last_result_id") or (live.get("control") or {}).get("mode") != "running":
                raise _OrphanProofChanged
            original = db.execute(
                "SELECT 1 FROM events WHERE project=? AND command_id=? AND kind='research.assigned' "
                "AND json_extract(body_json,'$.assignment.assignment_id')=?", (self.project, f"assign-{aid}", aid),
            ).fetchone()
            prior = db.execute(
                "SELECT 1 FROM events WHERE project=? AND ((kind='dispatch.opened' "
                "AND json_extract(body_json,'$.dispatch.context.assignment_id')=?) "
                "OR (kind='dispatch.stage_opened' AND json_extract(body_json,'$.stage.context.assignment_id')=?)) LIMIT 1",
                (self.project, aid, aid),
            ).fetchone()
            if original is None or prior is not None:
                raise _OrphanProofChanged

            # A legitimate task effect/outbox entry and its dispatch share a durable opening.
            # An unmatched row cannot prove absence of handoff, so leave this lease alone.
            opened_effect = "SELECT 1 FROM events e WHERE e.project=? AND e.kind='dispatch.opened' AND "
            orphan_effect = db.execute(
                "SELECT 1 FROM effects x WHERE x.project=? AND x.reserved_at>=? AND x.effect_id LIKE 'fx-eng-task-%' "
                f"AND NOT EXISTS ({opened_effect} json_extract(e.body_json,'$.dispatch.effect_id')=x.effect_id) LIMIT 1",
                (self.project, since, self.project),
            ).fetchone()
            if orphan_effect is not None:
                raise _OrphanProofChanged
            for table in ("carrier_jobs", "carrier_jobs_archive"):
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is None:
                    continue
                orphan_job = db.execute(
                    f"SELECT 1 FROM {table} j WHERE j.project=? AND j.recipient=? AND j.generation=? "
                    "AND j.created_at>=? AND j.effect_id LIKE 'fx-eng-task-%' "
                    f"AND NOT EXISTS ({opened_effect} json_extract(e.body_json,'$.dispatch.effect_id')=j.effect_id "
                    "AND json_extract(e.body_json,'$.dispatch.dispatch_id')=j.delivery_id) LIMIT 1",
                    (self.project, current["agent_id"], current["generation"], since, self.project),
                ).fetchone()
                if orphan_job is not None:
                    raise _OrphanProofChanged

        reason = "assignment_never_dispatched"
        try:
            self._submit_many(self.owner_principal, [(f"cancel-asgn-{aid}-{reason}", "research.cancel_assignment",
                              {"assignment_id": aid, "reason": reason})], precondition=still_orphaned)
        except _OrphanProofChanged:
            return
        actions.append(f"assignment_released:{aid}:{reason}")

    @staticmethod
    def _rework_text(task: Mapping[str, Any]) -> str:
        """Independent critique of earlier attempts: the next attempt starts from it."""
        items = list(task.get("rework") or [])[-3:]
        if not items:
            return ""
        lines = [f"- review `{r.get('review_id')}` ({r.get('decision')}): {r.get('critique', '')}" for r in items]
        return "## PRIOR INDEPENDENT REVIEW FEEDBACK (address it)\n" + "\n".join(lines) + "\n\n"

    def _step_help_routing(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Expire lapsed help claims, then route open requests to the best available helper."""
        rstate = snapshot.get("research") or {}
        now = self._now()
        for hid, req in sorted((rstate.get("help_requests") or {}).items()):
            if not isinstance(req, dict):
                continue
            try:
                if req.get("status") == "claimed":
                    until = _parse(req.get("expires_at"))
                    claimed = _parse(req.get("claimed_at"))
                    attempts = [r for r in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
                                if r.get("dispatch_kind") == "help" and (r.get("context") or {}).get("help_id") == hid
                                and r.get("agent_id") == req.get("claimant_id") and claimed is not None
                                and (_parse(r.get("sent_at")) or now) >= claimed]
                    latest = max(attempts, key=lambda r: (str(r.get("sent_at")), str(r.get("dispatch_id"))), default={})
                    open_help = dispatch_ledger.find_open(snapshot, kind="help", key="help_id", value=hid)
                    if open_help is None and latest.get("status") in {"not_handed_off", "rejected", "timed_out", "uncertain"}:
                        self._release_help_claim(hid, req, str(latest["status"]), actions)
                        continue
                    if until is not None and claimed is not None and now >= until:
                        granted = float(req.get("claim_granted_s") or (until - claimed).total_seconds())
                        used = adaptive.running_elapsed(snapshot, _iso(claimed), now)
                        if used < granted:  # the project was not running: extend, never expire
                            new_until = now + timedelta(seconds=granted - used)
                            self._submit(self.owner_principal, f"hrenew-{hid}-{_short_hash(_iso(new_until))}", "research.renew_help_claim",
                                         {"help_id": hid, "expires_at": _iso(new_until), "granted_s": granted})
                            actions.append(f"help_claim_renewed:{hid}")
                            continue
                    if until is not None and now >= until:
                        self._submit(self.owner_principal, f"hexp-{hid}-{_short_hash(req.get('expires_at'))}", "research.expire_help", {"help_id": hid})
                        if open_help is not None and open_help.get("dispatch_id"):
                            self._timeout_dispatch(snapshot, open_help, "help claim expired")
                        actions.append(f"help_claim_expired:{hid}")
                    continue
                if req.get("status") != "open":
                    continue
                self._route_help(hid, req, actions)
            except Exception as exc:
                self._error(f"help {hid}", exc)
                actions.append(f"help_route_failed:{hid}")

    def _route_help(self, hid: str, req: Mapping[str, Any], actions: list[str]) -> None:
        snapshot = self._snapshot()
        rstate = snapshot.get("research") or {}
        task = (rstate.get("tasks") or {}).get(str(req.get("task_id"))) or {}
        family = f"help:{adaptive.task_family(task)}"
        retry = self._attempt_gate(snapshot, kind="help", key="help_id", value=hid, label=f"help:{hid}")
        if retry is None:
            return
        helpers = self._rank(snapshot, "help", now=self._now(), family=family,
                                       required_capabilities=req.get("capabilities") or [],
                                       exclude={str(req.get("requester_id", ""))}, retry=retry, seed_key=hid)
        target = req.get("target_agent")
        if target:
            helpers = [helper for helper in helpers if helper["id"] == target]
        elif callable(self.ports.get("codex_peer_binding")):
            requester = str(req.get("requester_id") or "")
            verified = []
            for helper in helpers:
                try:
                    if self._peer_binding(snapshot, requester, helper["id"]):
                        verified.append(helper)
                except PermissionError:
                    continue
            if verified:
                helpers = verified
        if not helpers:
            self._blocked[f"help:{hid}"] = (f"addressed helper {target} is unavailable" if target
                                           else "no available helper with the requested capabilities")
            return
        self._blocked.pop(f"help:{hid}", None)
        helper = helpers[0]
        route = self._route_for(helper["id"], helper)
        deadline = adaptive.dispatch_deadline(snapshot, kind="help", route=route, family=family)
        lease = float(min(max(60.0, float(deadline["value"])), 7 * 86400))
        self._submit(self._agent_principal(snapshot, helper["id"]), f"hclaim-{hid}-{helper['id']}-{len(req.get('claims') or [])}",
                     "research.claim_help", {"help_id": hid, "lease_seconds": lease})
        task_prefix = f"Task {req['task_id']}: " if req.get("task_id") else ""
        try:
            self._dispatch_to_agent(
                self._snapshot(), agent_id=helper["id"], role=self._briefing_role(helper),
                subject=f"Help request {hid} from {req.get('requester_id')}",
                instruction=(f"## HELP REQUEST {hid}\n{task_prefix}{req.get('question')}\n\n"
                             f"## REPLY\n{_CONTRACTS['help']}\n"),
                dispatch_kind="help", family=family,
                context_meta={"help_id": hid, "task_id": req.get("task_id")}, priority=85,
                deadline_override_s=lease, parameters={"selection": helper.get("selection")},
            )
        except Exception:
            current = self._snapshot()
            if not dispatch_ledger.find_open(current, kind="help", key="help_id", value=hid):
                claim = current["research"]["help_requests"][hid]
                if claim.get("status") == "claimed":
                    self._release_help_claim(hid, claim, "dispatch_preflight_failed", actions)
            raise
        actions.append(f"help_routed:{hid}->{helper['id']}")

    def _release_help_claim(self, hid: str, claim: Mapping[str, Any], reason: str, actions: list[str]) -> None:
        claim_number = len(claim.get("claims") or [])
        self._submit(self.owner_principal, f"hrelease-{hid}-{claim_number}", "research.release_help_claim",
                     {"help_id": hid, "claimed_at": claim.get("claimed_at"), "reason": reason})
        actions.append(f"help_claim_released:{hid}:{reason}")

    def _step_independent_reviews(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        rstate = snapshot.get("research") or {}
        # A nonacceptance can arrive while another team member is still working.
        # Reopen only after the current team reaches its independent review gate.
        reworked = False
        for task in (rstate.get("tasks") or {}).values():
            if task.get("status") != "awaiting_review":
                continue
            team_reviews = research.team_required_reviews(rstate, task) or []
            rejected = next(((result, verdict) for result, verdict in team_reviews
                             if not result.get("source_improvement") and verdict is not None
                             and verdict.get("decision") in {"revise", "challenge"}), None)
            if rejected is not None:
                result, verdict = rejected
                updates = self._request_rework(snapshot, task, str(verdict["review_id"]), str(result.get("author_id") or ""))
                actions += updates
                reworked = reworked or any(action.startswith("rework_requested:") for action in updates)
        if reworked:
            snapshot = self._snapshot()
            rstate = snapshot.get("research") or {}
        reviews = rstate.get("reviews") or {}
        reviewed = {str(rv.get("result_id")) for rv in reviews.values() if isinstance(rv, dict)}
        reviewed.update((rec.get("context") or {}).get("result_id") for rec in self._unconfirmed_external_records(snapshot)
                        if rec.get("dispatch_kind") == "review")
        for res_id, res in sorted((rstate.get("results") or {}).items()):
            if not isinstance(res, dict) or res.get("status") != "complete" or res_id in reviewed:
                continue
            if dispatch_ledger.find_open(snapshot, kind="review", key="result_id", value=res_id):
                continue
            # Every completed result is reviewed even when its task does not require it: independent
            # verdicts are the only ground truth for competence learning and for knowledge status.
            # While the author is answering an audit about this work, a reviewer turn would
            # judge the same missing evidence: wait for that answer (never longer).
            if any(dispatch_ledger.find_open(snapshot, kind="audit", key="assignment_id", value=v)
                   for v in (res.get("assignment_id"), res.get("task_id")) if v):
                continue
            try:
                self._dispatch_review(snapshot, res_id, res, actions)
            except Exception as exc:
                self._error(f"review {res_id}", exc)
                actions.append(f"review_dispatch_failed:{res_id}")
            snapshot = self._snapshot()

    def _unconfirmed_external_records(self, snapshot: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        read = getattr(self.carrier_queue, "unconfirmed_drive_sends", None)
        if not read:
            return []
        records = (snapshot.get("dispatch") or {}).get("dispatches") or {}
        return [records[did] for did in read(self.project) if did in records]

    def _dispatch_review(self, snapshot: dict[str, Any], res_id: str, res: Mapping[str, Any], actions: list[str]) -> None:
        if True:  # keeps the original block's indentation
            rstate = snapshot.get("research") or {}
            author_id = str(res.get("author_id", ""))
            task = (rstate.get("tasks") or {}).get(str(res.get("task_id"))) or {}
            retry = self._attempt_gate(snapshot, kind="review", key="result_id", value=res_id, label=f"review:{res_id}")
            if retry is None:
                return
            # Whoever proposed the hypothesis a test task checks is not independent of its result.
            synthesizer = self._synthesizer_of(snapshot, str(res.get("task_id") or ""))
            reviewers = self._rank(snapshot, "review", now=self._now(), family="review",
                                             author_id=author_id, task_id=str(res.get("task_id") or ""),
                                             exclude={synthesizer} if synthesizer else set(), retry=retry,
                                             seed_key=res_id)
            if not reviewers:
                self._blocked[f"review:{res_id}"] = "no available reviewer independent of the author and task team"
                return
            declared_check = self._declared_check(snapshot, str(res.get("task_id") or ""))
            material, instruction = self._review_instruction(snapshot, res_id, res, declared_check=declared_check)
            source_binding = {}
            if res.get("source_improvement"):
                bridge = self.ports.get("source_improvement")
                if bridge is None:
                    self._blocked[f"review:{res_id}"] = "protected source improvement configuration is unavailable"
                    return
                from .fingerprint import digest
                material += bridge.review_material(res["source_improvement"])
                source_binding = {"improvement_binding": digest(res["source_improvement"])}
                instruction += "\nYour verdict applies to evaluation authorization only. Do not award acceptance-check credit for an unevaluated patch."
            task_dispatch = self._task_dispatch_for_assignment(snapshot, res.get("assignment_id")) or {}
            deep_review = bool((task_dispatch.get("context") or {}).get("deep_research"))
            if deep_review:
                instruction += "\n" + plain.DEEP_REVIEW
            keys = list((task_dispatch.get("parameters") or {}).get("delta_critical_keys") or [])[:3]
            if keys:
                material += "\nCritical references in the task: " + ", ".join(keys) + "\n"
                instruction += "\nIf the result demonstrates a listed constraint, add CONTEXT: <ref> :: how."
            context = {"result_id": res_id, "task_id": res.get("task_id"), "author_id": author_id,
                       "check_id": declared_check, "task_family": adaptive.task_family(task), **source_binding}
            if res.get("prerequisite_outcome"):
                context["prerequisite_outcome"] = res["prerequisite_outcome"]
            if deep_review:
                context["deep_research_review"] = True
            reviewer = self._reviewer_for_material(snapshot, reviewers, instruction, material, context)
            role = self._briefing_role(reviewer, preferred="independent_critic")
            self._dispatch_to_agent(
                snapshot, agent_id=reviewer["id"], role=role, subject=f"Independent review of {res_id}",
                instruction=instruction, material=material, dispatch_kind="review", family="review",
                context_meta=context,
                briefing_args={"agent_id": reviewer["id"], "role": role, "task_id": res.get("task_id")},
                priority=85, parameters={"selection": reviewer.get("selection")},
            )
            actions.append(f"review_dispatched:{res_id}->{reviewer['id']}")

    @staticmethod
    def _declared_check(snapshot: dict[str, Any], task_id: str) -> str | None:
        """The acceptance check a strategy branch declared for this task, if any."""
        rstate = snapshot.get("research") or {}
        strat = (rstate.get("strategies") or {}).get(rstate.get("active_strategy_id") or "") or {}
        for br in strat.get("branches") or []:
            if isinstance(br, dict) and str(br.get("task_id")) == task_id and br.get("check_id"):
                return str(br["check_id"])
        return None

    @staticmethod
    def _unmet_checks(snapshot: dict[str, Any], *, final: bool) -> list[tuple[str, dict[str, Any]]]:
        checks = (snapshot.get("research") or {}).get("progress_checks") or {}
        return sorted((cid, c) for cid, c in checks.items()
                      if isinstance(c, dict) and not c.get("verified") and bool(c.get("is_final_review")) == final)

    def _review_instruction(self, snapshot: dict[str, Any], res_id: str, res: Mapping[str, Any],
                            *, declared_check: str | None = None) -> tuple[str, str]:
        """(material, instruction): the whole result under review, then the contract.

        Nothing is cut: a result too large for one message is staged by the dispatcher.
        """
        evidence = [f"  - {json.dumps(e, ensure_ascii=False)}" for e in (res.get("evidence") or [])]
        material = (f"## INDEPENDENT REVIEW TARGET\n"
                    f"- result_id: {res_id} (author: {res.get('author_id')}, task: {res.get('task_id')})\n"
                    f"- summary: {res.get('summary') or ''}\n"
                    "- evidence:\n" + ("\n".join(evidence) if evidence else "  (none)") + "\n")
        unmet = self._unmet_checks(snapshot, final=False)
        if declared_check:
            check_text = f"- this task is declared to evidence acceptance check `{declared_check}`.\n"
        elif unmet:
            listing = "; ".join(f"`{cid}`: {c.get('title', '')}" for cid, c in unmet)
            material += f"- unmet acceptance checks: {listing}.\n"
            check_text = "If this result alone establishes an unmet check, add CHECK: <check id>.\n"
        else:
            check_text = ""
        instruction = (f"## REVIEW {res_id}\n" + check_text
                       + plain.contract("review") + "\n")
        if res.get("prerequisite_outcome"):
            task = ((snapshot.get("research") or {}).get("tasks") or {}).get(res["task_id"]) or {}
            material += f"- condition: {task.get('prerequisite')}\n- reported outcome: {res['prerequisite_outcome']}\n"
            instruction += plain.PREREQUISITE_REVIEW + "\n"
        return material, instruction

    def _open_final_followup(self, ctx: Mapping[str, Any], payload: Mapping[str, Any], check_id: str) -> list[str]:
        """A non-accepting final review becomes work: one task to close the named gap.

        The new result changes the evidence basis, so the final review is asked again. The
        number of such rounds is bounded by the attempt policy and then reported as blocked.
        """
        snapshot = self._snapshot()
        rstate = snapshot.get("research") or {}
        prior = [t for t in (rstate.get("tasks") or {}) if str(t).startswith(f"T-final-{check_id}-")]
        cap = adaptive.attempt_cap(snapshot, "review", success_rate=adaptive.family_baseline(snapshot, "final_review")["value"])
        if len(prior) >= int(cap["value"]):
            self._blocked[f"final_review:{check_id}"] = (f"final review not accepted after {len(prior)} follow-up rounds; "
                                                        f"needs an owner decision ({cap['basis']})")
            return [f"final_followup_exhausted:{check_id}"]
        critique = str(payload.get("critique") or "Close the gaps named by the final independent review.")
        task_id = f"T-final-{check_id}-{_short_hash(ctx.get('final_basis'))}"
        self._submit(self.owner_principal, f"open-{task_id}", "research.open", {
            "task_id": task_id, "title": f"Address final review of {check_id}",
            "objective": critique, "require_independent_review": True,
        })
        return [f"final_followup_opened:{task_id}"]

    def _step_final_review(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Ask for the final independent acceptance once every other check is verified.

        The reviewer must be independent of every author of the work being accepted.
        A non-accepting verdict leaves the check unmet; new verified work re-opens the review.
        """
        bridge = self.ports.get("source_improvement")
        if (bridge is not None and bridge.pending(snapshot)) or (bridge is None and any(
                r.get("source_improvement", {}).get("objective_revision") == snapshot["control"]["objective_revision"]
                for r in ((snapshot.get("research") or {}).get("results") or {}).values())):
            return
        rstate = snapshot.get("research") or {}
        if not rstate.get("active_strategy_id") or self._unmet_checks(snapshot, final=False):
            return
        finals = self._unmet_checks(snapshot, final=True)
        if not finals:
            return
        check_id, check = finals[0]
        if dispatch_ledger.find_open(snapshot, kind="review", key="final_check_id", value=check_id):
            return
        checks = rstate.get("progress_checks") or {}
        verified = sorted(cid for cid, c in checks.items() if isinstance(c, dict) and c.get("verified"))
        basis = _short_hash(*verified, *sorted(str(r) for r in (rstate.get("results") or {})))
        past = [rec for rec in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
                if isinstance(rec, dict) and rec.get("dispatch_kind") == "review"
                and (rec.get("context") or {}).get("final_check_id") == check_id
                and (rec.get("context") or {}).get("final_basis") == basis and rec.get("status") == "replied"]
        required_reviews = 2 if harmony.classify_risk_tier("review", {"final_check_id": check_id}) == "tier2_high" else 1
        accepted_reviewers = {str(rec.get("agent_id")) for rec in past
                              if any(str(a).startswith((f"final_review_positive_pending:{check_id}", f"final_review_accepted:{check_id}"))
                                     for a in rec.get("actions") or [])}
        if len(accepted_reviewers) >= required_reviews:
            return
        prior_nonaccept = any(any(str(a).startswith((f"final_review_revise:{check_id}", f"final_review_challenge:{check_id}"))
                                  for a in rec.get("actions") or []) for rec in past)
        if prior_nonaccept:
            return
        if self._open_hard_audit(snapshot):
            self._blocked[f"final_review:{check_id}"] = "waiting for open missing-proof audits to resolve"
            return
        # Pre-decision Epistemic Gap Gate (Invariant H4): block final acceptance if high-severity contradictions or split verdicts remain unresolved.
        epistemic_gaps = harmony.detect_epistemic_gaps(snapshot)
        blocking_gaps = [g for g in epistemic_gaps if g.get("severity") == "high"]
        if blocking_gaps:
            self._blocked[f"epistemic_gap:{check_id}"] = "; ".join(str(g.get("detail") or g.get("gap_kind")) for g in blocking_gaps[:3])
            return
        self._blocked.pop(f"epistemic_gap:{check_id}", None)
        retry = self._attempt_gate(snapshot, kind="review", key="final_basis", value=basis, label=f"final_review:{check_id}")
        if retry is None:
            return
        authors = {str(r.get("author_id")) for r in (rstate.get("results") or {}).values() if isinstance(r, dict)}
        strat_token = str(rstate.get("active_strategy_id") or "").rsplit("-", 1)[-1]
        authors |= {str(r.get("agent_id")) for r in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
                    if isinstance(r, dict) and r.get("dispatch_kind") == "strategy" and _short_hash(r.get("dispatch_id")) == strat_token}
        reviewers = self._rank(snapshot, "review", now=self._now(), family="review",
                                         exclude=authors | accepted_reviewers, retry=retry,
                                         seed_key=f"final|{check_id}|{basis}|{len(accepted_reviewers)}")
        if not reviewers:
            self._blocked[f"final_review:{check_id}"] = (
                "no review-capable agent is independent of every result author; register or free an independent reviewer")
            return
        objective = str((snapshot.get("control") or {}).get("objective") or "")
        lines = []
        for cid in verified:
            c = checks[cid]
            lines.append(f"- `{cid}` ({c.get('weight')}%): {c.get('title', '')} | evidence: {json.dumps(c.get('evidence_refs', []), ensure_ascii=False)}")
        material = (f"Final check `{check_id}`: {check.get('title', '')}\n"
                    f"Objective: {objective}\nVerified checks:\n" + "\n".join(lines))
        instruction = (
            f"## FINAL INDEPENDENT ACCEPTANCE `{check_id}`\n"
            "Judge whether the verified work, taken together, meets the objective. You are independent of every author.\n"
            "Name any gap in your critique. " + plain.contract("review") + "\n"
        )
        context = {"final_check_id": check_id, "verified_checks": verified, "final_basis": basis}
        reviewer = self._reviewer_for_material(snapshot, reviewers, instruction, material, context)
        role = self._briefing_role(reviewer, preferred="independent_critic")
        self._dispatch_to_agent(
            snapshot, agent_id=reviewer["id"], role=role, subject=f"Final independent acceptance {check_id}",
            instruction=instruction, material=material, dispatch_kind="review", family="final_review",
            context_meta=context,
            briefing_args={"agent_id": reviewer["id"], "role": role}, priority=90,
            parameters={"selection": reviewer.get("selection"), "final_basis": basis},
        )
        actions.append(f"final_review_dispatched:{check_id}->{reviewer['id']}")

    def _step_cross_domain_synthesis(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Synthesize new information by related clusters, in parallel where agents are free.

        A cluster is a connected group of cards joined by new structural links; uncovered cards
        no link joins form one open cluster when they come from at least two authors (so an
        agent can find a link the index missed). Each cluster goes to its own synthesizer with
        its cards whole and, for context, the claims of earlier cards that share a variable
        with them. Cards already in an open synthesis wait for it.
        """
        state = snapshot.get("dispatch") or {}
        all_cards_map = state.get("cards") or {}
        if len(all_cards_map) < 2:
            return
        busy: set[str] = set()
        for rec in dispatch_ledger.open_dispatches(snapshot).values():
            if (rec.get("context") or {}).get("kind") == "synthesis" or rec.get("dispatch_kind") == "synthesis":
                busy |= {str(c) for c in (rec.get("context") or {}).get("card_ids") or []}
        for stage in dispatch_ledger.open_stages(snapshot).values():
            if stage.get("kind") == "synthesis":
                busy |= {str(c) for c in (stage.get("context") or {}).get("card_ids") or []}
        covered = set(state.get("synthesized_links") or {})
        card_ids = sorted(all_cards_map)
        all_cards = [all_cards_map[cid] for cid in card_ids]
        uncovered = [c for c in all_cards if f"card:{c['card_id']}" not in covered and not c.get("lineage") and c["card_id"] not in busy]
        # Indexed and incremental: only pairs involving findings not yet synthesized are scored.
        links = cards.discover_links(all_cards, top_k=max(3, len(uncovered)), mode="structural",
                                     focus_card_ids=[c["card_id"] for c in uncovered])

        def _link_key(link: Mapping[str, Any]) -> str:
            ids = sorted(str(x) for x in (link.get("pair") or []) if x)
            relation = (link.get("causal_alignment") or {}).get("relation") or link.get("family")
            return f"link:{'+'.join(ids)}:{relation}"

        def _related(a: str, b: str) -> bool:
            ca, cb = all_cards_map.get(a) or {}, all_cards_map.get(b) or {}
            return a in (cb.get("lineage") or []) or b in (ca.get("lineage") or [])

        new_links = [lk for lk in links if _link_key(lk) not in covered
                     and not _related(*[str(x) for x in lk.get("pair", ("", ""))][:2])
                     and not ({str(x) for x in lk.get("pair", ())} & busy)]
        # Connected components of the new links (union-find).
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for lk in new_links:
            a, b = [str(x) for x in lk.get("pair", ("", ""))][:2]
            parent[find(a)] = find(b)
        # Also include higher-arity (>=3 card) hidden-profile clusters discovered across independent authors.
        for hp_cluster in harmony.discover_hidden_profile_clusters(all_cards):
            cids = [c for c in hp_cluster["card_ids"] if c not in busy]
            if len(cids) >= 3 and any(f"card:{c}" not in covered for c in cids):
                for c in cids[1:]:
                    parent[find(cids[0])] = find(c)
        clusters: dict[str, list[str]] = {}
        for cid in parent:
            clusters.setdefault(find(cid), []).append(cid)
        groups = [sorted(v) for v in clusters.values()]
        loose = [c["card_id"] for c in uncovered if c["card_id"] not in parent]
        if len(loose) >= 2 and len({all_cards_map[c].get("author") for c in loose}) >= 2:
            groups.append(sorted(loose))
        if not groups:
            return
        objective = str((snapshot.get("control") or {}).get("objective") or "Synthesize independent findings")
        used: set[str] = set()
        for focus in sorted(groups, key=lambda g: (-len(g), g)):
            cluster = _short_hash(*focus)
            retry = self._attempt_gate(snapshot, kind="synthesis", key="cluster", value=cluster, label=f"synthesis:{cluster}")
            if retry is None:
                continue
            focus_set = set(focus)
            authors = {str(all_cards_map[c].get("author")) for c in focus}
            synthesizers = self._rank(snapshot, "synthesis", now=self._now(), family="synthesis",
                                                exclude=authors | used, retry=retry, seed_key=",".join(focus))
            if not synthesizers:  # nobody independent of these reports: an author may synthesize
                synthesizers = self._rank(snapshot, "synthesis", now=self._now(), family="synthesis",
                                                    exclude=used, retry=retry, seed_key=",".join(focus))
            if not synthesizers:
                self._blocked["synthesis"] = "no available agent qualified for synthesis"
                break
            synthesizer = synthesizers[0]
            used.add(synthesizer["id"])
            focus_vars = {v.get("name") for c in focus for v in (all_cards_map[c].get("variables") or []) if isinstance(v, dict)}
            context_ids = [c for c in card_ids if c not in focus_set and focus_vars & {
                v.get("name") for v in (all_cards_map[c].get("variables") or []) if isinstance(v, dict)}]
            scope = [all_cards_map[c] for c in focus + context_ids]
            cluster_links = [lk for lk in links if {str(x) for x in lk.get("pair", ())} <= set(focus + context_ids)]
            material, instruction, shown_cards, shown_links = cards.synthesis_material(
                scope, objective=objective, candidate_links=cluster_links, focus_card_ids=focus)
            keys = [_link_key(lk) for lk in shown_links if {str(x) for x in lk.get("pair", ())} & focus_set] + [f"card:{cid}" for cid in shown_cards]
            try:
                self._dispatch_to_agent(
                    snapshot, agent_id=synthesizer["id"], role=self._briefing_role(synthesizer),
                    subject=f"Cross-domain synthesis ({len(focus)} findings)", instruction=instruction, material=material,
                    dispatch_kind="synthesis", family="synthesis",
                    context_meta={"kind": "synthesis", "card_ids": shown_cards, "link_keys": keys, "cluster": cluster,
                                  "new_links": sum(1 for lk in new_links if {str(x) for x in lk.get("pair", ())} <= focus_set)},
                    priority=80, parameters={"selection": synthesizer.get("selection"), "context_cards": len(context_ids)},
                )
                actions.append(f"synthesis_dispatched:{synthesizer['id']}:cluster={cluster}:cards={len(focus)}")
            except Exception as exc:
                self._error(f"synthesis {cluster}", exc)
            snapshot = self._snapshot()

    def _step_supervisor_audits(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Open audits for detected signals: hard signals always, soft ones within adaptive concurrency."""
        detected = list(supervision.detect_audit_signals(snapshot, self.project, _iso(self._now())))
        harmony_anomalies = harmony.detect_harmony_anomalies(snapshot, now=self._now())
        for anom in harmony_anomalies:
            ik = str(anom.get("issue_kind") or "")
            if ik in supervision.AUDIT_ISSUE_KINDS:
                detected.append(anom)
            elif ik in {"retired_dependency_deadlock", "strategy_reassessment_loop", "contradictory_active_plans"}:
                self._blocked[f"anomaly:{ik}:{anom.get('assignment_id', 'project')}"] = str(anom.get("reason", ik))
        if not detected:
            self._reask_open_audits(actions)
            return
        sup_state = snapshot.get("supervision") or {}
        audits = [a for a in (sup_state.get("audits") or {}).values() if isinstance(a, dict)]
        assignments = (snapshot.get("research") or {}).get("assignments") or {}

        def _subject(ref: str) -> str:
            # The detector can report one issue on both an assignment and its task: audit the
            # underlying task once.
            asgn = assignments.get(ref)
            return str(asgn.get("task_id")) if isinstance(asgn, dict) and asgn.get("task_id") else ref

        existing = {(_subject(str(a.get("assignment_id"))), str(a.get("issue_kind"))) for a in audits}
        # Prefer signals that name the responsible agent.
        detected = sorted(detected, key=lambda sg: (0 if sg.get("agent_id") else 1, 0 if sg.get("severity") == "hard" else 1))
        active = sum(1 for a in audits if a.get("status") in supervision.AUDIT_ACTIVE_STATUSES)
        # One open soft audit per agent: an agent answers one audit question at a time.
        busy = {str(a.get("agent_id")) for a in audits if a.get("status") in {"open", "intervened"}
                and a.get("issue_kind") != "unsupported_completion"}
        for sig in detected:
            try:
                opened = self._open_one_audit(snapshot, sig, existing, _subject, busy, active, actions)
            except Exception as exc:
                self._error(f"audit {sig.get('assignment_id')}", exc)
                continue
            if opened:
                active += 1
        self._reask_open_audits(actions)

    def _reask_open_audits(self, actions: list[str]) -> None:
        """An open audit whose question went unanswered or broke its contract is asked again,
        with the reason, until the attempt policy says further asking is futile."""
        snapshot = self._snapshot()
        agents = (snapshot.get("sessions") or {}).get("agents") or {}
        for case_id, audit in sorted(((snapshot.get("supervision") or {}).get("audits") or {}).items()):
            if not isinstance(audit, dict) or audit.get("status") != "open":
                continue
            agent_id = str(audit.get("agent_id") or "")
            if agent_id not in agents or dispatch_ledger.find_open(snapshot, kind="audit", key="case_id", value=case_id):
                continue
            if self._agent_has_open_turn(snapshot, agent_id):
                continue
            previous = sorted(
                [r for r in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
                 if isinstance(r, dict) and r.get("dispatch_kind") == "audit" and (r.get("context") or {}).get("case_id") == case_id],
                key=lambda r: (str(r.get("sent_at")), str(r.get("dispatch_id"))),
            )
            if previous and previous[-1].get("status") not in {"rejected", "timed_out", "not_handed_off"}:
                continue
            if previous and previous[-1].get("error") == "BUSY":
                offered_at = _parse(previous[-1].get("sent_at"))
                if offered_at and self._now() - offered_at < timedelta(seconds=20):
                    continue
            if self._attempt_gate(snapshot, kind="audit", key="case_id", value=case_id, label=f"audit:{case_id}") is None:
                continue
            reason = str(previous[-1].get("error") or "no answer")[:300] if previous else "initial dispatch was not handed off"
            try:
                self._dispatch_to_agent(
                    snapshot, agent_id=agent_id, role=self._briefing_role(agents[agent_id]),
                    subject=f"Supervisor audit {case_id} (asked again)",
                    instruction=(f"## SUPERVISOR AUDIT {case_id}\nYour previous answer could not be used: {reason}\n"
                                 f"{audit.get('question')}\n\n## REPLY\n{_CONTRACTS['audit']}\n"),
                    dispatch_kind="audit", context_meta={"case_id": case_id, "assignment_id": audit.get("assignment_id")}, priority=95,
                )
                actions.append(f"supervisor_audit_reasked:{case_id}->{agent_id}")
                snapshot = self._snapshot()
            except Exception as exc:
                self._error(f"audit re-ask {case_id}", exc)

    def _open_one_audit(self, snapshot: dict[str, Any], sig: Mapping[str, Any], existing: set, _subject: Callable[[str], str],
                        busy: set[str], active: int, actions: list[str]) -> bool:
        if True:  # keeps the original block's indentation
            asgn_id = str(sig.get("assignment_id") or "project")
            issue_kind = str(sig.get("issue_kind") or "repeated_work")
            if (_subject(asgn_id), issue_kind) in existing:
                return False
            hard = sig.get("severity") == "hard"
            agent_id = str(sig.get("agent_id") or "")
            if not hard:
                # Soft signals: audited with the probability current evidence gives this kind of
                # issue for this agent (see adaptive.soft_audit_decision); never switched off.
                if agent_id in busy:
                    return False
                decision = adaptive.soft_audit_decision(snapshot, issue_kind=issue_kind, agent_id=agent_id,
                                                        subject_key=f"{_subject(asgn_id)}|{sig.get('source_revision', 'r1')}")
                self._note_parameter(f"soft_audit[{issue_kind}]", decision)
                if not decision["audit"]:
                    return False
            agents = (snapshot.get("sessions") or {}).get("agents") or {}
            route = self._route_for(agent_id, agents.get(agent_id) or {}) if agent_id in agents else "unavailable"
            deadline = adaptive.dispatch_deadline(snapshot, kind="audit", route=route)
            ev = self._submit(self.owner_principal, f"aud-open-{_short_hash(asgn_id, issue_kind)}", "supervision.open_audit", {
                "assignment_id": asgn_id,
                "agent_id": agent_id or "unknown",
                "issue_kind": issue_kind,
                "observed_facts": [str(f) for f in (sig.get("observed_facts") or [sig.get("reason", "Automated signal detected")])],
                "expected_evidence": str(sig.get("expected_evidence") or "Verified run artifact, proof step, or justified blocker"),
                "alternate_explanation": str(sig.get("alternate_explanation") or "Healthy long reasoning, valid replication, or delayed artifact"),
                "question": str(sig.get("question") or f"Audit ({issue_kind}): Which exact input or proof step changed, and where is the verified trace?"),
                "source_revision": str(sig.get("source_revision", "r1")),
                # One focused question per audit; time allowance from observed audit reply times.
                "budget": {"turns": 1, "time_s": float(deadline["value"])},
                # Hard signals block acceptance and are always audited; soft ones were sampled above.
                "active_audit_limit": active + 1,
            })
            if not ev:
                return False
            existing.add((_subject(asgn_id), issue_kind))
            if not hard:
                busy.add(agent_id)
            case = ev[0]["body"]["audit"]
            case_id = case["case_id"]
            actions.append(f"supervisor_audit_opened:{case_id}:{issue_kind}")
            if agent_id in agents:
                fresh = self._snapshot()
                if not self._agent_has_open_turn(fresh, agent_id):
                    self._dispatch_to_agent(
                        fresh, agent_id=agent_id, role=self._briefing_role(agents[agent_id]),
                        subject=f"Supervisor audit {case_id}",
                        instruction=f"## SUPERVISOR AUDIT {case_id}\n{case['question']}\n\n## REPLY\n{_CONTRACTS['audit']}\n",
                        dispatch_kind="audit", context_meta={"case_id": case_id, "assignment_id": asgn_id}, priority=95,
                    )
                    actions.append(f"supervisor_audit_dispatched:{case_id}->{agent_id}")
            return True

    @staticmethod
    def _agent_has_open_turn(snapshot: Mapping[str, Any], agent_id: str) -> bool:
        return any(record.get("agent_id") == agent_id for record in dispatch_ledger.open_dispatches(snapshot).values())

    _INCIDENT_LIVE = frozenset({"open", "waiting", "diagnosing", "verifying", "recovering"})

    def _incident_transition(self, incident_id: str, status: str, action: str, tag: str) -> None:
        self._submit(self.owner_principal, f"incident-{status}-{incident_id}-{tag}", "control.incident_transition", {
            "incident_id": incident_id, "status": status, "action": action[:3000]})

    def _step_incident_deadlines(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        incidents = ((snapshot.get("control") or {}).get("incidents") or {})
        # 0. Hard incident deadline reflex (P6: unconditional escalation without any model turn).
        deadline = adaptive.incident_deadline(snapshot)
        self._note_parameter("incident_deadline_s", deadline)
        now = self._now()
        for incident_id, prior in sorted(incidents.items()):
            if not isinstance(prior, Mapping) or str(prior.get("status") or "") not in self._INCIDENT_LIVE:
                continue
            created_at = str(prior.get("created_at") or "")
            if not created_at:
                continue
            created = _parse(created_at)
            if created is None:
                continue
            wall_elapsed = (now - created).total_seconds()
            running_elapsed = adaptive.running_elapsed(snapshot, created_at, now)
            hard_cap = adaptive.PARAMETER_BOUNDS["incident_deadline_s"][1]
            if running_elapsed > float(deadline["value"]) or wall_elapsed >= hard_cap:
                history = [h for h in (prior.get("history") or []) if isinstance(h, Mapping)]
                try:
                    self._incident_transition(
                        incident_id, "escalated",
                        json.dumps({"reason": "hard_deadline_exceeded", "elapsed_s": round(running_elapsed, 1),
                                    "wall_elapsed_s": round(wall_elapsed, 1),
                                    "deadline_s": deadline["value"], "reflex": True}, ensure_ascii=False),
                        f"deadline-{len(history)}",
                    )
                    actions.append(f"incident_escalated_deadline:{incident_id}")
                    self._blocked[f"incident:{incident_id}"] = (
                        f"{prior.get('issue_kind')}: exceeded hard incident deadline "
                        f"({running_elapsed:.0f}s running, {wall_elapsed:.0f}s elapsed); owner direction needed"
                    )
                except Exception as exc:
                    self._error(f"incident deadline escalate {incident_id}", exc)

    def _step_incident_recovery(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        """Closed-loop organizational recovery with a universal progress invariant.

        Detection is not resolution. Each hard anomaly or high-severity epistemic gap becomes a
        durable incident that is (1) diagnosed by an independent agent, (2) reviewed by another,
        (3) executed as ordinary bounded work, and (4) verified deterministically: an incident is
        resolved only when its detector stops firing. The diagnosis budget is bounded; when it
        is spent the incident is escalated to the owner with its history. No incident is left
        open without an owner-visible reason, an in-flight dispatch, or recovery work.
        """
        # Instruction drift on an open dispatch is already handled where it matters: the reply is
        # fenced at commit and preserved as late. Diagnosing it would spend a model turn per
        # ordinary objective/criteria change.
        anomalies = [a for a in harmony.detect_harmony_anomalies(snapshot, now=self._now())
                     if str(a.get("severity")) in {"hard", "high", "critical"}
                     and a.get("issue_kind") != "instruction_drift"]
        anomalies.extend(g for g in harmony.detect_epistemic_gaps(snapshot) if g.get("severity") == "high")
        incidents = ((snapshot.get("control") or {}).get("incidents") or {})
        current: dict[str, dict[str, Any]] = {}
        if board := self.ports.get("maintenance_board"):
            self._run_isolated("publish_maintenance_incidents", lambda: board.publish_incidents(self.project, incidents))
        for anomaly in anomalies:
            normalized = dict(anomaly)
            normalized.setdefault("issue_kind", anomaly.get("gap_kind"))
            normalized.setdefault("reason", anomaly.get("detail"))
            incident = harmony.incident_reflex(snapshot, normalized)
            if incident.get("id"):
                # A condition that recurs after its incident was resolved is a new occurrence,
                # never silently ignored: occurrence ids are `<base>-n<k>`.
                occurrence = self._incident_occurrence(incidents, str(incident["id"]))
                current[occurrence] = {**incident, "id": occurrence}

        snapshot = self._snapshot()
        incidents = ((snapshot.get("control") or {}).get("incidents") or {})

        # Deterministic verification: a live incident whose condition no longer exists is resolved,
        # but only after it stayed clear for `incident_clear_checks` consecutive checks (a flapping
        # detector must not resolve and reopen an incident every few ticks).
        for incident_id in list(self._incident_clear_ticks):
            if incident_id in current:
                self._incident_clear_ticks.pop(incident_id, None)
        for incident_id, prior in sorted(incidents.items()):
            if not isinstance(prior, Mapping) or incident_id in current:
                continue
            status = str(prior.get("status") or "")
            if status not in self._INCIDENT_LIVE and status != "escalated":
                continue
            if status == "escalated" and self._occurrence_index(incident_id) >= self.max_incident_occurrences:
                continue  # a recurring condition handed to the owner stays with the owner
            clear = self._incident_clear_ticks.get(incident_id, 0) + 1
            self._incident_clear_ticks[incident_id] = clear
            if clear < self.incident_clear_checks:
                continue
            self._incident_clear_ticks.pop(incident_id, None)
            tag = str(len(prior.get("history") or []))
            try:
                if status == "recovering":
                    self._incident_transition(incident_id, "verifying", "detector no longer fires", tag)
                    tag += "v"
                self._incident_transition(incident_id, "resolved", "condition cleared; repair verification is separate", tag)
                actions.append(f"incident_resolved:{incident_id}")
            except Exception as exc:
                self._error(f"incident resolve {incident_id}", exc)

        rstate = snapshot.get("research") or {}
        control = snapshot.get("control") or {}
        strategy = (rstate.get("strategies") or {}).get(rstate.get("active_strategy_id")) or {}
        revision = control.get("objective_revision")
        can_reassess = strategy and control.get("objective") and revision and strategy.get("objective_revision", revision) == revision
        unmet_routes = self._prerequisites_without_routes(snapshot) if can_reassess else {}
        for incident_id, incident in sorted(current.items()):
            prior = incidents.get(incident_id)
            if not isinstance(prior, Mapping):
                body = {
                    "id": incident_id,
                    "issue_kind": str(incident.get("issue_kind") or "unknown"),
                    "severity": str(incident.get("severity") or "high"),
                    "subject_type": str(incident.get("subject_type") or "project"),
                    "subject_id": str(incident.get("subject_id") or self.project),
                    "summary": str(incident.get("summary") or incident.get("issue_kind") or "Organizational recovery required"),
                    "evidence_refs": list(incident.get("evidence_refs") or []),
                    "status": "open",
                    "owner": incident.get("owner") or "",
                    "recovery_budget": incident.get("recovery_budget", 3),
                    "attempts": 0,
                    "created_at": incident.get("created_at") or _iso(self._now()),
                    **({"measurements": dict(incident["measurements"])} if incident.get("measurements") else {}),
                }
                try:
                    self._submit(self.owner_principal, f"incident-open-{incident_id}", "control.incident_upsert", {"incident": body})
                    actions.append(f"incident_opened:{incident_id}")
                    occurrence = self._occurrence_index(incident_id)
                    if occurrence >= self.max_incident_occurrences:
                        # The condition keeps coming back after verified recoveries: more automatic
                        # diagnosis would spend model turns without bound. The owner decides.
                        self._incident_transition(incident_id, "escalated",
                                                  f"condition recurred {occurrence} times after resolution", "0")
                        actions.append(f"incident_escalated:{incident_id}")
                    snapshot = self._snapshot()
                    incidents = ((snapshot.get("control") or {}).get("incidents") or {})
                    prior = incidents.get(incident_id)
                except Exception as exc:
                    self._error(f"incident open {incident_id}", exc)
                    continue
            if not isinstance(prior, Mapping):
                continue
            status = str(prior.get("status") or "")
            label = f"incident:{incident_id}"
            if status == "escalated":
                self._blocked[label] = (f"{prior.get('issue_kind')}: bounded recovery exhausted; owner direction needed "
                                        f"({str(prior.get('summary') or '')[:160]})")
                continue
            if status not in self._INCIDENT_LIVE:
                continue
            if (dispatch_ledger.find_open(snapshot, kind="incident_recovery", key="incident_id", value=incident_id)
                    or dispatch_ledger.find_open(snapshot, kind="incident_recovery_review", key="incident_id", value=incident_id)):
                continue  # in flight: tracked dependency
            history = [h for h in (prior.get("history") or []) if isinstance(h, Mapping)]
            if prior.get("issue_kind") == "capability_unavailable" and prior.get("subject_id") in unmet_routes:
                # The missing capability is already diagnosed. Replanning will address it and
                # the detector retains responsibility for confirming that the condition cleared.
                reason = f"{prior.get('summary')}; waiting for strategy reassessment"
                if status == "open":
                    self._incident_transition(incident_id, "waiting", reason, str(len(history)))
                self._blocked[label] = reason
                continue
            if status == "recovering":
                task_ids = self._incident_recovery_tasks(prior)
                all_tasks = ((snapshot.get("research") or {}).get("tasks") or {})
                running = [t for t in task_ids if isinstance(all_tasks.get(t), Mapping)
                           and all_tasks[t].get("status") in {"open", "proposed", "active", "awaiting_review"}]
                if running:
                    self._blocked[label] = f"recovery task(s) {', '.join(running)} in progress"
                    continue
                # The recovery work finished (or vanished) but the condition still holds: rediagnose.
                what = f"recovery task(s) {', '.join(task_ids)} ended" if task_ids else "reviewed recovery actions applied"
                try:
                    self._incident_transition(incident_id, "waiting", f"{what}; condition persists",
                                              str(len(history)))
                    status = "waiting"
                    snapshot = self._snapshot()
                except Exception as exc:
                    self._error(f"incident requeue {incident_id}", exc)
                    continue
            if status in {"diagnosing", "verifying"}:
                # Nothing in flight: the last diagnosis or its review ended without an applied
                # outcome (rejected, timed out, unroutable). Count it and try again within budget.
                try:
                    self._incident_transition(incident_id, "waiting", f"{status} ended without an applied outcome",
                                              str(len(history)))
                    status = "waiting"
                    snapshot = self._snapshot()
                    prior = ((snapshot.get("control") or {}).get("incidents") or {}).get(incident_id) or prior
                    history = [h for h in (prior.get("history") or []) if isinstance(h, Mapping)]
                except Exception as exc:
                    self._error(f"incident requeue {incident_id}", exc)
                    continue
            budget = prior.get("recovery_budget", 3)
            max_attempts = int(budget.get("max_attempts", budget.get("attempts", 3))) if isinstance(budget, Mapping) else int(budget or 3)
            diagnoses = sum(1 for h in history if h.get("status") == "diagnosing")
            if diagnoses >= max_attempts:
                try:
                    self._incident_transition(incident_id, "escalated",
                                              f"bounded diagnosis budget exhausted after {diagnoses} attempts", str(len(history)))
                    actions.append(f"incident_escalated:{incident_id}")
                except Exception as exc:
                    self._error(f"incident escalate {incident_id}", exc)
                self._blocked[label] = f"{prior.get('issue_kind')}: bounded recovery exhausted; owner direction needed"
                continue
            involved = {str(prior.get("owner") or "")}
            previous = {str(r.get("agent_id")) for r in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values()
                        if isinstance(r, Mapping) and r.get("dispatch_kind") == "incident_recovery"
                        and (r.get("context") or {}).get("incident_id") == incident_id}
            # Prefer a fresh perspective on a healthy route; fall back cleanly if needed.
            open_cb = self._open_breaker_agents(snapshot)
            candidates = []
            for excluded in (involved | previous | open_cb, involved | open_cb, involved | previous, involved):
                rank_args = {"now": self._now(), "family": "recovery", "exclude": excluded,
                             "seed_key": f"{incident_id}|{diagnoses}"}
                candidates = self._rank(snapshot, "supervision", **rank_args)
                if self.ports.get("quadron_parallel_target"):
                    candidates = (self._local_candidates(snapshot, candidates)
                                  or self._local_candidates(snapshot, self._rank(snapshot, "researcher", **rank_args)))
                else:
                    candidates = candidates or self._rank(snapshot, "researcher", **rank_args)
                if candidates:
                    break
            if not candidates:
                self._blocked[label] = "no independent agent available to diagnose incident"
                continue
            agent = candidates[0]
            try:
                if status != "diagnosing":
                    self._incident_transition(incident_id, "diagnosing", f"bounded cognitive diagnosis by {agent['id']}",
                                              str(len(history)))
                detail = {
                    "incident_id": incident_id, "issue_kind": prior.get("issue_kind"), "severity": prior.get("severity"),
                    "summary": prior.get("summary"), "evidence_refs": prior.get("evidence_refs") or [],
                    "previous_attempts": [str(h.get("action") or "")[:300] for h in history[-4:]],
                }
                instruction = (
                    "Diagnose this organizational incident and propose one bounded, evidence-backed recovery. "
                    "Do not alter QUAD policy, production state, credentials, or protected runtime files. "
                    "If more information is needed, make the probe itself the recovery.\n"
                    f"Incident: {json.dumps(detail, ensure_ascii=False)}\n"
                    + plain.contract("incident_recovery")
                )
                self._dispatch_to_agent(
                    snapshot, agent_id=str(agent["id"]), role=self._briefing_role(agent),
                    subject=f"Recovery diagnosis {incident_id}", instruction=instruction,
                    dispatch_kind="incident_recovery", context_meta={"incident_id": incident_id},
                    family="recovery", priority=95,
                    briefing_args={"agent_id": agent["id"], "role": self._briefing_role(agent)},
                )
                actions.append(f"incident_diagnosis_dispatched:{incident_id}->{agent['id']}")
            except QuotaHeld:
                self._blocked[label] = "diagnosis waits for provider capacity"
            except Exception as exc:
                self._error(f"incident diagnose {incident_id}", exc)

    @staticmethod
    def _validate_recovery_actions(snapshot: Mapping[str, Any], raw: Any, *, subject_task: str | None = None) -> list[dict[str, Any]]:
        """A whole recovery program, checked before review (see recovery.py)."""
        try:
            return recovery.validate(snapshot, raw, subject_task=subject_task)
        except recovery.ProgramError as exc:
            raise ContractError(str(exc)) from exc

    def _execute_recovery_actions(self, snapshot: Mapping[str, Any], incident_id: str,
                                  ops: list[Mapping[str, Any]], review_tag: str,
                                  *, subject_task: str | None = None) -> list[str]:
        """Run an independently reviewed program: every ledger step in ONE transaction.

        If the world moved since review and any step no longer applies, nothing is applied
        (no half-repaired organization); the detector decides whether the incident remains.
        """
        steps = [op for op in ops if isinstance(op, Mapping)]
        try:
            commands, _opened, labels = recovery.compile_program(
                self._snapshot(), steps, tag=review_tag, incident_id=incident_id, subject_task=subject_task,
            )
            if commands:
                self._submit_many(self.owner_principal, commands)
        except (recovery.ProgramError, ValueError, KeyError, PermissionError) as exc:
            self._error(f"incident {incident_id} recovery program", exc)
            return [f"incident_program_failed:{incident_id}:{type(exc).__name__}"]
        return [f"incident_action:{incident_id}:{label}" for label in labels]

    @staticmethod
    def _occurrence_index(incident_id: str) -> int:
        base, sep, k = incident_id.rpartition("-n")
        return int(k) if sep and base.startswith("inc-") and k.isdigit() else 1

    @staticmethod
    def _incident_occurrence(incidents: Mapping[str, Any], base_id: str) -> str:
        """The live occurrence of a condition, or the next one if every earlier one is closed."""
        prior = incidents.get(base_id)
        if not isinstance(prior, Mapping) or prior.get("status") != "resolved":
            return base_id
        k = 2
        while True:
            candidate = f"{base_id}-n{k}"
            rec = incidents.get(candidate)
            if not isinstance(rec, Mapping) or rec.get("status") != "resolved":
                return candidate
            k += 1

    @staticmethod
    def _incident_recovery_tasks(incident: Mapping[str, Any]) -> list[str]:
        """Task ids the latest accepted recovery opened (a reviewed open_task or the fallback task)."""
        for h in reversed(incident.get("history") or []):
            if isinstance(h, Mapping) and h.get("status") == "recovering":
                try:
                    doc = json.loads(str(h.get("action") or "{}"))
                except ValueError:
                    return []
                ids = [str(t) for t in (doc.get("recovery_task_ids") or []) if t]
                if doc.get("recovery_task_id"):
                    ids.append(str(doc["recovery_task_id"]))
                return ids
        return []

    def _apply_peer_messages(self, snapshot: Mapping[str, Any], agent: dict[str, Any],
                             dispatch_id: str, payload: Mapping[str, Any], actions: list[str]) -> None:
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return
        signals = snapshot.get("signals") or {}
        deliveries = signals.get("deliveries") or {}
        sender = str(agent["id"])
        now = self._now()

        def can_receive(aid: str, candidate: Mapping[str, Any]) -> bool:
            return sessions.is_eligible(candidate, now=now, require_endpoint=True)[0] and self._route_for(aid, candidate) != "unavailable"

        seen = set()
        for index, message in enumerate(messages[:4]):
            if not isinstance(message, Mapping):
                continue
            kind, target, body = message.get("kind"), message.get("to"), message.get("body")
            if kind not in {"say", "ask", "urgent", "reply"} or not isinstance(body, str) or not body.strip():
                continue
            body = " ".join(line.strip() for line in body.splitlines() if line.strip())
            identifier = f"peer-{_short_hash(dispatch_id, index)}"
            reply_fields: dict[str, str] = {}
            if kind == "reply":
                reference = message.get("re")
                if isinstance(reference, str) and reference not in deliveries:
                    reference = f"{reference}:{sender}"
                prior = deliveries.get(reference) if isinstance(reference, str) else None
                if not prior or prior.get("recipient") != sender:
                    continue
                original = (signals.get("messages") or {}).get(prior["message_id"]) or {}
                target = original.get("sender")
                reply_fields["in_reply_to"] = reference
                if message.get("resolution") == "resolved":
                    reply_fields["resolution"] = "resolved"
                body = f"In reply to {reference}: {body}"
            if not isinstance(target, str):
                actions.append(f"peer_message_invalid_recipient:{identifier}")
                continue
            fingerprint = (kind, target, body.strip(), tuple(reply_fields.items()))
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            recipients, _ = router.resolve_recipients(
                snapshot, "owner" if target == self.owner_principal["id"] else target,
                sender=sender, rank_fn=self._rank, can_receive=can_receive, now=now,
            )
            recipients = [self.owner_principal["id"] if aid == "owner" else aid for aid in recipients if aid != sender]
            if not recipients:
                actions.append(f"peer_message_invalid_recipient:{identifier}")
                continue
            try:
                self._submit(agent, identifier, "signals.publish", {
                    "message_id": identifier, "recipients": recipients, "kind": kind,
                    "origin": "agent_message", "priority": 95 if kind == "urgent" else 65,
                    "subject": "Research message", "content": {"text": body},
                    **reply_fields,
                })
            except (KeyError, ValueError, PermissionError) as exc:
                actions.append(f"peer_message_rejected:{identifier}:{exc}")
                continue
            actions.append(f"peer_message_published:{identifier}")

    def _route_new_peer_messages(self, actions: list[str]) -> None:
        """Dispatch newly committed local conversations before unrelated background work."""
        from .outbound_messages import drain_pending_owner_messages
        snapshot = self._snapshot()
        if (snapshot.get("control") or {}).get("mode") != "running":
            return
        requests = (snapshot.get("research") or {}).get("help_requests") or {}
        published = {item.partition(":")[2] for item in actions if item.startswith("peer_message_published:")}
        for item in tuple(actions):
            if item.startswith("help_requested:"):
                hid = item.partition(":")[2]
                req = requests.get(hid) or {}
                if req.get("status") == "open":
                    self._route_help(hid, req, actions)
        if published:
            sources = [key for key, row in ((snapshot.get("signals") or {}).get("deliveries") or {}).items()
                       if row.get("message_id") in published]
            drain_pending_owner_messages(self, source_ids=sources)

    def _step_owner_messages(self, actions: list[str]) -> None:
        """Drain one bounded page of owner-panel deliveries (dedupe is durable in the dispatch ledger)."""
        from .outbound_messages import drain_pending_owner_messages
        page = drain_pending_owner_messages(self, after_seq=self._owner_message_cursor,
                                            through_seq=self._owner_message_sweep_cutoff)
        self._owner_message_cursor = int(page["next_cursor"]) if page.get("has_more") else 0
        self._owner_message_sweep_cutoff = int(page["through_seq"]) if page.get("has_more") else None
        # Undelivered owner messages stay visible until the owner resends or dismisses them.
        signals_state = self._snapshot().get("signals") or {}
        deliveries = signals_state.get("deliveries") or {}
        for source_id, rec in (signals_state.get("outbound") or {}).items():
            if (isinstance(rec, Mapping) and str(rec.get("detail") or "").startswith("Acil ajan mesajı:")
                    and (deliveries.get(source_id) or {}).get("state") == "pending"):
                self._blocked[f"urgent:{source_id}"] = str(rec["detail"])
            if (isinstance(rec, Mapping) and rec.get("status") == "undelivered"
                    and (deliveries.get(source_id) or {}).get("state") == "pending"):
                self._blocked[f"owner_message:{source_id}"] = str(rec.get("detail") or "undelivered")
        for item in page.get("items") or []:
            if item.get("status") == "undelivered":
                self._blocked[f"owner_message:{item['source_delivery_id']}"] = str(item.get("detail") or "undelivered")
            if item.get("status") not in {"waiting", "queued"}:  # steady states are not news every tick
                actions.append(f"owner_message:{item['source_delivery_id']}:{item['status']}")

    @staticmethod
    def _objective_closed(snapshot: Mapping[str, Any]) -> bool:
        """The project closure belongs to the CURRENT objective revision (same rule as research)."""
        closure = (snapshot.get("research") or {}).get("project_closure")
        obj_rev = (snapshot.get("control") or {}).get("objective_revision", 0)
        return isinstance(closure, Mapping) and closure.get("objective_revision") == obj_rev

    def _step_auto_close(self, snapshot: dict[str, Any], actions: list[str]) -> None:
        bridge = self.ports.get("source_improvement")
        if (bridge is not None and bridge.pending(snapshot)) or (bridge is None and any(
                r.get("source_improvement", {}).get("objective_revision") == snapshot["control"]["objective_revision"]
                for r in ((snapshot.get("research") or {}).get("results") or {}).values())):
            self._blocked["source_improvement"] = "protected source evaluation or evidence publication pending"
            return
        rstate = snapshot.get("research") or {}
        progress = research.compute_progress(rstate)
        obj_rev = int((snapshot.get("control") or {}).get("objective_revision", 0))
        closure = rstate.get("project_closure")
        if progress.get("measurable") and progress.get("percent") == 100:
            if not (isinstance(closure, dict) and closure.get("objective_revision") == obj_rev):
                self._submit(self.owner_principal, f"auto-close-rev{obj_rev}", "research.complete_project", {
                    "summary": "All weighted acceptance checks and final independent review reached 100%.",
                    "evidence_refs": [f"criteria_revision:{progress.get('criteria_revision', 1)}"],
                })
                actions.append(f"project_completed:rev{obj_rev}")

    # ------------------------------------------------------------------ loop

    def step(self) -> dict[str, Any]:
        """Run one autonomous organization cycle; each step is isolated from the others' failures."""
        t_step_start = time.perf_counter()
        with self._lock:
            actions: list[str] = []
            self._tick_count += 1
            self._last_tick_at = _iso(self._now())
            with self._state_lock:
                errors_before = self._error_seq
            self._blocked = {}
            if self.canary_until is not None and self._now() >= self.canary_until:
                self._blocked["canary"] = "canary deadline expired"
            with self._state_lock:
                for job_key, why in self._quarantined_jobs.items():
                    self._blocked[f"drive_job:{job_key}"] = why

            snapshot = self._snapshot()
            mode = (snapshot.get("control") or {}).get("mode", "paused")
            # Harvest completed async local CLI replies off-lock.
            self._harvest_local_port_replies(actions)
            self._run_isolated("quadron_drive_harvest", lambda: self._harvest_quadron_drive_replies(actions))
            # Observations are allowed after STOP: harvest replies and Carrier outcomes.
            if self.carrier_queue is not None:
                self._run_isolated("carrier_reclaim", lambda: self.carrier_queue.reclaim_expired_claims(self.project))
                if mode != "running":
                    # STOP/pause: nothing queued may leave. Claimed jobs are left for reconciliation.
                    self._run_isolated("carrier_cancel", lambda: self._withdraw_queued(snapshot, mode, actions))
                self._run_isolated("carrier_outcomes", lambda: self._ingest_carrier_outcomes(actions))
                try:
                    harvested = self.carrier_queue.harvest_replies(self.project, consume=False)
                except Exception as exc:
                    self._error("carrier harvest", exc)
                    harvested = []
                for item in harvested:
                    try:
                        if item.get("drive_reply_only"):
                            continue
                        if item.get("kind") in {"onboarding_read", "registration_handshake"} and self.ports.get("registration"):
                            if self._record_registration_reply(item, actions):
                                self.carrier_queue.mark_consumed(item["job_id"])
                            continue
                        bound, binding_error = self._carrier_reply_binding(self._snapshot(), item)
                        if not bound:
                            self._error(f"carrier reply {item.get('delivery_id')}", PermissionError(binding_error))
                            continue  # retain for queue-side reconciliation; never consume unverifiable data
                        if item.get("effect_id"):
                            self._observe(str(item["effect_id"]), "handed_off", {
                                "source": "carrier_reply", "job_id": item.get("job_id"),
                                "reply_sha256": hashlib.sha256(str(item.get("reply_text") or "").encode("utf-8")).hexdigest(),
                            })
                        res = self.ingest_agent_reply(delivery_id=item["delivery_id"], agent_id=item["recipient"],
                                                      generation=int(item["generation"]), raw_text=str(item.get("reply_text") or ""),
                                                      marker=item.get("marker"), replied_at=_parse(item.get("updated_at")),
                                                      clipped=bool(item.get("reply_clipped", False)), strict_wire=True)
                        # Every returned outcome is terminal for this reply: its bytes are archived
                        # and the dispatch ledger holds the verdict. Leaving it unconsumed would
                        # re-ingest it on every tick (unbounded cost, no progress).
                        self.carrier_queue.mark_consumed(item["job_id"])
                        self._carrier_ingest_failures.pop(str(item["job_id"]), None)
                        cb_key = self._breaker_key_for_dispatch(self._snapshot(), str(item.get("delivery_id") or ""))
                        if cb_key:
                            if res.get("reason") == "wire_rejected":
                                self._circuit_breaker.record_failure(cb_key, self._now(), str(res.get("error") or "wire rejected"))
                            else:
                                # Applied, contract-rejected, or stale/late: transport & model answered.
                                self._circuit_breaker.record_success(cb_key)
                        actions.append(f"carrier_reply_ingested:{item['delivery_id']}:{len(res.get('actions', []))}")
                    except Exception as exc:
                        self._error(f"ingest {item.get('delivery_id')}", exc)
                        cb_key = self._breaker_key_for_dispatch(self._snapshot(), str(item.get("delivery_id") or ""))
                        if cb_key:
                            self._circuit_breaker.record_failure(cb_key, self._now(), f"carrier_ingest:{type(exc).__name__}")
                        # A transient fault (e.g. a locked DB) gets bounded retries; a reply that
                        # keeps failing is archived and consumed so it cannot poison every tick.
                        jid = str(item.get("job_id") or "")
                        fails = self._carrier_ingest_failures.get(jid, 0) + 1
                        self._carrier_ingest_failures[jid] = fails
                        if jid and fails >= 3:
                            reply_text = str(item.get("reply_text") or "")
                            try:
                                self._preserve_reply(reply_text, required=True)
                            except Exception as archive_exc:
                                # Never consume bytes that are not safely archived: keep the row.
                                self._blocked[f"carrier_reply:{item.get('delivery_id')}"] = (
                                    f"reply cannot be applied or archived: {type(archive_exc).__name__}")
                                continue
                            did = str(item.get("delivery_id") or "")
                            # Close the dispatch with the reason: the agent replied, so it must not be
                            # charged a timeout later, and the work is re-planned now.
                            self._run_isolated("carrier_quarantine_close", lambda d=did, e=exc, t=reply_text: self._close(
                                d, "rejected", raw_text=t, summary=t[:300], error=f"ingest_failed: {type(e).__name__}: {e}"[:400]))
                            self._run_isolated("carrier_quarantine", lambda j=jid: self.carrier_queue.mark_consumed(j))
                            self._carrier_ingest_failures.pop(jid, None)
                            actions.append(f"carrier_reply_quarantined:{did}")

            if mode == "paused":
                self._run_isolated("launch_intent", lambda: self._advance_launch_intent(actions))
                snapshot = self._snapshot()
                mode = (snapshot.get("control") or {}).get("mode", "paused")

            if mode == "running":
                self._job_cancel.clear()
            else:
                self._job_cancel.set()  # running experiments stop with the project
            if mode == "running":
                # Staged deliveries continue first so a request follows its material promptly.
                self._run_isolated("stages", lambda: self._step_stages(actions))
            if mode == "running":
                # Leases first: expiry decides whether a delivered task timed out on its agent.
                self._run_isolated("reclaim", lambda: self._reclaim_expired_assignments(self._snapshot(), actions))
            self._run_isolated("close_overdue", lambda: self._close_overdue_dispatches(self._snapshot(), actions))
            if mode == "running":
                # Autonomic reflexes (release expired holds, half-open cooled breakers) need no model.
                self._run_isolated("reflexes", lambda: self._step_reflexes(self._snapshot(), actions))
                # Drive is optional and can be slow (mounted folders): it never holds up the tick.
                t_drv = time.perf_counter()
                fast_drive = bool(self.ports.get("quadron_drive_results") and self._thread and self._thread.is_alive())
                self._run_isolated("drive", lambda: self._step_drive(actions, background=fast_drive))
                self._perf.record_drive_cycle((time.perf_counter() - t_drv) * 1000.0)
            source_bridge = self.ports.get("source_improvement")
            if source_bridge is not None:
                self._run_isolated("source_improvement", lambda: source_bridge.reconcile(self, actions))
            if mode == "running" and self._objective_closed(self._snapshot()):
                # The current objective is met: no new strategy rounds or work are generated (they
                # could not be leased anyway). Recovery and owner messages keep running; the owner's
                # next objective revision reopens the work loop.
                self._blocked.setdefault("objective", "objective completed; waiting for the owner's next objective")
            elif mode == "running" and self.ports.get("shared_research"):
                self._run_isolated("shared_research", lambda: self._shared_memory().step(self._snapshot(), actions))
            elif mode == "running":
                parallel_project = bool(self.ports.get("quadron_parallel_target"))
                if parallel_project:
                    self._run_isolated("initial_evidence", lambda: self._open_initial_evidence(self._snapshot(), actions))
                    self._run_isolated("reviews", lambda: self._step_independent_reviews(self._snapshot(), actions))
                    self._run_isolated("branches", lambda: self._open_strategy_branches(self._snapshot(), actions))
                    self._run_isolated("schedule", lambda: self._step_schedule_and_dispatch(actions))
                self._run_isolated("strategy", lambda: self._step_goal_to_strategy(self._snapshot(), actions))
                if self.enable_workspace:
                    self._run_isolated("workspace", lambda: self._step_workspace(self._snapshot(), actions))
                if not parallel_project:
                    self._run_isolated("branches", lambda: self._open_strategy_branches(self._snapshot(), actions))
                    self._run_isolated("schedule", lambda: self._step_schedule_and_dispatch(actions))
                self._run_isolated("help", lambda: self._step_help_routing(self._snapshot(), actions))
                self._run_isolated("continue", lambda: self._step_continuations(self._snapshot(), actions))
                self._run_isolated("audits", lambda: self._step_supervisor_audits(self._snapshot(), actions))
                if not parallel_project:
                    self._run_isolated("reviews", lambda: self._step_independent_reviews(self._snapshot(), actions))
                if source_bridge is not None:
                    self._run_isolated("source_improvement", lambda: source_bridge.reconcile(self, actions))
                self._run_isolated("final_review", lambda: self._step_final_review(self._snapshot(), actions))
                self._run_isolated("synthesis", lambda: self._step_cross_domain_synthesis(self._snapshot(), actions))
                self._run_isolated("close", lambda: self._step_auto_close(self._snapshot(), actions))
            self._run_isolated("incident_deadlines", lambda: self._step_incident_deadlines(self._snapshot(), actions))
            if mode == "running" and not self.ports.get("shared_research"):
                # Every blocking condition gets a recovery path: incidents are opened, diagnosed,
                # independently reviewed, executed as work, verified by the detector clearing,
                # or escalated with a reason once the bounded budget is spent.
                self._run_isolated("incidents", lambda: self._step_incident_recovery(self._snapshot(), actions))
            # Owner messages: dispatched while running; otherwise their status reads "waiting".
            self._run_isolated("owner_messages", lambda: self._step_owner_messages(actions))
            with self._state_lock:
                fresh = self._error_seq - errors_before
                new_errors = list(self._last_errors[-fresh:]) if fresh > 0 else []
            self._last_actions = actions
            self._last_error = new_errors[-1] if new_errors else None
            out: dict[str, Any] = {"tick": self._tick_count, "mode": mode, "actions": actions}
            if new_errors:
                out["errors"] = list(new_errors)
            self._perf.record_tick((time.perf_counter() - t_step_start) * 1000.0)
            return out

    def _record_provider_usage(self, dispatch_id: str, result: Mapping[str, Any], provider: str) -> None:
        meta = result.get("meta")
        reported = meta.get("usage") if isinstance(meta, Mapping) else None
        usage = {}
        if isinstance(reported, Mapping):
            for name, value in reported.items():
                if type(value) is int and value >= 0:
                    usage[name] = value
        input_tokens = usage.get("input_tokens")
        if provider == "claude" and input_tokens is not None:
            input_tokens += usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
        self._submit(self.owner_principal, f"usage-{_short_hash(dispatch_id)}", "dispatch.record_usage", {
            "dispatch_id": dispatch_id, "provider": provider,
            "usage": {"input_tokens": input_tokens, "output_tokens": usage.get("output_tokens"),
                      "cache_read_input_tokens": usage.get("cache_read_input_tokens", usage.get("cached_input_tokens"))},
        })

    @staticmethod
    def _usage_summary(snapshot: Mapping[str, Any]) -> dict[str, Any]:
        groups: dict[str, dict[str, Any]] = {}
        for dispatch in ((snapshot.get("dispatch") or {}).get("dispatches") or {}).values():
            kind = str(dispatch["dispatch_kind"])
            group = groups.setdefault(kind, {"dispatches": 0, "measured": 0, "input_tokens": 0, "output_tokens": 0,
                                             "cache_measured": 0, "cached_input_tokens": 0, "uncached_input_tokens": 0})
            group["dispatches"] += 1
            usage = dispatch.get("usage") or {}
            if usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
                group["measured"] += 1
                group["input_tokens"] += usage["input_tokens"]
                group["output_tokens"] += usage["output_tokens"]
                cached = usage.get("cache_read_input_tokens")
                if type(cached) is int and 0 <= cached <= usage["input_tokens"]:
                    group["cache_measured"] += 1
                    group["cached_input_tokens"] += cached
                    group["uncached_input_tokens"] += usage["input_tokens"] - cached
        for group in groups.values():
            if not group["measured"]:
                group["input_tokens"] = group["output_tokens"] = None
            if not group["cache_measured"]:
                group["cached_input_tokens"] = group["uncached_input_tokens"] = None
        return {"scope": "retained_dispatches", "by_kind": groups}

    def _handle_local_port_failure(
        self, agent_id: str, generation: int, endpoint_ref: str, outcome: str, cb_key: str, port: Any = None,
    ) -> None:
        if outcome in {"SESSION_LOCKED", "AUTH_REQUIRED"}:
            seconds = 60 if outcome == "SESSION_LOCKED" else 3600
            try:
                self._submit(self.owner_principal, f"hold-{agent_id}-{outcome}-{_short_hash(self._now().isoformat())}",
                             "sessions.hold", {"agent_id": agent_id, "seconds": seconds, "reason": f"local_port:{outcome}"})
            except (ValueError, KeyError, PermissionError):
                pass
            self._blocked[f"local:{agent_id}"] = f"{agent_id}: {outcome} ({seconds} saniye askıya alındı)"
            if cb_key:
                self._circuit_breaker.release_probe(cb_key)
        elif outcome == "RATE_LIMITED":
            if cb_key:
                self._circuit_breaker.record_failure(cb_key, self._now(), f"local_port:{outcome}")
            self._blocked[f"rate:{agent_id}"] = f"{agent_id}: provider rate limited"
        elif outcome == "CONTEXT_EXHAUSTED":
            reset_fn = getattr(port, "reset_session", None)
            if callable(reset_fn):
                reset_fn(self.project, agent_id, endpoint_ref, int(generation))
            if not hasattr(self, "_fresh_sessions"):
                self._fresh_sessions: set[str] = set()
            self._fresh_sessions.add(agent_id)
            if cb_key:
                self._circuit_breaker.release_probe(cb_key)
        elif outcome == "DISCONNECTED":
            if cb_key:
                self._circuit_breaker.record_failure(cb_key, self._now(), f"local_port:{outcome}")
        else:
            if cb_key:
                self._circuit_breaker.release_probe(cb_key)

    def _harvest_local_port_replies(self, actions: list[str]) -> None:
        for did, thread in list(self._local_threads.items()):
            if not thread.is_alive():
                self._local_threads.pop(did, None)
        with self._state_lock:
            ready, self._pending_local_replies = self._pending_local_replies, []
        for item in ready:
            did = item["delivery_id"]
            effect_id = item["effect_id"]
            res = item["res"]
            outcome = str(res.get("outcome", "ERROR"))
            cb_key = self._breaker_key_for_dispatch(self._snapshot(), did)
            if item.get("provider"):
                try:
                    self._record_provider_usage(did, res, item["provider"])
                except (ValueError, KeyError, PermissionError) as exc:
                    self._error(f"provider usage {did}", exc)
            try:
                if outcome == "REPLY_READY":
                    self._observe(effect_id, "handed_off", {"source": "local_port", "sha256": res.get("reply_sha256")})
                    ingest_res = self.ingest_agent_reply(
                        delivery_id=did, agent_id=item["agent_id"], generation=int(item["generation"]),
                        raw_text=str(res.get("reply_text", "")), marker=item.get("marker"), replied_at=item.get("at"),
                        clipped=bool(res.get("clipped", False)), strict_wire=bool(item.get("strict_wire", False)),
                    )
                    if cb_key:
                        if ingest_res.get("reason") == "wire_rejected":
                            self._circuit_breaker.record_failure(cb_key, self._now(), str(ingest_res.get("error") or "wire_rejected"))
                        else:
                            self._circuit_breaker.record_success(cb_key)
                    actions.append(f"local_reply_ingested:{did}")
                elif outcome in {"BUSY", "DISCONNECTED", "SESSION_LOCKED", "AUTH_REQUIRED", "RATE_LIMITED", "CONTEXT_EXHAUSTED"} or (
                    outcome == "STOPPED" and res.get("stop_phase") != "in_flight"):
                    self._observe(effect_id, "not_handed_off", {"source": "local_port", "outcome": outcome})
                    self._close(did, "not_handed_off", error=outcome)
                    snap_now = self._snapshot()
                    ag = ((snap_now.get("sessions") or {}).get("agents") or {}).get(item["agent_id"]) or {}
                    port_obj = self._local_port_for(item["agent_id"], ag) if isinstance(ag, Mapping) else None
                    self._handle_local_port_failure(
                        item["agent_id"], int(item["generation"]),
                        str(item.get("endpoint_ref") or ag.get("endpoint_ref") or ""),
                        outcome, cb_key, port_obj,
                    )
                    actions.append(f"local_not_handed_off:{did}:{outcome}")
                else:
                    self._observe(effect_id, "uncertain", {"source": "local_port", "outcome": outcome, "error": str(res.get("error", ""))[:200]})
                    if cb_key:
                        self._circuit_breaker.record_failure(cb_key, self._now(), f"local_port:{outcome}")
                    actions.append(f"local_uncertain:{did}:{outcome}")
            except Exception as exc:
                self._error(f"local reply {did}", exc)
                if cb_key:
                    self._circuit_breaker.record_failure(cb_key, self._now(), f"local_ingest:{type(exc).__name__}")

    def _withdraw_queued(self, snapshot: dict[str, Any], reason: str, actions: list[str]) -> None:
        """Nothing queued may leave while not running; withdrawn sends never reached the agent."""
        by_effect = {str(r.get("effect_id")): r for r in dispatch_ledger.open_dispatches(snapshot).values()}
        for job_id in self.carrier_queue.cancel_unsent(self.project, reason=reason):
            rec = by_effect.get(job_id[3:] if job_id.startswith("cj-") else job_id)
            if rec is not None:
                self._close(str(rec["dispatch_id"]), "not_handed_off", error=f"withdrawn: project {reason}")
                self._observe(str(rec["effect_id"]), "not_handed_off", {"source": "engine", "reason": f"withdrawn while {reason}"})
                cb_key = self._breaker_key_for_dispatch(snapshot, str(rec["dispatch_id"]))
                if cb_key:
                    # Owner pause/STOP withdrawal is not a provider outage; only release any half-open probe.
                    self._circuit_breaker.release_probe(cb_key)
            actions.append(f"carrier_send_withdrawn:{job_id}")

    def _ingest_carrier_outcomes(self, actions: list[str]) -> None:
        """Carrier refusals and uncertain sends become ledger outcomes instead of silent timeouts."""
        for item in self.carrier_queue.harvest_outcomes(self.project, mark=False):
            did = str(item.get("delivery_id") or "")
            state = str(item.get("state") or "")
            self._record_carrier_outcome(item, did, state, actions)
            self.carrier_queue.mark_outcome_recorded(item["job_id"], state)

    def _carrier_reply_binding(self, snapshot: Mapping[str, Any], item: Mapping[str, Any]) -> tuple[bool, str]:
        """Bind a harvested reply to the durable dispatch and its fenced Carrier lease."""
        did = str(item.get("delivery_id") or "")
        record = ((snapshot.get("dispatch") or {}).get("dispatches") or {}).get(did)
        if not isinstance(record, Mapping):
            return False, "carrier_unknown_dispatch"
        if str(record.get("agent_id") or "") != str(item.get("recipient") or ""):
            return False, "carrier_recipient_mismatch"
        try:
            if int(record.get("generation", 0)) != int(item.get("generation", -1)):
                return False, "carrier_generation_mismatch"
        except (TypeError, ValueError):
            return False, "carrier_generation_invalid"
        if str(record.get("marker") or "") != str(item.get("marker") or ""):
            return False, "carrier_marker_mismatch"
        if str(record.get("endpoint_ref") or "") != str(item.get("endpoint_ref") or ""):
            return False, "carrier_endpoint_mismatch"
        if not str(item.get("transport") or "").strip():
            return False, "carrier_transport_missing"
        if not str(item.get("claim_token") or "").strip():
            return False, "carrier_claim_token_missing"
        try:
            if int(item.get("claim_generation", 0)) < 1:
                return False, "carrier_claim_generation_invalid"
        except (TypeError, ValueError):
            return False, "carrier_claim_generation_invalid"
        claimant = str(item.get("claimed_by") or "")
        completer = str(item.get("completed_by") or "")
        if not claimant or not completer or claimant != completer:
            return False, "carrier_completion_identity_mismatch"
        return True, ""

    def _record_registration_reply(self, item: Mapping[str, Any], actions: list[str]) -> bool:
        manager = self.ports["registration"]
        token = str(item.get("token") or "")
        reg = manager.get(token)
        text = str(item.get("reply_text") or "").strip()
        marker = f"QUAD-END:{item.get('marker')}"
        if (not reg or reg["project"] != self.project or reg["agent_id"] != item.get("recipient")
                or reg["generation"] != item.get("generation") or reg["thread_id"] != item.get("endpoint_ref")
                or item.get("reply_clipped") or not text.endswith("\n" + marker)):
            self._preserve_reply(text)
            raise ValueError("registration reply has invalid identity, generation, or final marker")
        if item["kind"] == "onboarding_read":
            drive = self.ports.get("drive")
            if drive is not None and manager.onboarding_reports_write(text):
                hello = drive.project_path(self.project, f"agents/{reg['agent_id']}/{reg['hello_name']}")
                if not hello.is_file() and self._now() < datetime.fromisoformat(reg["expires_at"]):
                    self.carrier_queue.defer_onboarding_reply(item["job_id"])
                    actions.append(f"registration:{reg['agent_id']}:waiting_for_drive_sync")
                    return False
            result = manager.verify_onboarding(self.runtime, self.owner_principal, token, text, drive=drive)
        elif reg["state"] == "verified":
            return True
        else:
            expected = f"ok {reg['handshake_nonce']}\n{marker}"
            if text != expected:
                raise ValueError("handshake reply did not match the exact challenge")
            result = manager.verify_handshake(self.runtime, self.owner_principal, token, text,
                                              job_id=item["job_id"], carrier_id=item["completed_by"])
        if not result.get("ok"):
            self._error("Quadron registration", ValueError(str(result.get("reason"))))
        actions.append(f"registration:{reg['agent_id']}:{result.get('state') or result.get('reason')}")
        return True

    def _advance_launch_intent(self, actions: list[str]) -> bool:
        """Queue intended QUADREG handshakes and atomically resume a fully verified cohort."""
        snapshot = self._snapshot()
        control_state = snapshot.get("control") or {}
        intent = control_state.get("launch_intent")
        if (not isinstance(intent, Mapping) or intent.get("status") != "pending"
                or intent.get("participants_finalized") is not True):
            return False
        intent_id = str(intent.get("id") or "")
        if (control_state.get("mode") != "paused"
                or control_state.get("epoch") != intent.get("epoch")
                or control_state.get("objective_revision") != intent.get("objective_revision")
                or control_state.get("objective") != intent.get("objective")):
            self._submit(self.owner_principal, f"launch-cancel-stale-{hashlib.sha256(intent_id.encode()).hexdigest()[:16]}",
                         "control.launch_intent_cancel", {"intent_id": intent_id, "reason": "stale_fence"})
            actions.append("launch_intent_cancelled:stale_fence")
            return False

        agents = ((snapshot.get("sessions") or {}).get("agents") or {})
        manager = self.ports.get("registration")
        queue = self.carrier_queue
        ready_all = True
        for expected in intent.get("participants", []):
            if not isinstance(expected, Mapping):
                ready_all = False
                continue
            aid = str(expected.get("agent_id") or "")
            agent = agents.get(aid)
            if not isinstance(agent, Mapping):
                self._submit(self.owner_principal, f"launch-cancel-missing-{hashlib.sha256(intent_id.encode()).hexdigest()[:12]}",
                             "control.launch_intent_cancel", {"intent_id": intent_id, "reason": "participant_missing"})
                actions.append(f"launch_intent_cancelled:participant_missing:{aid}")
                return False
            token_sha = str(expected.get("registration_token_sha256") or "")
            actual_endpoint = str(agent.get("endpoint_ref") or "")
            expected_endpoint = str(expected.get("endpoint_ref") or "")
            endpoint_matches = actual_endpoint == expected_endpoint
            if (expected.get("transport") == "chat" and token_sha
                    and expected_endpoint == f"pending:{token_sha[:12]}"
                    and actual_endpoint and not actual_endpoint.startswith("pending:")):
                endpoint_matches = True  # QUADREG binds this pending slot to a provider-discovered thread.
            if (agent.get("generation") != expected.get("generation")
                    or agent.get("transport") != expected.get("transport")
                    or agent_registry.provider_of(dict(agent)) != expected.get("provider")
                    or not endpoint_matches
                    or dict(agent.get("cli_options") or {}) != dict(expected.get("cli_options") or {})):
                self._submit(self.owner_principal, f"launch-cancel-identity-{hashlib.sha256(intent_id.encode()).hexdigest()[:12]}",
                             "control.launch_intent_cancel", {"intent_id": intent_id, "reason": "participant_identity_changed"})
                actions.append(f"launch_intent_cancelled:participant_identity_changed:{aid}")
                return False
            session_reg = agent.get("registration") or {}
            if token_sha and session_reg.get("token_sha256") != token_sha:
                self._submit(self.owner_principal, f"launch-cancel-registration-{hashlib.sha256(intent_id.encode()).hexdigest()[:12]}",
                             "control.launch_intent_cancel", {"intent_id": intent_id, "reason": "registration_identity_changed"})
                actions.append(f"launch_intent_cancelled:registration_identity_changed:{aid}")
                return False
            if expected.get("transport") == "chat" and token_sha:
                reg = manager.find_by_agent(self.project, aid) if manager is not None else None
                reg_token_identity = (
                    reg is not None
                    and int(reg.get("generation") or 0) == int(expected.get("generation") or 0)
                    and hashlib.sha256(str(reg.get("token") or "").encode("utf-8")).hexdigest() == token_sha
                    and (reg.get("purpose") != "replace" or reg.get("memory_verified") == 1)
                )
                reg_bound_identity = (reg_token_identity and reg.get("state") in {"bound", "handshake", "verified"}
                                      and reg.get("thread_id") == actual_endpoint)
                if reg is not None and not reg_token_identity:
                    self._submit(self.owner_principal, f"launch-cancel-registration-row-{hashlib.sha256(intent_id.encode()).hexdigest()[:12]}",
                                 "control.launch_intent_cancel", {"intent_id": intent_id, "reason": "registration_identity_changed"})
                    actions.append(f"launch_intent_cancelled:registration_row_changed:{aid}")
                    return False
                if reg_token_identity and reg.get("state") in {"bound", "handshake", "verified"} and not reg_bound_identity:
                    self._submit(self.owner_principal, f"launch-cancel-registration-thread-{hashlib.sha256(intent_id.encode()).hexdigest()[:12]}",
                                 "control.launch_intent_cancel", {"intent_id": intent_id, "reason": "registration_endpoint_changed"})
                    actions.append(f"launch_intent_cancelled:registration_thread_changed:{aid}")
                    return False
                if reg_bound_identity and reg.get("state") == "handshake" and queue is not None:
                    marker = str(reg["onboard_marker"]) + f"-HS-{intent['epoch']}"
                    job = queue.enqueue_registration_handshake(
                        reg, epoch=int(intent["epoch"]), marker=marker,
                        message=prompts.render_handshake(nonce=str(reg["handshake_nonce"]), marker=marker),
                        launch_intent_id=intent_id,
                    )
                    if job.get("state") in {"queued", "in_flight_send", "awaiting_reply", "in_flight_poll", "uncertain", "in_flight_reconcile"}:
                        actions.append(f"launch_handshake_queued:{aid}:{job['job_id']}")
                if not reg_bound_identity or reg.get("state") != "verified":
                    ready_all = False
            eligible, _reason = sessions.is_eligible(dict(agent), now=self._now(), require_endpoint=True)
            route_ready = self._route_for(aid, dict(agent)) != "unavailable"
            if not eligible or not route_ready:
                ready_all = False
        if not ready_all:
            return False
        try:
            self._submit(self.owner_principal,
                         f"launch-activate-{hashlib.sha256(intent_id.encode()).hexdigest()[:20]}",
                         "control.launch_intent_activate", {
                             "intent_id": intent_id, "epoch": intent.get("epoch"),
                             "objective_revision": intent.get("objective_revision"),
                         })
        except (ValueError, PermissionError) as exc:
            # A concurrent STOP, pause, registration change, or stale session won the CAS.
            actions.append(f"launch_activation_rejected:{type(exc).__name__}")
            return False
        actions.append("launch_intent_activated")
        return True

    def _record_carrier_outcome(self, item: Mapping[str, Any], did: str, state: str, actions: list[str]) -> None:
        if True:  # keeps the original block's indentation
            snapshot = self._snapshot()
            rec = ((snapshot.get("dispatch") or {}).get("dispatches") or {}).get(did) or {}
            params = rec.get("parameters") or {}
            cb_key = str(params.get("circuit_breaker_key") or "")
            quota = self._quota.get(did)
            if state == "found":
                manager = self.ports.get("registration")
                if manager is not None:
                    token = str(item.get("token") or "")
                    reg = manager.get(token)
                    if (not reg or reg["project"] != self.project or reg["agent_id"] != item.get("recipient")
                            or reg["generation"] != item.get("generation")):
                        self._error("Quadron discovery", ValueError("discovery registration identity mismatch"))
                        return
                    try:
                        manager.bind_discovered(
                            self.runtime, self.owner_principal, token,
                            thread_id=str(item.get("found_thread") or ""), carrier_queue=self.carrier_queue,
                            evidence={"job_id": item["job_id"], "carrier_id": item["completed_by"],
                                      "evidence_path": item.get("evidence_path")},
                        )
                    except (PermissionError, ValueError) as exc:
                        self._error("Quadron discovery", exc)
                        return
                actions.append(f"carrier_discover_found:{item.get('recipient')}:{item.get('found_thread')}")
                return
            if state == "failed_ambiguous":
                self._blocked[f"discover:{item.get('recipient')}"] = (
                    f"{item.get('recipient')}: QUADREG token birden fazla sohbette bulundu; kopyayı silip yeniden kaydet."
                )
                actions.append(f"carrier_discover_ambiguous:{item.get('recipient')}")
                return
            if item.get("kind") in {"discover", "onboarding_read", "registration_handshake"}:
                if state in {"uncertain", "rejected_not_sent", "failed", "failed_reset"}:
                    agent_id = str(item.get("recipient") or "")
                    self._blocked[f"registration:{agent_id}"] = (
                        f"{agent_id}: Quadron bağlantı testi bekliyor ({item.get('outcome') or state})."
                    )
                return
            if state == "failed_reset":
                self._observe(str(item.get("effect_id")), "uncertain", {"source": "carrier", "outcome": item.get("outcome")})
                ag_id = str(item.get("recipient") or "")
                if ag_id:
                    try:
                        self._submit(self.owner_principal, f"obs-reset-{item.get('job_id')}",
                                     "sessions.observe", {"agent_id": ag_id, "generation": int(item.get("generation") or 1),
                                                          "observation": "disconnected"})
                    except (ValueError, KeyError, PermissionError):
                        pass
                    self._blocked[f"reset:{ag_id}"] = f"{ag_id}: sohbet sıfırlandı veya bulunamadı ({item.get('outcome')}); yenileme gerekli."
                actions.append(f"carrier_failed_reset:{did}:{item.get('outcome')}")
                return
            if state == "rejected_not_sent":
                self._close(did, "not_handed_off", error=f"carrier: {item.get('outcome')}")
                self._observe(str(item.get("effect_id")), "not_handed_off", {"source": "carrier", "outcome": item.get("outcome")})
                if quota and quota.get("effect_id"):
                    self._quota_report(quota, "not_received", evidence=self._quota_evidence("not_received", f"carrier:{did}", str(item.get("outcome"))))
                outcome_str = str(item.get("outcome") or "carrier refused")
                if outcome_str == "NO_ROLLOUT_FOUND":
                    ag_id = str(item.get("recipient") or "")
                    if ag_id:
                        try:
                            self._submit(self.owner_principal, f"obs-noroll-{item.get('job_id')}",
                                         "sessions.observe", {"agent_id": ag_id, "generation": int(item.get("generation") or 1),
                                                              "observation": "disconnected"})
                        except (ValueError, KeyError, PermissionError):
                            pass
                        self._blocked[f"norollout:{ag_id}"] = f"{ag_id}: sohbet bulunamadı (NO_ROLLOUT_FOUND); yenileme gerekli."
                # Internal pre-send gate refusals (dispatch already closed/paused/stale) are not provider outages.
                if cb_key:
                    if outcome_str.startswith(("PRE_SEND_GATE", "LUNA_")):
                        self._circuit_breaker.release_probe(cb_key)
                    else:
                        self._circuit_breaker.record_failure(cb_key, self._now(), outcome_str)
                actions.append(f"carrier_refused:{did}:{item.get('outcome')}")
            elif state in {"sent", "awaiting_reply", "handed_off"}:
                self._observe(str(item.get("effect_id")), "handed_off", {"source": "carrier", "outcome": item.get("outcome")})
                if quota and quota.get("effect_id"):
                    self._quota_report(quota, "handed_off", evidence=self._quota_evidence("sent", f"carrier:{did}", str(item.get("outcome"))))
                if cb_key:
                    self._circuit_breaker.record_success(cb_key)
                actions.append(f"carrier_handed_off:{did}")
            else:
                # Uncertain: the message may have been delivered. Keep the dispatch open so a reply
                # can still be matched; the deadline decides, and the effect records the doubt.
                self._observe(str(item.get("effect_id")), "uncertain", {"source": "carrier", "outcome": item.get("outcome")})
                if quota and quota.get("effect_id"):
                    self._quota_report(quota, "ambiguous", evidence=self._quota_evidence("ambiguous", f"carrier:{did}", str(item.get("outcome"))))
                if cb_key:
                    self._circuit_breaker.record_failure(cb_key, self._now(), str(item.get("outcome") or "uncertain carrier send"))
                actions.append(f"carrier_uncertain:{did}:{item.get('outcome')}")

    def _run_isolated(self, name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            self._error(name, exc)

    def wake(self) -> None:
        """New information (owner command, reply): run the next tick now."""
        self._current_interval = self.poll_interval_seconds
        self._wake_event.set()
        self._quadron_drive_wake.set()

    def _start_quadron_drive_workers(self) -> None:
        if not self.ports.get("quadron_drive_results") or self.carrier_queue is None:
            return

        def watch_expected_files() -> None:
            while not self._stop_event.is_set():
                self._quadron_drive_wake.clear()
                try:
                    pending = self._read_quadron_drive_replies()
                except Exception as exc:
                    self._error("quadron Drive reply watch", exc)
                    pending = False
                if pending and self.ports.get("shared_research"):
                    fallback = 0.5
                else:
                    fallback = 0.25 if pending and self._quadron_alarm_mode == "polling" else 2.0
                self._quadron_drive_wake.wait(fallback)

        drive = self.ports.get("drive")
        if drive is not None and (self._quadron_file_alarm is None or not self._quadron_file_alarm.is_alive()):
            from .result_file_alarm import watch_agent_files
            self._quadron_file_alarm = threading.Thread(
                target=watch_agent_files, args=(lambda: drive.project_path(self.project, "agents"), self._stop_event,
                    self._quadron_drive_wake.set, lambda mode: setattr(self, "_quadron_alarm_mode", mode)),
                name="quad-drive-file-notifications", daemon=True,
            )
            self._quadron_file_alarm.start()

        def publish_receipts() -> None:
            while not self._stop_event.is_set():
                self._quadron_results_dirty.clear()
                actions: list[str] = []
                try:
                    read_domains = getattr(self.runtime, "snapshot_domains", None)
                    snapshot = read_domains(self.project, "control") if callable(read_domains) else self._snapshot()
                    control = snapshot.get("control") or {}
                    if control.get("mode") == "running":
                        self._publish_quadron_result_collection(actions)
                except Exception as exc:
                    self._error("quadron Drive result collection", exc)
                if actions:
                    with self._state_lock:
                        self._drive_actions.extend(actions)
                # A backstop also restores the mounted aggregate after an interrupted sync.
                self._quadron_results_dirty.wait(15.0)

        if self._quadron_drive_reader is None or not self._quadron_drive_reader.is_alive():
            self._quadron_drive_reader = threading.Thread(target=watch_expected_files, name="quad-drive-reply-watch", daemon=True)
            self._quadron_drive_reader.start()
        if self._quadron_drive_publisher is None or not self._quadron_drive_publisher.is_alive():
            self._quadron_drive_publisher = threading.Thread(target=publish_receipts, name="quad-drive-result-publish", daemon=True)
            self._quadron_drive_publisher.start()

    def start(self) -> None:
        """Start the background loop (idempotent). Idle ticks back off; activity resets the interval."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._next_bulk_drive_scan = 0.0

            def _loop() -> None:
                while not self._stop_event.is_set():
                    # A wake during step() must survive until the following wait.
                    self._wake_event.clear()
                    if self._stop_event.is_set():
                        break
                    try:
                        result = self.step()
                        snapshot = self._snapshot()
                        outstanding = bool(dispatch_ledger.open_dispatches(snapshot)) or any(
                            t.is_alive() for t in self._job_threads.values())
                        if result.get("actions") or outstanding:
                            # Replies or job results may arrive at any moment: keep polling at the base rate.
                            self._current_interval = self.poll_interval_seconds
                        else:
                            idle_max = float(adaptive.value(snapshot, "engine_idle_max_s"))
                            self._current_interval = min(max(idle_max, self.poll_interval_seconds), self._current_interval * 2)
                    except Exception as exc:  # never let the loop thread die silently
                        self._error("loop", exc)
                        self._current_interval = self.poll_interval_seconds
                    self._wake_event.wait(self._current_interval)

            self._thread = threading.Thread(target=_loop, name=f"quad-engine-{self.project}", daemon=True)
            self._thread.start()
            self._start_quadron_drive_workers()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self._quadron_drive_wake.set()
        self._quadron_results_dirty.set()
        bridge = self.ports.get("source_improvement")
        if bridge is not None:
            bridge.stop()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        drive_deadline = time.monotonic() + 2.0
        for worker in (self._quadron_drive_reader, self._quadron_drive_publisher, self._quadron_file_alarm):
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                # Let the readers close their SQLite and filesystem handles before a
                # stopped profile is moved. A stalled mount still has a bounded wait.
                worker.join(timeout=max(0.0, drive_deadline - time.monotonic()))

    def _degraded_state(self, snapshot: Mapping[str, Any], *, harmony_metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Explicit degraded-mode indicator with owner-readable reasons."""
        reasons: list[str] = []
        now = self._now()
        # 1. Missing eligible agent for a needed purpose.
        for key, detail in sorted(self._blocked.items()):
            low = str(detail).lower()
            if any(tok in low for tok in ("no available", "no independent", "no verified", "no eligible")):
                reasons.append(f"{key}: {detail}")
        agents = ((snapshot.get("sessions") or {}).get("agents") or {})
        open_tasks = [t for t in ((snapshot.get("research") or {}).get("tasks") or {}).values()
                      if isinstance(t, Mapping) and t.get("status") == "open"]
        if open_tasks and agents:
            any_ready = any(sessions.is_eligible(dict(a), now=now, require_endpoint=False, allow_listening=True)[0]
                            for a in agents.values() if isinstance(a, Mapping))
            if not any_ready and not any("no available" in r.lower() or "no eligible" in r.lower() for r in reasons):
                reasons.append("agents: no eligible agent available for open work")
        # 2. Every registered circuit breaker is open.
        breakers = self._circuit_breaker.snapshot()
        if breakers and all(v.get("state") == "open" for v in breakers.values()):
            reasons.append(f"circuit_breakers: all {len(breakers)} provider breaker(s) open ({', '.join(sorted(breakers))})")
        # 3. Any live incident waiting for an independent reviewer.
        for inc_id, inc in sorted((((snapshot.get("control") or {}).get("incidents")) or {}).items()):
            if not isinstance(inc, Mapping) or inc.get("status") != "waiting":
                continue
            hist = [h for h in (inc.get("history") or []) if isinstance(h, Mapping)]
            if hist and "reviewer" in str(hist[-1].get("action") or "").lower():
                msg = f"incident:{inc_id}: waiting for an independent recovery reviewer"
                if not any(r.startswith(f"incident:{inc_id}:") for r in reasons):
                    reasons.append(msg)
        # 4. Watchdog stall ratio exceeds 1.0.
        stall = ((harmony_metrics.get("progress") or {}).get("stall_ratio") or {}).get("value")
        if isinstance(stall, (int, float)) and stall > 1.0:
            reasons.append(f"watchdog: stall_ratio {stall:.2f} > 1.0")
        return {"on": bool(reasons), "reasons": reasons}

    def status(self) -> dict[str, Any]:
        from .communication_metrics import dispatch_slo
        snapshot = self._snapshot()
        now = self._now()
        carrier_latency = self.carrier_queue.latency_metrics(self.project) if self.carrier_queue else None
        hm = metrics.live(
            snapshot, now=now,
            breaker_metrics=self._circuit_breaker.metrics(),
            session_metrics=self._session_metrics(),
            carrier_latency=carrier_latency,
        )
        perf = self._perf.summary()
        baseline = (snapshot.get("control") or {}).get("objective_dispatch_baseline")
        dispatches = (snapshot.get("dispatch") or {}).get("dispatches") or {}
        sent = (self.carrier_queue.sent_evidence_since(self.project, baseline["at"])
                if self.carrier_queue and baseline and baseline.get("at") else [])
        return {
            "running": bool(self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()),
            "tick_count": self._tick_count,
            "last_tick_at": self._last_tick_at,
            "tick_ms": perf["tick_ms"],
            "snapshot_ms": perf["snapshot_ms"],
            "drive_cycle_ms": perf["drive_cycle_ms"],
            "current_interval_s": self._current_interval,
            "last_actions": list(self._last_actions[-20:]),
            "last_error": self._last_error,
            "recent_errors": list(self._last_errors[-10:]),
            "open_dispatches": len(dispatch_ledger.open_dispatches(snapshot)),
            "quadron_research_activity": (self.carrier_queue.open_research_activity(
                self.project, (snapshot.get("dispatch") or {}).get("dispatches") or {})
                if self.carrier_queue else None),
            "quadron_result_collection": (dict(self._quadron_result_view) if self.ports.get("quadron_drive_results") else None),
            "quadron_file_alarm": self._quadron_alarm_mode if self.ports.get("quadron_drive_results") else None,
            "org_role_policy": self._org_role_policy(snapshot),
            "workspace_enabled": self.enable_workspace,
            "structure_mode": self.structure_mode,
            "canary": ({"turn_limit": self.canary_turn_limit,
                        "turns_reserved": (snapshot.get("dispatch") or {}).get("canary_turns", 0),
                        "until": _iso(self.canary_until)} if self.canary_until is not None else None),
            "indexed_cards": len((snapshot.get("dispatch") or {}).get("cards") or {}),
            "adaptive_parameters": dict(self._parameters),
            "blocked": {**self._blocked, **{f"approval:{aid}": f"{aid} Codex onayı bekliyor"
                        for aid in self.ports.get("codex_approval_waits", list)()}},
            "codex_approval_waits": self.ports.get("codex_approval_waits", list)(),
            "degraded": self._degraded_state(snapshot, harmony_metrics=hm),
            "running_jobs": sorted(k for k, t in self._job_threads.items() if t.is_alive()),
            "carrier_workers": self.carrier_queue.list_workers() if self.carrier_queue is not None else [],
            "carrier_provider_holds": self.carrier_queue.provider_holds() if self.carrier_queue is not None else [],
            "communication_slo": dispatch_slo(baseline, dispatches, sent),
            "drive_memory": (self.ports["drive_memory"].status()
                             if "drive_memory" in self.ports else None),
            "executed_drive_jobs": sorted(self._executed_jobs),
            "quarantined_drive_jobs": dict(self._quarantined_jobs),
            "carrier_jobs": self.carrier_queue.list_jobs(self.project) if self.carrier_queue else [],
            "circuit_breakers": self._circuit_breaker.snapshot(),
            "epistemic_gaps": harmony.detect_epistemic_gaps(snapshot),
            "harmony_anomalies": harmony.detect_harmony_anomalies(snapshot, now=now),
            # Live Harmony metrics from the ledger: value, sample size, target, trend (see metrics.py).
            "harmony_metrics": hm,
            "model_usage": self._usage_summary(snapshot),
        }


__all__ = ["QuadOrganizationEngine"]
