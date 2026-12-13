"""Protected, offline improvement replay lifecycle.

This module stores JSON proposals and replays them through an explicitly supplied
trusted evaluator. Candidate text is data only: this module never compiles,
imports, or executes candidate supplied code.
"""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Any, Callable, Mapping


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _identity(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 160 or "\x00" in value:
        raise ValueError(f"{field} must be a non-empty string of at most 160 characters")
    return value.strip()


def _detached(value: Any) -> Any:
    return json.loads(_json(value))


class EvaluationCancelled(RuntimeError):
    """The trusted evaluation was cancelled or its authorization became stale."""


class EvaluationBusy(RuntimeError):
    """Another process holds the protected evaluation boundary."""


class ImprovementLifecycle:
    """Append-only record of pinned replay sets, candidate proposals and outcomes.

    Evaluators are trusted application code supplied by composition. They must
    expose ``trusted_restricted = True`` and a stable ``source_id``. Each call
    receives fresh JSON copies. The lifecycle does not grant a candidate access
    to the evaluator, filesystem, process, network, or executor.
    """

    def __init__(self, db_path: str | Path, evaluator: Any, *,
                 authenticate_actor: Callable[[Mapping[str, Any]], Mapping[str, Any]],
                 clock: Callable[[], datetime] | None = None) -> None:
        if (getattr(evaluator, "trusted_restricted", False) is not True
                or getattr(evaluator, "owner_kind", None) != "application"):
            raise PermissionError("a protected trusted evaluator is required")
        self.evaluator = evaluator
        self.source_id = _identity(getattr(evaluator, "source_id", None), "evaluator source_id")
        source_digest = getattr(evaluator, "source_digest", None)
        if (not isinstance(source_digest, str) or len(source_digest) != 64
                or any(char not in "0123456789abcdef" for char in source_digest)):
            raise ValueError("protected evaluator must expose its pinned source SHA-256")
        self.source_digest = source_digest
        if not callable(authenticate_actor):
            raise PermissionError("an application-owned actor authenticator is required")
        self._authenticate_actor = authenticate_actor
        self.db_path = str(db_path)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS improvement_replays (
                    project TEXT NOT NULL, replay_id TEXT NOT NULL, source_id TEXT NOT NULL,
                    source_digest TEXT NOT NULL, cases_json TEXT NOT NULL, cases_digest TEXT NOT NULL,
                    created_at TEXT NOT NULL, PRIMARY KEY(project,replay_id));
                CREATE TABLE IF NOT EXISTS improvement_candidates (
                    project TEXT NOT NULL, replay_id TEXT NOT NULL, candidate_id TEXT NOT NULL,
                    author_id TEXT NOT NULL, spec_json TEXT, spec_digest TEXT, status TEXT NOT NULL, reason TEXT,
                    created_at TEXT NOT NULL, PRIMARY KEY(project,replay_id,candidate_id));
                CREATE TABLE IF NOT EXISTS improvement_reviews (
                    project TEXT NOT NULL, replay_id TEXT NOT NULL, candidate_id TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL, decision TEXT NOT NULL, reason TEXT,
                    base_digest TEXT NOT NULL, cases_digest TEXT NOT NULL, candidate_digest TEXT NOT NULL,
                    created_at TEXT NOT NULL, PRIMARY KEY(project,replay_id,candidate_id));
                CREATE TABLE IF NOT EXISTS improvement_results (
                    project TEXT NOT NULL, replay_id TEXT NOT NULL, candidate_id TEXT NOT NULL,
                    status TEXT NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY(project,replay_id,candidate_id));
                CREATE TABLE IF NOT EXISTS improvement_attempts (
                    project TEXT NOT NULL, replay_id TEXT NOT NULL, candidate_id TEXT NOT NULL,
                    started_at TEXT NOT NULL, PRIMARY KEY(project,replay_id,candidate_id));
            """)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=10, isolation_level="IMMEDIATE")
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _now(self) -> str:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("clock must return timezone-aware datetime")
        return value.astimezone(timezone.utc).isoformat(timespec="microseconds")

    def _actor(self, supplied: Mapping[str, Any], project: str) -> dict[str, Any]:
        if not isinstance(supplied, Mapping):
            raise PermissionError("authenticated actor principal is required")
        try:
            actor = self._authenticate_actor(supplied)
        except Exception as exc:
            raise PermissionError("actor authentication failed") from exc
        if not isinstance(actor, Mapping):
            raise PermissionError("actor authenticator returned no principal")
        if actor.get("project") != project:
            raise PermissionError("actor principal is not authenticated for this project")
        return {"id": _identity(actor.get("id"), "actor id"), "role": actor.get("role"),
                "project": actor.get("project")}

    def pin_replay(self, project: str, replay_id: str, cases: list[Mapping[str, Any]]) -> dict[str, Any]:
        project = _identity(project, "project")
        replay_id = _identity(replay_id, "replay_id")
        if not isinstance(cases, list) or not cases or len(cases) > 10000:
            raise ValueError("cases must be a non-empty list with at most 10000 entries")
        normalized = []
        for case in cases:
            if not isinstance(case, Mapping):
                raise ValueError("each replay case must be a JSON object")
            normalized.append(_detached(case))
        cases_json = _json(normalized)
        cases_digest = _digest(cases_json)
        source_digest = self.source_digest
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM improvement_replays WHERE project=? AND replay_id=?", (project, replay_id)).fetchone()
            if row:
                if (row["cases_digest"] != cases_digest or row["source_id"] != self.source_id
                        or row["source_digest"] != self.source_digest):
                    raise ValueError("a pinned replay cannot be replaced")
                return self._replay_row(row)
            db.execute("INSERT INTO improvement_replays VALUES(?,?,?,?,?,?,?)",
                       (project, replay_id, self.source_id, source_digest, cases_json, cases_digest, self._now()))
            return {"project": project, "replay_id": replay_id, "source_id": self.source_id,
                    "source_digest": source_digest, "cases_digest": cases_digest, "case_count": len(normalized)}

    @staticmethod
    def _replay_row(row: sqlite3.Row) -> dict[str, Any]:
        return {"project": row["project"], "replay_id": row["replay_id"], "source_id": row["source_id"],
                "source_digest": row["source_digest"], "cases_digest": row["cases_digest"],
                "case_count": len(json.loads(row["cases_json"]))}

    def submit_candidate(self, project: str, replay_id: str, candidate_id: str, candidate_spec: Any,
                         *, author: Mapping[str, Any]) -> dict[str, Any]:
        project = _identity(project, "project")
        replay_id = _identity(replay_id, "replay_id")
        candidate_id = _identity(candidate_id, "candidate_id")
        author_principal = self._actor(author, project)
        if author_principal["role"] not in {"author", "owner"}:
            raise PermissionError("candidate author role is required")
        author_id = author_principal["id"]
        try:
            if not isinstance(candidate_spec, Mapping):
                raise ValueError("candidate must be a JSON object; executable code is forbidden")
            artifact = candidate_spec.get("patch_artifact")
            if (not isinstance(artifact, Mapping) or artifact.get("kind") != "isolated_patch"
                    or not isinstance(artifact.get("uri"), str) or not artifact["uri"].strip()
                    or not isinstance(artifact.get("sha256"), str)
                    or len(artifact["sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in artifact["sha256"])):
                raise ValueError("patch_artifact must identify an isolated patch by URI and SHA-256")
            spec_json = _json(_detached(candidate_spec))
            reason = None
            validate = getattr(self.evaluator, "validate_candidate", None)
            if callable(validate):
                try:
                    validate(_detached(candidate_spec))
                except (ValueError, PermissionError, OSError) as exc:
                    reason = str(exc) or "source candidate validation failed"
        except (TypeError, ValueError, OverflowError) as exc:
            spec_json = None
            reason = str(exc) or "candidate is not valid finite JSON"
        with self._lock, self._connect() as db:
            replay = db.execute("SELECT source_id,source_digest FROM improvement_replays WHERE project=? AND replay_id=?", (project, replay_id)).fetchone()
            if replay is None:
                raise KeyError("replay is not pinned")
            if (replay["source_id"], replay["source_digest"]) != (self.source_id, self.source_digest):
                raise PermissionError("evaluator does not match the pinned source")
            existing = db.execute("SELECT * FROM improvement_candidates WHERE project=? AND replay_id=? AND candidate_id=?",
                                  (project, replay_id, candidate_id)).fetchone()
            digest = _digest(spec_json) if spec_json is not None else None
            if existing:
                if (existing["spec_digest"] != digest or existing["reason"] != reason
                        or existing["author_id"] != author_id):
                    raise ValueError("candidate id is immutable; use a new id for a revision")
                return self._candidate_row(existing)
            status = "rejected" if reason else "submitted"
            db.execute("INSERT INTO improvement_candidates VALUES(?,?,?,?,?,?,?,?,?)",
                       (project, replay_id, candidate_id, author_id, spec_json, digest, status, reason, self._now()))
            row = db.execute("SELECT * FROM improvement_candidates WHERE project=? AND replay_id=? AND candidate_id=?",
                             (project, replay_id, candidate_id)).fetchone()
            return self._candidate_row(row)

    @staticmethod
    def _candidate_row(row: sqlite3.Row) -> dict[str, Any]:
        return {"project": row["project"], "replay_id": row["replay_id"], "candidate_id": row["candidate_id"],
                "author_id": row["author_id"],
                "status": row["status"], "reason": row["reason"], "spec_digest": row["spec_digest"]}

    def review_candidate(self, project: str, replay_id: str, candidate_id: str, *, reviewer: Mapping[str, Any],
                         approve: bool, reason: str = "") -> dict[str, Any]:
        """Record a distinct authenticated reviewer decision bound to exact pinned bytes."""
        project, replay_id, candidate_id = (_identity(project, "project"), _identity(replay_id, "replay_id"),
                                             _identity(candidate_id, "candidate_id"))
        reviewer_principal = self._actor(reviewer, project)
        reviewer_id = reviewer_principal["id"]
        if reviewer_principal["role"] not in {"reviewer", "owner"}:
            raise PermissionError("reviewer must be authenticated for this project")
        if not isinstance(approve, bool):
            raise ValueError("approve must be boolean")
        if not isinstance(reason, str) or len(reason) > 1000:
            raise ValueError("review reason must be a string of at most 1000 characters")
        with self._lock, self._connect() as db:
            replay = db.execute("SELECT * FROM improvement_replays WHERE project=? AND replay_id=?", (project, replay_id)).fetchone()
            candidate = db.execute("SELECT * FROM improvement_candidates WHERE project=? AND replay_id=? AND candidate_id=?",
                                   (project, replay_id, candidate_id)).fetchone()
            if replay is None or candidate is None:
                raise KeyError("pinned replay and candidate are required")
            if reviewer_id == candidate["author_id"]:
                raise PermissionError("candidate authors cannot review their own candidate")
            decision = "approved" if approve else "rejected"
            prior = db.execute("SELECT * FROM improvement_reviews WHERE project=? AND replay_id=? AND candidate_id=?",
                               (project, replay_id, candidate_id)).fetchone()
            candidate_digest = candidate["spec_digest"] or _digest("rejected:" + (candidate["reason"] or ""))
            binding = (replay["source_digest"], replay["cases_digest"], candidate_digest)
            if prior:
                if (prior["reviewer_id"], prior["decision"], prior["reason"],
                    prior["base_digest"], prior["cases_digest"], prior["candidate_digest"]) != (
                    reviewer_id, decision, reason, *binding):
                    raise ValueError("review is immutable; create a new candidate revision")
                return self._review_row(prior)
            db.execute("INSERT INTO improvement_reviews VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (project, replay_id, candidate_id, reviewer_id, decision, reason,
                        *binding, self._now()))
            return {"project": project, "replay_id": replay_id, "candidate_id": candidate_id,
                    "reviewer_id": reviewer_id, "decision": decision, "reason": reason,
                    "base_digest": binding[0], "cases_digest": binding[1], "candidate_digest": binding[2]}

    @staticmethod
    def _review_row(row: sqlite3.Row) -> dict[str, Any]:
        return {"project": row["project"], "replay_id": row["replay_id"], "candidate_id": row["candidate_id"],
                "reviewer_id": row["reviewer_id"], "decision": row["decision"], "reason": row["reason"],
                "base_digest": row["base_digest"], "cases_digest": row["cases_digest"],
                "candidate_digest": row["candidate_digest"]}

    def _prepare_evaluation(self, project: str, replay_id: str, candidate_id: str) -> tuple[dict[str, Any], dict[str, Any]] | dict[str, Any]:
        project = _identity(project, "project")
        replay_id = _identity(replay_id, "replay_id")
        candidate_id = _identity(candidate_id, "candidate_id")
        with self._lock, self._connect() as db:
            replay = db.execute("SELECT * FROM improvement_replays WHERE project=? AND replay_id=?", (project, replay_id)).fetchone()
            candidate = db.execute("SELECT * FROM improvement_candidates WHERE project=? AND replay_id=? AND candidate_id=?",
                                   (project, replay_id, candidate_id)).fetchone()
            if replay is None or candidate is None:
                raise KeyError("pinned replay and candidate are required")
            if (replay["source_id"], replay["source_digest"]) != (self.source_id, self.source_digest):
                raise PermissionError("evaluator does not match the pinned source")
            if _digest(replay["cases_json"]) != replay["cases_digest"]:
                raise PermissionError("pinned replay cases failed digest verification")
            if candidate["spec_json"] is not None and _digest(candidate["spec_json"]) != candidate["spec_digest"]:
                raise PermissionError("candidate failed digest verification")
            review = db.execute("SELECT * FROM improvement_reviews WHERE project=? AND replay_id=? AND candidate_id=?",
                                (project, replay_id, candidate_id)).fetchone()
            if (review is None or review["decision"] != "approved"
                    or (review["base_digest"], review["cases_digest"], review["candidate_digest"]) !=
                       (replay["source_digest"], replay["cases_digest"],
                        candidate["spec_digest"] or _digest("rejected:" + (candidate["reason"] or "")))):
                raise PermissionError("an independent review approved for this exact candidate and replay is required")
            previous = db.execute("SELECT result_json FROM improvement_results WHERE project=? AND replay_id=? AND candidate_id=?",
                                  (project, replay_id, candidate_id)).fetchone()
            if previous:
                return json.loads(previous["result_json"])
            attempt = db.execute("SELECT 1 FROM improvement_attempts WHERE project=? AND replay_id=? AND candidate_id=?",
                                 (project, replay_id, candidate_id)).fetchone()
            if attempt:
                # The caller holds the cross-process execution lock. A committed launch with
                # no outcome can only be an interrupted attempt; never repeat it blindly.
                result = {"status": "interrupted", "case_count": 0,
                          "reason": "prior evaluation launch has no durable outcome"}
                result.update({"project": project, "replay_id": replay_id,
                               "candidate_id": candidate_id, "source_id": self.source_id})
                db.execute("INSERT INTO improvement_results VALUES(?,?,?,?,?,?)",
                           (project, replay_id, candidate_id, result["status"], _json(result), self._now()))
                return result
            cap = getattr(self.evaluator, "max_attempts", None)
            if cap is not None and db.execute("SELECT COUNT(*) FROM improvement_attempts WHERE project=?", (project,)).fetchone()[0] >= cap:
                result = {"status": "budget_exhausted", "case_count": 0, "project": project, "replay_id": replay_id,
                          "candidate_id": candidate_id, "source_id": self.source_id}
                db.execute("INSERT INTO improvement_results VALUES(?,?,?,?,?,?)",
                           (project, replay_id, candidate_id, result["status"], _json(result), self._now()))
                return result
            db.execute("INSERT INTO improvement_attempts VALUES(?,?,?,?)",
                       (project, replay_id, candidate_id, self._now()))
            return dict(replay), dict(candidate)

    def evaluate_candidate(self, project: str, replay_id: str, candidate_id: str) -> dict[str, Any]:
        # Separate SQLite lock: it survives a long external call without holding the ledger
        # or runtime write lock. OS process death releases it, while the launch marker survives.
        lock = sqlite3.connect(self.db_path + ".evaluation-lock.sqlite", timeout=0, isolation_level=None)
        try:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise EvaluationBusy("protected evaluation already in progress") from exc
            prepared = self._prepare_evaluation(project, replay_id, candidate_id)
            if isinstance(prepared, dict):
                return prepared
            replay, candidate = prepared
            if candidate["status"] == "rejected":
                result = {"status": "rejected", "reason": candidate["reason"], "case_count": 0}
            else:
                cases = json.loads(replay["cases_json"])
                spec = json.loads(candidate["spec_json"])
                baseline: list[Any] = []
                proposed: list[Any] = []
                errors = []
                cancelled = False
                for index, case in enumerate(cases):
                    try:
                        baseline.append(_detached(self.evaluator.evaluate(_detached(case), None)))
                        proposed.append(_detached(self.evaluator.evaluate(_detached(case), _detached(spec))))
                    except EvaluationCancelled as exc:
                        errors.append({"case": index, "error": str(exc)[:500]})
                        cancelled = True
                        break
                    except Exception as exc:  # persist failures as evidence; never erase a failed attempt
                        errors.append({"case": index, "error": f"{type(exc).__name__}: {exc}"[:500]})
                        if getattr(self.evaluator, "abort_on_error", False):
                            break  # an unknown external effect must not launch another arm
                if errors:
                    result = {"status": "cancelled" if cancelled else "failed", "case_count": len(cases), "errors": errors,
                              "baseline": baseline, "candidate": proposed}
                else:
                    try:
                        result = self._compare(baseline, proposed)
                        result["case_count"] = len(cases)
                        if result["delta"] < 0:
                            result["status"] = "negative"
                        elif any(delta < 0 for delta in result["paired_deltas"]):
                            result["status"] = "regression"
                        else:
                            result["status"] = "improved" if result["delta"] > 0 else "no_change"
                        classify = getattr(self.evaluator, "classify_result", None)
                        if callable(classify):
                            result["status"] = classify(cases, result)
                    except Exception as exc:
                        result = {"status": "failed", "case_count": len(cases),
                                  "errors": [{"case": None, "error": f"{type(exc).__name__}: {exc}"[:500]}],
                                  "baseline": baseline, "candidate": proposed}
            result.update({"project": project, "replay_id": replay_id, "candidate_id": candidate_id,
                           "source_id": self.source_id})
            result_json = _json(result)
            with self._lock, self._connect() as db:
                db.execute("INSERT INTO improvement_results VALUES(?,?,?,?,?,?)",
                           (project, replay_id, candidate_id, result["status"], result_json, self._now()))
            return _detached(result)
        finally:
            lock.close()

    @staticmethod
    def _compare(baseline: list[Any], candidate: list[Any]) -> dict[str, Any]:
        def scores(rows: list[Any]) -> list[float]:
            values = []
            for row in rows:
                if not isinstance(row, Mapping) or isinstance(row.get("score"), bool) or not isinstance(row.get("score"), (int, float)):
                    raise ValueError("protected evaluator must return a finite numeric score")
                number = float(row["score"])
                if number != number or number in (float("inf"), float("-inf")):
                    raise ValueError("protected evaluator returned a non-finite score")
                values.append(number)
            return values
        base, proposed = scores(baseline), scores(candidate)
        deltas = [b - a for a, b in zip(base, proposed)]
        return {"baseline": baseline, "candidate": candidate, "baseline_mean": sum(base) / len(base),
                "candidate_mean": sum(proposed) / len(proposed), "delta": sum(deltas) / len(deltas),
                "paired_deltas": deltas}

    def history(self, project: str, replay_id: str) -> list[dict[str, Any]]:
        project, replay_id = _identity(project, "project"), _identity(replay_id, "replay_id")
        with self._lock, self._connect() as db:
            rows = db.execute("""SELECT c.candidate_id,c.status,c.reason,c.spec_digest,r.result_json
                FROM improvement_candidates c LEFT JOIN improvement_results r
                USING(project,replay_id,candidate_id) WHERE c.project=? AND c.replay_id=? ORDER BY c.created_at,candidate_id""",
                              (project, replay_id)).fetchall()
            return [{"candidate_id": row["candidate_id"], "status": row["status"], "reason": row["reason"],
                     "spec_digest": row["spec_digest"], "result": json.loads(row["result_json"]) if row["result_json"] else None}
                    for row in rows]

    def candidate(self, project: str, replay_id: str, candidate_id: str) -> dict[str, Any] | None:
        """Application-side immutable candidate record, including its actual artifact binding."""
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM improvement_candidates WHERE project=? AND replay_id=? AND candidate_id=?",
                             (project, replay_id, candidate_id)).fetchone()
            if row is None:
                return None
            return {**self._candidate_row(row), "spec": json.loads(row["spec_json"]) if row["spec_json"] else None}

    def recommendation(self, project: str, replay_id: str, candidate_id: str) -> dict[str, Any]:
        """Read an evidence-based recommendation; this never activates a candidate."""
        project, replay_id, candidate_id = (_identity(project, "project"), _identity(replay_id, "replay_id"),
                                             _identity(candidate_id, "candidate_id"))
        with self._lock, self._connect() as db:
            candidate = db.execute("SELECT * FROM improvement_candidates WHERE project=? AND replay_id=? AND candidate_id=?",
                                   (project, replay_id, candidate_id)).fetchone()
            if candidate is None:
                raise KeyError("candidate not found")
            review = db.execute("SELECT * FROM improvement_reviews WHERE project=? AND replay_id=? AND candidate_id=?",
                                (project, replay_id, candidate_id)).fetchone()
            row = db.execute("SELECT result_json FROM improvement_results WHERE project=? AND replay_id=? AND candidate_id=?",
                             (project, replay_id, candidate_id)).fetchone()
            result = json.loads(row["result_json"]) if row else None
            if candidate["status"] == "rejected":
                recommendation = "do_not_advance"
            elif review is None:
                recommendation = "awaiting_independent_review"
            elif review["decision"] != "approved":
                recommendation = "do_not_advance"
            elif result is None:
                recommendation = "approved_for_offline_replay"
            elif result["status"] == "improved":
                recommendation = "advance_to_owner_decision"
            else:
                recommendation = "do_not_advance"
            return {"project": project, "replay_id": replay_id, "candidate_id": candidate_id,
                    "recommendation": recommendation, "review": self._review_row(review) if review else None,
                    "result": result, "activation": "not_performed"}


class _OfflineRoutingEvaluator:
    """Fixed app-owned adapter over QUAD's real deterministic routing comparison."""

    trusted_restricted = True
    owner_kind = "application"
    source_id = "quad_brain.learning.compare_routing_policy/offline-v1"
    source_digest = hashlib.sha256(
        Path(__file__).read_bytes() + Path(__file__).with_name("learning.py").read_bytes()
    ).hexdigest()

    def evaluate(self, case: Mapping[str, Any], candidate: Mapping[str, Any] | None) -> dict[str, Any]:
        from .learning import compare_routing_policy

        every = 0 if candidate is None else candidate.get("new_agent_exploration_every")
        if isinstance(every, bool) or not isinstance(every, int) or not 0 <= every <= 20:
            raise ValueError("new_agent_exploration_every must be an integer from 0 through 20")
        report = compare_routing_policy(case["tasks"], case["agents"], case["ledger"],
                                        new_agent_exploration_every=every)
        arm = report["skill_weighted"]
        acceptance = arm.get("acceptance_rate")
        cost, wait = arm.get("mean_cost"), arm.get("mean_wait_s")
        if acceptance is None or cost is None or wait is None:
            raise ValueError("routing replay lacks complete outcome measurements")
        return {"score": float(acceptance) * 100.0 - float(cost) - float(wait),
                "acceptance_rate": acceptance, "mean_cost": cost, "mean_wait_s": wait,
                "selected_agents": [row["agent_id"] for row in arm["assignments"]],
                "changed_assignments": report["changed_assignments"],
                "policy_parameter": every,
                "decision_reason": report["decision_reason"]}


def _offline_actor_authenticator(principal: Mapping[str, Any]) -> Mapping[str, Any]:
    """Explicitly local drill identities; never used by live QUAD composition."""
    if principal.get("offline_drill") is not True or principal.get("authenticated") is not True:
        raise PermissionError("offline drill principal required")
    return {key: principal.get(key) for key in ("id", "role", "project")}


def run_offline_drill(db_path: str | Path) -> dict[str, Any]:
    """Run deterministic inert routing cases and retain baseline, neutral and worse trials."""
    from .learning import initial_state

    project, replay_id = "offline-phase2", "routing-exploration-v1"
    agents = [{"id": "A", "tools": [], "expected_cost": 0, "expected_wait_s": 0},
              {"id": "B", "tools": [], "expected_cost": 0, "expected_wait_s": 0}]
    tasks = [{"id": f"T{i}", "task_family": "general", "difficulty": "medium", "tools": [],
              "outcomes_by_agent": {
                  "A": {"accepted": True, "cost": 0, "wait_s": 0},
                  "B": {"accepted": False, "cost": 0, "wait_s": 0},
              }} for i in range(1, 6)]
    cases = [{"case_id": "fixed-five-task-routing-replay", "tasks": tasks,
              "agents": agents, "ledger": initial_state()}]
    store = ImprovementLifecycle(db_path, _OfflineRoutingEvaluator(),
                                 authenticate_actor=_offline_actor_authenticator)
    store.pin_replay(project, replay_id, cases)
    rows = []
    for candidate_id, every in (("neutral-every-0", 0), ("worse-every-1", 1)):
        candidate_spec = {
            "new_agent_exploration_every": every,
            "patch_artifact": {
                "kind": "isolated_patch",
                "uri": f"offline://phase2/new-agent-exploration-every/{every}",
                "sha256": hashlib.sha256(f"parameter-only:{every}".encode()).hexdigest(),
            },
        }
        store.submit_candidate(project, replay_id, candidate_id, candidate_spec,
            author={"id": "offline-owner", "role": "author", "project": project,
                    "authenticated": True, "offline_drill": True})
        store.review_candidate(project, replay_id, candidate_id,
            reviewer={"id": "offline-independent-reviewer", "role": "reviewer", "project": project,
                      "authenticated": True, "offline_drill": True},
            approve=True, reason="Fixed offline drill policy parameter; no patch execution")
        result = store.evaluate_candidate(project, replay_id, candidate_id)
        rows.append({"candidate_id": candidate_id, "policy_parameter": every,
                     "result": result, "recommendation": store.recommendation(project, replay_id, candidate_id)})
    return {"mode": "offline_dry_run", "project": project, "replay_id": replay_id,
            "behavior": "quad_brain.learning.compare_routing_policy",
            "case_count": len(tasks), "candidate_code_executed": False,
            "review_identity_note": "offline drill identities only; live authorization is not exercised",
            "trials": rows, "history": store.history(project, replay_id)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an offline QUAD Phase 2 improvement drill")
    parser.add_argument("--db", required=True, help="SQLite path for retained offline drill history")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run_offline_drill(args.db), ensure_ascii=False, indent=2, allow_nan=False))
    except Exception as exc:
        print(f"offline improvement drill failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
