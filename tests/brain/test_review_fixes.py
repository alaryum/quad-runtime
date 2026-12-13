"""Regression tests for the independent review findings (Sonnet + Opus, 2026-12-08).

Each test reproduces a failure the reviewers demonstrated and pins the fixed behaviour.
Real engine + SQLite profile; agents are injected responders; the Carrier path uses the
real transactional outbox on the profile database.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import QuadOrganizationEngine
from tests.brain.test_adaptive_round2 import EngineHarness, advance_to_next_carrier_poll
from tests.brain import test_autonomous_engine as _auto
from tests.brain import test_wired_incidents_owner as _wired
from tests.brain.test_autonomous_engine import _ACK, _cmd
from tests.brain.test_wired_incidents_owner import _deadlock

_STRATEGY = {
    "acceptance_checks": [{"check_id": "K1", "title": "x", "weight": 60, "is_final_review": False},
                          {"check_id": "KF", "title": "final", "weight": 40, "is_final_review": True}],
    "assumptions": ["the workload is memory bound"],
    "branches": [{"task_id": "T1", "title": "t", "objective": "o", "check_id": "K1"}],
}


def _carrier_reply(queue: LiveCarrierQueue, body: str) -> dict[str, Any]:
    """Drive the next queued job through SENT and REPLY_READY with a framed reply."""
    job = queue.claim_next("org1", carrier_id="c1")
    sent = queue.report_done(job["job_id"], outcome="SENT", carrier_id="c1", claim_token=job["claim_token"],
                             claim_generation=job["claim_generation"])
    if hasattr(queue._clock, "advance"):
        advance_to_next_carrier_poll(queue._clock, sent)
    job = queue.claim_next("org1", carrier_id="c1")
    queue.report_done(job["job_id"], outcome="REPLY_READY", carrier_id="c1", claim_token=job["claim_token"],
                      claim_generation=job["claim_generation"], reply_text=body + f"\nQUAD-END:{job['marker']}")
    return job


class ReplyFenceTests(EngineHarness):
    def test_accepting_strategy_review_is_not_invalidated_by_its_own_approval(self) -> None:
        """Approving a strategy bumps criteria_revision; the reply's later commands must still apply."""
        from tests.brain.test_autonomous_engine import _strategy_choice
        self.add_agent("A")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Show X"})

        def lead(d: dict[str, Any]) -> str:
            if d["dispatch_kind"] == "strategy":
                return json.dumps(_STRATEGY)
            return json.dumps({"status": "partial", "summary": "wip"})

        def critic(d: dict[str, Any]) -> str:
            return json.dumps({"decision": "accept", "semantic_ack": _ACK,
                               "strategy_id": _strategy_choice(d["wire_text"]), "critique": "ok"})

        eng = self.engine({"A": lead, "C1": critic}, auto_approve_initial_strategy=True)
        for _ in range(6):
            self.clock.advance(5)
            eng.step()
        reviews = self.dispatches("review")
        self.assertEqual([r["status"] for r in reviews], ["replied"], reviews)
        self.assertTrue(any(a.startswith("learning_updated:") for a in reviews[0]["actions"]), reviews[0]["actions"])
        claims = self.snap()["knowledge"].get("claims") or {}
        self.assertFalse([c for c in claims if c.startswith("late-")])


    def test_crash_replay_of_an_approving_review_is_not_judged_by_its_own_changes(self) -> None:
        from tests.brain.test_autonomous_engine import _strategy_choice
        self.add_agent("A")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Show X"})
        lead = lambda d: json.dumps(_STRATEGY if d["dispatch_kind"] == "strategy" else {"status": "partial", "summary": "wip"})  # noqa: E731
        critic = lambda d: json.dumps({"decision": "accept", "semantic_ack": _ACK,  # noqa: E731
                                       "strategy_id": _strategy_choice(d["wire_text"]), "critique": "ok"})
        eng = self.engine({"A": lead, "C1": critic}, auto_approve_initial_strategy=True)
        real_close, crashed = eng._close, []

        def crash_once(did: str, status: str, **kw: Any) -> Any:
            if not crashed and status == "replied" and any(a.startswith("review_recorded") for a in (kw.get("actions") or [])):
                crashed.append(did)
                raise RuntimeError("simulated crash after the review's commits, before close")
            return real_close(did, status, **kw)

        eng._close = crash_once
        for _ in range(4):
            self.clock.advance(5)
            try:
                eng.step()
            except RuntimeError:
                pass
        self.assertTrue(crashed)
        (review,) = self.dispatches("review")
        self.assertEqual(review["status"], "open")
        replay = eng.ingest_agent_reply(delivery_id=review["dispatch_id"], agent_id="C1", generation=1,
                                        raw_text=json.dumps({"decision": "accept", "semantic_ack": _ACK, "critique": "ok"}))
        self.assertTrue(replay["applied"], replay)
        self.assertEqual(self.dispatches("review")[0]["status"], "replied")
        self.assertFalse([c for c in (self.snap()["knowledge"].get("claims") or {}) if c.startswith("late-")])

    def test_foreign_change_after_the_replys_first_commit_still_blocks_the_result(self) -> None:
        """The first commit of a task reply is bookkeeping (signal completion); an owner write
        landing after it must still stop the result, while the reply's own changes never do."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine(carrier_queue=LiveCarrierQueue(self.rt.db_path, clock=self.clock))
        eng.step()
        (task,) = self.dispatches("task")
        real_submit, raced = eng._submit, []

        def racing_submit(principal: Any, command_id: str, kind: str, body: Any, **kw: Any) -> Any:
            out = real_submit(principal, command_id, kind, body, **kw)
            if not raced and getattr(eng._fence_local, "baseline", None) is not None:
                raced.append(kind)  # a concurrent owner write right after the reply's first commit
                self.submit("control.set_objective", {"objective": "a different objective"})
            return out

        eng._submit = racing_submit  # type: ignore[method-assign]
        out = eng.ingest_agent_reply(
            delivery_id=task["dispatch_id"], agent_id="Q07", generation=1, strict_wire=True, marker=task["marker"],
            raw_text=json.dumps({"status": "complete", "summary": "done", "evidence": ["bench:1"],
                                 "comparison": "Both runs agreed.", "falsifier": "A divergent repeat."})
            + "\nQUAD-END:" + task["marker"])
        self.assertTrue(raced)
        self.assertEqual(out["reason"], "stale_context_preserved", out)
        self.assertIn("another writer", out["error"])
        self.assertEqual(self.snap()["research"]["results"], {})


class CarrierReplyTests(EngineHarness):
    def test_rejected_reply_is_consumed_once_not_reingested_every_tick(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        job = _carrier_reply(queue, json.dumps({"summary": "no status field"}))
        ingested = 0
        for _ in range(4):
            self.clock.advance(5)
            ingested += sum(a.startswith("carrier_reply_ingested:") for a in eng.step()["actions"])
        self.assertEqual(ingested, 1)
        self.assertEqual([j["state"] for j in queue.list_jobs("org1") if j["job_id"] == job["job_id"]], ["consumed"])

    def test_reply_that_keeps_failing_is_archived_consumed_and_its_dispatch_closed(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        job = _carrier_reply(queue, json.dumps({"status": "complete", "summary": "ok", "evidence": []}))

        def broken(**kw: Any) -> Any:
            raise RuntimeError("persistent ingest bug")

        eng.ingest_agent_reply = broken  # type: ignore[method-assign]
        actions: list[str] = []
        for _ in range(4):
            self.clock.advance(5)
            actions += eng.step()["actions"]
        self.assertIn(f"carrier_reply_quarantined:{job['delivery_id']}", actions)
        self.assertEqual([j["state"] for j in queue.list_jobs("org1") if j["job_id"] == job["job_id"]], ["consumed"])
        record = self.snap()["dispatch"]["dispatches"][job["delivery_id"]]
        self.assertEqual(record["status"], "rejected")
        self.assertIn("ingest_failed", record.get("error") or "")

    def test_crash_before_close_does_not_duplicate_the_followup_turn(self) -> None:
        self.add_agent("D1")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.add_agent("C2", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        _deadlock(self)
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        self.clock.advance(5)
        eng.step()
        diag = self.dispatches("incident_recovery")[0]
        _carrier_reply(queue, json.dumps({
            "diagnosis": "T1 waits on retired T0", "recovery_proposal": "retire T1", "verification_plan": "detector stops",
            "actions": [{"op": "retire_task", "task_id": "T1", "reason": "prerequisite T0 was retired"}]}))
        real_close, crashed = eng._close, []

        def crash_once(did: str, outcome: str, **kw: Any) -> Any:
            if not crashed and did == diag["dispatch_id"] and outcome == "replied":
                crashed.append(did)
                raise RuntimeError("simulated process crash before close")
            return real_close(did, outcome, **kw)

        eng._close = crash_once
        self.clock.advance(5)
        eng.step()
        self.assertTrue(crashed)
        restarted = self.engine(carrier_queue=LiveCarrierQueue(self.rt.db_path, clock=self.clock))
        self.clock.advance(5)
        restarted.step()
        self.assertEqual(len(self.dispatches("incident_recovery_review")), 1)
        self.assertEqual(len([j for j in queue.list_jobs("org1") if "incident_recovery_review" in j["delivery_id"]]), 1)


class IncidentLifecycleTests(EngineHarness):
    def test_recurring_condition_opens_a_new_occurrence(self) -> None:
        self.add_agent("D1")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        _deadlock(self)
        eng = self.engine({"D1": lambda d: "", "C1": lambda d: ""})
        self.clock.advance(5)
        eng.step()
        (base_id,) = self.snap()["control"]["incidents"]
        self.submit("control.incident_transition", {"incident_id": base_id, "status": "resolved", "action": "cleared"})
        actions: list[str] = []
        for _ in range(2):
            self.clock.advance(5)
            actions += eng.step()["actions"]
        incidents = self.snap()["control"]["incidents"]
        self.assertEqual(incidents[base_id]["status"], "resolved")
        self.assertIn(f"{base_id}-n2", incidents)
        self.assertIn(f"incident_opened:{base_id}-n2", actions)

    def test_flapping_detector_spends_a_bounded_number_of_diagnoses(self) -> None:
        from unittest import mock
        from quad_brain import harmony
        self.add_agent("D1")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        _deadlock(self)
        useless = lambda d: json.dumps({"x": 1})  # noqa: E731 - never a usable diagnosis
        eng = self.engine({"D1": useless, "C1": useless})
        real, calls = harmony.detect_harmony_anomalies, {"n": 0}

        def flapping(snap: Any, **kw: Any) -> Any:
            calls["n"] += 1
            return real(snap, **kw) if (calls["n"] // 3) % 2 == 0 else []

        with mock.patch.object(harmony, "detect_harmony_anomalies", flapping):
            for _ in range(40):
                self.clock.advance(5)
                eng.step()
        incidents = self.snap()["control"]["incidents"]
        self.assertLessEqual(len(incidents), eng.max_incident_occurrences)
        self.assertLessEqual(len(self.dispatches("incident_recovery")), 3 * eng.max_incident_occurrences)
        self.assertTrue(any(i["status"] == "escalated" for i in incidents.values()), incidents)

    def test_open_task_recovery_is_tracked_and_later_rounds_do_not_collide(self) -> None:
        for agent in ("D1", "D2", "D3"):
            self.add_agent(agent)
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        _deadlock(self)
        rounds = {"n": 0}

        def diagnose(d: dict[str, Any]) -> str:
            if d["dispatch_kind"] != "incident_recovery":
                return json.dumps({"status": "complete", "summary": "probe done; nothing changed", "evidence": []})
            rounds["n"] += 1
            return json.dumps({"diagnosis": "T1 waits on retired T0", "recovery_proposal": "probe",
                               "verification_plan": "detector stops",
                               "actions": [{"op": "open_task", "title": f"probe {rounds['n']}",
                                            "objective": f"investigate dependency variant {rounds['n']}",
                                            "reason": "need more information"}]})

        eng = self.engine({"D1": diagnose, "D2": diagnose, "D3": diagnose,
                           "C1": lambda d: json.dumps({"decision": "accept", "critique": "ok"})})
        actions: list[str] = []
        for _ in range(4):
            self.clock.advance(5)
            actions += eng.step()["actions"]
        (incident,) = self.snap()["control"]["incidents"].values()
        recovering = [h for h in incident["history"] if h["status"] == "recovering"]
        self.assertTrue(recovering)
        opened = json.loads(recovering[0]["action"])["recovery_task_ids"]
        self.assertEqual(len(opened), 1)
        self.assertIn(opened[0], self.snap()["research"]["tasks"])
        # While the probe task is live the incident waits on it instead of rediagnosing.
        self.assertNotIn("recovery task(s)  ended", " ".join(h["action"] for h in incident["history"]))
        self.assertFalse([a for a in actions if a.startswith("incident_action_failed:")], actions)

    def test_accepted_recovery_is_deferred_while_paused(self) -> None:
        self.add_agent("D1")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        _deadlock(self)
        holder: dict[str, QuadOrganizationEngine] = {}

        def critic(d: dict[str, Any]) -> str:
            self.submit("control.pause", {})  # the owner pauses while the review is in flight
            return json.dumps({"decision": "accept", "critique": "ok"})

        diagnoser = lambda d: json.dumps({  # noqa: E731
            "diagnosis": "T1 waits on retired T0", "recovery_proposal": "retire T1", "verification_plan": "detector stops",
            "actions": [{"op": "retire_task", "task_id": "T1", "reason": "prerequisite T0 was retired"}]})
        holder["eng"] = self.engine({"D1": diagnoser, "C1": critic})
        for _ in range(3):
            self.clock.advance(5)
            holder["eng"].step()
        self.assertEqual(self.snap()["research"]["tasks"]["T1"]["status"], "open")  # nothing executed while paused
        (incident,) = self.snap()["control"]["incidents"].values()
        self.assertIn('"decision": "deferred"', " ".join(h["action"] for h in incident["history"]))


class DriveJobTests(_auto.AutonomousEngineTests):
    def _profile(self) -> tuple[Any, Any]:
        composed = self._setup_profile(with_drive=True)
        rt = composed.runtime
        self._add_agent(rt, "Q07", role="quadron", caps=["research"])
        self._add_agent(rt, "Luna-1", role="local_luna", caps=["workspace", "local_exec"], transport="local", ws_proof=True)
        rt.submit(_cmd("start", "org1", self.owner, "control.resume", {}, self.clock()), principal=self.owner)
        rt.submit(_cmd("open-x", "org1", self.owner, "research.open",
                       {"task_id": "T-x", "title": "x", "objective": "measure x"}, self.clock()), principal=self.owner)
        return composed, rt

    @staticmethod
    def _submitter(d: dict[str, Any]) -> str:
        return json.dumps({"status": "partial", "summary": "submitted", "semantic_ack": _ACK,
                           "experiment_job": {"job_id": "agent-label", "inputs": {"run.py": "print(1)"},
                                              "command": ["python", "run.py"], "expected_outputs": ["out.bin"]}})

    def test_failed_launch_runs_at_most_once_and_is_quarantined_for_the_owner(self) -> None:
        calls = {"n": 0}

        class Down:
            trusted_restricted = True

            def execute(self, command, *, cwd, timeout_s, cancel_event, expected_outputs=None):
                calls["n"] += 1
                raise RuntimeError("container runtime is down")

        composed, rt = self._profile()
        eng = QuadOrganizationEngine(rt, "org1", owner_principal=self.owner,
                                     ports={**composed.ports, "experiment_backend": Down()},
                                     agent_responders={"Q07": self._submitter}, clock=self.clock)
        for _ in range(6):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(calls["n"], 1)  # launched once: a second launch could duplicate side effects
        status = eng.status()
        self.assertEqual(len(status["quarantined_drive_jobs"]), 1)
        self.assertTrue(any(k.startswith("drive_job:") for k in status["blocked"]))

    def test_owner_can_release_a_quarantined_job_and_it_runs_again(self) -> None:
        calls = {"n": 0}

        class Flaky:
            trusted_restricted = True

            def execute(self, command, *, cwd, timeout_s, cancel_event, expected_outputs=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("container runtime is down")
                return {"exit_code": 0, "stdout": "ok", "stderr": "", "outputs": {"out.bin": b"x"}}

        composed, rt = self._profile()
        eng = QuadOrganizationEngine(rt, "org1", owner_principal=self.owner,
                                     ports={**composed.ports, "experiment_backend": Flaky()},
                                     agent_responders={"Q07": self._submitter}, clock=self.clock)
        for _ in range(3):
            self.clock.advance(5)
            eng.step()
        (job_key,) = eng.status()["quarantined_drive_jobs"]
        from quad_brain.owner import OwnerController
        owner = OwnerController(rt, self.owner, "org1", available_domains=("control", "signals", "research", "sessions", "dispatch"),
                                engine=eng, now=self.clock)
        with self.assertRaises(ValueError):
            owner.execute("release_drive_job", {"job": job_key, "reason": "x"})  # a reason is required
        owner.execute("release_drive_job", {"job": job_key, "reason": "runtime restarted; rerun is safe"})
        actions: list[str] = []
        for _ in range(2):
            self.clock.advance(5)
            actions += eng.step()["actions"]
        self.assertEqual(calls["n"], 2)
        self.assertIn(f"drive_experiment_executed:{job_key}:exit=0", actions)
        self.assertEqual(eng.status()["quarantined_drive_jobs"], {})

    def test_pause_during_a_run_cancels_the_attempt_and_it_reruns_after_resume(self) -> None:
        calls = {"n": 0}
        holder: dict[str, Any] = {}

        class PausedMidRun:
            trusted_restricted = True

            def execute(self, command, *, cwd, timeout_s, cancel_event, expected_outputs=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    holder["rt"].submit(_cmd("pause-mid", "org1", holder["owner"], "control.pause", {}, holder["clock"]()),
                                        principal=holder["owner"])
                    cancel_event.set()  # what the engine's stop path does to a running job
                    return {"exit_code": 137, "stdout": "", "stderr": "killed", "outputs": {}}
                return {"exit_code": 0, "stdout": "ok", "stderr": "", "outputs": {"out.bin": b"x"}}

        composed, rt = self._profile()
        holder.update(rt=rt, owner=self.owner, clock=self.clock)
        eng = QuadOrganizationEngine(rt, "org1", owner_principal=self.owner,
                                     ports={**composed.ports, "experiment_backend": PausedMidRun()},
                                     agent_responders={"Q07": self._submitter}, clock=self.clock)
        actions: list[str] = []
        for _ in range(3):
            self.clock.advance(5)
            actions += eng.step()["actions"]
        self.assertEqual(calls["n"], 1)
        self.assertTrue([a for a in actions if a.startswith("drive_experiment_cancelled:")], actions)
        self.assertEqual(eng.status()["quarantined_drive_jobs"], {})
        rt.submit(_cmd("resume-2", "org1", self.owner, "control.resume", {}, self.clock()), principal=self.owner)
        for _ in range(3):
            self.clock.advance(5)
            actions += eng.step()["actions"]
        self.assertEqual(calls["n"], 2)
        self.assertTrue([a for a in actions if a.startswith("drive_experiment_executed:") and a.endswith(":exit=0")], actions)

    def test_repeated_experiment_collapses_and_missing_outputs_are_reported(self) -> None:
        calls = {"n": 0}

        class NoOutputs:
            trusted_restricted = True

            def execute(self, command, *, cwd, timeout_s, cancel_event, expected_outputs=None):
                calls["n"] += 1
                return {"exit_code": 0, "stdout": "", "stderr": "", "outputs": {}}

        composed, rt = self._profile()
        eng = QuadOrganizationEngine(rt, "org1", owner_principal=self.owner,
                                     ports={**composed.ports, "experiment_backend": NoOutputs()},
                                     agent_responders={"Q07": self._submitter}, clock=self.clock)
        actions: list[str] = []
        for _ in range(5):
            self.clock.advance(5)
            actions += eng.step()["actions"]
        self.assertEqual(calls["n"], 1, actions)  # the same experiment in later turns is not rerun
        executed = [a for a in actions if a.startswith("drive_experiment_executed:")]
        self.assertEqual(len(executed), 1)
        self.assertTrue(executed[0].endswith(":missing=out.bin"), executed)
        self.assertFalse([e for e in eng.status()["recent_errors"] if "FileExistsError" in str(e)])

    def test_missing_ack_drops_only_the_experiment_not_the_result(self) -> None:
        composed, rt = self._profile()
        no_ack = lambda d: json.dumps({  # noqa: E731
            "status": "complete", "summary": "measured x", "evidence": [],
            "experiment_job": {"inputs": {"run.py": "print(1)"}, "command": ["python", "run.py"], "expected_outputs": []}})
        eng = QuadOrganizationEngine(rt, "org1", owner_principal=self.owner, ports=composed.ports,
                                     agent_responders={"Q07": no_ack}, clock=self.clock)
        self.clock.advance(5)
        actions = eng.step()["actions"]
        self.assertTrue(rt.snapshot("org1")["research"].get("results"), actions)
        self.assertIn("optional_task_action_rejected", " ".join(
            " ".join(d.get("actions") or []) for d in rt.snapshot("org1")["dispatch"]["dispatches"].values()))
        self.assertFalse([a for a in actions if a.startswith("drive_experiment_submitted:")])


class OwnerMessageLifecycleTests(_wired.OwnerMessageTests):
    def test_message_without_receipt_becomes_undelivered_and_stays_visible(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        eng = self.engine(carrier_queue=LiveCarrierQueue(self.rt.db_path, clock=self.clock))
        sent = self._owner(eng).execute("message", {"to": "Q07", "text": "Status please."})
        source_id = sent["outbound"][0]["source_delivery_id"]
        queued_reports = 0
        for _ in range(25):
            self.clock.advance(120)
            out = eng.step()
            queued_reports += sum(a.endswith(":queued") and a.startswith("owner_message:") for a in out["actions"])
        snap = self.snap()
        self.assertEqual(snap["signals"]["outbound"][source_id]["status"], "undelivered")
        rows = [r for r in self.dispatches("owner_message") if r["context"].get("source_delivery_id") == source_id]
        self.assertEqual([r["status"] for r in rows], ["not_handed_off"])
        self.assertIn("did not hand off", snap["signals"]["outbound"][source_id]["detail"])
        self.assertEqual(queued_reports, 0)  # a steady state is not reported every tick
        self.assertIn(f"owner_message:{source_id}", eng.status()["blocked"])


class RestoreFenceTests(EngineHarness):
    def test_restored_profile_never_resends_outbox_rows(self) -> None:
        from quad_brain.profile_backup import _fence_outbox_rows
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "p.sqlite3"
            conn = sqlite3.connect(str(db_path))
            try:
                with conn as db:
                    db.execute("CREATE TABLE carrier_jobs (job_id TEXT, state TEXT, outcome TEXT)")
                    db.executemany("INSERT INTO carrier_jobs VALUES (?,?,NULL)",
                                   [("a", "queued"), ("b", "in_flight_send"), ("c", "consumed")])
                    counts = _fence_outbox_rows(db)
                    states = dict(db.execute("SELECT job_id, state FROM carrier_jobs").fetchall())
            finally:
                conn.close()
        self.assertEqual(counts, {"withdrawn": 1, "uncertain": 1})
        self.assertEqual(states, {"a": "cancelled", "b": "uncertain", "c": "consumed"})


# These classes reuse their bases' fixtures; do not run the bases' own tests a second time.
def _hide_inherited_tests() -> None:
    for cls, base in ((DriveJobTests, _auto.AutonomousEngineTests), (OwnerMessageLifecycleTests, _wired.OwnerMessageTests)):
        for name in dir(base):
            if name.startswith("test_") and name not in cls.__dict__:
                setattr(cls, name, None)


_hide_inherited_tests()
