"""Integrated tests: incident recovery and owner messages run in the normal engine step.

Real engine + SQLite profile; agents are injected responders, the Carrier path uses the
real transactional outbox on the profile database.
"""
from __future__ import annotations

import json
from typing import Any

from quad_brain import dispatch as dispatch_ledger
from quad_brain import protocol
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.owner import OwnerController
from tests.brain.test_adaptive_round2 import EngineHarness

_DOMAINS = ("control", "signals", "research", "sessions", "dispatch")


def _deadlock(h: EngineHarness) -> None:
    """T1 depends on T0; T0 is retired: T1 can never be scheduled."""
    h.submit("research.open", {"task_id": "T0", "title": "prereq", "objective": "prerequisite work"})
    h.submit("research.open", {"task_id": "T1", "title": "main", "objective": "main work", "dependencies": ["T0"]})
    h.submit("research.retire_task", {"task_id": "T0", "reason": "strategy changed its approach"})


def _incident(h: EngineHarness) -> dict[str, Any]:
    incidents = h.snap()["control"].get("incidents") or {}
    assert len(incidents) == 1, incidents
    return next(iter(incidents.values()))


class StructuredWireResultTests(EngineHarness):
    def test_key_value_quad_out_reaches_task_result_ledger(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Measure", "objective": "Record the exact result"})
        summary = "Observed exactly 42 operations for Çığ 🙂."

        def respond(item):
            return protocol.batch_ack_with_result(delivery_id=item["delivery_id"], result_summary=summary,
                                                   marker=item["marker"], project="org1", generation=1)

        engine = self.engine({"Q07": respond})
        engine.step()
        result, = self.snap()["research"]["results"].values()
        self.assertEqual(result["summary"], summary)
        self.assertEqual(result["status"], "complete")


class IncidentLoopTests(EngineHarness):
    def test_deadlock_is_diagnosed_reviewed_acted_on_and_verified_resolved(self) -> None:
        self.add_agent("D1")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        _deadlock(self)
        seen: dict[str, list[str]] = {"D1": [], "C1": []}

        def diagnoser(d: dict[str, Any]) -> str:
            seen["D1"].append(d["dispatch_kind"])
            return json.dumps({
                "diagnosis": "T1 waits on retired T0; its premise was abandoned with T0",
                "recovery_proposal": "retire T1 alongside its retired prerequisite",
                "verification_plan": "deadlock detector stops firing",
                "actions": [{"op": "retire_task", "task_id": "T1", "reason": "prerequisite T0 was retired"}],
            })

        def critic(d: dict[str, Any]) -> str:
            seen["C1"].append(d["dispatch_kind"])
            assert "RETIRE T1" in d["wire_text"]  # the reviewer sees exactly what it authorizes
            return json.dumps({"decision": "accept", "critique": "action matches the evidence"})

        eng = self.engine({"D1": diagnoser, "C1": critic})
        all_actions: list[str] = []
        for _ in range(3):
            self.clock.advance(5)
            all_actions += eng.step()["actions"]
        inc = _incident(self)
        self.assertEqual(inc["issue_kind"], "retired_dependency_deadlock")
        self.assertEqual(inc["status"], "resolved")
        self.assertEqual(self.snap()["research"]["tasks"]["T1"]["status"], "retired")
        self.assertEqual(seen, {"D1": ["incident_recovery"], "C1": ["incident_recovery_review"]})
        statuses = [h["status"] for h in inc["history"]]
        self.assertEqual(statuses, ["diagnosing", "verifying", "recovering", "verifying", "resolved"])
        for prefix in ("incident_opened:", "incident_diagnosis_dispatched:", "incident_resolved:"):
            self.assertTrue(any(a.startswith(prefix) for a in all_actions), prefix)
        # In-process replies are applied inside the dispatch; the durable ledger shows the chain.
        kinds = {r["dispatch_kind"]: r["status"] for r in self.dispatches()}
        self.assertEqual(kinds, {"incident_recovery": "replied", "incident_recovery_review": "replied"})

    def test_challenged_or_broken_diagnoses_are_bounded_then_escalated_to_owner(self) -> None:
        self.add_agent("D1")
        self.add_agent("D2")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        _deadlock(self)
        calls: list[str] = []

        def useless(name: str):
            def respond(_d: dict[str, Any]) -> str:
                calls.append(name)
                return json.dumps({"diagnosis": "unclear"})  # no recovery_proposal: contract failure
            return respond

        eng = self.engine({"D1": useless("D1"), "D2": useless("D2"),
                           "C1": lambda d: json.dumps({"decision": "challenge", "critique": "no"})})
        for _ in range(10):
            self.clock.advance(5)
            eng.step()
        inc = _incident(self)
        self.assertEqual(inc["status"], "escalated")
        # One attempt = a diagnosis plus at most one repair turn; the budget counts attempts.
        diagnoses = [r for r in self.dispatches("incident_recovery") if not r["context"].get("repair_of")]
        self.assertEqual(len(diagnoses), 3)  # the default bounded budget, then stop spending turns
        self.assertEqual(len({r["agent_id"] for r in diagnoses}), 3)  # a fresh perspective on each retry
        self.assertLessEqual(len(self.dispatches("incident_recovery")), 6)
        blocked = eng.status()["blocked"]
        self.assertTrue(any(k.startswith("incident:") and "owner direction" in v for k, v in blocked.items()), blocked)
        # Escalated is an explicit owner-visible terminal: further ticks spend nothing.
        for _ in range(3):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(len([r for r in self.dispatches("incident_recovery") if not r["context"].get("repair_of")]), 3)
        self.assertLessEqual(len(self.dispatches("incident_recovery")), 6)

    def test_condition_clearing_resolves_and_a_late_diagnosis_changes_nothing(self) -> None:
        self.add_agent("D1")
        self.submit("control.resume", {})
        _deadlock(self)
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)  # the diagnosis stays in flight
        eng = self.engine(carrier_queue=queue)
        self.clock.advance(5)
        eng.step()
        self.assertEqual(_incident(self)["status"], "diagnosing")
        (diag,) = self.dispatches("incident_recovery")
        # The owner fixes it directly: the detector clears and the incident resolves itself.
        self.submit("research.retire_task", {"task_id": "T1", "reason": "owner decision"})
        self.clock.advance(5)
        out = eng.step()
        # Hysteresis: one clear check is not yet proof (a flapping detector would reopen it).
        self.assertFalse(any(a.startswith("incident_resolved:") for a in out["actions"]))
        self.clock.advance(5)
        out = eng.step()
        self.assertTrue(any(a.startswith("incident_resolved:") for a in out["actions"]))
        self.assertEqual(_incident(self)["status"], "resolved")
        # A diagnosis that arrives afterwards is recorded but cannot reopen or act on anything.
        late = eng.ingest_agent_reply(
            delivery_id=diag["dispatch_id"], agent_id="D1", generation=1, strict_wire=True, marker=diag["marker"],
            raw_text=json.dumps({"diagnosis": "x", "recovery_proposal": "y", "actions": [
                {"op": "open_task", "title": "t", "objective": "should never be opened", "reason": "late reply"}]})
            + f"\nQUAD-END:{diag['marker']}")
        self.assertTrue(any(a.startswith("incident_reply_superseded:") for a in late["actions"]), late)
        self.assertEqual(_incident(self)["status"], "resolved")
        self.assertEqual(set(self.snap()["research"]["tasks"]), {"T0", "T1"})

    def test_empty_reply_is_a_recorded_rejection_not_an_open_dispatch(self) -> None:
        self.add_agent("D1")
        self.submit("control.resume", {})
        _deadlock(self)
        eng = self.engine({"D1": lambda d: "   "})
        self.clock.advance(5)
        out = eng.step()
        self.assertNotIn("errors", out)
        self.assertEqual([r["status"] for r in self.dispatches("incident_recovery")], ["rejected"])


class OwnerMessageTests(EngineHarness):
    def _owner(self, eng: QuadOrganizationEngine | None = None) -> OwnerController:
        return OwnerController(self.rt, self.owner, "org1", available_domains=_DOMAINS, engine=eng, now=self.clock)

    def test_owner_message_reaches_agent_once_and_receipt_is_recorded(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        got: list[str] = []
        eng = self.engine({"Q07": lambda d: (got.append(d["wire_text"]), "Received; starting the profiling run next.")[1]})
        sent = self._owner(eng).execute("message", {"to": "Q07", "text": "Please profile the decode loop first."})
        source_id = sent["outbound"][0]["source_delivery_id"]
        for _ in range(3):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(len(got), 1)
        self.assertIn("Please profile the decode loop first.", got[0])
        self.assertIn(f"RESOLVED: {source_id} :: <complete result in the requested format>", got[0])
        self.assertIn(f"REPLY: {source_id} :: <status and next action>", got[0])
        snap = self.snap()
        self.assertEqual(snap["signals"]["outbound"][source_id]["status"], "receipt")
        self.assertIn("profiling run", snap["signals"]["outbound"][source_id]["detail"])
        # An acknowledgement of planned work is only receipt.
        self.assertEqual(snap["signals"]["deliveries"][source_id]["state"], "received")

    def test_urgent_peer_message_delivered_with_explicit_receipt_only(self) -> None:
        import re

        self.add_agent("Q07")
        self.add_agent("Q19")
        self.submit("control.resume", {})
        seen: list[str] = []

        def receive(dispatch):
            wire = dispatch["wire_text"]
            seen.append(wire)
            source_id = re.search(r"Message (peer-[^ ]+) from Q07", wire).group(1)
            return f"REPLY: {source_id} :: Received and will investigate."

        engine = self.engine({
            "Q07": lambda dispatch: "URGENT: Q19 :: The reported hash conflicts with the original record.",
            "Q19": receive,
        })
        engine._dispatch_to_agent(self.snap(), agent_id="Q07", role="quadron",
            subject="Relay test", instruction="Send a peer message.",
            dispatch_kind="message", context_meta={})
        engine.step()
        messages = self.snap()["signals"]
        record = next(row for row in messages["deliveries"].values()
                      if row["recipient"] == "Q19" and row["message_id"].startswith("peer-"))
        self.assertEqual(len(seen), 1)
        self.assertIn("hash conflicts with the original record", seen[0])
        self.assertEqual(record["state"], "received")

    def test_pending_request_follows_recipient_after_restart_until_linked_result(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        first = self.engine({"Q07": lambda _dispatch: "Received. I will profile later."})
        sent = self._owner(first).execute("message", {"to": "Q07", "text": "Profile the decode loop."})
        source_id = sent["outbound"][0]["source_delivery_id"]
        first.step()
        self.assertEqual(self.snap()["signals"]["deliveries"][source_id]["state"], "received")

        wires: list[str] = []

        def respond(record):
            wires.append(record["wire_text"])
            return f"RESOLVED: {source_id} :: The decode loop took 42 ms on the reference input."

        restarted = self.engine({"Q07": respond})
        restarted._dispatch_to_agent(self.snap(), agent_id="Q07", role="quadron",
            subject="Next task", instruction="Report any completed outstanding result.",
            dispatch_kind="message", context_meta={})
        state = self.snap()["signals"]
        self.assertIn(f"[{source_id}]", wires[0])
        self.assertIn("Profile the decode loop", wires[0])
        delivery = state["deliveries"][source_id]
        self.assertEqual(delivery["state"], "completed")
        self.assertIn("42 ms", delivery["summary"])
        result = state["messages"][delivery["resolution_message_id"]]
        self.assertEqual(result["in_reply_to"], source_id)
        self.assertEqual(result["resolution"], "resolved")

    def test_owner_and_agent_capability_selectors_reach_real_recipient(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Q19", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        seen: list[str] = []
        engine = self.engine({
            "Q07": lambda _dispatch: "SAY: cap:review :: Please inspect the error bound.",
            "Q19": lambda record: (seen.append(record["wire_text"]), "Received.")[1],
        })
        sent = self._owner(engine).execute("message", {"to": "cap:review", "text": "Review the comparison."})
        self.assertTrue(sent["outbound"][0]["source_delivery_id"].endswith(":Q19"))
        engine._dispatch_to_agent(self.snap(), agent_id="Q07", role="quadron",
            subject="Find a reviewer", instruction="Send a peer message.", dispatch_kind="message", context_meta={})
        engine.step()
        self.assertTrue(any("Review the comparison" in wire for wire in seen))
        self.assertTrue(any("Please inspect the error bound" in wire for wire in seen))

    def test_owner_message_reply_can_open_addressed_help_without_completing_owner_request(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Q19", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        answers = []

        def requester(dispatch):
            if "The endpoint term is zero." in dispatch["wire_text"]:
                answers.append(dispatch["wire_text"])
                request_id = next(iter(self.snap()["research"]["help_requests"]))
                return f"RESOLVED: {request_id}"
            return "ASK: Q19 :: Check the endpoint term [needs review]"

        engine = self.engine({"Q07": requester, "Q19": lambda _: "The endpoint term is zero."})
        sent = self._owner(engine).execute("message", {"to": "Q07", "text": "Check the derivation."})
        delivery_id = sent["outbound"][0]["source_delivery_id"]
        for _ in range(4):
            self.clock.advance(5)
            engine.step()

        state = self.snap()
        [request] = state["research"]["help_requests"].values()
        self.assertEqual(request["target_agent"], "Q19")
        self.assertEqual(request["claimant_id"], "Q19")
        self.assertEqual(request["status"], "resolved")
        self.assertEqual(state["signals"]["deliveries"][delivery_id]["state"], "received")
        self.assertEqual(len(answers), 1)

    def test_paused_owner_message_waits_then_goes_after_resume(self) -> None:
        self.add_agent("Q07")
        got: list[str] = []
        eng = self.engine({"Q07": lambda d: (got.append(d["wire_text"]), "ok, received")[1]})
        sent = self._owner(eng).execute("message", {"to": "Q07", "text": "Hold until resumed."})
        source_id = sent["outbound"][0]["source_delivery_id"]
        eng.step()
        self.assertEqual(self.snap()["signals"]["outbound"][source_id]["status"], "waiting")
        self.assertEqual(got, [])
        self.submit("control.resume", {})
        self.clock.advance(5)
        eng.step()
        self.assertEqual(len(got), 1)

    def test_carrier_owner_message_is_never_resent_across_engine_restart(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        sent = self._owner(eng).execute("message", {"to": "Q07", "text": "Status please."})
        source_id = sent["outbound"][0]["source_delivery_id"]
        eng.step()
        self.assertEqual(self.snap()["signals"]["outbound"][source_id]["status"], "queued")
        # Crash/restart: a brand-new engine (fresh cursor, empty memory) on the same profile.
        for _ in range(3):
            eng2 = self.engine(carrier_queue=LiveCarrierQueue(self.rt.db_path, clock=self.clock))
            self.clock.advance(5)
            eng2.step()
        owner_jobs = [j for j in queue.list_jobs("org1") if j["delivery_id"].startswith("eng-owner_message-")]
        self.assertEqual(len(owner_jobs), 1)
        index = self.snap()["dispatch"]["source_index"][source_id]
        self.assertEqual(index["status"], "open")
        # The ledger itself refuses a second dispatch for the same source delivery.
        with self.assertRaises(ValueError):
            dispatch_ledger.decide(self.snap(), {"kind": "dispatch.open", "principal": self.owner, "at": self.clock().isoformat(),
                                                 "body": {"dispatch_id": "dup", "dispatch_kind": "owner_message", "agent_id": "Q07",
                                                          "route": "carrier_queue", "deadline_s": 60,
                                                          "context": {"source_delivery_id": source_id}}})
        # The Carrier delivers and the agent's framed receipt closes the loop.
        job = queue.claim_next("org1", carrier_id="c1")
        queue.report_done(job["job_id"], outcome="SENT", carrier_id="c1", claim_token=job["claim_token"],
                          claim_generation=job["claim_generation"])
        self.clock.advance(25)
        job = queue.claim_next("org1", carrier_id="c1")
        queue.report_done(job["job_id"], outcome="REPLY_READY", carrier_id="c1", claim_token=job["claim_token"],
                          claim_generation=job["claim_generation"],
                          reply_text=f"Received the status request; report follows.\nQUAD-END:{job['marker']}")
        self.clock.advance(5)
        eng2.step()
        self.assertEqual(self.snap()["signals"]["outbound"][source_id]["status"], "receipt")


class CommitFenceTests(EngineHarness):
    def test_objective_change_between_precheck_and_commit_applies_nothing(self) -> None:
        """Another writer changes the objective after the reply's freshness precheck: the fenced
        transaction refuses the result, which is preserved as a late claim instead."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"record_type": "opportunity", "opportunity_id": "O1",
                                      "title": "Study", "objective": "Verify independent results"})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o",
                                      "opportunity_id": "O1", "branch_id": "B1", "approach": "Compare against control"})
        eng = self.engine(carrier_queue=LiveCarrierQueue(self.rt.db_path, clock=self.clock))
        eng.step()
        (task,) = self.dispatches("task")
        real_apply = eng._apply_reply

        def racing_apply(*args: Any, **kwargs: Any) -> Any:
            # Simulates a concurrent owner/process write landing right after the precheck.
            self.submit("control.set_objective", {"objective": "a different objective"})
            return real_apply(*args, **kwargs)

        eng._apply_reply = racing_apply  # type: ignore[method-assign]
        out = eng.ingest_agent_reply(
            delivery_id=task["dispatch_id"], agent_id="Q07", generation=1, strict_wire=True, marker=task["marker"],
            raw_text=json.dumps({"status": "complete", "summary": "done", "evidence": ["bench:1"],
                                 "comparison": "The method matches the matched baseline.",
                                 "falsifier": "A reproducible divergence overturns the result."})
            + "\nQUAD-END:" + task["marker"])
        self.assertFalse(out["applied"], out)
        self.assertEqual(out["reason"], "stale_context_preserved")
        self.assertIn("objective_revision_changed", out["error"])
        snap = self.snap()
        self.assertEqual(snap["research"]["results"], {})
        self.assertEqual(snap["dispatch"]["dispatches"][task["dispatch_id"]]["status"], "late")
        late_claim, = (slot["revisions"]["1"] for cid, slot in snap["knowledge"]["claims"].items()
                       if cid.startswith("late-"))
        self.assertEqual(late_claim["task_id"], "T1")
        self.assertEqual(late_claim["assignment_id"], task["context"]["assignment_id"])
        self.assertEqual(late_claim["branch_id"], "B1")
        self.assertEqual(late_claim["opportunity_id"], "O1")


class HungDriveTests(EngineHarness):
    def test_hung_drive_mount_never_stalls_scheduling_replies_or_stop(self) -> None:
        import threading
        import time

        release = threading.Event()
        scans: list[float] = []

        class HungDrive:
            def scan(self, project: str) -> list[dict[str, Any]]:
                scans.append(time.monotonic())
                release.wait(30)  # a mounted folder that stopped answering
                return []

        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        got: list[str] = []
        eng = QuadOrganizationEngine(
            self.rt, "org1", owner_principal=self.owner, ports={**self.composed.ports, "drive": HungDrive()},
            agent_responders={"Q07": lambda d: (got.append(d["dispatch_kind"]),
                                                json.dumps({"status": "complete", "summary": "ok", "evidence": ["bench:1"]}))[1]},
            clock=self.clock, poll_interval_seconds=0.2)
        eng.drive_slow_after_seconds = 10
        try:
            started = time.monotonic()
            out = eng.step()
            self.assertLess(time.monotonic() - started, 5.0)  # bounded wait, not the 30 s hang
            self.assertIn("task", got)  # unrelated work was scheduled and its reply applied
            self.assertTrue(any(a.startswith("task_dispatched:T1") for a in out["actions"]))
            self.clock.advance(15)
            started = time.monotonic()
            eng.step()
            self.assertLess(time.monotonic() - started, 1.0)  # no second scan piles up behind the first
            self.assertEqual(len(scans), 1)
            self.assertIn("drive_scan", eng.status()["blocked"])
            self.submit("control.stop", {})
            self.assertEqual(eng.step()["mode"], "stopped")
        finally:
            release.set()
