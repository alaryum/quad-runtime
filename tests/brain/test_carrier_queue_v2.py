"""WS-3 tests: Carrier queue v2 transition table, scheduling, backoff, discover, clipped accumulation, heartbeats."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quad_brain import control, dispatch, harmony, research, sessions, signals
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.runtime import Runtime


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


class CarrierQueueV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-cq2-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.db = self.root / "profile.sqlite3"
        self.clock = _Clock(datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc))
        self.owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": "p1"}
        self.rt = Runtime(
            self.db,
            {"control": control, "sessions": sessions, "signals": signals,
             "dispatch": dispatch, "research": research},
            clock=self.clock,
        )
        self.q = LiveCarrierQueue(self.db, clock=self.clock)
        self._n = 0
        self._submit("control.resume", {})

    def _submit(self, kind: str, body: dict) -> None:
        self._n += 1
        self.rt.submit(
            {"v": 1, "id": f"c-{self._n}", "project": "p1", "actor": "owner-1", "generation": 1,
             "kind": kind, "at": self.clock().isoformat(timespec="microseconds"), "body": body},
            principal=self.owner,
        )

    def _ready_send(self, agent_id: str = "Q01", endpoint: str = "th-01", eff_suffix: str = "1",
                    *, priority: int = 50, interrupt: bool = False, eta_seconds: int | None = None,
                    stage_id: str | None = None, deep_research: bool = False) -> dict:
        snap = self.rt.snapshot("p1")
        if agent_id not in (snap.get("sessions") or {}).get("agents", {}):
            self._submit("control.grant", {"id": agent_id, "role": "quadron", "generation": 1})
            self._submit("sessions.register", {
                "agent_id": agent_id, "generation": 1, "transport": "chat", "persistent": True,
                "endpoint_ref": endpoint, "roles": ["quadron"], "capabilities": ["research"],
                "challenge_id": f"ch-{agent_id}", "challenge": "ok",
            })
            self._submit("sessions.prove", {
                "agent_id": agent_id, "generation": 1, "challenge_id": f"ch-{agent_id}",
                "response": "ok", "identity": agent_id, "understood": "u", "memory": "m",
            })
        snap = self.rt.snapshot("p1")
        did = f"msg-{eff_suffix}:{agent_id}"
        eid = f"fx-{eff_suffix}"
        marker = f"M-{eff_suffix}"
        kind = "context" if stage_id else "task"
        context = {"stage_id": stage_id, "part": 1} if stage_id else {}
        if deep_research:
            context["deep_research"] = True
        manifest = harmony.build_context_manifest(snap, agent_id=agent_id, dispatch_kind=kind, context_meta=context)
        self._submit("dispatch.open", {
            "dispatch_id": did, "dispatch_kind": kind, "agent_id": agent_id, "generation": 1,
            "role": "quadron", "route": "carrier_queue", "endpoint_ref": endpoint, "marker": marker,
            "effect_id": eid, "prompt_chars": 10, "deadline_s": 600, "context_manifest": manifest, "context": context,
        })
        lease_until = (self.clock() + timedelta(seconds=600)).isoformat(timespec="microseconds")
        self._submit("runtime.effect.reserve", {"effect_id": eid, "kind": "send", "subject": did, "claimant": "owner-1", "epoch": 1, "generation": 1, "lease_until": lease_until})
        self.rt.claim_effect("p1", eid, epoch=1, principal=self.owner)
        return self.q.enqueue_send(
            project="p1", effect_id=eid, delivery_id=did, recipient=agent_id, generation=1,
            endpoint_ref=endpoint, marker=marker, message_text=f"hello {eff_suffix}",
            priority=priority, interrupt=interrupt, eta_seconds=eta_seconds,
        )

    def test_send_poll_schedule_and_backoff(self) -> None:
        self._ready_send(eta_seconds=300)  # clamp(300/10=30, 20, 60) -> 30s
        j = self.q.claim_next("p1", carrier_id="C1")
        assert j is not None and j["action"] == "send"
        rep = self.q.report_done(j["job_id"], outcome="SENT", carrier_id="C1",
                                 claim_token=j["claim_token"], claim_generation=j["claim_generation"])
        self.assertEqual(rep["state"], "awaiting_reply")
        # Not yet due at +10s
        self.clock.advance(10)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        # Due at +31s
        self.clock.advance(21)
        p1 = self.q.claim_next("p1", carrier_id="C1")
        assert p1 is not None and p1["action"] == "read_reply"
        rep2 = self.q.report_done(p1["job_id"], outcome="NO_REPLY", carrier_id="C1",
                                  claim_token=p1["claim_token"], claim_generation=p1["claim_generation"],
                                  intake_seen=True)
        self.assertEqual(rep2["polls"], 1)
        self.assertEqual(rep2["intake_seen"], 1)
        # Backoff 60s
        self.clock.advance(59)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        self.clock.advance(2)
        p2 = self.q.claim_next("p1", carrier_id="C1")
        assert p2 is not None
        # Heartbeat worker recorded
        workers = self.q.list_workers()
        self.assertEqual(len(workers), 1)
        self.assertEqual(workers[0]["carrier_id"], "C1")

    def test_overdue_first_research_reads_rotate_with_older_observations_across_restart(self) -> None:
        planned = [("Q01", 90, False, "SEND_UNCERTAIN"), ("Q02", 70, True, "SENT"), ("Q03", 70, True, "SENT")]
        for recipient, priority, deep, outcome in planned:
            self._ready_send(recipient, f"th-{recipient}", recipient, priority=priority, deep_research=deep)
            job = self.q.claim_next("p1", carrier_id="C1", send_only=True)
            self.q.report_done(job["job_id"], outcome=outcome, carrier_id="C1",
                               claim_token=job["claim_token"], claim_generation=job["claim_generation"])
            self.clock.advance(1)
        self._submit("dispatch.close", {"dispatch_id": "msg-Q01:Q01", "outcome": "timed_out"})
        self.clock.advance(51)
        self._ready_send("Q04", "th-Q04", "emergency", priority=95)
        emergency = self.q.claim_next("p1", carrier_id="C1")
        self.assertEqual((emergency["recipient"], emergency["action"]), ("Q04", "send"))

        first = self.q.claim_next("p1", carrier_id="C1")
        self.assertEqual((first["recipient"], first["action"]), ("Q02", "read_reply"))
        restarted = LiveCarrierQueue(self.db, clock=self.clock)
        next_read = restarted.claim_next("p1", carrier_id="C2")
        self.assertEqual((next_read["recipient"], next_read["action"]), ("Q01", "reconcile_uncertain"))
        second = restarted.claim_next("p1", carrier_id="C2")
        self.assertEqual((second["recipient"], second["action"]), ("Q03", "read_reply"))

    def test_timed_out_deep_research_first_read_keeps_its_ordinary_priority(self) -> None:
        self._ready_send("Q01", "th-Q01", "old", priority=70, deep_research=True)
        expired = self.q.claim_next("p1", carrier_id="C1", send_only=True)
        self.q.report_done(expired["job_id"], outcome="SENT", carrier_id="C1",
                           claim_token=expired["claim_token"], claim_generation=expired["claim_generation"])
        self._submit("dispatch.close", {"dispatch_id": expired["delivery_id"], "outcome": "timed_out"})
        self.clock.advance(34)
        self._ready_send("Q02", "th-Q02", "other", priority=90)
        current = self.q.claim_next("p1", carrier_id="C1", send_only=True)
        self.q.report_done(current["job_id"], outcome="SENT", carrier_id="C1",
                           claim_token=current["claim_token"], claim_generation=current["claim_generation"])
        self.clock.advance(20)

        next_read = self.q.claim_next("p1", carrier_id="C1")
        self.assertEqual((next_read["recipient"], next_read["action"]), ("Q02", "read_reply"))

    def test_rate_limited_first_read_retries_as_read_without_losing_rotation(self) -> None:
        for agent, priority, deep in [("Q01", 90, False), ("Q02", 70, True), ("Q03", 90, False)]:
            self._ready_send(agent, f"th-{agent}", agent, priority=priority, deep_research=deep)
            sent = self.q.claim_next("p1", carrier_id="C1", send_only=True)
            self.q.report_done(sent["job_id"], outcome="SENT", carrier_id="C1",
                               claim_token=sent["claim_token"], claim_generation=sent["claim_generation"])
            self.clock.advance(1)
        self.clock.advance(50)
        first = self.q.claim_next("p1", carrier_id="C1")
        self.assertEqual((first["recipient"], first["action"]), ("Q02", "read_reply"))
        fault = self.q.report_done(first["job_id"], outcome="RATE_LIMIT_ERROR", carrier_id="C1",
                                  claim_token=first["claim_token"], claim_generation=first["claim_generation"])
        self.assertEqual(fault["sent_at"], first["sent_at"])
        self.assertEqual(fault["polls"], 0)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))

        self.clock.advance(91)
        other = self.q.claim_next("p1", carrier_id="C1")
        self.assertEqual((other["recipient"], other["action"]), ("Q01", "read_reply"))
        self.q.report_done(other["job_id"], outcome="REPLY_READY", reply_text="Observed", carrier_id="C1",
                           claim_token=other["claim_token"], claim_generation=other["claim_generation"])
        retried = self.q.claim_next("p1", carrier_id="C1")
        self.assertEqual((retried["job_id"], retried["action"]), (first["job_id"], "read_reply"))
        observed = self.q.report_done(retried["job_id"], outcome="NO_REPLY", intake_seen=True, carrier_id="C1",
                                      claim_token=retried["claim_token"], claim_generation=retried["claim_generation"])
        self.assertTrue(observed["intake_seen"])
        self.assertEqual(observed["polls"], 1)

    def test_research_activity_tracks_observations_per_recipient(self) -> None:
        self._ready_send()
        records = self.rt.snapshot("p1")["dispatch"]["dispatches"]
        record, = records.values()
        record["context"]["deep_research"] = True

        def stage(name):
            activity = self.q.open_research_activity("p1", records)
            self.assertEqual(sum(activity.values()), 1)
            self.assertEqual(activity[name], 1)

        def report(outcome, **detail):
            claim = self.q.claim_next("p1", carrier_id="C1")
            return self.q.report_done(claim["job_id"], carrier_id="C1", claim_token=claim["claim_token"],
                                      claim_generation=claim["claim_generation"], outcome=outcome, **detail)

        stage("pending")
        report("SENT")
        stage("sent")
        self.clock.advance(22)
        first = report("NO_REPLY", intake_seen=True)
        stage("intake_observed")
        self.clock.advance(61)
        reply = report("REPLY_READY", reply_text="Measured baseline", intake_seen=True)
        stage("reply_observed")
        self.assertEqual(first["intake_at"], reply["intake_at"])
        latency = self.q.latency_metrics("p1")
        self.assertEqual(latency["sent_to_observed_intake"]["median_s"], 22)
        self.assertEqual(latency["observed_intake_to_reply"]["median_s"], 61)
        for field, value in (("status", "replied"), ("dispatch_kind", "workspace"), ("generation", 2)):
            with self.subTest(field=field):
                altered = {record["dispatch_id"]: {**record, field: value}}
                self.assertEqual(sum(self.q.open_research_activity("p1", altered).values()), 0)

    def test_provider_fault_holds_queued_and_preclaimed_sends_without_losing_intake(self) -> None:
        self._ready_send()
        sent = self.q.claim_next("p1", carrier_id="C1")
        self.q.report_done(sent["job_id"], outcome="SENT", carrier_id="C1",
                           claim_token=sent["claim_token"], claim_generation=sent["claim_generation"])
        self._ready_send("Q02", "th-02", "2")
        preclaimed = self.q.claim_next("p1", carrier_id="C2")
        pending = self._ready_send("Q03", "th-03", "3")
        self.clock.advance(21)
        read = self.q.claim_next("p1", carrier_id="C1")
        self.assertEqual(read["action"], "read_reply")
        for _ in range(2):
            self.q.report_done(sent["job_id"], outcome="PROVIDER_SYSTEM_ERROR", intake_seen=True, carrier_id="C1",
                               claim_token=read["claim_token"], claim_generation=read["claim_generation"])
            if _ == 0:
                hold, = self.q.provider_holds()
                reloaded = LiveCarrierQueue(self.db, clock=self.clock)
                self.assertEqual(reloaded.provider_holds(), [hold])
                self.assertTrue(reloaded.get_job_by_effect("p1", sent["effect_id"])["intake_seen"])
                self.assertIsNone(reloaded.claim_next("p1", carrier_id="C3"))
                self.assertEqual(reloaded.get_job_by_effect("p1", pending["effect_id"])["state"], "queued")
                with self.assertRaisesRegex(PermissionError, "provider_hold"):
                    reloaded.check_send_claim("p1", preclaimed["job_id"], carrier_id="C2",
                                               claim_token=preclaimed["claim_token"],
                                               claim_generation=preclaimed["claim_generation"])
                self.clock.advance(61)
                read = self.q.claim_next("p1", carrier_id="C1")
                self.assertEqual((read["job_id"], read["action"]), (sent["job_id"], "read_reply"))
        self.assertEqual(self.q.provider_holds(), [hold])

    def test_history_rate_limit_pauses_the_route_then_allows_one_probe(self) -> None:
        for index in range(1, 4):
            self._ready_send(f"Q{index:02d}", f"th-{index}", str(index))
        for job in self.q.claim_batch("p1", carrier_id="sender", max_items=2):
            self.q.report_done(job["job_id"], outcome="SENT", carrier_id="sender",
                               claim_token=job["claim_token"], claim_generation=job["claim_generation"])
        self.clock.advance(21)
        first, second = self.q.claim_batch("p1", carrier_id="reader", max_items=2)
        self.assertEqual(first["action"], "read_reply")
        self.assertEqual(second["action"], "read_reply")
        self.q.report_done(first["job_id"], outcome="RATE_LIMIT_ERROR", carrier_id="reader",
                           claim_token=first["claim_token"], claim_generation=first["claim_generation"])
        hold, = self.q.provider_holds()
        self.assertEqual(datetime.fromisoformat(hold["until_at"]), self.clock.now + timedelta(seconds=60))
        self.clock.advance(10)
        self.q.report_done(second["job_id"], outcome="RATE_LIMIT_ERROR", carrier_id="reader",
                           claim_token=second["claim_token"], claim_generation=second["claim_generation"])
        self.assertEqual(self.q.provider_holds(), [hold])
        self.assertEqual(self.q.claim_batch("p1", carrier_id="other", max_items=4), [])
        self.clock.advance(51)
        probe, = self.q.claim_batch("p1", carrier_id="probe", max_items=4)
        self.assertEqual(self.q.claim_batch("p1", carrier_id="other", max_items=4), [])
        self.q.report_done(probe["job_id"], outcome="REPLY_READY", reply_text="observed",
                           carrier_id="probe", claim_token=probe["claim_token"],
                           claim_generation=probe["claim_generation"])
        self.assertEqual(len(self.q.claim_batch("p1", carrier_id="other", max_items=4)), 2)

    def test_send_limit_requires_verified_probe_before_paced_resume(self) -> None:
        for index in range(1, 5):
            self._ready_send(f"Q{index:02d}", f"th-{index}", str(index))

        def report(job, outcome, **fields):
            return self.q.report_done(job["job_id"], outcome=outcome, carrier_id="C1",
                                      claim_token=job["claim_token"], claim_generation=job["claim_generation"], **fields)

        first = self.q.claim_next("p1", carrier_id="C1")
        report(first, "RATE_LIMIT_ERROR")
        hold, = self.q.provider_holds()
        self.assertEqual(datetime.fromisoformat(hold["until_at"]), self.clock.now + timedelta(seconds=120))
        self.clock.advance(120)
        probe, = self.q.claim_batch("p1", carrier_id="C1", max_items=4)
        report(probe, "SENT")
        self.assertEqual(self.q.claim_batch("p1", carrier_id="C1", max_items=4), [])
        self.clock.advance(20)
        read, = self.q.claim_batch("p1", carrier_id="C1", max_items=4)
        self.assertEqual((read["job_id"], read["action"]), (probe["job_id"], "read_reply"))
        report(read, "REPLY_READY", reply_text="verified", intake_seen=True)

        first_resumed, = self.q.claim_batch("p1", carrier_id="C1", max_items=4)
        report(first_resumed, "SENT")
        self.assertEqual(self.q.claim_batch("p1", carrier_id="C1", max_items=4), [])
        self.clock.advance(8)
        second_resumed, = self.q.claim_batch("p1", carrier_id="C1", max_items=4)
        self.assertNotEqual(first_resumed["job_id"], second_resumed["job_id"])

    def test_verified_intake_gets_one_opt_in_short_recheck(self) -> None:
        self._ready_send()
        job = self.q.claim_next("p1", carrier_id="C1")
        self.q.report_done(job["job_id"], outcome="SENT", carrier_id="C1", claim_token=job["claim_token"],
                           claim_generation=job["claim_generation"])
        self.clock.advance(20)
        first = self.q.claim_next("p1", carrier_id="C1")
        self.q.report_done(first["job_id"], outcome="NO_REPLY", carrier_id="C1", claim_token=first["claim_token"],
                           claim_generation=first["claim_generation"], intake_seen=True, fast_recheck=True)
        self.clock.advance(19)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        self.clock.advance(1)
        second = self.q.claim_next("p1", carrier_id="C1")
        self.q.report_done(second["job_id"], outcome="NO_REPLY", carrier_id="C1", claim_token=second["claim_token"],
                           claim_generation=second["claim_generation"], intake_seen=True, fast_recheck=True)
        self.clock.advance(119)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        self.clock.advance(1)
        self.assertIsNotNone(self.q.claim_next("p1", carrier_id="C1"))

    def test_thread_busy_backoff_and_six_attempt_cap(self) -> None:
        self._ready_send(eff_suffix="busy")
        for i in range(6):
            j = self.q.claim_next("p1", carrier_id="C1")
            assert j is not None
            rep = self.q.report_done(j["job_id"], outcome="THREAD_BUSY", carrier_id="C1",
                                     claim_token=j["claim_token"], claim_generation=j["claim_generation"])
            if i < 5:
                self.assertEqual(rep["state"], "queued")
                self.clock.advance(1900)
            else:
                self.assertEqual(rep["state"], "rejected_not_sent")

    def test_reconcile_requires_two_not_found_60s_apart(self) -> None:
        self._ready_send(eff_suffix="unc")
        j = self.q.claim_next("p1", carrier_id="C1")
        assert j is not None
        self.q.report_done(j["job_id"], outcome="SEND_UNCERTAIN", carrier_id="C1",
                           claim_token=j["claim_token"], claim_generation=j["claim_generation"])
        self.clock.advance(31)
        r1 = self.q.claim_next("p1", carrier_id="C1")
        assert r1 is not None and r1["action"] == "reconcile_uncertain"
        rep1 = self.q.report_done(r1["job_id"], outcome="INTAKE_NOT_FOUND", carrier_id="C1",
                                  claim_token=r1["claim_token"], claim_generation=r1["claim_generation"])
        self.assertEqual(rep1["state"], "uncertain")
        self.clock.advance(61)
        r2 = self.q.claim_next("p1", carrier_id="C1")
        assert r2 is not None
        rep2 = self.q.report_done(r2["job_id"], outcome="INTAKE_NOT_FOUND", carrier_id="C1",
                                  claim_token=r2["claim_token"], claim_generation=r2["claim_generation"])
        self.assertEqual(rep2["state"], "uncertain")
        self.assertEqual(rep2["outcome"], "INTAKE_NOT_FOUND_REVIEW_REQUIRED")
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        self.clock.advance(59)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        self.clock.advance(1)
        r3 = self.q.claim_next("p1", carrier_id="C1")
        assert r3 is not None and r3["action"] == "reconcile_uncertain"
        rep3 = self.q.report_done(r3["job_id"], outcome="INTAKE_NOT_FOUND", carrier_id="C1",
                                  claim_token=r3["claim_token"], claim_generation=r3["claim_generation"])
        self.assertEqual(rep3["outcome"], "INTAKE_NOT_FOUND_REVIEW_REQUIRED")
        self.assertEqual(rep3["not_found_count"], 3)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))

    def test_delayed_provider_history_can_confirm_after_review_required(self) -> None:
        self._ready_send(eff_suffix="delayed-history")
        send = self.q.claim_next("p1", carrier_id="C1")
        assert send is not None
        self.q.report_done(send["job_id"], outcome="SEND_UNCERTAIN", carrier_id="C1",
                           claim_token=send["claim_token"], claim_generation=send["claim_generation"])
        self.clock.advance(31)
        first = self.q.claim_next("p1", carrier_id="C1")
        assert first is not None and first["action"] == "reconcile_uncertain"
        self.q.report_done(first["job_id"], outcome="INTAKE_NOT_FOUND", carrier_id="C1",
                           claim_token=first["claim_token"], claim_generation=first["claim_generation"])
        self.clock.advance(61)
        second = self.q.claim_next("p1", carrier_id="C1")
        assert second is not None and second["action"] == "reconcile_uncertain"
        review = self.q.report_done(second["job_id"], outcome="INTAKE_NOT_FOUND", carrier_id="C1",
                                    claim_token=second["claim_token"], claim_generation=second["claim_generation"])
        self.assertEqual((review["state"], review["outcome"]), ("uncertain", "INTAKE_NOT_FOUND_REVIEW_REQUIRED"))

        # History becomes visible later. Positive proof remains accepted and clears the review marker.
        self.clock.advance(61)
        delayed = self.q.claim_next("p1", carrier_id="C1")
        assert delayed is not None and delayed["action"] == "reconcile_uncertain"
        confirmed = self.q.report_done(delayed["job_id"], outcome="INTAKE_CONFIRMED", carrier_id="C1",
                                       claim_token=delayed["claim_token"], claim_generation=delayed["claim_generation"])
        self.assertEqual((confirmed["state"], confirmed["intake_seen"]), ("awaiting_reply", 1))
        self.assertEqual(confirmed["not_found_count"], 0)
        settled = self.q.harvest_outcomes("p1", mark=False)
        self.assertTrue(any(item["state"] == "awaiting_reply" and item["outcome"] == "INTAKE_CONFIRMED"
                            for item in settled))

    def test_partial_clipped_accumulation_and_reset(self) -> None:
        self._ready_send(eff_suffix="clip")
        j = self.q.claim_next("p1", carrier_id="C1")
        assert j is not None
        self.q.report_done(j["job_id"], outcome="SENT", carrier_id="C1",
                           claim_token=j["claim_token"], claim_generation=j["claim_generation"])
        self.clock.advance(25)
        p1 = self.q.claim_next("p1", carrier_id="C1")
        assert p1 is not None
        r1 = self.q.report_done(p1["job_id"], outcome="PARTIAL_CLIPPED", carrier_id="C1",
                                claim_token=p1["claim_token"], claim_generation=p1["claim_generation"],
                                reply_text="part one")
        self.assertEqual(r1["state"], "awaiting_reply")
        self.clock.advance(35)
        p2 = self.q.claim_next("p1", carrier_id="C1")
        assert p2 is not None
        r2 = self.q.report_done(p2["job_id"], outcome="PARTIAL_CLIPPED", carrier_id="C1",
                                claim_token=p2["claim_token"], claim_generation=p2["claim_generation"],
                                reply_text="part two\nQUAD-END:M-clip")
        self.assertEqual(r2["state"], "awaiting_reply")
        self.clock.advance(35)
        p3 = self.q.claim_next("p1", carrier_id="C1")
        assert p3 is not None
        r3 = self.q.report_done(p3["job_id"], outcome="PARTIAL_CLIPPED", carrier_id="C1",
                                claim_token=p3["claim_token"], claim_generation=p3["claim_generation"],
                                reply_text="part two\nQUAD-END:M-clip")
        self.assertEqual(r3["state"], "reply_ready")
        self.assertEqual(r3["reply_clipped"], 1)
        self.assertIn("part one", r3["reply_text"])

    def test_confirmed_intake_is_not_reversed_on_later_missing_history(self) -> None:
        self._ready_send(eff_suffix="intake")

        def report(outcome, **fields):
            job = self.q.claim_next("p1", carrier_id="C1")
            assert job is not None
            return self.q.report_done(job["job_id"], outcome=outcome, carrier_id="C1",
                                      claim_token=job["claim_token"], claim_generation=job["claim_generation"], **fields)

        report("SENT")
        self.clock.advance(30)
        report("NO_REPLY", intake_seen=True)
        for _ in range(3):
            self.clock.advance(65)
            result = report("INTAKE_NOT_FOUND")
            self.assertEqual((result["state"], result["intake_seen"]), ("awaiting_reply", 1))

    def test_discover_evidence_validation_and_backoff(self) -> None:
        tok = "QUADREG-AABBCCDD11223344"
        self.q.enqueue_discover("p1", agent_id="Q99", generation=1, token=tok)
        d1 = self.q.claim_next("p1", carrier_id="C1")
        assert d1 is not None and d1["action"] == "discover"
        # NOT_FOUND -> queued with 120s backoff
        rep_nf = self.q.report_done(d1["job_id"], outcome="NOT_FOUND", carrier_id="C1",
                                    claim_token=d1["claim_token"], claim_generation=d1["claim_generation"])
        self.assertEqual(rep_nf["state"], "queued")
        self.clock.advance(119)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        self.clock.advance(2)
        d2 = self.q.claim_next("p1", carrier_id="C1")
        assert d2 is not None
        # Bad evidence (missing token) rejected
        bad_ev = self.root / "bad.txt"
        bad_ev.write_text("thread-xyz only", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.q.report_done(d2["job_id"], outcome="FOUND", carrier_id="C1",
                               claim_token=d2["claim_token"], claim_generation=d2["claim_generation"],
                               found_thread="thread-xyz", evidence_path=str(bad_ev))
        good_ev = self.root / "good.txt"
        good_ev.write_text(f"thread-xyz contains {tok}", encoding="utf-8")
        rep_ok = self.q.report_done(d2["job_id"], outcome="FOUND", carrier_id="C1",
                                    claim_token=d2["claim_token"], claim_generation=d2["claim_generation"],
                                    found_thread="thread-xyz", evidence_path=str(good_ev))
        self.assertEqual(rep_ok["state"], "found")
        self.assertEqual(rep_ok["found_thread"], "thread-xyz")

    def test_interrupt_bypasses_awaiting_reply_only(self) -> None:
        self._ready_send(agent_id="Q01", endpoint="th-01", eff_suffix="normal")
        j1 = self.q.claim_next("p1", carrier_id="C1")
        assert j1 is not None
        # While in_flight_send, even interrupt cannot claim same endpoint
        self._ready_send(agent_id="Q01", endpoint="th-01", eff_suffix="int", priority=95, interrupt=True)
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C2"))
        # Move j1 to awaiting_reply (not yet due for poll)
        self.q.report_done(j1["job_id"], outcome="SENT", carrier_id="C1",
                           claim_token=j1["claim_token"], claim_generation=j1["claim_generation"])
        # Now interrupt job CAN claim on awaiting_reply!
        j_int = self.q.claim_next("p1", carrier_id="C2")
        assert j_int is not None
        self.assertEqual(j_int["effect_id"], "fx-int")

    def test_claim_batch_distinct_endpoints(self) -> None:
        self._ready_send(agent_id="Q01", endpoint="th-01", eff_suffix="b1")
        self._ready_send(agent_id="Q02", endpoint="th-02", eff_suffix="b2")
        batch = self.q.claim_batch("p1", carrier_id="CLI-1", max_items=4, mode="cli")
        self.assertEqual(len(batch), 2)
        self.assertEqual({b["endpoint_ref"] for b in batch}, {"th-01", "th-02"})

    def test_zero_sized_batch_does_not_claim_work(self) -> None:
        self._ready_send(eff_suffix="zero")
        self.assertEqual(self.q.claim_batch("p1", carrier_id="C1", max_items=0), [])
        self.assertEqual(self.q.due_job_count("p1"), 1)

    def test_idle_carrier_heartbeat_is_visible(self) -> None:
        observed = self.q.heartbeat("Luna-Carrier-7", mode="cli", note="idle poll loop")
        worker = next(w for w in self.q.list_workers() if w["carrier_id"] == "Luna-Carrier-7")
        self.assertEqual(worker["last_heartbeat_at"], observed)
        self.assertEqual(worker["mode"], "cli")
        self.assertIsNone(worker["last_claim_at"])

    def test_owner_authorized_carrier_gate_uses_verified_probe_and_revocable_bearer(self) -> None:
        self.q.enqueue_readonly_poll("p1", kind="inspect", agent_id="Q1", endpoint_ref="th-1", marker="M1")
        self.q.set_carrier_authorization_required(True)
        with self.assertRaises(PermissionError):
            self.q.claim_next("p1", carrier_id="Luna-Carrier-1")
        probe = {"probe": "codex-tools", "verdict": "verified", "cli_carrier_eligible": True,
                 "args_visible": True, "result_visible": True, "verified_actions": ["discover", "send", "read_reply"]}
        with self.assertRaises(PermissionError):
            self.q.authorize_carrier("Luna-Carrier-1", authorized_by="owner-1", authorization_ref="evt-1",
                                     tools_probe={"probe": "codex-tools", "verdict": "inconclusive"})
        token = self.q.authorize_carrier("Luna-Carrier-1", authorized_by="owner-1", authorization_ref="evt-1",
                                         tools_probe=probe)
        claimed = self.q.claim_next("p1", carrier_id="Luna-Carrier-1", authorization_token=token)
        assert claimed is not None
        with self.q._connect() as db:
            stored = db.execute("SELECT token_sha256 FROM carrier_authorizations WHERE carrier_id='Luna-Carrier-1'").fetchone()[0]
        self.assertNotEqual(stored, token)
        self.assertTrue(self.q.revoke_carrier("Luna-Carrier-1"))
        self.q.enqueue_readonly_poll("p1", kind="inspect", agent_id="Q2", endpoint_ref="th-2", marker="M2")
        with self.assertRaises(PermissionError):
            self.q.claim_next("p1", carrier_id="Luna-Carrier-1", authorization_token=token)

    def test_check_send_claim_rejects_foreign_scope_expiry_and_a_stop_after_claim(self) -> None:
        self._ready_send()
        self._ready_send(agent_id="Q02", endpoint="th-02", eff_suffix="2")
        self._ready_send(agent_id="Q03", endpoint="th-03", eff_suffix="3")
        jobs = self.q.claim_batch("p1", carrier_id="C1", max_items=3, claim_ttl_seconds=5)
        self.assertEqual(len(jobs), 3)

        def check(job, *, project="p1", **overrides):
            identity = {"carrier_id": "C1", "claim_token": job["claim_token"], "claim_generation": job["claim_generation"]}
            self.q.check_send_claim(project, job["job_id"], **{**identity, **overrides})

        check(jobs[0])
        with self.assertRaises(PermissionError):
            check(jobs[0], project="p2")
        with self.assertRaises(PermissionError):
            check(jobs[0], claim_generation=jobs[0]["claim_generation"] + 1)
        with self.assertRaises(PermissionError):
            check(jobs[0], claim_token=jobs[1]["claim_token"])
        self.clock.advance(5)
        with self.assertRaisesRegex(PermissionError, "lease expired"):
            check(jobs[0])

        # An unexpired later member from a different batch must still cross the STOP fence.
        self._ready_send(agent_id="Q04", endpoint="th-04", eff_suffix="4")
        next_job = self.q.claim_next("p1", carrier_id="C1")
        assert next_job is not None and next_job["action"] == "reconcile_uncertain"
        unstarted = self.q.claim_batch("p1", carrier_id="C1", max_items=4, include_uncertain=False)
        self.assertEqual(len(unstarted), 1)
        check(unstarted[0])
        self._submit("control.stop", {})
        with self.assertRaisesRegex(PermissionError, "project_not_running"):
            check(unstarted[0])
        self._submit("control.resume", {})
        with self.assertRaises(PermissionError):
            check(unstarted[0])
        # Retaining the claim keeps the ambiguous send out of the automatic send path.
        records = self.q.list_jobs("p1")
        self.assertEqual(next(row["state"] for row in records if row["job_id"] == unstarted[0]["job_id"]), "in_flight_send")

    def test_check_send_claim_honors_revocation_at_send_time(self) -> None:
        self._ready_send()
        self.q.set_carrier_authorization_required(True)
        probe = {"probe": "codex-tools", "verdict": "verified", "cli_carrier_eligible": True,
                 "args_visible": True, "result_visible": True, "verified_actions": ["discover", "send", "read_reply"]}
        token = self.q.authorize_carrier("C1", authorized_by="owner-1", authorization_ref="evt-1",
                                         tools_probe=probe, project="p1")
        job = self.q.claim_next("p1", carrier_id="C1", authorization_token=token)
        assert job is not None
        identity = {"carrier_id": "C1", "authorization_token": token, "claim_token": job["claim_token"],
                    "claim_generation": job["claim_generation"]}
        self.q.check_send_claim("p1", job["job_id"], **identity)
        self.assertTrue(self.q.revoke_carrier("C1", project="p1"))
        with self.assertRaisesRegex(PermissionError, "not owner-authorized"):
            self.q.check_send_claim("p1", job["job_id"], **identity)

    def test_closed_stage_refuses_previously_claimed_context_send(self) -> None:
        stage_id = "stage1"
        self._submit("dispatch.open_stage", {"stage_id": stage_id, "agent_id": "Q01", "parts": ["fixture"],
                                            "final": {"dispatch_kind": "task"}})
        self._ready_send(stage_id=stage_id)
        job = self.q.claim_next("p1", carrier_id="C1")
        assert job is not None
        identity = {"carrier_id": "C1", "claim_token": job["claim_token"], "claim_generation": job["claim_generation"]}
        self.q.check_send_claim("p1", job["job_id"], **identity)
        self._submit("dispatch.close_stage", {"stage_id": stage_id, "status": "failed"})
        with self.assertRaisesRegex(PermissionError, "stage_not_open"):
            self.q.check_send_claim("p1", job["job_id"], **identity)

    def test_external_desktop_proof_keeps_a_distinct_evidence_kind(self) -> None:
        self.q.set_carrier_authorization_required(True)
        proof = {
            "evidence_kind": "independent_desktop_transport", "provider": "chatgpt_desktop",
            "carrier_id": "Desktop-Luna-1", "proof_ref": "desktop-run-2026-12-09-a",
            "proof_sha256": "a" * 64, "verified_by": "owner-review",
            "observed_at": "2026-12-09T10:00:00+00:00",
            "observed_actions": ["discover", "send", "read_reply"],
        }
        token = self.q.authorize_carrier(
            "Desktop-Luna-1", authorized_by="owner-1", authorization_ref="desktop-run-2026-12-09-a",
            desktop_transport_proof=proof,
        )
        with self.q._connect() as db:
            row = db.execute("SELECT evidence_kind,evidence_sha256 FROM carrier_authorizations WHERE carrier_id=?",
                             ("Desktop-Luna-1",)).fetchone()
        self.assertEqual(row["evidence_kind"], "independent_desktop_transport")
        self.assertEqual(len(row["evidence_sha256"]), 64)
        self.assertNotEqual(row["evidence_kind"], "codex_tools_cli_probe")

    def test_renew_claim_is_fenced_and_late_reports_stay_rejected(self) -> None:
        self._ready_send(eff_suffix="renew")
        job = self.q.claim_next("p1", carrier_id="C1", claim_ttl_seconds=5)
        assert job is not None
        renewed_until = self.q.renew_claim(
            job["job_id"], carrier_id="C1", claim_token=job["claim_token"],
            claim_generation=job["claim_generation"], claim_ttl_seconds=10,
        )
        self.clock.advance(6)
        self.assertEqual(self.q.claim_next("p1", carrier_id="C2"), None)
        self.assertGreater(datetime.fromisoformat(renewed_until), self.clock())
        self.clock.advance(5)
        with self.assertRaises(PermissionError):
            self.q.report_done(job["job_id"], outcome="SENT", carrier_id="C1",
                               claim_token=job["claim_token"], claim_generation=job["claim_generation"])
        replacement = self.q.claim_next("p1", carrier_id="C2")
        assert replacement is not None
        with self.assertRaises(PermissionError):
            self.q.renew_claim(job["job_id"], carrier_id="C1", claim_token=job["claim_token"],
                               claim_generation=job["claim_generation"])

    def test_claim_reclaims_expired_interlock_from_another_project(self) -> None:
        self.q.enqueue_readonly_poll("p1", kind="inspect", agent_id="Q1", endpoint_ref="shared-thread", marker="M1")
        self.q.enqueue_readonly_poll("p2", kind="inspect", agent_id="Q2", endpoint_ref="shared-thread", marker="M2")
        old = self.q.claim_next("p1", carrier_id="C1", claim_ttl_seconds=5)
        assert old is not None
        self.clock.advance(6)
        fresh = self.q.claim_next("p2", carrier_id="C2", claim_ttl_seconds=5)
        assert fresh is not None
        self.assertEqual(fresh["project"], "p2")
        with self.assertRaises(PermissionError):
            self.q.report_done(old["job_id"], outcome="NO_REPLY", carrier_id="C1",
                               claim_token=old["claim_token"], claim_generation=old["claim_generation"])

    def test_cancelled_registration_stops_discovery_but_not_sent_handshake_poll(self) -> None:
        with self.q._connect() as db:
            db.execute("CREATE TABLE registrations(token TEXT, project TEXT, agent_id TEXT, state TEXT, expires_at TEXT, generation INTEGER, thread_id TEXT)")
            db.execute("INSERT INTO registrations VALUES('tok-cancel','p1','Q77','cancelled',?,1,'th-77')",
                       ((self.clock() + timedelta(hours=1)).isoformat(),))
        self.q.enqueue_discover("p1", agent_id="Q77", generation=1, token="tok-cancel")
        self.assertIsNone(self.q.claim_next("p1", carrier_id="C1"))
        with self.q._connect() as db:
            row = db.execute("SELECT state,outcome FROM carrier_jobs WHERE kind='discover'").fetchone()
        self.assertEqual((row["state"], row["outcome"]), ("cancelled", "REGISTRATION_STALE"))

        with self.q._connect() as db:
            db.execute("UPDATE registrations SET state='handshake' WHERE token='tok-cancel'")
        self._ready_send(agent_id="Q77", endpoint="th-77", eff_suffix="handshake")
        with self.q._connect() as db:
            db.execute("UPDATE carrier_jobs SET kind='registration_handshake', token='tok-cancel', "
                       "state='awaiting_reply', next_attempt_at=NULL WHERE effect_id='fx-handshake'")
            db.execute("UPDATE registrations SET state='cancelled' WHERE token='tok-cancel'")
        observation = self.q.claim_next("p1", carrier_id="C2")
        assert observation is not None
        self.assertEqual(observation["action"], "read_reply")


if __name__ == "__main__":
    unittest.main()
