"""Regression tests for the round-2 review findings (Sonnet + Opus).

Each test reproduces a reported failure scenario on the real engine and SQLite.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quad_brain import adaptive
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.ui.composition import compose_profile


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


def mark_carrier_sent(queue: LiveCarrierQueue, delivery_id: str) -> None:
    job = queue.claim_next("org1", carrier_id="test-carrier")
    assert job is not None and job["delivery_id"] == delivery_id, job
    queue.report_done(job["job_id"], outcome="SENT", carrier_id="test-carrier",
                      claim_token=job["claim_token"], claim_generation=job["claim_generation"])


def advance_to_next_carrier_poll(clock: _Clock, sent: dict[str, Any]) -> None:
    due = datetime.fromisoformat(sent["next_attempt_at"])
    clock.advance(max(0, (due - clock()).total_seconds()))


class EngineHarness(unittest.TestCase):
    """Real engine + SQLite profile; no tests of its own."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-r2-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.clock = _Clock(datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc))
        self.owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": "org1"}
        self.composed = compose_profile(self.root / "profile.sqlite3", enable_live_actions=True,
                                        artifact_root=self.root / "artifacts", clock=self.clock)
        self.rt = self.composed.runtime
        self._n = 0

    def submit(self, kind: str, body: dict[str, Any], principal: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self._n += 1
        p = principal or self.owner
        cmd = {"v": 1, "id": f"t-{self._n}", "project": "org1", "actor": p["id"], "generation": p["generation"],
               "kind": kind, "at": self.clock().isoformat(timespec="microseconds"), "body": body}
        return self.rt.submit(cmd, principal=p)

    def add_agent(self, agent_id: str, *, role: str = "quadron", caps: list[str] | None = None) -> dict[str, Any]:
        self.submit("control.grant", {"id": agent_id, "role": role, "generation": 1})
        self.submit("sessions.register", {
            "agent_id": agent_id, "generation": 1, "transport": "chat", "persistent": False,
            "endpoint_ref": f"chat:{agent_id}", "roles": [role], "capabilities": caps or ["research"],
            "pool": "default", "challenge_id": f"ch-{agent_id}", "challenge": f"OK-{agent_id}",
        })
        self.submit("sessions.prove", {
            "agent_id": agent_id, "generation": 1, "challenge_id": f"ch-{agent_id}", "response": f"OK-{agent_id}",
            "identity": agent_id, "understood": "ready", "memory": "clean",
        })
        return {"id": agent_id, "generation": 1, "role": role, "project": "org1"}

    def engine(self, responders: dict[str, Any] | None = None, **kw: Any) -> QuadOrganizationEngine:
        if "carrier_queue" not in kw:
            kw["carrier_queue"] = LiveCarrierQueue(self.root / "profile.sqlite3", clock=self.clock)
        return QuadOrganizationEngine(self.rt, "org1", owner_principal=self.owner, ports=self.composed.ports,
                                      agent_responders=responders or {}, clock=self.clock, **kw)

    def snap(self) -> dict[str, Any]:
        return self.rt.snapshot("org1")

    def dispatches(self, kind: str | None = None) -> list[dict[str, Any]]:
        # In send order (projections are stored with sorted keys, so dict order is not send order).
        rows = [r for r in self.snap()["dispatch"]["dispatches"].values() if kind is None or r["dispatch_kind"] == kind]
        return sorted(rows, key=lambda r: (r["sent_at"], r["dispatch_id"]))


class Round2Tests(EngineHarness):
    # ------------------------------------------------------------------ integrity

    def test_review_without_decision_is_rejected_not_accepted_and_not_reasked(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Critic-A", role="independent_critic", caps=["review"])
        self.add_agent("Critic-B", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        asked: list[str] = []

        def vague(name: str):
            def respond(_d: dict[str, Any]) -> str:
                asked.append(name)
                return json.dumps({"critique": "evidence is missing, cannot verify"})
            return respond

        eng = self.engine({"Q07": lambda d: json.dumps({"status": "complete", "summary": "ok", "evidence": ["run:1"]}),
                           "Critic-A": vague("Critic-A"), "Critic-B": vague("Critic-B")})
        for _ in range(4):
            self.clock.advance(5)
            eng.step()
        snap = self.snap()
        self.assertEqual(snap["research"]["reviews"], {})          # nothing recorded as accept
        self.assertFalse(snap["learning"]["outcomes"])             # no false competence evidence
        # Each critic gets one attempt: its reply plus ONE repair turn naming the problem, then exclusion.
        self.assertEqual(sorted(asked), ["Critic-A", "Critic-A", "Critic-B", "Critic-B"])
        reviews = self.dispatches("review")
        self.assertTrue(all(r["status"] == "rejected" for r in reviews))
        repairs = [r for r in reviews if r["context"].get("repair_of")]
        self.assertEqual(len(repairs), 2)
        self.assertFalse(any(r["context"]["repair_of"] in {x["dispatch_id"] for x in repairs} for r in repairs))  # never a repair of a repair
        self.assertIn("review:", " ".join(eng.status()["blocked"]))  # the owner can see why it stalled

    def test_task_without_evidence_is_not_given_invented_evidence(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: json.dumps({"status": "complete", "summary": "trust me"})})
        out = eng.step()
        result = next(iter(self.snap()["research"]["results"].values()))
        self.assertEqual(result["evidence"], [])
        self.assertTrue(any(a.startswith("supervisor_audit_opened:") for a in out["actions"]))

    def test_plain_text_task_reply_gets_one_repair_turn_then_counts_as_failure(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: "I think it works."})
        out = eng.step()
        self.assertTrue(any(a.startswith("task_dispatched:T1->Q07") for a in out["actions"]))
        tasks = self.dispatches("task")
        self.assertEqual(len(tasks), 2)  # original + one repair
        self.assertTrue(all(r["status"] == "rejected" for r in tasks))
        bucket = next(iter(self.snap()["learning"]["buckets"].values()))
        self.assertEqual((bucket["attempts"], bucket["accepted"], bucket["errors"]), (1, 0, 1))

    # ------------------------------------------------------------------ liveness & learning

    def test_delivered_task_that_times_out_is_learned_and_retried_elsewhere(self) -> None:
        self.add_agent("A")
        self.add_agent("C")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine()
        first = [a for a in eng.step()["actions"] if a.startswith("task_dispatched:")]
        self.assertEqual(len(first), 1)
        first_agent = first[0].rsplit("->", 1)[1]
        delivery = self.dispatches("task")[0]
        mark_carrier_sent(eng.carrier_queue, delivery["dispatch_id"])
        before = adaptive.competence(self.snap(), agent_id=first_agent, family="general")
        lease = delivery["deadline_s"]
        self.clock.advance(lease + 1)
        out = eng.step()
        self.assertTrue(any(a.startswith(f"learning_updated:{first_agent}:False") for a in out["actions"]))
        second = [a for a in out["actions"] if a.startswith("task_dispatched:")]
        self.assertEqual(len(second), 1)
        self.assertNotEqual(second[0].rsplit("->", 1)[1], first_agent)
        bucket = next(b for b in self.snap()["learning"]["buckets"].values() if b["agent_id"] == first_agent)
        self.assertEqual(bucket["timeouts"], 1)
        self.assertEqual(adaptive.competence(self.snap(), agent_id=first_agent, family="general"), before)
        trial = next(t for t in adaptive.forecast_trials(self.snap()) if t["members"] == [first_agent])
        self.assertIsNone(trial["outcome"])

    def test_pause_neither_times_out_dispatches_nor_expires_leases(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Critic-A", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine()
        eng.step()
        task = self.dispatches("task")[0]
        # Claim & send via carrier so the dispatch is in-flight (not an unsent queued job withdrawn on pause).
        job = eng.carrier_queue.claim_next("org1", carrier_id="C1")
        assert job is not None
        eng.carrier_queue.report_done(job["job_id"], outcome="SENT", carrier_id="C1",
                                      claim_token=job["claim_token"], claim_generation=job["claim_generation"])
        self.clock.advance(10)
        self.submit("control.pause", {})
        self.clock.advance(task["deadline_s"] * 3)  # a long owner pause
        self.assertEqual(eng.step()["actions"], [])
        self.submit("control.resume", {})
        self.clock.advance(5)
        out = eng.step()
        self.assertTrue(any(a.startswith("assignment_renewed:") for a in out["actions"]), out)
        self.assertFalse(any(a.startswith("assignment_expired:") for a in out["actions"]))
        self.assertEqual(self.snap()["learning"]["buckets"], {})
        # The agent can still report under the renewed lease.
        res = eng.ingest_agent_reply(delivery_id=task["dispatch_id"], agent_id="Q07", generation=1,
                                     raw_text=json.dumps({"status": "complete", "summary": "done", "comparison": "Replay and baseline returned the same result.",
                                                           "falsifier": "A different value on replay overturns the result.",
                                                           "evidence": ["run:9"]}))
        self.assertTrue(res["applied"], res)
        self.assertAlmostEqual(self.dispatches("task")[0]["duration_s"], 15.0, places=1)  # running time only

    def test_help_answer_reaches_the_task_and_resolution_credits_the_helper(self) -> None:
        self.add_agent("Q07")
        self.add_agent("H1", caps=["research", "math"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        seen: list[str] = []

        def q07(d: dict[str, Any]) -> str:
            seen.append(d["wire_text"])
            if "HELP ANSWERS FOR THIS TASK" in d["wire_text"]:
                hid = d["wire_text"].split("- `", 1)[1].split("`", 1)[0]
                return json.dumps({"status": "complete", "summary": "solved with help", "evidence": ["proof:1"],
                                   "help_resolutions": [{"help_id": hid, "resolution": "resolved"}]})
            return json.dumps({"status": "blocked", "summary": "need a bound",
                               "help_request": {"question": "Which bound applies?", "capabilities": ["math"]}})

        eng = self.engine({"Q07": q07, "H1": lambda d: json.dumps({"outcome": "answered", "summary": "Use Hoeffding."})})
        for _ in range(4):
            self.clock.advance(5)
            eng.step()
        self.assertTrue(any("Use Hoeffding." in text for text in seen))
        req = next(iter(self.snap()["research"]["help_requests"].values()))
        self.assertEqual(req["status"], "resolved")
        helper_bucket = [b for b in self.snap()["learning"]["buckets"].values() if b["agent_id"] == "H1"]
        self.assertEqual(helper_bucket[0]["accepted"], 1)

    def test_lapsed_help_claim_is_expired_and_rerouted(self) -> None:
        self.add_agent("Q07")
        self.add_agent("H1", caps=["research", "math"])
        self.add_agent("H2", caps=["research", "math"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: json.dumps({"status": "blocked", "summary": "stuck",
                                                        "help_request": {"question": "q?", "capabilities": ["math"]}})})
        eng.step()
        first = self.dispatches("help")[0]
        self.clock.advance(first["deadline_s"] + 1)
        eng.step()
        self.clock.advance(1)
        out = eng.step()
        helpers = [r["agent_id"] for r in self.dispatches("help")]
        self.assertEqual(len(helpers), 2, out)
        self.assertNotEqual(helpers[0], helpers[1])

    def test_stop_withdraws_queued_carrier_sends(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        self.assertEqual([j["state"] for j in queue.list_jobs("org1")], ["queued"])
        self.submit("control.stop", {})
        out = eng.step()
        self.assertTrue(any(a.startswith("carrier_send_withdrawn:") for a in out["actions"]))
        self.assertIsNone(queue.claim_next("org1", carrier_id="c1"))

    def test_carrier_refusal_closes_dispatch_as_not_handed_off(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        # Two negative history reads are review-required, not proof that the send was absent.
        job = queue.claim_next("org1", carrier_id="c1")
        queue.report_done(job["job_id"], outcome="SEND_UNCERTAIN", carrier_id=job["claimed_by"],
                          claim_token=job["claim_token"], claim_generation=job["claim_generation"])
        self.clock.advance(31)
        r1 = queue.claim_next("org1", carrier_id="c1")
        queue.report_done(r1["job_id"], outcome="INTAKE_NOT_FOUND", carrier_id=r1["claimed_by"],
                          claim_token=r1["claim_token"], claim_generation=r1["claim_generation"])
        self.clock.advance(61)
        r2 = queue.claim_next("org1", carrier_id="c1")
        queue.report_done(r2["job_id"], outcome="INTAKE_NOT_FOUND", carrier_id=r2["claimed_by"],
                          claim_token=r2["claim_token"], claim_generation=r2["claim_generation"])
        out = eng.step()
        self.assertTrue(any(a.startswith("carrier_uncertain:") for a in out["actions"]))
        self.assertFalse(any(a.startswith("carrier_refused:") for a in out["actions"]))
        self.assertFalse(any(a.startswith("task_resent:T1->Q07") for a in out["actions"]))
        dispatch = next(r for r in self.dispatches("task") if r["dispatch_id"] == job["delivery_id"])
        self.assertEqual(dispatch["status"], "open")
        self.assertEqual(self.snap()["learning"]["buckets"], {})

        # Delayed provider history can later confirm this original send; it is never duplicated.
        self.clock.advance(61)
        late = queue.claim_next("org1", carrier_id="c1")
        self.assertEqual(late["action"], "reconcile_uncertain")
        queue.report_done(late["job_id"], outcome="INTAKE_CONFIRMED", carrier_id=late["claimed_by"],
                          claim_token=late["claim_token"], claim_generation=late["claim_generation"])
        out2 = eng.step()
        self.assertTrue(any(a.startswith("carrier_handed_off:") for a in out2["actions"]))
        self.assertFalse(any(a.startswith("task_resent:T1->Q07") for a in out2["actions"]))

    # ------------------------------------------------------------------ selection

    def test_new_agent_gets_work_against_a_mediocre_incumbent(self) -> None:
        """Posterior sampling explores: a newcomer is not locked out by an incumbent's lower bound."""
        self.add_agent("Inc")
        self.add_agent("New")
        family = "caps:research"
        for i in range(10):  # incumbent: 3/10 accepted
            self.submit("learning.record_outcome", {"agent_id": "Inc", "task_family": family, "difficulty": "standard",
                                                    "tools": ["research"], "accepted": i < 3, "duration_s": 1.0, "spend": 1.0})
        picks = {"Inc": 0, "New": 0}
        now = self.clock()
        for k in range(40):
            ranked = adaptive.rank_agents(self.snap(), "strategy", now=now, family=family, seed_key=f"s{k}")
            picks[ranked[0]["id"]] += 1
        # With the lower-bound ranking the newcomer got 0 of 40; sampling gives it a real share.
        self.assertGreaterEqual(picks["New"], 10)

    def test_scheduler_team_choice_is_honoured_with_a_lease(self) -> None:
        self.add_agent("A", caps=["math"])
        self.add_agent("B", caps=["code"])
        self.add_agent("C", caps=["math", "code"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o", "required_capabilities": ["math", "code"]})
        self.submit("research.propose_team", {"team_id": "tm", "task_id": "T1", "required_capabilities": ["math", "code"],
                                              "members": ["A", "B"],
                                              "lease_until": (self.clock() + timedelta(seconds=600)).isoformat()})
        assignments = self.snap()["research"]["assignments"]
        self.assertEqual(sorted(a["agent_id"] for a in assignments.values()), ["A", "B"])
        self.assertTrue(all(a.get("lease_until") for a in assignments.values()))


if __name__ == "__main__":
    unittest.main()
