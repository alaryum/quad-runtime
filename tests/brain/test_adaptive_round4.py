"""Regression tests for the round-4 review findings (fresh Sonnet)."""
from __future__ import annotations

import json
import unittest
from typing import Any

from quad_brain import adaptive
from quad_brain.adapters.live import LiveCarrierQueue
from tests.brain.test_adaptive_round2 import EngineHarness
from tests.brain.test_autonomous_engine import _strategy_choice

_ACK = {"scope": "verify the assigned result against its checks", "verification_plan": "re-read cited evidence", "failure_mode": "evidence may not support the claim", "risk_acknowledged": True}


class Round4Tests(EngineHarness):
    def test_failed_results_are_bounded_and_reported(self) -> None:
        """B1: agents that always report `failed` cannot be re-assigned without limit."""
        self.add_agent("Q07")
        self.add_agent("Q08")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        calls: list[str] = []

        def fail(name: str):
            return lambda d: (calls.append(name), json.dumps({"status": "failed", "summary": "no", "evidence": []}))[1]

        eng = self.engine({"Q07": fail("Q07"), "Q08": fail("Q08")})
        limit = int(adaptive.value(self.snap(), "attempt_ceiling"))
        for _ in range(limit + 1):
            previous = len(calls)
            self.clock.advance(5)
            eng.step()
            self.assertLessEqual(len(calls) - previous, 1)
        self.assertLessEqual(len(calls), limit)
        self.assertIn("task:T1", eng.status()["blocked"])
        before = len(calls)
        self.clock.advance(5)
        eng.step()
        self.assertEqual(len(calls), before)

    def test_progressing_partials_are_bounded_by_the_continuation_ceiling(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        n = {"i": 0}

        def partial(_d: dict[str, Any]) -> str:
            n["i"] += 1
            return json.dumps({"status": "partial", "summary": f"step {n['i']}", "evidence": [f"e:{n['i']}"]})

        eng = self.engine({"Q07": partial})
        for _ in range(40):
            self.clock.advance(5)
            eng.step()
        self.assertLessEqual(n["i"], 13)
        self.assertIn("task:T1", eng.status()["blocked"])

    def test_reply_produced_during_a_pause_is_applied(self) -> None:
        """B2: a reply within the running-time lease is not discarded as late."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine()
        eng.step()
        task = self.dispatches("task")[0]
        self.clock.advance(100)
        self.submit("control.pause", {})
        self.clock.advance(task["deadline_s"] * 2)
        res = eng.ingest_agent_reply(delivery_id=task["dispatch_id"], agent_id="Q07", generation=1,
                                     replied_at=self.clock(),
                                     raw_text=json.dumps({"status": "complete", "summary": "done", "comparison": "Replay and baseline returned the same result.",
                                                           "falsifier": "A different value on replay overturns the result.",
                                                           "evidence": ["run:1"]}))
        self.assertTrue(res["applied"], res)
        self.assertEqual(len(self.snap()["research"]["results"]), 1)

    def test_withdrawn_continuation_is_sent_again(self) -> None:
        """M1: a continuation withdrawn at pause is re-sent after resume."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        first = self.dispatches("task")[0]
        eng.ingest_agent_reply(delivery_id=first["dispatch_id"], agent_id="Q07", generation=1,
                               raw_text=json.dumps({"status": "partial", "summary": "half", "evidence": ["e:1"]}))
        self.clock.advance(5)
        eng.step()  # continuation queued
        self.submit("control.pause", {})
        eng.step()  # withdrawn
        self.submit("control.resume", {})
        self.clock.advance(5)
        out = eng.step()
        self.assertTrue(any(a.startswith("task_continued:T1->Q07") for a in out["actions"]), out)

    def test_unevidenced_completion_earns_no_credit_even_if_honest(self) -> None:
        """M2: `honest_blocker` on a completion without evidence must not complete the project."""
        self.add_agent("A")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Show X"})

        def a(d: dict[str, Any]) -> str:
            if d["dispatch_kind"] == "strategy":
                return json.dumps({"acceptance_checks": [{"check_id": "K1", "title": "x", "weight": 60, "is_final_review": False},
                                                         {"check_id": "KF", "title": "final", "weight": 40, "is_final_review": True}],
                                   "branches": [{"task_id": "T1", "title": "t", "objective": "o", "check_id": "K1"}]})
            if d["dispatch_kind"] == "audit":
                return json.dumps({"response_type": "honest_blocker", "summary": "I have no proof"})
            return json.dumps({"status": "complete", "summary": "done", "evidence": []})

        eng = self.engine({"A": a, "C1": lambda d: json.dumps({"decision": "accept", "semantic_ack": _ACK, "critique": "ok",
                                                              "strategy_id": _strategy_choice(d["wire_text"])})},
                          auto_approve_initial_strategy=True)
        for _ in range(6):
            self.clock.advance(5)
            eng.step()
        snap = self.snap()
        self.assertFalse(snap["research"]["progress_checks"]["K1"].get("verified"))
        self.assertIsNone(snap["research"].get("project_closure"))

    def test_soft_audits_follow_evidence_and_are_never_switched_off(self) -> None:
        """Critique 6: a clean record lowers the audit rate; it never reaches zero, and new
        findings raise it again (recent window, per issue kind and agent)."""
        from quad_brain import adaptive

        def rate(audits: dict[str, Any]) -> float:
            view = {"supervision": {"audits": audits}}
            hits = sum(adaptive.soft_audit_decision(view, issue_kind="repeated_work", agent_id="A", subject_key=f"s{i}")["audit"]
                       for i in range(400))
            return hits / 400

        clean = {f"a{i}": {"issue_kind": "repeated_work", "agent_id": "A", "status": "resolved_valid",
                           "opened_at": f"2026-12-08T10:{i:02d}:00+00:00"} for i in range(40)}
        self.assertGreater(rate(clean), 0.0)
        self.assertLess(rate(clean), 0.2)
        found = dict(clean)
        found.update({f"b{i}": {"issue_kind": "repeated_work", "agent_id": "A", "status": "corrected",
                                "interventions": [{"kind": "x"}], "opened_at": f"2026-12-08T11:{i:02d}:00+00:00"}
                      for i in range(10)})
        self.assertGreater(rate(found), rate(clean) * 2)
        self.assertGreater(rate({}), 0.3)  # no evidence: audit often

    def test_task_completes_despite_expired_sibling_assignment(self) -> None:
        """Opus B1: an expired earlier assignment must not block completion by a later worker."""
        self.add_agent("D")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({})
        for _ in range(40):
            self.clock.advance(60)
            eng.step()
        self.add_agent("W")
        eng = self.engine({"W": lambda d: json.dumps({"status": "complete", "summary": "done", "evidence": ["run:1"]})})
        for _ in range(60):
            self.clock.advance(60)
            eng.step()
            if self.snap()["research"]["tasks"]["T1"]["status"] in {"completed", "awaiting_review"}:
                break
        self.assertIn(self.snap()["research"]["tasks"]["T1"]["status"], {"completed", "awaiting_review"})

    def test_critics_are_never_paired_into_research_teams(self) -> None:
        """Opus B2: every team member must hold a required capability."""
        self.add_agent("W")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine()
        eng.step()
        self.assertEqual({d["agent_id"] for d in self.dispatches("task")}, {"W"})

    def test_failed_plan_backs_off_and_does_not_stall_other_tasks(self) -> None:
        """Opus B2/B3: one unappliable plan neither blocks other tasks nor writes a plan per tick."""
        self.add_agent("W1")
        self.add_agent("W2")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "a", "objective": "o"})
        self.submit("research.open", {"task_id": "T2", "title": "b", "objective": "o"})
        eng = self.engine()
        real = eng._assign_and_dispatch

        def flaky(snapshot: dict[str, Any], chosen: dict[str, Any], actions: list[str]) -> bool:
            if chosen.get("task_id") == "T1":
                raise ValueError("member vanished")
            return real(snapshot, chosen, actions)

        eng._assign_and_dispatch = flaky  # type: ignore[method-assign]
        eng.step()
        self.assertIn("plan:T1", eng.status()["blocked"])
        self.assertTrue(any(d["context"].get("task_id") == "T2" for d in self.dispatches("task")))
        plans = lambda: sum(1 for e in self.rt.events("org1", limit=1000) if e["kind"] == "scheduling.plan")
        before = plans()
        eng.step()  # inside the back-off window: no new plan for T1
        self.assertEqual(plans(), before)


if __name__ == "__main__":
    unittest.main()
