"""Regression tests for the round-3 review findings (fresh Sonnet + fresh Opus).

Every test reproduces a reported failure on the real engine and SQLite.
"""
from __future__ import annotations

import json
import time
import unittest
from typing import Any

from quad_brain.adapters.live import LiveCarrierQueue
from tests.brain.test_adaptive_round2 import EngineHarness, advance_to_next_carrier_poll, mark_carrier_sent
from tests.brain.test_autonomous_engine import _strategy_choice

_ACK = {"scope": "verify the assigned result against its checks", "verification_plan": "re-read cited evidence", "failure_mode": "evidence may not support the claim", "risk_acknowledged": True}


def _card(claim: str, role: str) -> dict[str, Any]:
    return {"claim": claim, "mechanism": "byte traffic", "effect_direction": "positive", "falsifier": "f",
            "variables": [{"name": "kv_bytes", "unit": "MB", "causal_role": role, "value": 1}],
            "context": {"run_id": "r1"}, "conditions": ["c"], "assumptions": ["a"],
            "evidence_refs": ["e"], "uncertainty": {"level": "low", "basis": "measured"}}


class Round3Tests(EngineHarness):
    # ------------------------------------------------------------------ pause & lifecycle

    def test_lease_renewal_after_pause_is_finite(self) -> None:
        """Opus A / Sonnet B1: one pause must not renew a dead agent's lease forever."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine()
        eng.step()
        lease = self.dispatches("task")[0]["deadline_s"]
        self.submit("control.pause", {})
        self.clock.advance(300)
        self.submit("control.resume", {})
        renewals = 0
        expired = False
        for _ in range(40):
            self.clock.advance(lease / 4)
            actions = eng.step()["actions"]
            renewals += sum(a.startswith("assignment_renewed:") for a in actions)
            expired = expired or any(a.startswith("assignment_expired:") for a in actions)
            if expired:
                break
        self.assertTrue(expired)
        self.assertLessEqual(renewals, 1)

    def test_help_claim_survives_a_pause(self) -> None:
        """Opus F: help claims count running time, not wall time."""
        self.add_agent("Q07")
        self.add_agent("H1", caps=["research", "math"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: json.dumps({"status": "blocked", "summary": "stuck",
                                                        "help_request": {"question": "q?", "capabilities": ["math"]}})})
        eng.step()
        help_dispatch = self.dispatches("help")[0]
        self.clock.advance(5)
        self.submit("control.pause", {})
        self.clock.advance(help_dispatch["deadline_s"] * 3)
        self.submit("control.resume", {})
        out = eng.step()
        self.assertTrue(any(a.startswith("help_claim_renewed:") for a in out["actions"]), out)
        self.assertEqual(self.dispatches("help")[0]["status"], "open")
        hid = next(iter(self.snap()["research"]["help_requests"]))
        res = eng.ingest_agent_reply(delivery_id=help_dispatch["dispatch_id"], agent_id="H1", generation=1,
                                     raw_text=json.dumps({"outcome": "answered", "summary": "use X"}))
        self.assertTrue(res["applied"], res)
        self.assertEqual(self.snap()["research"]["help_requests"][hid]["status"], "awaiting_requester")

    def test_withdrawn_send_is_not_an_agent_timeout_and_is_resent(self) -> None:
        """Opus E: STOP-withdrawn work never reached the agent; it is re-sent after resume."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        self.submit("control.pause", {})
        eng.step()
        self.assertEqual(self.dispatches("task")[0]["status"], "not_handed_off")
        self.submit("control.resume", {})
        out = eng.step()
        self.assertTrue(any(a.startswith("task_resent:T1->Q07") for a in out["actions"]), out)
        self.assertEqual(self.snap()["learning"]["buckets"], {})

    # ------------------------------------------------------------------ bounded retries

    def test_final_review_contract_failures_are_bounded(self) -> None:
        """Opus B / Sonnet B3: a reviewer that never follows the contract is not re-asked every tick."""
        calls: list[str] = []
        self.add_agent("A")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Show X"})

        def a(d: dict[str, Any]) -> str:
            if d["dispatch_kind"] == "strategy":
                return json.dumps({"acceptance_checks": [{"check_id": "K1", "title": "x", "weight": 60, "is_final_review": False},
                                                         {"check_id": "KF", "title": "final", "weight": 40, "is_final_review": True}],
                                   "branches": [{"task_id": "T1", "title": "t", "objective": "o", "check_id": "K1"}]})
            return json.dumps({"status": "complete", "summary": "done", "evidence": ["run:1"]})

        def c1(d: dict[str, Any]) -> str:
            calls.append(d["dispatch_kind"])
            if "FINAL INDEPENDENT ACCEPTANCE" in d["wire_text"]:
                return "looks fine to me"  # contract broken every time
            if _strategy_choice(d["wire_text"]):
                return json.dumps({"decision": "accept", "semantic_ack": _ACK, "strategy_id": _strategy_choice(d["wire_text"]), "critique": "ok"})
            return json.dumps({"decision": "accept", "semantic_ack": _ACK, "critique": "ok"})

        eng = self.engine({"A": a, "C1": c1}, auto_approve_initial_strategy=True)
        for _ in range(15):
            self.clock.advance(5)
            eng.step()
        finals = [r for r in self.dispatches("review") if (r.get("context") or {}).get("final_check_id")]
        self.assertGreaterEqual(len(finals), 1)
        self.assertLessEqual(len(finals), 3)
        self.assertTrue(any(k.startswith("final_review:") for k in eng.status()["blocked"]))

    def test_synthesis_contract_failures_are_bounded(self) -> None:
        """Opus C: a rejected synthesis is not re-sent to the same agent every tick."""
        self.add_agent("A")
        self.add_agent("B")
        self.add_agent("S", caps=["synthesis"])
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        replies = {"A": _card("a claim", "effect"), "B": _card("b claim", "cause")}
        eng = self.engine({
            "A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e:a"], "card": replies["A"]}),
            "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e:b"], "card": replies["B"]}),
            "S": lambda d: json.dumps({"summary": "no hypothesis"}),
        })
        for _ in range(12):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(len(self.snap()["dispatch"]["cards"]), 2)  # the scenario really has two cards
        synth = self.dispatches("synthesis")
        attempts = [r for r in synth if not r["context"].get("repair_of")]  # a reply + its repair = one attempt
        self.assertGreaterEqual(len(attempts), 1)
        self.assertLessEqual(len(attempts), 4)
        self.assertLessEqual(len(synth), 2 * len(attempts))
        self.assertIn("synthesis", eng.status()["blocked"])

    def test_agent_supplied_ids_cannot_collide(self) -> None:
        """Sonnet B2: two reviewers both answering review_id 'rev-1' must both be recorded."""
        self.add_agent("A")
        self.add_agent("B")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        eng = self.engine({
            "A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e:a"]}),
            "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e:b"]}),
            "C1": lambda d: json.dumps({"review_id": "rev-1", "decision": "accept", "semantic_ack": _ACK, "critique": "ok"}),
        })
        for _ in range(4):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(len(self.snap()["research"]["reviews"]), 2)
        self.assertEqual(len(self.dispatches("review")), 2)

    def test_unshowable_synthesis_is_not_dispatched_repeatedly(self) -> None:
        """Sonnet B4: links whose cards cannot fit one message do not trigger a call every tick."""
        self.add_agent("A")
        self.add_agent("B")
        self.add_agent("S", caps=["synthesis"])
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        big = "kv cache bytes dominate decode " * 100  # ~3100 chars: two cards exceed one chat message
        # S has no in-process responder: it is reached over the chat-limited route.
        eng = self.engine({
            "A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e:a"], "card": _card(big, "effect")}),
            "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e:b"], "card": _card(big, "cause")}),
        })
        for _ in range(10):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(len(self.snap()["dispatch"]["cards"]), 2)
        self.assertLessEqual(len(self.dispatches("synthesis")), 1)

    def test_partial_without_progress_stops_continuing(self) -> None:
        """Sonnet B5: identical partial reports do not buy a model call per tick for the whole lease."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        calls: list[int] = []
        eng = self.engine({"Q07": lambda d: (calls.append(1), json.dumps({"status": "partial", "summary": "same", "evidence": ["e:1"]}))[1]})
        for _ in range(20):
            self.clock.advance(5)
            eng.step()
        self.assertLessEqual(len(calls), 3)
        self.assertTrue(any(k.startswith("no_progress:") for k in eng.status()["blocked"]))

    # ------------------------------------------------------------------ verdicts

    def test_challenge_reopens_the_task_with_its_critique(self) -> None:
        """Opus H: a negative review produces rework carrying the critique, not a dead end."""
        self.add_agent("A")
        self.add_agent("B")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o", "require_independent_review": True})
        seen: list[str] = []
        verdicts = iter(["challenge", "accept"])

        def worker(d: dict[str, Any]) -> str:
            seen.append(d["wire_text"])
            return json.dumps({"status": "complete", "summary": "attempt", "evidence": ["run:1"]})

        eng = self.engine({"A": worker, "B": worker,
                           "C1": lambda d: json.dumps({"decision": next(verdicts), "critique": "control group missing"})})
        for _ in range(6):
            self.clock.advance(5)
            eng.step()
        task = self.snap()["research"]["tasks"]["T1"]
        self.assertEqual(len(task.get("rework") or []), 1)
        self.assertTrue(any("control group missing" in t for t in seen))
        self.assertEqual(task["status"], "completed")

    def test_late_second_review_does_not_double_count_learning(self) -> None:
        """A late independent review remains inspectable without updating the work or learning."""
        self.add_agent("Q07")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.add_agent("C2", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: json.dumps({"status": "complete", "summary": "ok", "evidence": ["run:1"]})})
        eng.step()
        first = self.dispatches("review")[0]
        mark_carrier_sent(eng.carrier_queue, first["dispatch_id"])
        self.clock.advance(first["deadline_s"] + 1)
        eng.step()
        second = next(r for r in self.dispatches("review") if r["dispatch_id"] != first["dispatch_id"])
        eng.ingest_agent_reply(delivery_id=second["dispatch_id"], agent_id=second["agent_id"], generation=1,
                               raw_text=json.dumps({"decision": "accept", "semantic_ack": _ACK, "critique": "fine"}))
        late = eng.ingest_agent_reply(delivery_id=first["dispatch_id"], agent_id=first["agent_id"], generation=1,
                                      raw_text=json.dumps({"decision": "challenge", "critique": "late doubt"}))
        self.assertEqual(late["reason"], "late_after_timeout")
        self.assertEqual(len(self.snap()["research"]["reviews"]), 1)
        self.assertIn("late_result_preserved", late["actions"])
        outcomes = self.snap()["learning"]["outcomes"]
        self.assertEqual(len([o for o in outcomes if o["agent_id"] == "Q07"]), 1)

    def test_evidenced_completion_triggers_no_audit(self) -> None:
        """Opus D: an assignment whose result cites evidence is not a missing-proof completion."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: json.dumps({"status": "complete", "summary": "ok", "evidence": ["bench:1"]})})
        out = eng.step()
        self.assertFalse(any(a.startswith("supervisor_audit_opened:") for a in out["actions"]), out)

    # ------------------------------------------------------------------ transport & cost

    def test_carrier_reply_is_consumed_only_after_it_is_applied(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        job = queue.claim_next("org1", carrier_id="c1")
        sent = queue.report_done(job["job_id"], outcome="SENT", carrier_id=job["claimed_by"],
                                 claim_token=job["claim_token"], claim_generation=job["claim_generation"])
        advance_to_next_carrier_poll(self.clock, sent)
        job = queue.claim_next("org1", carrier_id="c1")
        queue.report_done(job["job_id"], outcome="REPLY_READY",
                          # A real Carrier reply is framed: it must end with the issued marker.
                          reply_text=json.dumps({"status": "complete", "summary": "ok", "comparison": "Replay and baseline returned the same result.",
                                                           "falsifier": "A different value on replay overturns the result.",
                                                           "evidence": ["e:1"]})
                          + f"\nQUAD-END:{job['marker']}",
                          carrier_id=job["claimed_by"], claim_token=job["claim_token"],
                          claim_generation=job["claim_generation"])
        # A harvest without application (crash) leaves the reply available.
        self.assertEqual(len(queue.harvest_replies("org1", consume=False)), 1)
        self.assertEqual(len(queue.harvest_replies("org1", consume=False)), 1)
        eng.step()
        self.assertEqual(queue.harvest_replies("org1", consume=False), [])
        self.assertEqual(len(self.snap()["research"]["results"]), 1)

    def test_tick_cost_does_not_grow_with_ledger_history(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        eng = self.engine()
        for i in range(400):
            self.submit("dispatch.open", {"dispatch_id": f"h{i}", "dispatch_kind": "help", "agent_id": "Q07",
                                          "route": "carrier_queue", "deadline_s": 60, "context": {}})
            self.submit("dispatch.close", {"dispatch_id": f"h{i}", "outcome": "replied"})
        started = time.perf_counter()
        for _ in range(10):
            self.clock.advance(2)
            eng.step()
        per_tick = (time.perf_counter() - started) / 10
        self.assertLess(per_tick, 0.5, f"idle tick took {per_tick:.3f}s with 400 closed dispatches")


if __name__ == "__main__":
    unittest.main()
