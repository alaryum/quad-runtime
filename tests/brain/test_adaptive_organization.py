"""Tests that adaptive mechanisms are operational, not merely present.

Each test drives the real engine over real SQLite and checks that an observation changes
a later decision (or that durable memory survives a restart).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quad_brain import adaptive, supervision
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.ui.composition import compose_profile
from tests.brain.test_adaptive_round2 import mark_carrier_sent

_ACK = {"scope": "verify the assigned result against its checks", "verification_plan": "re-read cited evidence", "failure_mode": "evidence may not support the claim", "risk_acknowledged": True}


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


def _cmd(cid: str, principal: dict[str, Any], kind: str, body: dict[str, Any], dt: datetime) -> dict[str, Any]:
    return {"v": 1, "id": cid, "project": "org1", "actor": principal["id"], "generation": principal["generation"],
            "kind": kind, "at": dt.isoformat(timespec="microseconds"), "body": body}


class AdaptiveOrganizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-adapt-")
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
        return self.rt.submit(_cmd(f"t-{self._n}", p, kind, body, self.clock()), principal=p)

    def add_agent(self, agent_id: str, *, role: str = "quadron", caps: list[str] | None = None,
                  persistent: bool = False) -> None:
        self.submit("control.grant", {"id": agent_id, "role": role, "generation": 1})
        self.submit("sessions.register", {
            "agent_id": agent_id, "generation": 1, "transport": "chat", "persistent": persistent,
            "endpoint_ref": f"chat:{agent_id}", "roles": [role], "capabilities": caps or ["research"],
            "pool": "default", "challenge_id": f"ch-{agent_id}", "challenge": f"OK-{agent_id}",
        })
        self.submit("sessions.prove", {
            "agent_id": agent_id, "generation": 1, "challenge_id": f"ch-{agent_id}", "response": f"OK-{agent_id}",
            "identity": agent_id, "understood": "ready", "memory": "clean",
        })

    def engine(self, responders: dict[str, Any] | None = None, **kw: Any) -> QuadOrganizationEngine:
        if "carrier_queue" not in kw:
            kw["carrier_queue"] = LiveCarrierQueue(self.root / "profile.sqlite3", clock=self.clock)
        return QuadOrganizationEngine(self.rt, "org1", owner_principal=self.owner, ports=self.composed.ports,
                                      agent_responders=responders or {}, clock=self.clock, **kw)

    def snap(self) -> dict[str, Any]:
        return self.rt.snapshot("org1")

    # ------------------------------------------------------------------

    def test_idle_engine_writes_no_plan_events(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        eng = self.engine()
        for _ in range(5):
            self.clock.advance(2)
            out = eng.step()
            self.assertEqual(out["actions"], [])
        plans = (self.snap().get("scheduling") or {})
        self.assertFalse(any("plan" in str(k) for k in (plans.get("decisions") or {})))
        self.assertNotIn("errors", out)

    def test_plain_addressed_help_and_team_proposal_reach_the_research_queue(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Reviewer-A", caps=["review"])
        self.add_agent("Reviewer-B", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Bound", "objective": "Estimate the upper bound",
                                      "required_capabilities": ["research"]})
        engine = self.engine()
        engine.step()
        dispatch = next(row for row in self.snap()["dispatch"]["dispatches"].values() if row["dispatch_kind"] == "task")
        result = engine.ingest_agent_reply(
            delivery_id=dispatch["dispatch_id"], agent_id="Q07", generation=1,
            raw_text="BLOCKED: Waiting for the checked bound.\n"
                     "ASK: Reviewer-B :: Check the upper bound [needs review]\n"
                     "PROPOSE: Rerun boundary checks :: Sample endpoints [team research 2, review 1]",
        )
        self.assertTrue(result["applied"], result)
        research_state = self.snap()["research"]
        request = next(iter(research_state["help_requests"].values()))
        self.assertEqual(request["target_agent"], "Reviewer-B")
        proposal = next(task for task in research_state["tasks"].values() if task["id"] != "T1")
        self.assertEqual(proposal["team_hint"], {"research": 2, "review": 1})
        self.assertEqual(set(proposal["required_capabilities"]), {"research", "review"})
        with self.assertRaises(PermissionError):
            self.submit("research.claim_help", {"help_id": request["help_id"]},
                        principal={"id": "Reviewer-A", "generation": 1, "role": "quadron", "project": "org1"})
        engine.step()
        request = self.snap()["research"]["help_requests"][request["help_id"]]
        self.assertEqual(request["claimant_id"], "Reviewer-B")

    def test_general_help_answer_reaches_the_requester_and_is_resolved_explicitly(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Q19", caps=["review"])
        self.submit("control.resume", {})
        engine = self.engine()
        dispatch = engine._dispatch_to_agent(self.snap(), agent_id="Q07", role="quadron",
            subject="Research message", instruction="Identify useful help.", dispatch_kind="message", context_meta={})
        ask = engine.ingest_agent_reply(delivery_id=dispatch["delivery_id"], agent_id="Q07", generation=1,
                                         raw_text="ASK: Q19 :: Check this derivation [needs review]")
        self.assertTrue(ask["applied"], ask)
        request = next(iter(self.snap()["research"]["help_requests"].values()))
        self.assertEqual(request["scope"], "general")
        hid = request["help_id"]
        engine.step()
        turn = next(row for row in self.snap()["dispatch"]["dispatches"].values() if row["dispatch_kind"] == "help")
        answer = engine.ingest_agent_reply(delivery_id=turn["dispatch_id"], agent_id="Q19", generation=1,
                                            raw_text="The boundary term vanishes because the endpoint is zero.")
        self.assertTrue(answer["applied"], answer)
        state = self.snap()
        self.assertEqual(state["research"]["help_requests"][hid]["status"], "awaiting_requester")
        answer_message = next(row for row in state["signals"]["messages"].values() if row.get("subject") == f"Answer to {hid}")
        self.assertIn(f"RESOLVED: {hid}", answer_message["content"]["text"])
        engine.step()
        next_turn = next(row for row in self.snap()["dispatch"]["dispatches"].values()
                         if row["agent_id"] == "Q07" and row["dispatch_kind"] == "message" and row["status"] == "open")
        resolved = engine.ingest_agent_reply(delivery_id=next_turn["dispatch_id"], agent_id="Q07", generation=1,
                                              raw_text=f"RESOLVED: {hid}")
        self.assertTrue(resolved["applied"], resolved)
        self.assertEqual(self.snap()["research"]["help_requests"][hid]["status"], "resolved")

    def test_reply_after_restart_keeps_dispatch_kind_and_context(self) -> None:
        """A late Carrier-style reply processed by a NEW engine instance still records the result."""
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        first = self.engine()  # no responder: the dispatch stays open (queued, no transport)
        out = first.step()
        self.assertTrue(any(a.startswith("task_dispatched:T1->Q07") for a in out["actions"]))
        opened = [r for r in self.snap()["dispatch"]["dispatches"].values() if r["status"] == "open"]
        self.assertEqual(len(opened), 1)
        delivery_id = opened[0]["dispatch_id"]

        restarted = self.engine()  # fresh process memory
        self.clock.advance(30)
        res = restarted.ingest_agent_reply(delivery_id=delivery_id, agent_id="Q07", generation=1,
                                           raw_text=json.dumps({"status": "complete", "summary": "done", "comparison": "Replay and baseline returned the same result.",
                                                           "falsifier": "A different value on replay overturns the result.",
                                                           "evidence": ["bench:1"]}))
        self.assertTrue(res["applied"], res)
        results = self.snap()["research"]["results"]
        self.assertEqual(len(results), 1)
        closed = self.snap()["dispatch"]["dispatches"][delivery_id]
        self.assertEqual(closed["status"], "replied")
        self.assertAlmostEqual(closed["duration_s"], 30.0, places=1)

    def test_learning_outcomes_reach_scheduler_estimates(self) -> None:
        """Outcomes written by the engine are read back by the Scheduler's competence estimate."""
        self.add_agent("Q07")
        self.add_agent("Critic-1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        for i in range(3):
            self.submit("research.open", {"task_id": f"T{i}", "title": "t", "objective": "o", "required_capabilities": ["research"]})
        eng = self.engine({
            "Q07": lambda d: json.dumps({"status": "complete", "summary": "ok", "evidence": [f"run:{d['msg_id']}"]}),
            "Critic-1": lambda d: json.dumps({"decision": "accept", "semantic_ack": _ACK, "critique": "verified"}),
        })
        family = adaptive.task_family({"required_capabilities": ["research"]})
        self.assertEqual(family, "caps:research")  # recurs across tasks, unlike a branch id
        before = adaptive.p_low(self.snap(), agent_id="Q07", family=family)["p_low"]
        for _ in range(4):
            self.clock.advance(10)
            eng.step()
        snap = self.snap()
        after = adaptive.p_low(snap, agent_id="Q07", family=family)
        self.assertGreaterEqual(after["attempts"], 3)
        self.assertGreater(after["p_low"], before)
        # Calibration is recorded: the Scheduler's pre-assignment estimate is stored per outcome.
        self.assertTrue(snap["learning"]["pre_estimates"])

    def test_unanswered_review_times_out_and_is_rerouted_to_another_reviewer(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Critic-A", role="independent_critic", caps=["review"])
        self.add_agent("Critic-B", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        # Q07 answers; reviewers are reached only through a queue (no in-process responder)
        eng = self.engine({"Q07": lambda d: json.dumps({"status": "complete", "summary": "ok", "evidence": ["run:1"]})})
        out = eng.step()
        first = [a for a in out["actions"] if a.startswith("review_dispatched:")]
        self.assertEqual(len(first), 1)
        first_reviewer = first[0].rsplit("->", 1)[1]
        dispatch = next(r for r in self.snap()["dispatch"]["dispatches"].values() if r["dispatch_kind"] == "review")
        mark_carrier_sent(eng.carrier_queue, dispatch["dispatch_id"])
        deadline = dispatch["deadline_s"]
        self.clock.advance(deadline + 1)
        out = eng.step()
        self.assertTrue(any(a.startswith("dispatch_timed_out:review") for a in out["actions"]))
        second = [a for a in out["actions"] if a.startswith("review_dispatched:")]
        self.assertEqual(len(second), 1)
        self.assertNotEqual(second[0].rsplit("->", 1)[1], first_reviewer)

    def test_assignment_lease_adapts_to_observed_reply_times(self) -> None:
        snap = self.snap()
        prior = adaptive.assignment_lease(snap, route="carrier_queue", family="general")
        self.assertEqual(prior["source"], "prior")
        # Synthesize closed task dispatches (observations) through the real ledger commands.
        # q=0.9 needs at least 1/(1-q)=10 observations before it is estimable.
        for i, seconds in enumerate([100, 110, 120, 130, 140, 150, 160, 170, 180, 200]):
            self.submit("dispatch.open", {"dispatch_id": f"d{i}", "dispatch_kind": "task", "agent_id": "Q07", "route": "carrier_queue",
                                          "family": "general", "deadline_s": 1800, "context": {}})
            self.clock.advance(seconds)
            self.submit("dispatch.close", {"dispatch_id": f"d{i}", "outcome": "replied"})
        observed = adaptive.assignment_lease(self.snap(), route="carrier_queue", family="general")
        self.assertEqual(observed["source"], "observed")
        self.assertEqual(observed["value"], 270)  # KM q0.9 of 10 exact replies = 180 s x 1.5
        # Timeouts beyond every exact reply are censored lower bounds: the lease grows.
        for name in ("dx", "dy"):
            self.submit("dispatch.open", {"dispatch_id": name, "dispatch_kind": "task", "agent_id": f"Q-{name}", "route": "carrier_queue",
                                          "family": "general", "deadline_s": 300, "context": {}})
            self.clock.advance(400)
            self.submit("dispatch.close", {"dispatch_id": name, "outcome": "timed_out"})
        grown = adaptive.assignment_lease(self.snap(), route="carrier_queue", family="general")
        self.assertGreater(grown["value"], observed["value"])
        # A different route never borrows these observations.
        self.assertEqual(adaptive.assignment_lease(self.snap(), route="local_port", family="general")["source"], "prior")
        # A late reply un-censors the same observation with its true duration.
        self.clock.advance(100)
        self.submit("dispatch.close", {"dispatch_id": "dx", "outcome": "late"})
        # dx was censored at 400 s (open->timeout) and replied 100 s later.
        self.assertEqual(self.snap()["dispatch"]["dispatches"]["dx"]["status"], "late")
        self.assertAlmostEqual(self.snap()["dispatch"]["dispatches"]["dx"]["duration_s"], 900.0, places=1)

    def test_policy_canary_on_adaptive_parameter_takes_effect_and_reverts(self) -> None:
        self.assertIn("assignment_lease_s", supervision.POLICY_BOUNDS)
        view = self.snap()
        self.assertEqual(adaptive.resolve(view, "assignment_lease_s")["source"], "prior")
        view["supervision"] = {"active_canaries": {"POLICY_KNOB:assignment_lease_s": {
            "status": "active", "surface": "POLICY_KNOB", "target_key": "assignment_lease_s",
            "canary_version": {"value": 999999999}, "change_id": "chg-1"}}}
        resolved = adaptive.resolve(view, "assignment_lease_s")
        self.assertEqual(resolved["source"], "canary")
        self.assertEqual(resolved["value"], adaptive.PARAMETERS["assignment_lease_s"].high)  # clamped to bounds
        view["supervision"]["active_canaries"]["POLICY_KNOB:assignment_lease_s"]["status"] = "rolled_back"
        self.assertEqual(adaptive.resolve(view, "assignment_lease_s")["source"], "prior")

    def test_review_material_larger_than_a_message_is_staged_whole(self) -> None:
        """Long evidence is delivered whole in parts on a chat-limited route; nothing is cut and
        every message stays within the provider limit."""
        self.add_agent("Q07")
        self.add_agent("Critic-1", role="independent_critic", caps=["review"], persistent=True)
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        big_evidence = [f"bench:{'x' * 180}-{i}" for i in range(60)]
        eng = self.engine({"Q07": lambda d: json.dumps({"status": "complete", "summary": "ok", "evidence": big_evidence})})
        eng.step()
        parts = [r for r in self.snap()["dispatch"]["dispatches"].values() if r["dispatch_kind"] == "context"]
        self.assertEqual(len(parts), 1)  # the next part waits for the critic's receipt
        stage = next(iter(self.snap()["dispatch"]["stages"].values()))
        self.assertEqual(stage["kind"], "review")
        delivered = "\n".join(stage["parts"])
        for item in big_evidence:
            self.assertIn(item, delivered)
        msg_id = parts[0]["dispatch_id"].split(":")[0]
        content = self.snap()["signals"]["messages"][msg_id]["content"]
        if content.get("refs"):
            text = self.composed.ports["artifact_store"].get_compact(content["refs"][0], project=eng.project, max_bytes=200000).decode("utf-8")
        else:
            text = content["text"]
        self.assertLessEqual(len(text), adaptive.ROUTE_MESSAGE_LIMIT["carrier_queue"])
        self.assertIn("reply OK", text.split("## REPLY")[-1])  # the same chat retains the full part
        self.assertNotIn("JSON", text.split("## REPLY")[-1])  # the model is never asked for a schema

    def test_reviewer_choice_excludes_task_team_and_spreads_reviews(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Q19", caps=["research", "review"])
        self.add_agent("Critic-A", role="independent_critic", caps=["review"])
        self.add_agent("Critic-B", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        now = self.clock()
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        # Q19 worked on the task earlier (expired assignment), Q07 holds it now.
        self.submit("research.assign", {"task_id": "T1", "assignment_id": "A1", "agent_id": "Q19",
                                         "lease_until": (self.clock() + timedelta(seconds=1)).isoformat()})
        self.clock.advance(2)
        now = self.clock()
        self.submit("research.expire_assignment", {"assignment_id": "A1", "reason": "lease_expired"})
        self.submit("research.assign", {"task_id": "T1", "assignment_id": "A2", "agent_id": "Q07"})
        ranked = adaptive.rank_agents(self.snap(), "review", now=now, author_id="Q07", task_id="T1")
        ids = [a["id"] for a in ranked]
        self.assertNotIn("Q07", ids)
        self.assertNotIn("Q19", ids)  # team member, though review-capable
        self.assertEqual(set(ids), {"Critic-A", "Critic-B"})


if __name__ == "__main__":
    unittest.main()
