"""Offline coverage for strategy routing and the handoff/quality boundary."""
from __future__ import annotations

import json
from datetime import timedelta
from unittest.mock import patch

from quad_brain import adaptive
from tests.brain.test_adaptive_round2 import EngineHarness


class RoutingRecoveryTests(EngineHarness):
    def test_delegated_new_project_starts_one_baseline_before_strategy_is_ready(self):
        self.add_agent("Q1")
        self.add_agent("Plan", caps=["strategy"])
        self.submit("control.set_objective", {"objective": "Measure hours spent waiting for review"})
        self.submit("control.resume", {})
        engine = self.engine(auto_approve_initial_strategy=True)
        engine.ports["quadron_parallel_target"] = 2
        engine.step()
        baseline, = self.dispatches("task")
        self.assertEqual(baseline["agent_id"], "Q1")
        task_id = baseline["context"]["task_id"]
        self.assertIn("Measure hours spent waiting", self.snap()["research"]["tasks"][task_id]["objective"])
        self.assertEqual(len(self.dispatches("strategy")), 1)
        engine.step()
        self.assertEqual(len(self.dispatches("task")), 1)

    def test_failed_pair_survives_restart_and_leaves_other_agents_available(self):
        from quad_brain.engine import InstructionBudgetExceeded
        self.add_agent("Q1")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T", "title": "Measure", "objective": "Check the baseline"})
        engine = self.engine()
        with patch.object(engine, "_compose", side_effect=InstructionBudgetExceeded("x" * 4911, "carrier_queue", 4800)):
            engine._step_schedule_and_dispatch([])
        assignment, = self.snap()["research"]["assignments"].values()
        self.assertEqual(assignment["status"], "cancelled")
        self.assertEqual(assignment["dispatch_failure"]["error_type"], "InstructionBudgetExceeded")
        self.assertIn("4911", assignment["dispatch_failure"]["detail"])
        self.assertEqual(len(assignment["dispatch_failure"]["input_sha256"]), 64)
        again = self.engine()
        again._step_schedule_and_dispatch([])
        self.assertEqual(len(self.snap()["research"]["assignments"]), 1)
        self.add_agent("Q2")
        again._step_schedule_and_dispatch([])
        assigned, = self.dispatches("task")
        self.assertEqual(assigned["agent_id"], "Q2")

    def test_review_proceeds_with_durable_candidate_and_fences_delayed_alternative(self) -> None:
        self.add_agent("Lead-A", caps=["strategy"])
        self.add_agent("Lead-B", caps=["strategy"])
        self.add_agent("Critic", role="independent_critic", caps=["review"])
        self.submit("control.set_objective", {"objective": "Compare methods for a testable improvement"})
        self.submit("control.resume", {})
        engine = self.engine(auto_approve_initial_strategy=True)
        engine.step()
        initial = {r["agent_id"]: r for r in self.dispatches("strategy")}
        self.assertEqual(set(initial), {"Lead-A", "Lead-B"})
        for _ in initial:
            job = engine.carrier_queue.claim_next("org1", carrier_id="test-carrier", send_only=True)
            engine.carrier_queue.report_done(job["job_id"], outcome="SENT", carrier_id="test-carrier",
                                             claim_token=job["claim_token"], claim_generation=job["claim_generation"])
        proposal = json.dumps({"bottleneck": "startup", "baseline": "stock configuration",
                               "acceptance_checks": [{"check_id": "K1", "title": "Compare identical runs", "weight": 60},
                                                     {"check_id": "KF", "title": "Independent replay", "weight": 40, "is_final_review": True}],
                               "branches": [{"title": "Baseline study", "objective": "Run the stock profile", "check_id": "K1"}]})
        accepted = engine.ingest_agent_reply(delivery_id=initial["Lead-A"]["dispatch_id"], agent_id="Lead-A", generation=1, raw_text=proposal)
        self.assertTrue(accepted["applied"], accepted)
        engine.step()
        self.assertEqual(self.dispatches("review"), [])
        self.clock.advance(181)
        engine.step()

        review, = self.dispatches("review")
        self.assertEqual(review["agent_id"], "Critic")
        chosen, = review["context"]["strategy_ids"]
        verdict = {"decision": "accept", "strategy_id": chosen, "critique": "The comparison separates the effects", "semantic_ack": {
            "scope": "Compare matched configurations", "verification_plan": "Replay and measure each configuration",
            "failure_mode": "Different input profiles would invalidate the comparison", "risk_acknowledged": True}}
        approval = engine.ingest_agent_reply(delivery_id=review["dispatch_id"], agent_id="Critic", generation=1, raw_text=json.dumps(verdict))
        self.assertTrue(approval["applied"], approval)

        late = engine.ingest_agent_reply(delivery_id=initial["Lead-B"]["dispatch_id"], agent_id="Lead-B", generation=1, raw_text=proposal)
        self.assertEqual(late["reason"], "strategy_slate_closed")
        self.assertEqual(self.snap()["research"]["active_strategy_id"], chosen)
        self.assertEqual(set(self.snap()["research"]["strategies"]), {chosen})

    def test_branch_work_estimate_is_durable_and_bounds_the_work_lease(self) -> None:
        self.add_agent("Researcher")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Compare two methods",
                                      "objective": "Reproduce both methods on matched seeds",
                                      "expected_minutes": 35})
        engine = self.engine()
        engine.step()

        delivery, = self.dispatches("task")
        cargo = engine.carrier_queue.get_job_by_effect("org1", delivery["effect_id"])
        self.assertEqual(cargo["eta_seconds"], 2100)
        self.assertGreaterEqual(delivery["deadline_s"], 2520)
        self.assertEqual(delivery["parameters"]["work_estimate"], {"expected_seconds": 2100, "source": "declared_estimate"})
        self.assertNotIn("Estimated useful work is about", cargo["message_text"])
        self.assertIn("Reproduce both methods on matched seeds", cargo["message_text"])
        for outcome in ("DONE", "PARTIAL", "BLOCKED", "FAILED"):
            self.assertIn(outcome, cargo["message_text"])

    def test_parallel_work_fills_distinct_ready_assignments_before_adding_team_members(self) -> None:
        for number in range(1, 7):
            self.add_agent(f"Researcher-{number}")
        self.submit("control.resume", {})
        self.submit("scheduling.sample", {"pools": {"default": {"remaining_units": 10000}}})
        for number in range(1, 7):
            self.submit("research.open", {"task_id": f"T{number}", "title": f"Question {number}",
                                          "objective": f"Run independent comparison {number}"})
        engine = self.engine()
        engine.ports["quadron_parallel_target"] = 6

        engine._step_schedule_and_dispatch([])

        deliveries = self.dispatches("task")
        self.assertEqual(len(deliveries), 6)
        self.assertEqual(len({row["context"]["task_id"] for row in deliveries}), 6)
        self.assertEqual(len({row["agent_id"] for row in deliveries}), 6)

    def test_scheduler_orphan_reopens_same_task_and_fences_a_racing_handoff(self) -> None:
        self.add_agent("Worker")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Measure", "objective": "Record independent data"})
        engine = self.engine()
        aid = "asgn-crashed"
        engine._submit(self.owner, f"assign-{aid}", "research.assign", {
            "task_id": "T1", "assignment_id": aid, "agent_id": "Worker",
            "lease_until": (self.clock() + timedelta(minutes=20)).isoformat(),
        })
        original = self.snap()
        early = []
        engine._step_continuations(original, early)
        self.assertEqual(early, [])
        self.clock.advance(2 * engine.poll_interval_seconds + 31)
        actions = []
        engine._step_continuations(self.snap(), actions)
        self.assertIn(f"assignment_released:{aid}:assignment_never_dispatched", actions)
        self.assertEqual(self.snap()["research"]["tasks"]["T1"]["status"], "open")

        with self.assertRaisesRegex(PermissionError, "active assignment"):
            engine._dispatch_to_agent(original, agent_id="Worker", role="quadron", subject="Slow first sender",
                                      instruction="Measure and report.", dispatch_kind="task",
                                      context_meta={"assignment_id": aid, "task_id": "T1"})
        self.assertEqual(self.dispatches("task"), [])
        engine._step_schedule_and_dispatch(actions)
        dispatch, = self.dispatches("task")
        self.assertEqual(dispatch["context"]["task_id"], "T1")
        self.assertNotEqual(dispatch["context"]["assignment_id"], aid)
        self.assertEqual(len(self.snap()["research"]["tasks"]), 1)

    def test_orphan_recovery_leaves_manual_leases_and_unbound_outbox_untouched(self) -> None:
        self.add_agent("Worker")
        self.add_agent("Manual")
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "Collect evidence"})
        engine = self.engine()
        expiry = (self.clock() + timedelta(minutes=20)).isoformat()
        self.submit("research.assign", {"task_id": "T2", "assignment_id": "asgn-manual", "agent_id": "Manual",
                                        "lease_until": expiry})
        engine._submit(self.owner, "assign-asgn-unknown", "research.assign", {
            "task_id": "T1", "assignment_id": "asgn-unknown", "agent_id": "Worker", "lease_until": expiry,
        })
        engine.carrier_queue.enqueue_send(project="org1", recipient="Worker", generation=1,
                                          endpoint_ref="chat:Worker", effect_id="fx-eng-task-unbound",
                                          delivery_id="unknown-delivery", marker="marker", message_text="Recorded cargo")
        self.clock.advance(2 * engine.poll_interval_seconds + 31)
        actions = []
        engine._step_continuations(self.snap(), actions)
        self.assertEqual(actions, [])
        self.assertTrue(all(a["status"] == "active" for a in self.snap()["research"]["assignments"].values()))

    def test_strategist_ranking_keeps_eligible_chat_agents(self) -> None:
        self.add_agent("Local", caps=["strategy"])
        self.add_agent("Remote", caps=["strategy"])
        self.add_agent("Critic", role="independent_critic", caps=["review"])
        self.submit("control.set_objective", {"objective": "Find a testable improvement"})
        self.submit("control.resume", {})
        engine = self.engine({"Local": lambda _: "Still working"})

        with patch.object(adaptive, "thompson", side_effect=lambda _, agent_id, **kw: 0.9 if agent_id == "Remote" else 0.1):
            actions = engine.step()["actions"]

        selected = [action for action in actions if action.startswith("strategy_dispatched:")]
        self.assertTrue(selected, actions)
        self.assertEqual(selected[0], "strategy_dispatched:Remote:r1")

    def test_comparable_strategists_split_parallel_proposals_across_routes(self) -> None:
        for agent in ("Remote-A", "Remote-B", "Local"):
            self.add_agent(agent, caps=["strategy"])
        self.add_agent("Critic", role="independent_critic", caps=["review"])
        self.submit("control.set_objective", {"objective": "Find a testable improvement"})
        self.submit("control.resume", {})
        engine = self.engine({"Local": lambda _: "Still working"})
        scores = {"Remote-A": 0.9, "Remote-B": 0.88, "Local": 0.83, "Critic": 0.75}
        with patch.object(adaptive, "thompson", side_effect=lambda _, agent_id, **kw: scores[agent_id]):
            actions = engine.step()["actions"]
        selected = [action for action in actions if action.startswith("strategy_dispatched:")]
        self.assertEqual(selected[:2], ["strategy_dispatched:Remote-A:r1", "strategy_dispatched:Local:r1"])

    def test_unsent_task_expiry_is_transport_failure_and_censors_quality(self) -> None:
        self.add_agent("A")
        self.add_agent("B")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Work", "objective": "Measure it"})
        engine = self.engine()
        engine.step()
        first = self.dispatches("task")[0]
        self.clock.advance(first["deadline_s"] + 1)
        engine.step()

        original, retry = self.dispatches("task")
        self.assertEqual(original["status"], "not_handed_off")
        self.assertNotEqual(retry["agent_id"], original["agent_id"])
        budget = adaptive.task_attempts(self.snap(), "T1")
        self.assertEqual((budget["failures"], budget["timeouts"], budget["transport_failures"]), (0, 0, 1))
        self.assertEqual(self.snap()["learning"]["outcomes"], [])
        self.assertIsNone(adaptive.forecast_trials(self.snap())[0]["outcome"])

    def test_blocked_worker_uses_free_capacity_while_waiting_for_help(self) -> None:
        self.add_agent("Worker")
        self.add_agent("Helper", caps=["math"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Work", "objective": "Measure it"})

        def work(record):
            if record["context_meta"].get("task_id") == "T1":
                return json.dumps({"status": "blocked", "summary": "Need a bound",
                                   "help_request": {"question": "Which bound?", "capabilities": ["math"]}})
            return json.dumps({"status": "complete", "summary": "Independent work done", "evidence": ["run:2"]})

        engine = self.engine({"Worker": work})
        engine.step()
        self.assertEqual(self.snap()["research"]["tasks"]["T1"]["status"], "active")
        self.assertEqual(adaptive.agent_load(self.snap(), "Worker", self.clock()), 0)
        self.submit("research.open", {"task_id": "T2", "title": "Independent work", "objective": "Measure a separate outcome"})
        engine.step()

        assignments = self.snap()["research"]["assignments"]
        self.assertEqual({(x["task_id"], x["agent_id"]) for x in assignments.values()}, {("T1", "Worker"), ("T2", "Worker")})

    def test_refused_help_handoff_releases_claim_before_its_lease_expires(self) -> None:
        self.add_agent("Worker")
        self.add_agent("H1", caps=["math"])
        self.add_agent("H2", caps=["math"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Work", "objective": "Measure it"})
        response = json.dumps({"status": "blocked", "summary": "Need a bound",
                               "help_request": {"question": "Which bound?", "capabilities": ["math"]}})
        engine = self.engine({"Worker": lambda _: response})
        engine.step()
        first = self.dispatches("help")[0]
        queue = engine.carrier_queue
        job = queue.claim_next("org1", carrier_id="test-carrier")
        self.assertEqual(job["delivery_id"], first["dispatch_id"])
        queue.report_done(job["job_id"], outcome="NO_ROLLOUT_FOUND", carrier_id="test-carrier",
                          claim_token=job["claim_token"], claim_generation=job["claim_generation"])
        self.clock.advance(5)
        self.assertTrue(any(a.startswith("help_claim_released:") for a in engine.step()["actions"]))
        self.assertEqual(adaptive.agent_load(self.snap(), first["agent_id"], self.clock()), 0)
        engine.step()
        self.assertEqual(len(self.dispatches("help")), 2)
        self.assertEqual(len({r["agent_id"] for r in self.dispatches("help")}), 2)

    def test_failed_task_material_releases_assignment_and_counts_one_attempt(self) -> None:
        self.add_agent("Worker")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Work", "objective": "Measure it"})
        self.submit("research.assign", {"task_id": "T1", "assignment_id": "assign-1", "agent_id": "Worker"})
        engine = self.engine()
        stage = engine._dispatch_to_agent(
            self.snap(), agent_id="Worker", role="quadron", subject="Task T1", instruction="Measure it",
            material="Required baseline and measurements.\n" * 400, dispatch_kind="task",
            context_meta={"task_id": "T1", "assignment_id": "assign-1"},
        )
        self.assertTrue(stage.get("staged"))
        material_dispatch = self.dispatches("context")[0]
        self.clock.advance(material_dispatch["deadline_s"] + 1)
        engine.step()

        actions = engine.step()["actions"]

        state = self.snap()
        self.assertEqual(state["research"]["assignments"]["assign-1"].get("cancelled_reason"), "staged_task_dispatch_failed", actions)
        self.assertEqual(adaptive.task_attempts(state, "T1")["transport_failures"], 1)
