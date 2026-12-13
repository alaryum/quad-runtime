"""Composable recovery programs, atomic execution, and ZIP-10 audit regressions (Phase 1, step 4)."""
from __future__ import annotations

import unittest
from datetime import timedelta
from typing import Any

from quad_brain import adaptive, harmony, metrics, plain, recovery, sessions
from quad_brain.engine import _extract_json_block
from tests.brain.test_adaptive_round2 import EngineHarness


class RecoveryParseAndValidateTests(EngineHarness):
    def setUp(self) -> None:
        super().setUp()
        self.add_agent("Q07")
        self.add_agent("Q19")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Main", "objective": "Solve the primary bottleneck"})
        self.submit("research.open", {"task_id": "T2", "title": "Other", "objective": "Verify the secondary invariant"})

    def test_parse_all_eight_plain_verbs_and_match_json_ops(self) -> None:
        reply = (
            "Diagnosis: T1 is overloaded and Q07 keeps timing out.\n"
            "FIX: split T1, wire dependencies, ask a specialist, hold Q07, and replan\n"
            "VERIFY: deadlock and failure detectors stop firing\n"
            "OPEN: Prep :: Collect clean baseline measurements [needs research] [after T2]\n"
            "SPLIT: T1 :: Isolate kernel latency breakdown | Validate memory bandwidth bound\n"
            "DEPEND: T1 :: on #1\n"
            "ASK: Which profiler counters are stable? [for #2] [needs research]\n"
        )
        parsed = plain.parse("incident_recovery", reply)
        self.assertNotIn("_issues", parsed)
        ops = [s["op"] for s in parsed["actions"]]
        self.assertEqual(ops, ["open_task", "split_task", "depend", "ask"])
        norm = recovery.validate(self.snap(), parsed["actions"])
        self.assertEqual([s["op"] for s in norm], ops)
        self.assertEqual(norm[0]["after"], ["T2"])
        self.assertEqual(norm[2]["on"], ["#1"])
        self.assertEqual(norm[3]["task"], "#2")

        reply2 = (
            "Diagnosis: T2 is obsolete and Q19 should cool down.\n"
            "RETIRE: T2 :: superseded by new evidence\n"
            "REASSIGN: T1 :: move away from stalled worker\n"
            "PAUSE: Q19 [for 90m] :: repeated timeouts on this route\n"
            "REPLAN: Assumptions about bandwidth saturation no longer hold\n"
        )
        parsed2 = plain.parse("incident_recovery", reply2)
        self.assertNotIn("_issues", parsed2)
        norm2 = recovery.validate(self.snap(), parsed2["actions"])
        self.assertEqual([s["op"] for s in norm2], ["retire_task", "reassign", "pause_agent", "revise_strategy"])
        self.assertEqual(norm2[2]["seconds"], 5400)
        # Equivalent JSON steps validate to the same normalized shape.
        json_norm = recovery.validate(self.snap(), [
            {"op": "retire_task", "task_id": "T2", "reason": "superseded by new evidence"},
            {"op": "reassign", "task_id": "T1", "reason": "move away from stalled worker"},
            {"op": "pause_agent", "agent_id": "Q19", "seconds": 5400, "reason": "repeated timeouts on this route"},
            {"op": "revise_strategy", "concern": "Assumptions about bandwidth saturation no longer hold"},
        ])
        self.assertEqual(norm2, json_norm)

    def test_validation_rejects_bad_refs_bounds_and_oversize_programs(self) -> None:
        snap = self.snap()
        bad_cases = [
            ([{"op": "depend", "task": "T1", "on": ["#2"]},
              {"op": "open_task", "title": "a", "objective": "concrete objective text"}], "earlier OPEN or SPLIT"),
            ([{"op": "retire_task", "task_id": "NOPE", "reason": "not real task"}], "is not a task"),
            ([{"op": "pause_agent", "agent_id": "GHOST", "seconds": 600, "reason": "missing agent"}], "registered agent"),
            ([{"op": "pause_agent", "agent_id": "Q07", "seconds": 10, "reason": "too short hold"}], "1m to 24h"),
            ([{"op": "revise_strategy", "concern": "concern number one is valid"}] * 5, "at most 4 steps"),
            ([{"op": "open_task", "title": "huge", "objective": "x" * 1800},
              {"op": "open_task", "title": "huge2", "objective": "y" * 1800}], "keep it under"),
        ]
        for steps, msg in bad_cases:
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(recovery.ProgramError, msg):
                    recovery.validate(snap, steps)

    def test_sequential_state_consistency_catches_conflicts_cycles_and_active_retires(self) -> None:
        snap = self.snap()
        # RETIRE then SPLIT / DEPEND / OPEN [after] / second RETIRE must fail sequentially.
        for bad in (
            [{"op": "retire_task", "task_id": "T1", "reason": "drop it now"},
             {"op": "split_task", "task_id": "T1", "parts": ["Part one objective here", "Part two objective here"]}],
            [{"op": "retire_task", "task_id": "T1", "reason": "drop it now"},
             {"op": "open_task", "title": "Child", "objective": "Depends on retired parent", "after": ["T1"]}],
            [{"op": "retire_task", "task_id": "T1", "reason": "drop it now"},
             {"op": "retire_task", "task_id": "T1", "reason": "drop it twice"}],
            [{"op": "retire_task", "task_id": "T1", "reason": "drop it now"},
             {"op": "ask", "task": "T1", "question": "Question for retired task?"}],
        ):
            with self.assertRaises(recovery.ProgramError):
                recovery.validate(snap, bad)

        # Two-step dependency cycle and SPLIT + reverse DEPEND cycle must fail.
        for cyclic in (
            [{"op": "depend", "task": "T1", "on": ["T2"]},
             {"op": "depend", "task": "T2", "on": ["T1"]}],
            [{"op": "split_task", "task_id": "T1", "parts": ["Part one concrete goal", "Part two concrete goal"]},
             {"op": "depend", "task": "#1", "on": ["T1"]}],
            [{"op": "depend", "task": "T1", "on": ["T2"]},
             {"op": "depend", "task": "T1", "on": ["T2"]}],
        ):
            with self.assertRaises(recovery.ProgramError):
                recovery.validate(snap, cyclic)

        # Active task cannot be retired or split directly, but REASSIGN -> RETIRE / SPLIT is valid!
        self.submit("research.assign", {
            "task_id": "T1", "assignment_id": "asgn-1", "agent_id": "Q07",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })
        active_snap = self.snap()
        with self.assertRaisesRegex(recovery.ProgramError, "not open/proposed|active"):
            recovery.validate(active_snap, [{"op": "retire_task", "task_id": "T1", "reason": "retire while held"}])
        with self.assertRaisesRegex(recovery.ProgramError, "not open|active"):
            recovery.validate(active_snap, [{"op": "split_task", "task_id": "T1",
                                             "parts": ["Part one concrete goal", "Part two concrete goal"]}])
        ok_chain = recovery.validate(active_snap, [
            {"op": "reassign", "task_id": "T1", "reason": "cancel stalled assignment first"},
            {"op": "split_task", "task_id": "T1", "parts": ["Part one concrete goal", "Part two concrete goal"]},
        ])
        self.assertEqual(ok_chain[0]["assignment_ids"], ["asgn-1"])


class RecoveryExecutionAndSafetyTests(EngineHarness):
    def setUp(self) -> None:
        super().setUp()
        self.add_agent("Q07")
        self.add_agent("Q19")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})

    def test_split_depend_open_ask_pause_and_replan_compile_and_commit(self) -> None:
        self.submit("research.open", {"task_id": "T1", "title": "Big", "objective": "Solve full pipeline optimization"})
        steps = recovery.validate(self.snap(), [
            {"op": "split_task", "task_id": "T1", "parts": ["Profile kernel launch overhead", "Optimize KV cache layout"]},
            {"op": "open_task", "title": "Integrate", "objective": "Combine split measurements cleanly", "after": ["#1"]},
            {"op": "ask", "question": "What target latency applies to part 1?", "capabilities": ["research"]},
            {"op": "pause_agent", "agent_id": "Q07", "seconds": 3600, "reason": "repeated timeouts"},
        ], subject_task="T1")
        eng = self.engine({})
        cmds, opened, labels = recovery.compile_program(self.snap(), steps, tag="tag1", incident_id="inc-1", subject_task="T1")
        self.assertEqual(len(opened), 3)
        eng._submit_many(self.owner, cmds)
        snap = self.snap()
        # Original T1 depends on its two split parts; #2 (Integrate) depends on both split parts.
        split_parts = opened[:2]
        self.assertEqual(set(snap["research"]["tasks"]["T1"]["dependencies"]), set(split_parts))
        self.assertEqual(set(snap["research"]["tasks"][opened[2]]["dependencies"]), set(split_parts))
        # ASK defaulted to subject_task T1.
        helps = list(snap["research"]["help_requests"].values())
        self.assertEqual(len(helps), 1)
        self.assertEqual(helps[0]["task_id"], "T1")
        # PAUSE held Q07; sessions.is_eligible reports agent_on_hold.
        ok, reason = sessions.is_eligible(snap["sessions"]["agents"]["Q07"], now=self.clock())
        self.assertFalse(ok)
        self.assertEqual(reason, "agent_on_hold")
        # Idempotent replay of the exact same batch (including sessions.hold!) creates no duplicates.
        self.clock.advance(10)
        eng._submit_many(self.owner, cmds)
        snap2 = self.snap()
        self.assertEqual(set(snap2["research"]["tasks"]), set(snap["research"]["tasks"]))
        self.assertEqual(len(snap2["research"]["help_requests"]), 1)

    def test_reassign_cancels_active_lease_preserves_late_reply_and_protects_new_live_work(self) -> None:
        self.submit("research.open", {"task_id": "T1", "title": "Work", "objective": "Measure decode latency"})
        eng = self.engine({})
        self.submit("research.assign", {
            "task_id": "T1", "assignment_id": "asgn-old", "agent_id": "Q07",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })
        # Open a dispatch for Q07 so we can simulate its late reply after REASSIGN.
        disp = eng._dispatch_to_agent(
            self.snap(), agent_id="Q07", role="quadron", subject="Task T1",
            instruction="Do T1\n" + plain.contract("task"), dispatch_kind="task",
            context_meta={"task_id": "T1", "assignment_id": "asgn-old"},
        )
        # Validate REASSIGN while asgn-old is active -> pins asgn-old.
        steps = recovery.validate(self.snap(), [{"op": "reassign", "task_id": "T1", "reason": "stalled lease"}])
        self.assertEqual(steps[0]["assignment_ids"], ["asgn-old"])
        cmds, _opened, labels = recovery.compile_program(self.snap(), steps, tag="r1", incident_id="inc-r")
        self.assertEqual(labels, ["reassign:T1"])
        eng._submit_many(self.owner, cmds)
        self.assertEqual(self.snap()["research"]["assignments"]["asgn-old"]["status"], "cancelled")
        self.assertEqual(self.snap()["research"]["tasks"]["T1"]["status"], "open")

        # P4: Q07's late reply after cancellation cannot mutate active task state, but is preserved.
        res = eng.ingest_agent_reply(
            delivery_id=disp["delivery_id"], agent_id="Q07", generation=1,
            raw_text="Late findings on T1 (bench:late).\nDONE",
        )
        self.assertFalse(res["applied"])
        self.assertEqual(self.snap()["research"]["results"], {})
        self.assertEqual(self.snap()["research"]["tasks"]["T1"]["status"], "open")

        # Reassign when already free labels already_free.
        steps_free = recovery.validate(self.snap(), [{"op": "reassign", "task_id": "T1", "reason": "already free"}])
        cmds_free, _o, labels_free = recovery.compile_program(self.snap(), steps_free, tag="r2", incident_id="inc-r")
        self.assertEqual(cmds_free, [])
        self.assertEqual(labels_free, ["reassign:T1:already_free"])

        # P4: If a brand-new assignment started between diagnosis and execution, pinned REASSIGN refuses to cancel it!
        self.submit("research.assign", {
            "task_id": "T1", "assignment_id": "asgn-fresh", "agent_id": "Q19",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })
        with self.assertRaisesRegex(recovery.ProgramError, "unreviewed active assignment"):
            recovery.compile_program(self.snap(), steps, tag="r3", incident_id="inc-r")
        self.assertEqual(self.snap()["research"]["assignments"]["asgn-fresh"]["status"], "active")

    def test_pause_agent_leaves_active_assignment_untouched(self) -> None:
        self.submit("research.open", {"task_id": "T1", "title": "Live", "objective": "Active work in progress"})
        self.submit("research.assign", {
            "task_id": "T1", "assignment_id": "asgn-live", "agent_id": "Q07",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })
        steps = recovery.validate(self.snap(), [
            {"op": "pause_agent", "agent_id": "Q07", "seconds": 1800, "reason": "stop new work only"},
        ])
        cmds, _, _ = recovery.compile_program(self.snap(), steps, tag="p1", incident_id="inc-p")
        self.engine({})._submit_many(self.owner, cmds)
        snap = self.snap()
        self.assertEqual(snap["research"]["assignments"]["asgn-live"]["status"], "active")
        ok, reason = sessions.is_eligible(snap["sessions"]["agents"]["Q07"], now=self.clock())
        self.assertFalse(ok)
        self.assertEqual(reason, "agent_on_hold")

    def test_atomic_approval_and_execution_records_failure_when_world_moved(self) -> None:
        """If state drifts between diagnosis and execution, NEITHER recovering NOR any step commits."""
        self.submit("control.set_objective", {"objective": "Cut decode latency"})
        self.submit("research.open", {"task_id": "T0", "title": "Prereq", "objective": "Prereq work"})
        self.submit("research.open", {"task_id": "T1", "title": "Blocked", "objective": "Blocked on T0", "dependencies": ["T0"]})
        self.submit("research.open", {"task_id": "T2", "title": "Healthy", "objective": "Unrelated healthy branch"})
        self.submit("research.retire_task", {"task_id": "T0", "reason": "obsolete"})

        # Give T2 an active assignment to prove unrelated live work survives recovery failure untouched.
        self.submit("research.assign", {
            "task_id": "T2", "assignment_id": "asgn-healthy", "agent_id": "Q19",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })

        def diagnoser(_d: dict[str, Any]) -> str:
            return (
                "T1 waits on retired T0; open a replacement and retire T1.\n"
                "FIX: replace T1\n"
                "VERIFY: deadlock clears\n"
                "OPEN: Fresh :: Build clean replacement without retired prereq\n"
                "RETIRE: T1 :: prerequisite T0 was retired\n"
            )

        def critic(d: dict[str, Any]) -> str:
            # Simulate concurrent state drift RIGHT before critic's ACCEPT is applied: T1 gets retired elsewhere.
            if self.snap()["research"]["tasks"]["T1"]["status"] == "open":
                self.submit("research.retire_task", {"task_id": "T1", "reason": "retired concurrently"})
            return "Reviewed.\nACCEPT"

        eng = self.engine({"Q07": diagnoser, "C1": critic})
        self.clock.advance(5)
        out = eng.step()
        snap = self.snap()
        # Because step 2 (RETIRE T1) fails on drifted state, step 1 (OPEN Fresh) MUST NOT be committed!
        self.assertNotIn("Fresh", [t.get("title") for t in snap["research"]["tasks"].values()])
        inc = next(iter(snap["control"]["incidents"].values()))
        # Incident never entered a half-applied 'recovering' state; failure is durably recorded in history!
        self.assertFalse(any(h.get("status") == "recovering" for h in inc["history"]))
        self.assertTrue(any("execution_state" in str(h.get("action")) and "failed" in str(h.get("action"))
                            for h in inc["history"]))
        # Unrelated healthy branch assignment is completely untouched.
        self.assertEqual(snap["research"]["assignments"]["asgn-healthy"]["status"], "active")
        # Recovery metrics record program_failed directly from the ledger.
        rec_m = metrics.live(snap, now=self.clock())["recovery"]
        self.assertEqual(rec_m["program_failed"]["value"], 1.0)
        self.assertIn("recovery.program_failed", metrics.live(snap, now=self.clock())["off_target"])

    def test_end_to_end_composed_plain_program_resolves_and_moves_metrics(self) -> None:
        self.add_agent("D1")
        self.add_agent("Helper", caps=["research", "gpu"])
        self.submit("control.set_objective", {"objective": "Optimize GPU kernel"})
        self.submit("research.open", {"task_id": "T0", "title": "Old", "objective": "Old approach"})
        self.submit("research.open", {"task_id": "T1", "title": "Stuck", "objective": "Needs decomposition", "dependencies": ["T0"]})
        self.submit("research.open", {"task_id": "T-healthy", "title": "Healthy", "objective": "Independent healthy task"})
        self.submit("research.retire_task", {"task_id": "T0", "reason": "replaced"})
        # Healthy task runs on Q19 while recovery repairs T1.
        self.submit("research.assign", {
            "task_id": "T-healthy", "assignment_id": "asgn-ok", "agent_id": "Q19",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })

        def responder(d: dict[str, Any]) -> str:
            kind = d["dispatch_kind"]
            if kind == "incident_recovery":
                return (
                    "T1 is deadlocked on retired T0. Retire T1, open a fresh task, ask for guidance, and pause Q07.\n"
                    "FIX: retire deadlocked T1, open replacement, request help, and pause Q07\n"
                    "VERIFY: retired_dependency_deadlock clears\n"
                    "RETIRE: T1 :: waits on retired T0\n"
                    "OPEN: Clean kernel :: Implement clean GPU kernel without retired prereq [needs gpu]\n"
                    "ASK: Confirm target precision for the new kernel [for #2] [needs gpu]\n"
                    "PAUSE: Q07 [for 30m] :: isolate while new branch warms up\n"
                )
            if kind == "incident_recovery_review":
                assert "RETIRE T1" in d["wire_text"]
                assert "OPEN Clean kernel" in d["wire_text"]
                assert "ASK for #2" in d["wire_text"]
                assert "PAUSE Q07" in d["wire_text"]
                return "Steps are sound and preserve live work.\nACCEPT"
            if kind == "help":
                return "Use fp16 accumulation (bench:fp16)."
            return "Working cleanly (bench:ok).\nDONE"

        eng = self.engine({"D1": responder, "C1": responder, "Helper": responder, "Q07": responder, "Q19": responder})
        for _ in range(4):
            self.clock.advance(5)
            eng.step()

        snap = self.snap()
        inc = next(i for i in snap["control"]["incidents"].values() if i["issue_kind"] == "retired_dependency_deadlock")
        self.assertEqual(inc["status"], "resolved")
        self.assertEqual(snap["research"]["tasks"]["T1"]["status"], "retired")
        opened_clean = [t for t in snap["research"]["tasks"].values() if t.get("title") == "Clean kernel"]
        self.assertEqual(len(opened_clean), 1)
        self.assertEqual(len(snap["research"]["help_requests"]), 1)
        self.assertEqual(next(iter(snap["research"]["help_requests"].values()))["task_id"], opened_clean[0]["id"])
        self.assertFalse(sessions.is_eligible(snap["sessions"]["agents"]["Q07"], now=self.clock())[0])
        # Healthy unrelated assignment was never disrupted.
        self.assertEqual(snap["research"]["assignments"]["asgn-ok"]["status"], "active")
        # Recovery metrics moved!
        rec_m = eng.status()["harmony_metrics"]["recovery"]
        self.assertEqual(rec_m["recovery_success_rate"]["value"], 1.0)
        self.assertEqual(rec_m["steps_per_program"]["value"], 4.0)
        self.assertEqual(rec_m["compositions"]["count"], 1)
        self.assertEqual(rec_m["compositions"]["sequences"], ["retire_task+open_task+ask+pause_agent"])
        self.assertEqual(rec_m["program_failed"]["value"], 0.0)

    def test_replan_primitive_triggers_strategy_reassessment(self) -> None:
        self.add_agent("D1")
        self.submit("control.set_objective", {"objective": "Cut decode latency"})
        self.submit("research.propose_strategy", {
            "strategy_id": "s1", "bottleneck": "latency", "baseline": "100ms",
            "acceptance_checks": [
                {"check_id": "k1", "title": "Fast", "weight": 60, "is_final_review": False},
                {"check_id": "kf", "title": "Final", "weight": 40, "is_final_review": True},
            ],
            "branches": [],
        })
        self.submit("research.approve_strategy", {"strategy_id": "s1"})
        self.clock.advance(5)
        self.submit("research.open", {"task_id": "T0", "title": "Old", "objective": "Old"})
        self.submit("research.open", {"task_id": "T1", "title": "Dead", "objective": "Dead", "dependencies": ["T0"]})
        self.submit("research.retire_task", {"task_id": "T0", "reason": "gone"})

        def diag(_d: dict[str, Any]) -> str:
            return "RETIRE: T1 :: deadlocked\nREPLAN: Strategy assumptions no longer match hardware limits\n"

        eng = self.engine({"D1": diag, "C1": lambda _d: "Valid.\nACCEPT", "Q07": diag, "Q19": diag})
        self.clock.advance(5)
        eng.step()
        reasons = eng._reassessment_reasons(self.snap())
        self.assertTrue(any(r.startswith("incident:") for r in reasons), reasons)


class Zip10AuditRegressionTests(EngineHarness):
    def setUp(self) -> None:
        super().setUp()
        self.submit("control.set_objective", {"objective": "Cut decode latency"})
        self.submit("control.resume", {})

    def test_collective_specialist_team_does_not_trigger_capability_unavailable(self) -> None:
        self.add_agent("A_gpu", caps=["gpu"])
        self.add_agent("B_prof", caps=["profiling"])
        self.submit("research.open", {
            "task_id": "T-team", "title": "Joint", "objective": "Profile GPU kernel",
            "required_capabilities": ["gpu", "profiling"],
        })
        found = harmony.progress_watchdog(self.snap(), now=self.clock())
        self.assertEqual([a["issue_kind"] for a in found], [])

        # Missing capability everywhere STILL fires.
        self.submit("research.open", {
            "task_id": "T-miss", "title": "Missing", "objective": "Needs fpga",
            "required_capabilities": ["gpu", "fpga"],
        })
        found2 = harmony.progress_watchdog(self.snap(), now=self.clock())
        self.assertEqual([(a["issue_kind"], a["task_id"]) for a in found2], [("capability_unavailable", "T-miss")])
        self.assertIn("missing everywhere: ['fpga']", found2[0]["reason"])

        # Temporarily unavailable (on-hold agent) distinguishes from missing everywhere.
        self.submit("sessions.hold", {"agent_id": "B_prof", "seconds": 3600, "reason": "cooling down"})
        found3 = [a for a in harmony.progress_watchdog(self.snap(), now=self.clock()) if a.get("task_id") == "T-team"]
        self.assertEqual(len(found3), 1)
        self.assertIn("temporarily unavailable", found3[0]["reason"])

    def test_watchdog_catches_local_branch_paralysis_while_another_branch_advances(self) -> None:
        self.add_agent("Q07")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("research.open", {"task_id": "T-healthy", "title": "Healthy", "objective": "Fast branch"})
        self.submit("research.open", {"task_id": "T-stuck", "title": "Stuck", "objective": "Blocked branch"})
        # Advance 8000s, with a recent accepted review on T-healthy at 7500s resetting global progress.
        self.clock.advance(7400)
        self.submit("research.assign", {
            "task_id": "T-healthy", "assignment_id": "a1", "agent_id": "Q07",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })
        self.clock.advance(50)
        q07 = {"id": "Q07", "role": "quadron", "generation": 1, "project": "org1"}
        c1 = {"id": "C1", "role": "independent_critic", "generation": 1, "project": "org1"}
        self.rt.submit({"v": 1, "id": "res-h", "project": "org1", "actor": "Q07", "generation": 1,
                        "kind": "research.result", "at": self.clock().isoformat(),
                        "body": {"assignment_id": "a1", "result_id": "r-h", "status": "complete",
                                 "summary": "done", "evidence": ["bench:1"]}}, principal=q07)
        self.clock.advance(50)
        self.rt.submit({"v": 1, "id": "rev-h", "project": "org1", "actor": "C1", "generation": 1,
                        "kind": "research.review", "at": self.clock().isoformat(),
                        "body": {"review_id": "rv-h", "result_id": "r-h", "decision": "accept",
                                 "critique": "verified", "evidence": ["bench:1"]}}, principal=c1)
        self.clock.advance(500)
        # Global progress happened only 500s ago (< 7200s), yet T-stuck has been stalled for 8000s!
        found = [a for a in harmony.progress_watchdog(self.snap(), now=self.clock()) if a["issue_kind"] == "stagnation"]
        self.assertEqual([a.get("task_id") for a in found], ["T-stuck"])

    def test_progress_window_uses_running_time_gaps_and_family_medians(self) -> None:
        # Pause for 10 hours between progress events must NOT inflate the p75 gap.
        snap = self.snap()
        snap["dispatch"]["dispatches"] = {
            f"t{i}": {"dispatch_id": f"t{i}", "dispatch_kind": "task", "family": "gpu", "status": "replied",
                      "duration_s": 400, "closed_at": f"2026-12-08T10:0{i}:00+00:00", "context": {}}
            for i in range(3)
        }
        snap["dispatch"]["dispatches"].update({
            f"g{i}": {"dispatch_id": f"g{i}", "dispatch_kind": "task", "family": "cpu", "status": "replied",
                      "duration_s": 2000, "closed_at": f"2026-12-08T10:1{i}:00+00:00", "context": {}}
            for i in range(3)
        })
        w_gpu = adaptive.progress_window(snap, family="gpu")
        w_cpu = adaptive.progress_window(snap, family="cpu")
        self.assertLess(w_gpu["value"], w_cpu["value"])
        self.assertIn("family=gpu", w_gpu["basis"])

    def test_malformed_outer_json_never_extracts_nested_dict(self) -> None:
        malformed = '{"status": "failed", "notes": {"status": "complete", "summary": "nested"}'
        self.assertIsNone(_extract_json_block(malformed))
        fenced_malformed = '```json\n{"status": "failed", "inner": {"status": "complete"}\n```'
        self.assertIsNone(_extract_json_block(fenced_malformed))
        valid = '{"status": "complete", "summary": "ok"}'
        self.assertEqual(_extract_json_block(valid), {"status": "complete", "summary": "ok"})
        quad_out_malformed = 'QUAD-OUT\n{"status": "failed", "inner": {"status": "complete"}'
        self.assertIsNone(_extract_json_block(quad_out_malformed))

    def test_data_block_respects_outer_fences_and_requires_closing_fence(self) -> None:
        # DATA: inside an outer code block is content, never parsed as DATA!
        nested = 'Example format:\n~~~~markdown\nDATA:\n```json\n{"status": "failed"}\n```\n~~~~\nDONE'
        parsed = plain.parse("task", nested)
        self.assertEqual(parsed["status"], "complete")
        self.assertNotIn("_issues", parsed)
        # Missing closing fence on DATA: must raise an explicit issue.
        unclosed = 'Finished.\nDATA:\n```json\n{"claim": "x"}\nDONE'
        parsed2 = plain.parse("task", unclosed)
        self.assertTrue(any("closing" in iss for iss in (parsed2.get("_issues") or [])), parsed2)

    def test_metrics_counts_timeouts_in_first_pass_and_enforces_min_samples(self) -> None:
        snap = {
            "dispatch": {
                "dispatches": {
                    "d1": {"dispatch_id": "d1", "dispatch_kind": "task", "status": "replied",
                           "closed_at": "2026-12-08T10:01:00+00:00", "context": {}},
                    "d2": {"dispatch_id": "d2", "dispatch_kind": "task", "status": "timed_out",
                           "closed_at": "2026-12-08T10:02:00+00:00", "context": {}},
                }
            }
        }
        inter = metrics.interaction(snap)
        # Timed-out dispatch counts in first_pass_rate denominator (1/2 = 0.5), never hidden as 1.0!
        self.assertEqual(inter["first_pass_rate"]["value"], 0.5)
        self.assertEqual(inter["first_pass_rate"]["n"], 2)
        # Insufficient samples (< min_n=5): ok is None and sufficient_samples is False.
        self.assertIsNone(inter["first_pass_rate"]["ok"])
        self.assertFalse(inter["first_pass_rate"]["sufficient_samples"])


if __name__ == "__main__":
    unittest.main()
