"""Product-path regressions for bounded idle initiative and assignment authority."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from quad_brain import plain
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import ContractError, QuadOrganizationEngine, _extract_json_block, _json_shaped
from tests.brain.test_adaptive_round2 import EngineHarness


class WorkspaceTests(EngineHarness):
    def test_default_quadron_prompt_focuses_on_evidence_without_a_minute_target(self):
        self.add_agent("Q-deep")
        self.submit("control.resume", {})
        self.submit("research.open", {
            "task_id": "T-deep", "title": "Reproduce the comparison",
            "objective": "Recompute both methods on a common baseline and investigate divergent results",
        })
        engine = self.engine()
        engine._step_schedule_and_dispatch([])
        delivery, = self.dispatches("task")
        job = engine.carrier_queue.get_job_by_effect("org1", delivery["effect_id"])
        prompt = job["message_text"]
        self.assertIn("Cross-check important claims", prompt)
        self.assertIn("write runnable code and execute a reproducible test", prompt)
        self.assertIn("Quadron chats run outside the owner's computer", prompt)
        self.assertNotIn("Estimated useful work is about", prompt)
        self.assertEqual(delivery["parameters"]["work_estimate"]["expected_seconds"], 900)

    def test_capacity_instruction_uses_selected_team_not_configured_ceiling(self):
        engine = self.engine()
        engine.ports["quadron_parallel_target"] = 47
        control = {"objective_revision": 1, "launch_intent": {
            "status": "completed", "objective_revision": 1, "counts": {"quadron": 50},
        }}
        note = engine._quadron_capacity_instruction({"control": control})
        self.assertIn("60%", note)
        self.assertIn("30 of 50", note)
        self.assertIn("confirmed in-progress turns", note)

    def test_default_capacity_floor_follows_the_project_roster(self):
        engine = self.engine()
        self.assertEqual(engine._quadron_target(self.snap()), 0)
        for idx in range(20):
            self.add_agent(f"Q{idx + 1:02d}")
        snapshot = self.snap()
        snapshot["sessions"]["agents"]["Q01"]["activity"] = "working"
        self.assertEqual(engine._quadron_target(snapshot), 12)
        self.assertIn("12 of 20", engine._quadron_capacity_instruction(snapshot))

    def test_quadron_target_requests_new_branch_supply_and_keeps_short_coordination_local(self):
        self.add_agent("Q-one")
        self.add_agent("Q-two")
        self.submit("control.set_objective", {"objective": "Compare independent scheduler failure modes"})
        self.submit("control.resume", {})
        engine = self.engine()
        engine.ports["quadron_parallel_target"] = 2
        self.assertTrue(any(reason.startswith("quadron_work_supply:2:") for reason in engine._reassessment_reasons(self.snap())))
        with self.assertRaisesRegex(PermissionError, "short coordination"):
            engine._dispatch_to_agent(self.snap(), agent_id="Q-one", role="quadron", subject="incident",
                                      instruction="diagnose", dispatch_kind="incident_recovery", context_meta={})
        self.assertEqual(self.dispatches("incident_recovery"), [])
        for task_id in ("T-one", "T-two"):
            self.submit("research.open", {"task_id": task_id, "title": task_id, "objective": f"Test {task_id}"})
        self.assertFalse(any(reason.startswith("quadron_work_supply:") for reason in engine._reassessment_reasons(self.snap())))
        with self.assertRaisesRegex(ValueError, "keep existing task T-one"):
            engine._validate_parallel_branches([{"title": " t-ONE "}], self.snap()["research"]["tasks"], set())

    def test_work_supply_changes_only_after_distinct_work_or_roster_progress(self):
        for aid in ("Q-one", "Q-two", "Q-three"):
            self.add_agent(aid)
        self.add_agent("L-probe", caps=["research", "execute_local"])
        self.submit("control.set_objective", {"objective": "Reproduce a scheduler result independently"})
        self.submit("control.resume", {})
        engine = self.engine({"L-probe": lambda _: ""})
        engine.ports["quadron_parallel_target"] = 4
        for tid, title, caps in (("base", "Latency", ["research"]), ("duplicate", " LATENCY ", ["research"]),
                                 ("local", "Run executable", ["execute_local"])):
            self.submit("research.open", {"task_id": tid, "title": title, "objective": f"Compare {tid}",
                                          "required_capabilities": caps})
        self.submit("research.open", {"record_type": "opportunity", "opportunity_id": "O1", "title": "Independent trials",
                                     "objective": "Compare candidate benchmark sources"})
        replica = {"title": "Latency", "objective": "Compare a separate dataset", "branch_id": "replica",
                   "approach": "Independent dataset B"}
        engine._validate_parallel_branches([replica], self.snap()["research"]["tasks"], set())
        self.submit("research.open", {**replica, "task_id": "replica", "opportunity_id": "O1"})
        snap = self.snap()
        supply = engine._quadron_work_supply(snap, 4)
        self.assertEqual((supply["ready_quadron"], supply["effective_target"], supply["quadron"], supply["local"]),
                         (3, 3, 2, 1))
        reason, = (r for r in engine._reassessment_reasons(snap) if r.startswith("quadron_work_supply:"))
        material = engine._strategy_material(snap, reasons=[reason], same_rounds=[], current_id=None)
        self.assertIn("2 Quadron, 1 local", material)

        snap["dispatch"]["dispatches"]["last-strategy"] = {
            "dispatch_kind": "strategy", "status": "replied", "actions": ["strategy_kept:S1"],
            "context": {"strategy_round": 1, "objective_revision": 1}, "parameters": {"reasons": [reason]},
        }
        tasks = snap["research"]["tasks"]
        tasks["another-duplicate"] = {**tasks["duplicate"], "id": "another-duplicate", "objective": "same work restated"}
        self.assertFalse(any(r.startswith("quadron_work_supply:") for r in engine._reassessment_reasons(snap)))

        tasks["replica"]["status"] = "awaiting_review"
        changed, = (r for r in engine._reassessment_reasons(snap) if r.startswith("quadron_work_supply:"))
        self.assertNotEqual(reason, changed)
        snap["sessions"]["agents"].pop("Q-three")
        roster_changed, = (r for r in engine._reassessment_reasons(snap) if r.startswith("quadron_work_supply:"))
        self.assertNotEqual(changed, roster_changed)

    def test_duplicate_plain_peer_messages_publish_once(self):
        sender = self.add_agent("Q-from")
        self.add_agent("Q-to")
        self.submit("control.resume", {})
        engine = self.engine()
        payload = plain.parse("task", "DONE\nSAY: Q-to :: 13 ms at batch 1; verify result:R-17.\n"
                              "SAY: Q-to :: 13 ms at batch 1; verify result:R-17.", {})
        actions = []
        engine._apply_peer_messages(self.snap(), sender, "test-peer", payload, actions)
        self.assertEqual(len(actions), 1)
        message, = self.snap()["signals"]["messages"].values()
        self.assertEqual(message["content"]["text"], "13 ms at batch 1; verify result:R-17.")

    def test_audit_waits_for_research_turn_without_enqueuing_duplicates(self):
        self.add_agent("Q-working")
        self.submit("control.set_objective", {"objective": "Measure reproducibility"})
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-open", "title": "Verify latency",
                                     "objective": "Collect a matched baseline"})
        engine = self.engine()
        engine._step_schedule_and_dispatch([])
        assigned = self.dispatches("task")[0]["context"]["assignment_id"]
        engine._open_one_audit(self.snap(), {"assignment_id": assigned, "agent_id": "Q-working",
                               "issue_kind": "repeated_work", "severity": "hard"}, set(), str, set(), 0, [])
        for _ in range(3):
            engine._reask_open_audits([])
        self.assertEqual(self.dispatches("audit"), [])
        self.assertEqual(len(self.snap()["supervision"]["audits"]), 1)

    def test_revised_strategy_carries_forward_persisted_independent_review(self):
        self.submit("control.set_objective", {"objective": "Repeat the latency benchmark"})
        engine = self.engine()
        review = {"dispatch_kind": "review", "summary": "Compare identical input and output token counts.",
                  "actions": ["review_recorded:strategy-r1:revise", "strategy_not_selected:r1"]}
        material = engine._strategy_material(self.snap(), reasons=["initial"], same_rounds=[{"reviews": [review]}],
                                             current_id=None)
        self.assertIn(review["summary"], material)
        self.assertIn("Address every applicable point", material)

    def test_live_quadron_gets_primary_research_and_never_a_short_workspace_offer(self):
        self.add_agent("Q-deep")
        self.submit("control.set_objective", {"objective": "Evaluate scheduling alternatives"})
        self.submit("control.resume", {})
        self.submit("research.open", {
            "task_id": "T-deep", "title": "Compare two scheduling approaches",
            "objective": "Reproduce the burst-traffic benchmark under equivalent conditions",
            "require_independent_review": True,
        })
        engine = self.engine(enable_workspace=True)
        engine._step_workspace(self.snap(), [])
        self.assertEqual(self.dispatches("workspace"), [])
        engine._step_schedule_and_dispatch([])
        record, = self.dispatches("task")
        self.assertTrue(record["context"]["deep_research"])
        job = engine.carrier_queue.get_job_by_effect("org1", record["effect_id"])
        self.assertNotIn("Estimated useful work is about", job["message_text"])
        self.assertEqual(record["parameters"]["work_estimate"]["expected_seconds"], 900)
        marker = job["marker"]
        payload = plain.parse("task", "Try both approaches.\nDONE", record["context"])
        with self.assertRaisesRegex(ContractError, "COMPARE"):
            engine._validate_contract("task", payload, record["context"], snapshot=self.snap())
        verified = plain.parse("task", "COMPARE: A sustained 11 qps vs B at 9 qps in the same test.\n"
                               "FALSIFY: Repeat with the same burst profile; a median below B overturns the result.\n"
                               "EVIDENCE: https://example.com/fixture\nDONE", record["context"])
        engine._validate_contract("task", verified, record["context"], snapshot=self.snap())
        self.assertTrue(marker)
        with self.assertRaisesRegex(ContractError, "VERIFY"):
            QuadOrganizationEngine._validate_contract("review", {"decision": "accept"},
                                                       {"deep_research_review": True}, snapshot=self.snap())
        QuadOrganizationEngine._validate_contract("task", {"status": "blocked"},
                                                   record["context"], snapshot=self.snap())

    def test_idle_agent_proposes_without_assignment_and_restart_does_not_reoffer(self):
        agent = self.add_agent("Q-idle")
        self.submit("control.set_objective", {"objective": "Find why research handoffs stall"})
        self.submit("control.resume", {})
        seen = []

        def reply(record):
            if record["dispatch_kind"] == "workspace":
                self.assertNotIn("CLAIM:", record["wire_text"])
                seen.append(record["agent_id"])
                return "PROPOSE: Compare handoffs :: Compare receipt failures before and after restart"
            return "PASS"

        for _ in range(2):
            self.engine({agent["id"]: reply}, enable_workspace=True).step()
            self.clock.advance(5)
        self.assertEqual(seen, [agent["id"]])
        task = next(task for task in self.snap()["research"]["tasks"].values() if task.get("proposed_by"))
        self.assertEqual(task["title"], "Compare handoffs")
        self.assertEqual(task["proposed_by"], agent["id"])

    def test_claim_uses_normal_task_dispatch(self):
        self.add_agent("Q-idle")
        self.submit("control.set_objective", {"objective": "Review handoffs"})
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-hand", "title": "Review", "objective": "Read the trace"})
        saw = []

        def reply(record):
            saw.append(record["dispatch_kind"])
            if record["dispatch_kind"] == "workspace":
                return "CLAIM: T-hand"
            return "DONE: Read the trace"

        self.engine({"Q-idle": reply}, enable_workspace=True).step()
        assignment = next(iter(self.snap()["research"]["assignments"].values()))
        self.assertEqual(assignment["origin"], "workspace")
        self.assertEqual(assignment["agent_id"], "Q-idle")
        self.assertIn("task", saw)

    def test_workspace_offers_distinct_tasks_to_idle_agents_once(self):
        agents = [self.add_agent(name)["id"] for name in ("Q-one", "Q-two", "Q-three")]
        self.submit("control.set_objective", {"objective": "Validate two distinct handoff stages"})
        self.submit("control.resume", {})
        for task_id in ("T-first", "T-second"):
            self.submit("research.open", {"task_id": task_id, "title": task_id, "objective": f"Measure {task_id}"})
        observed = []

        def reply(record):
            if record["dispatch_kind"] == "workspace":
                observed.append((record["agent_id"], tuple(record["context_meta"]["claim_options"])))
            return "PASS"

        for _ in range(2):
            restarted = self.engine({agent: reply for agent in agents}, enable_workspace=True)
            restarted._step_workspace(self.snap(), [])
            self.clock.advance(5)
        self.assertEqual(len(observed), 2)
        self.assertEqual(len({agent for agent, _ in observed}), 2)
        self.assertEqual({options for _, options in observed}, {("T-first",), ("T-second",)})

    def test_claim_and_dispatcher_assignment_have_one_winner(self):
        agent = self.add_agent("Q-claim")
        self.add_agent("Q-other")
        self.submit("control.set_objective", {"objective": "Review handoffs"})
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-hand", "title": "Review", "objective": "Read the trace"})
        assign = {"task_id": "T-hand", "assignment_id": "scheduled", "agent_id": "Q-other"}
        with self.assertRaises(PermissionError):
            self.submit("research.assign", assign, agent)
        control = self.snap()["control"]
        claim = {**assign, "assignment_id": "claimed", "epoch": control["epoch"],
                 "objective_revision": control["objective_revision"], "strategy_id": None,
                 "lease_until": (self.clock() + timedelta(minutes=10)).isoformat()}

        def attempt(kind, body, principal):
            try:
                return bool(self.submit(kind, body, principal))
            except ValueError:
                return False

        with ThreadPoolExecutor(max_workers=2) as executor:
            scheduled = executor.submit(attempt, "research.assign", assign, self.owner)
            claimed = executor.submit(attempt, "research.claim", claim, agent)
            self.assertEqual(sum((scheduled.result(), claimed.result())), 1)
        records = self.snap()["research"]["assignments"]
        if "claimed" in records:
            self.assertEqual(records["claimed"]["agent_id"], "Q-claim")


    def test_delegation_is_an_offer_until_the_recipient_claims(self):
        sender = self.add_agent("Q-sender")
        recipient = self.add_agent("Q-recipient")
        self.submit("control.set_objective", {"objective": "Review handoffs"})
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-hand", "title": "Review", "objective": "Read the trace",
                                      "proposed_by": sender["id"], "delegate_to": recipient["id"]})
        seen = []

        def answer(record):
            if record["dispatch_kind"] == "workspace":
                saw_assignment = bool(self.snap()["research"]["assignments"])
                seen.append((record["agent_id"], saw_assignment))
                return "CLAIM: T-hand"
            return "DONE: Trace inspected"

        self.engine({sender["id"]: answer, recipient["id"]: answer}, enable_workspace=True).step()
        self.assertEqual(seen, [(recipient["id"], False)])
        self.assertEqual(next(iter(self.snap()["research"]["assignments"].values()))["agent_id"], recipient["id"])

    def test_wrong_generation_reply_cannot_close_current_dispatch(self):
        self.add_agent("Q-carrier")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-hand", "title": "Review", "objective": "Read the trace"})
        engine = self.engine(carrier_queue=LiveCarrierQueue(self.rt.db_path, clock=self.clock))
        engine.step()
        sent = self.dispatches("task")[0]
        wrong = engine.ingest_agent_reply(delivery_id=sent["dispatch_id"], agent_id="Q-carrier", generation=2,
                                         raw_text="DONE: wrong generation")
        self.assertEqual(wrong["reason"], "stale_generation_ignored")
        self.assertEqual(self.dispatches("task")[0]["status"], "open")

    def test_canary_budget_persists_and_queued_carrier_expires_before_handoff(self):
        self.add_agent("Q-carrier")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-hand", "title": "Review", "objective": "Read the trace"})
        until = self.clock() + timedelta(seconds=60)
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        first = self.engine(carrier_queue=queue, canary_turn_limit=1, canary_until=until)
        first.step()
        self.assertEqual(first.status()["canary"]["turns_reserved"], 1)
        self.clock.advance(61)
        self.assertIsNone(queue.claim_next("org1", carrier_id="carrier"))
        self.assertEqual(queue.list_jobs("org1")[0]["outcome"], "PRE_SEND_GATE:canary_deadline_expired")
        self.submit("research.open", {"task_id": "T-new", "title": "New", "objective": "Read another trace"})
        self.engine(carrier_queue=queue).step()
        self.assertEqual(self.snap()["dispatch"]["canary_turns"], 1)


def test_structured_example_inside_fence_does_not_become_intent():
    example = 'Example:\n~~~text\nQUAD-OUT\n{"status":"failed"}\n~~~\nDONE: finished'
    assert not _json_shaped(example)
    assert _extract_json_block(example) is None
    assert _extract_json_block('{"status":"failed","status":"complete"}') is None
    assert _extract_json_block('QUAD-OUT v1\n{"status":"complete"}') == {"status": "complete"}
