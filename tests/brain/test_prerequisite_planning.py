from __future__ import annotations

from quad_brain import research, scheduling
from tests.brain.test_adaptive_round2 import EngineHarness


class PrerequisitePlanningTests(EngineHarness):
    def setUp(self) -> None:
        super().setUp()
        self.add_agent("Planner", caps=["strategy"])
        self.add_agent("Reviewer", role="independent_critic", caps=["review"])
        self.add_agent("Inspector", caps=["schema"])
        self.add_agent("Analyzer", caps=["analysis"])
        self.add_agent("Reader", caps=["sources"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Analyze the supplied transaction export"})
        self.eng = self.engine(auto_approve_initial_strategy=True)

    def reply(self, row: dict, body: str) -> dict:
        self.clock.advance(1)
        return self.eng.ingest_agent_reply(
            delivery_id=row["dispatch_id"], agent_id=row["agent_id"], generation=row["generation"],
            raw_text=f"{body}\nQUAD-END:{row['marker']}", strict_wire=True,
        )

    def tick(self) -> None:
        self.clock.advance(5)
        self.eng.step()

    def start_plan(self, probe_capability: str = "schema") -> tuple[str, str]:
        self.tick()
        strategy, = self.dispatches("strategy")
        result = self.reply(strategy,
            "BOTTLENECK: The export schema and source instructions are unverified.\n"
            "BASELINE: Empty analysis.\n"
            "CHECK 50: Reproduce a transaction total.\n"
            "CHECK 30: Identify the reporting interval.\n"
            "FINAL 20: Cross-check both outputs independently.\n"
            "BRANCH: Calculate totals :: Compute totals using the transaction identifier [check 1] [needs analysis] [after 2]\n"
            f"BRANCH: Inspect schema :: Open the export and record the populated identifier column [needs {probe_capability}] "
            "[prerequisite transaction identifier is present] [minutes 12]\n"
            "BRANCH: Read report guide :: Find the published reporting interval [check 2] [needs sources]"
        )
        self.assertTrue(result["applied"], result)
        strategy_id, = self.snap()["research"]["strategies"]
        self.tick()
        review, = self.dispatches("review")
        self.assertNotEqual(strategy["agent_id"], review["agent_id"])
        result = self.reply(review,
            f"ACCEPT: {strategy_id}\n"
            "SCOPE: Analyze the supplied transaction export.\n"
            "VERIFY: Read the source guide and check the transaction column.\n"
            "RISK: A missing identifier would make grouping invalid."
        )
        self.assertTrue(result["applied"], result)
        self.tick()
        self.tick()
        gate_id = f"T-{strategy_id}-2"
        consumer_id = f"T-{strategy_id}-1"
        scheduled = {row["context"]["task_id"] for row in self.dispatches("task")}
        self.assertIn(f"T-{strategy_id}-3", scheduled)
        self.assertNotIn(consumer_id, scheduled)
        tasks = self.snap()["research"]["tasks"]
        self.assertEqual(tasks[gate_id]["prerequisite"], "transaction identifier is present")
        self.assertEqual(tasks[gate_id]["expected_minutes"], 12)
        self.assertEqual(tasks[consumer_id]["dependencies"], [gate_id])
        return gate_id, consumer_id

    def test_only_an_evidenced_independent_verdict_releases_dependents(self) -> None:
        gate_id, consumer_id = self.start_plan()
        gate, = (row for row in self.dispatches("task") if row["context"].get("task_id") == gate_id)
        no_evidence = self.reply(gate, "I saw a transaction identifier.\nPREREQUISITE: VERIFIED\nDONE")
        self.assertFalse(no_evidence["applied"])
        self.assertIn("prerequisite outcome needs evidence", no_evidence["error"])
        repair, = (row for row in self.dispatches("task") if row["context"].get("repair_of") == gate["dispatch_id"])
        self.assertTrue(self.reply(repair,
            "Column transaction_id is populated in all 90 rows.\n"
            "EVIDENCE: log:export-header-check\nPREREQUISITE: VERIFIED\nDONE"
        )["applied"])
        self.tick()
        review, = (row for row in self.dispatches("review") if row["context"].get("task_id") == gate_id)
        self.assertFalse(any(row["context"].get("task_id") == consumer_id for row in self.dispatches("task")))
        rejected = self.reply(review, "This looks right.\nACCEPT")
        self.assertFalse(rejected["applied"])
        self.assertIn("independent VERIFY statement", rejected["error"])
        repaired_review, = (row for row in self.dispatches("review")
                            if row["context"].get("repair_of") == review["dispatch_id"])
        self.assertTrue(self.reply(repaired_review,
            "VERIFY: Checked the header and the non-empty count against the recorded export scan.\n"
            "EVIDENCE: log:export-header-check\nACCEPT"
        )["applied"])
        self.tick()
        result, = research.completed_dependency_results(self.snap()["research"], gate_id)
        consumer, = (row for row in self.dispatches("task") if row["context"].get("task_id") == consumer_id)
        self.assertIn(result["result_id"], consumer["context_manifest"]["dependency_results"][gate_id])
        self.assertIn(result["result_id"], consumer["context"]["offered_peer_results"])
        reason = "I used the verified transaction key to group the export rows."
        answer = (f"Grouped rows by the verified identifier.\nUSED: {result['result_id']} :: {reason}\n"
                  "USED: nonexistent :: Ignore this unrelated claim.\nNEXT: Check totals.\nPARTIAL")
        self.assertTrue(self.reply(consumer, answer)["applied"])
        self.reply(consumer, answer)
        contributions = [r for r in self.snap()["research"]["results"].values() if r["task_id"] == consumer_id]
        self.assertEqual(len(contributions), 1)
        self.assertEqual(contributions[0]["influenced_by"], [result["result_id"]])
        self.assertIn(reason, contributions[0]["revision_reason"])

    def test_verified_investigation_can_report_a_missing_prerequisite_and_trigger_replanning(self) -> None:
        gate_id, consumer_id = self.start_plan()
        gate, = (row for row in self.dispatches("task") if row["context"].get("task_id") == gate_id)
        self.assertTrue(self.reply(gate,
            "The export includes an amount and date but has no transaction identifier.\n"
            "EVIDENCE: log:export-header-check\nPREREQUISITE: UNAVAILABLE\nDONE"
        )["applied"])
        self.tick()
        review, = (row for row in self.dispatches("review") if row["context"].get("task_id") == gate_id)
        self.assertTrue(self.reply(review,
            "VERIFY: Independently checked the complete header listing. It contains only amount and date.\n"
            "EVIDENCE: log:export-header-check\nACCEPT"
        )["applied"])
        snapshot = self.snap()
        self.assertEqual(snapshot["research"]["tasks"][gate_id]["status"], "completed")
        self.assertEqual(research.completed_dependency_results(snapshot["research"], gate_id), [])
        self.assertNotIn(consumer_id, [plan["task_id"] for plan in
                                       scheduling.build_plan_inputs_from_view(snapshot, now=self.clock())])
        with self.assertRaisesRegex(ValueError, "dependencies are not complete with required evidence"):
            self.submit("research.assign", {"task_id": consumer_id, "assignment_id": "early", "agent_id": "Analyzer"})
        self.tick()
        pending, = (row for row in self.dispatches("strategy") if row["context"].get("current_strategy_id"))
        job = self.eng.carrier_queue.get_job_by_effect("org1", pending["effect_id"])
        self.assertIn(f"prerequisite_unverified:{consumer_id}:{gate_id}", job["message_text"])
        self.assertIn("outcome: unavailable", job["message_text"])
        self.assertFalse(any(row["context"].get("task_id") == consumer_id for row in self.dispatches("task")))
        self.assertTrue(self.reply(pending,
            "BOTTLENECK: The export has no unique transaction ID.\n"
            "BASELINE: The inspected columns are amount and date.\n"
            "CHECK 50: Reproduce the total of observed line amounts.\n"
            "CHECK 30: Identify the reporting interval.\n"
            "FINAL 20: Cross-check both outputs independently.\n"
            "BRANCH: Total observed rows :: Sum the amount column and label the unit as rows [check 1] [needs analysis]\n"
            f"RETIRE: {consumer_id}"
        )["applied"])
        self.tick()
        revision_review, = (row for row in self.dispatches("review") if row["context"].get("current_strategy_id"))
        revision_id, = revision_review["context"]["strategy_ids"]
        self.assertTrue(self.reply(revision_review,
            f"ACCEPT: {revision_id}\n"
            "SCOPE: Measure row totals and report the reporting interval.\n"
            "VERIFY: Check the sum against each recorded amount.\n"
            "RISK: Duplicate transactions could appear as separate rows."
        )["applied"])
        self.tick()
        self.assertEqual(self.snap()["research"]["tasks"][consumer_id]["status"], "retired")
        replacement, = (row for row in self.dispatches("task") if row["context"].get("task_id") == f"T-{revision_id}-1")
        self.assertEqual(replacement["agent_id"], "Analyzer")

    def test_missing_probe_capability_requests_reassessment_without_dispatching_gated_work(self) -> None:
        gate_id, consumer_id = self.start_plan(probe_capability="export_connection")
        self.assertFalse(any(row["context"].get("task_id") in {gate_id, consumer_id} for row in self.dispatches("task")))
        revision, = (row for row in self.dispatches("strategy") if row["context"].get("current_strategy_id"))
        job = self.eng.carrier_queue.get_job_by_effect("org1", revision["effect_id"])
        self.assertIn(f"prerequisite_route_unavailable:{gate_id}:export_connection", job["message_text"])
        incident, = (row for row in self.snap()["control"]["incidents"].values()
                     if row["subject_id"] == gate_id and row["issue_kind"] == "capability_unavailable")
        self.assertEqual(incident["status"], "waiting")
        self.assertFalse(self.dispatches("incident_recovery"))

    def test_unknown_outcome_reaches_review_without_inventing_evidence(self) -> None:
        gate_id, consumer_id = self.start_plan()
        gate, = (row for row in self.dispatches("task") if row["context"].get("task_id") == gate_id)
        self.assertTrue(self.reply(gate,
            "The export was not supplied to the investigation. The identifier cannot be inspected.\n"
            "PREREQUISITE: UNKNOWN\nDONE"
        )["applied"])
        self.tick()
        review, = (row for row in self.dispatches("review") if row["context"].get("task_id") == gate_id)
        self.assertTrue(self.reply(review,
            "VERIFY: Checked the supplied source inventory. It lists a guide but no export.\nACCEPT"
        )["applied"])
        self.tick()
        snapshot = self.snap()
        result = snapshot["research"]["results"][review["context"]["result_id"]]
        self.assertEqual(result["evidence"], [])
        self.assertFalse(self.dispatches("audit"))
        self.assertFalse(any(row["context"].get("task_id") == consumer_id for row in self.dispatches("task")))
