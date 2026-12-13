from __future__ import annotations

import unittest

from quad_brain import control, harmony


class HarmonyReliabilityPrimitiveTests(unittest.TestCase):
    def test_manifest_is_versioned_hashed_and_fails_closed_on_drift(self) -> None:
        snapshot = {
            "control": {"epoch": 3, "objective_revision": 2, "objective": "Ship reliable result"},
            "research": {"criteria_revision": 4, "active_strategy_id": "S1",
                         "strategies": {"S1": {"assumptions": ["input stable"]}}},
            "sessions": {"agents": {"A": {"generation": 2}}},
            "knowledge": {"claims": {"C1": {"current_revision": 3}}, "retractions": {}},
        }
        manifest = harmony.build_context_manifest(
            snapshot, agent_id="A", dispatch_kind="task", context_meta={"task_id": "T1"},
        )
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertTrue(harmony.check_context_freshness(snapshot, manifest)["fresh"])
        forged = {**manifest, "objective_revision": 99}
        self.assertFalse(harmony.check_context_freshness(snapshot, forged)["fresh"])
        self.assertFalse(harmony.check_context_freshness(snapshot, None)["fresh"])

    def test_semantic_ack_is_tiered_and_volunteered_bindings_cannot_contradict(self) -> None:
        manifest = {"objective_revision": 2, "task_id": "T1", "active_strategy_id": "S1"}
        ctx = {"task_id": "T1"}
        # Standard work: identifiers are bound by the dispatch record, not echoed by the agent.
        self.assertTrue(harmony.verify_semantic_commitment("task", {}, ctx, manifest)[0])
        # ...but whatever the agent does volunteer must agree with its assignment.
        self.assertFalse(harmony.verify_semantic_commitment("task", {"commitment": {"task_id": "T9"}}, ctx, manifest)[0])
        self.assertFalse(harmony.verify_semantic_commitment("task", {"commitment": {"objective_revision": 1}}, ctx, manifest)[0])
        self.assertFalse(harmony.verify_semantic_commitment("task", {"semantic_ack": {"task_id": "T9"}}, ctx, manifest)[0])
        self.assertFalse(harmony.verify_semantic_commitment("task", {"semantic_ack": "ok"}, ctx, manifest)[0])
        # High-risk acceptances need a comprehension ACK; rejections and proposals do not.
        final_ctx = {"final_check_id": "KF", "result_id": "R1"}
        self.assertFalse(harmony.verify_semantic_commitment("review", {"decision": "accept"}, final_ctx, manifest)[0])
        self.assertTrue(harmony.verify_semantic_commitment("review", {"decision": "revise", "critique": "x"}, final_ctx, manifest)[0])
        self.assertTrue(harmony.verify_semantic_commitment("strategy", {"acceptance_checks": []}, {}, manifest)[0])
        self.assertFalse(harmony.verify_semantic_commitment("task", {"experiment_job": {"command": ["x"]}}, ctx, manifest)[0])
        base = {
            "semantic_ack": {"objective_revision": 2, "task_id": "T1",
                              "scope": "Measure throughput under the assigned baseline",
                              "constraints_acknowledged": True},
            "commitment": {"objective_revision": 2, "task_id": "T1", "strategy_id": "S1"},
        }
        self.assertTrue(harmony.verify_semantic_commitment("task", base, ctx, manifest)[0])
        high_ctx = {"task_id": "T1", "team_size": 2}
        self.assertFalse(harmony.verify_semantic_commitment("task", base, high_ctx, manifest)[0])
        high = {**base, "semantic_ack": {**base["semantic_ack"], "risk_acknowledged": True,
                 "verification_plan": "Repeat the measurement independently",
                 "failure_mode": "Baseline drift invalidates the comparison"}}
        self.assertTrue(harmony.verify_semantic_commitment("task", high, high_ctx, manifest)[0])

    def test_evidence_requires_existing_namespaced_project_references(self) -> None:
        snapshot = {"knowledge": {"claims": {"C1": {}}, "evidence": {}}, "research": {"results": {}}, "artifacts": {"items": {}}}
        self.assertTrue(harmony.validate_evidence_entries(snapshot, ["claim:C1"])[0])
        self.assertFalse(harmony.validate_evidence_entries(snapshot, ["claim:missing"])[0])
        self.assertFalse(harmony.validate_evidence_entries(snapshot, ["freeform assertion"])[0])

    def test_common_ground_only_counts_incorporated_and_incidents_have_bounded_transitions(self) -> None:
        state = control.initial_state()
        principal = {"id": "owner", "role": "owner", "generation": 1, "project": "p"}
        def apply(kind: str, body: dict) -> None:
            nonlocal state
            facts = control.decide({"control": state}, {"kind": kind, "body": body, "principal": principal, "at": "2026-12-08T00:00:00+00:00"})
            for fact in facts:
                state = control.reduce(state, {**fact, "at": "2026-12-08T00:00:00+00:00"})

        with self.assertRaises(ValueError):
            apply("control.common_ground_transition", {"agent_id": "A", "message_id": "m1", "stage": "incorporated", "evidence_ref": "proof:1"})
        for stage, evidence in (("sent", None), ("received", None), ("verified", "review:r1"), ("incorporated", "review:r2")):
            body = {"agent_id": "A", "message_id": "m1", "stage": stage, "critical": True}
            if evidence:
                body["evidence_ref"] = evidence
            apply("control.common_ground_transition", body)
        cursor = harmony.common_ground_cursor({"control": state}, agent_id="A")
        self.assertEqual(cursor["incorporated_message_ids"], ["m1"])
        self.assertEqual(cursor["critical_pending"], [])

        record = {"id": "inc-1", "issue_kind": "stale_progress", "severity": "high",
                  "subject_type": "task", "subject_id": "T1", "summary": "Task stalled",
                  "evidence_refs": [], "recovery_budget": 1}
        apply("control.incident_upsert", {"incident": record})
        apply("control.incident_transition", {"incident_id": "inc-1", "status": "recovering", "action": "probe"})
        with self.assertRaises(ValueError):
            apply("control.incident_transition", {"incident_id": "inc-1", "status": "recovering", "action": "retry"})
        self.assertEqual(state["incidents"]["inc-1"]["attempts"], 1)


if __name__ == "__main__":
    unittest.main()
