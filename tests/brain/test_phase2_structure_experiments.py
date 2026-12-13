from __future__ import annotations

import hashlib
import json
import unittest

from quad_brain import learning, scheduling
from quad_brain.harmony_evidence import verified_structure_outcome
from quad_brain.ui.composition import compose_profile
from tests.brain.test_adaptive_round2 import EngineHarness


class Phase2StructureExperimentTests(unittest.TestCase):
    def setUp(self):
        self.alternatives = [
            {"id": "solo-a", "kind": "solo", "value": 10, "p_low": .7, "resource_cost": 1, "cost_basis": "metered tokens"},
            {"id": "team-ab", "kind": "team", "value": 10, "p_low": .9, "resource_cost": 2, "cost_basis": "metered tokens"},
        ]

    def test_shadow_persists_proposal_but_uses_solo_and_sparse_canary_falls_back(self):
        shadow = scheduling.select_structure_experiment(self.alternatives, experiment_id="e1")
        self.assertEqual(shadow["proposed"]["id"], "team-ab")
        self.assertEqual(shadow["chosen"]["id"], "solo-a")
        self.assertTrue(shadow["selection_record"]["selected_before_outcome"])
        canary = scheduling.select_structure_experiment(
            self.alternatives, experiment_id="e2", shadow=False, canary_enabled=True,
        )
        self.assertEqual(canary["chosen"]["id"], "solo-a")
        self.assertEqual(canary["reason"], "sparse_evidence_solo_fallback")
        negative = scheduling.select_structure_experiment(
            self.alternatives, experiment_id="e2b", shadow=False, canary_enabled=True,
            outcome_history=[{"verified": True, "paired_count": 3, "mean_net_delta": -0.2}],
        )
        self.assertEqual(negative["chosen"]["id"], "solo-a")

    def test_verified_paired_outcomes_retain_negative_collaboration_signal(self):
        outcomes = [{
            "pair_id": "pair-1",
            "solo": {"accepted": True, "resource_cost": 1.0},
            "team": {"accepted": False, "resource_cost": 4.0},
        }]
        statement = {
            "project": "p", "experiment_id": "e3", "recorder": "runner",
            "independent_verifier": "reviewer", "outcomes": outcomes,
        }
        payload = json.dumps(statement, sort_keys=True, separators=(",", ":")).encode()
        ref = {"id": "attestation", "project": "p", "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
        state = learning.record_structure_outcomes(
            learning.initial_state(), project="p", selection={"experiment_id": "e3", "proposed_id": "team-ab"},
            outcomes=outcomes, verification_ref=ref, trusted_evidence_resolver=lambda _ref: payload,
        )
        result = state["structure_experiments"][0]
        self.assertTrue(result["verified"])
        self.assertEqual(result["negative_collaboration_pairs"], 1)
        self.assertEqual(result["mean_net_delta"], -4.0)

    def test_outcome_evidence_digest_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            learning.record_structure_outcomes(
                learning.initial_state(), project="p", selection={"experiment_id": "e"},
                outcomes=[{"pair_id": "p1", "solo": {"accepted": False, "resource_cost": 1}, "team": {"accepted": True, "resource_cost": 1}}],
                verification_ref={"id": "x", "project": "p", "sha256": "0" * 64, "size": 2},
                trusted_evidence_resolver=lambda _ref: b"{}",
            )

    def test_learning_domain_records_selection_then_owner_verified_outcome(self):
        selection = {
            "experiment_id": "e4", "selected_before_outcome": True, "mode": "shadow",
            "proposed_id": "team-ab", "operational_id": "solo-a", "alternatives": [],
        }
        facts = learning.decide({}, {
            "kind": "learning.structure_selection", "project": "p", "actor": "local-owner", "principal": {"role": "owner"},
            "body": {"selection": selection},
        })
        state = learning.reduce({}, facts[0])
        outcomes = [{"pair_id": "pair-1", "solo": {"accepted": True, "resource_cost": 1},
                     "team": {"accepted": False, "resource_cost": 2}}]
        payload = json.dumps({"project": "p", "experiment_id": "e4", "outcomes": outcomes}).encode()
        ref = {"id": "verified-pairs", "project": "p", "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
        cmd = {"kind": "learning.record_structure_outcomes", "project": "p", "actor": "local-owner", "principal": {"role": "owner"}, "body": {
            "experiment_id": "e4", "outcomes": outcomes, "verification_ref": ref,
            "trusted_evidence_verified": True, "recorder": "runner", "independent_verifier": "reviewer",
        }}
        with self.assertRaises(PermissionError):
            learning.decide({"learning": state}, {**cmd, "actor": "worker", "principal": {"role": "researcher"}})
        event = learning.decide({"learning": state}, cmd)[0]
        state = learning.reduce(state, event)
        self.assertEqual(state["structure_experiments"][0]["negative_collaboration_pairs"], 1)


class StructureRestartTests(EngineHarness):
    def test_engine_selection_binds_independent_artifact_and_updates_after_reopen(self):
        self.add_agent("Q-research")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-structure", "title": "Review", "objective": "Read the trace"})
        engine = self.engine({"Q-research": lambda record: "DONE: Read the trace"}, structure_mode="shadow")
        engine.step()
        selection = self.snap()["learning"]["structure_selections"][0]["selection"]
        encoded = json.dumps(selection, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        outcomes = [{"pair_id": "p1", "solo": {"accepted": True, "resource_cost": 1},
                     "team": {"accepted": False, "resource_cost": 2}}]
        artifact = {"project": "org1", "evidence_class": "observed", "experiment_id": selection["experiment_id"],
                    "selection_sha256": hashlib.sha256(encoded).hexdigest(), "outcomes": outcomes,
                    "recorder": "independent-runner", "independent_verifier": "independent-reviewer"}
        content = json.dumps(artifact).encode()
        evidence = self.root / "owner-evidence"
        evidence.mkdir()
        (evidence / "pair-result.json").write_bytes(content)
        ref = {"project": "org1", "id": "pair-result", "sha256": hashlib.sha256(content).hexdigest(),
               "size": len(content)}
        body = verified_structure_outcome(self.rt, "org1", ref, evidence)
        self.submit("learning.record_structure_outcomes", body)
        reopened = compose_profile(self.rt.db_path, enable_live_actions=True, clock=self.clock).runtime
        learned = reopened.snapshot("org1")["learning"]["structure_experiments"]
        self.assertEqual(learned[0]["experiment_class"], selection["experiment_class"])
        self.assertEqual(learned[0]["mean_net_delta"], -2.0)


if __name__ == "__main__":
    unittest.main()
