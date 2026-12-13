from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from quad_brain.improvement import ImprovementLifecycle, run_offline_drill


class FixtureEvaluator:
    trusted_restricted = True
    owner_kind = "application"
    source_id = "fixture-score-v1"
    source_digest = hashlib.sha256(b"fixture evaluator source v1").hexdigest()

    def evaluate(self, case, candidate):
        # candidate is parsed JSON data. It is never interpreted as code.
        baseline = float(case["baseline"])
        return {"score": baseline if candidate is None else baseline + float(candidate.get("delta", 0))}


def patch_spec(delta: float = 0) -> dict:
    return {"delta": delta, "patch_artifact": {
        "kind": "isolated_patch", "uri": "artifact://fixture/patch-1",
        "sha256": hashlib.sha256(b"inert patch bytes").hexdigest(),
    }}


def authenticate(actor):
    # A fixture app authenticator; production composition must supply its real principal verifier.
    if not isinstance(actor, dict) or actor.get("authenticated") is not True:
        raise ValueError("bad fixture principal")
    return {key: actor[key] for key in ("id", "role", "project")}


class Phase2ImprovementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ImprovementLifecycle(Path(self.temp.name) / "improvements.sqlite", FixtureEvaluator(),
                                          authenticate_actor=authenticate)
        self.store.pin_replay("p", "r1", [{"baseline": 2}, {"baseline": 4}])

    def review(self, candidate="c1", approve=True, reviewer_id="reviewer"):
        return self.store.review_candidate("p", "r1", candidate,
            reviewer={"id": reviewer_id, "role": "reviewer", "project": "p", "authenticated": True},
            approve=approve, reason="fixture review")

    def test_independent_review_gates_paired_independent_replay_and_caches_result(self):
        candidate = self.store.submit_candidate("p", "r1", "c1", patch_spec(1),
            author={"id": "author", "role": "author", "project": "p", "authenticated": True})
        self.assertEqual(candidate["status"], "submitted")
        with self.assertRaises(PermissionError):
            self.store.evaluate_candidate("p", "r1", "c1")
        with self.assertRaises(PermissionError):
            self.review(reviewer_id="author")
        self.review()
        result = self.store.evaluate_candidate("p", "r1", "c1")
        self.assertEqual(result["status"], "improved")
        self.assertEqual(result["paired_deltas"], [1, 1])
        self.assertEqual(self.store.recommendation("p", "r1", "c1")["recommendation"],
                         "advance_to_owner_decision")
        self.assertEqual(self.store.recommendation("p", "r1", "c1")["activation"], "not_performed")
        self.assertEqual(self.store.evaluate_candidate("p", "r1", "c1"), result)

    def test_negative_result_and_rejected_submission_are_retained(self):
        self.store.submit_candidate("p", "r1", "bad", patch_spec(-2),
            author={"id": "a", "role": "author", "project": "p", "authenticated": True})
        self.review("bad")
        result = self.store.evaluate_candidate("p", "r1", "bad")
        self.assertEqual(result["status"], "negative")
        rejected = self.store.submit_candidate("p", "r1", "reject", {"python": "raise SystemExit()"},
            author={"id": "b", "role": "author", "project": "p", "authenticated": True})
        self.assertEqual(rejected["status"], "rejected")
        self.review("reject")
        rejected_result = self.store.evaluate_candidate("p", "r1", "reject")
        self.assertEqual(rejected_result["status"], "rejected")
        history = self.store.history("p", "r1")
        self.assertEqual([row["candidate_id"] for row in history], ["bad", "reject"])
        self.assertEqual(history[0]["result"]["status"], "negative")
        self.assertEqual(history[1]["result"]["status"], "rejected")

    def test_pinned_cases_and_review_binding_are_immutable(self):
        with self.assertRaises(ValueError):
            self.store.pin_replay("p", "r1", [{"baseline": 99}])
        self.store.submit_candidate("p", "r1", "c1", patch_spec(0),
            author={"id": "author", "role": "author", "project": "p", "authenticated": True})
        self.review()
        with self.assertRaises(ValueError):
            self.store.submit_candidate("p", "r1", "c1", patch_spec(9),
                author={"id": "author", "role": "author", "project": "p", "authenticated": True})

    def test_evaluator_cannot_be_swapped_after_review(self):
        path = Path(self.temp.name) / "improvements.sqlite"
        self.store.submit_candidate("p", "r1", "c1", patch_spec(1),
            author={"id": "author", "role": "author", "project": "p", "authenticated": True})
        self.review()
        other = FixtureEvaluator()
        other.source_digest = hashlib.sha256(b"different evaluation rules").hexdigest()
        replaced = ImprovementLifecycle(path, other, authenticate_actor=authenticate)
        with self.assertRaisesRegex(PermissionError, "pinned source"):
            replaced.evaluate_candidate("p", "r1", "c1")
        with self.assertRaisesRegex(PermissionError, "pinned source"):
            replaced.submit_candidate("p", "r1", "c2", patch_spec(1),
                author={"id": "author", "role": "author", "project": "p", "authenticated": True})

    def test_mean_improvement_cannot_hide_a_held_out_regression(self):
        class Mixed(FixtureEvaluator):
            def evaluate(self, case, candidate):
                return {"score": case["baseline"] if candidate is None else case["baseline"] + case["delta"]}

        store = ImprovementLifecycle(Path(self.temp.name) / "holdout.sqlite", Mixed(),
                                     authenticate_actor=authenticate)
        store.pin_replay("p", "holdout", [{"baseline": 0, "delta": 4}, {"baseline": 1, "delta": -1}])
        store.submit_candidate("p", "holdout", "c1", patch_spec(),
                               author={"id": "a", "role": "author", "project": "p", "authenticated": True})
        store.review_candidate("p", "holdout", "c1",
                               reviewer={"id": "b", "role": "reviewer", "project": "p", "authenticated": True},
                               approve=True, reason="Pinned mixed outcome check")
        self.assertEqual(store.evaluate_candidate("p", "holdout", "c1")["status"], "regression")
        self.assertEqual(store.recommendation("p", "holdout", "c1")["recommendation"], "do_not_advance")

    def test_untrusted_or_model_owned_evaluator_is_refused(self):
        class Untrusted:
            source_id = "guess"
            source_digest = hashlib.sha256(b"untrusted").hexdigest()
            trusted_restricted = True
            owner_kind = "model"

        with self.assertRaises(PermissionError):
            ImprovementLifecycle(Path(self.temp.name) / "no.sqlite", Untrusted(), authenticate_actor=authenticate)

    def test_forged_principal_without_authenticator_acceptance_is_refused(self):
        with self.assertRaises(PermissionError):
            self.store.submit_candidate("p", "r1", "c1", patch_spec(),
                author={"id": "forged", "role": "author", "project": "p"})

    def test_owner_offline_drill_uses_real_routing_behavior_and_retains_neutral_and_worse_trials(self):
        report = run_offline_drill(Path(self.temp.name) / "drill.sqlite")
        by_id = {trial["candidate_id"]: trial for trial in report["trials"]}
        self.assertEqual(report["mode"], "offline_dry_run")
        self.assertEqual(report["behavior"], "quad_brain.learning.compare_routing_policy")
        self.assertFalse(report["candidate_code_executed"])
        self.assertEqual(by_id["neutral-every-0"]["result"]["status"], "no_change")
        self.assertEqual(by_id["worse-every-1"]["result"]["status"], "negative")
        self.assertEqual(by_id["worse-every-1"]["result"]["paired_deltas"], [-40.0])
        self.assertEqual(len(report["history"]), 2)
        self.assertEqual(by_id["worse-every-1"]["recommendation"]["activation"], "not_performed")

    def test_candidate_text_is_never_executed(self):
        marker = Path(self.temp.name) / "executed"
        payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
        spec = patch_spec(0)
        spec["description"] = payload
        self.store.submit_candidate("p", "r1", "text", spec,
            author={"id": "author", "role": "author", "project": "p", "authenticated": True})
        self.review("text")
        self.store.evaluate_candidate("p", "r1", "text")
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
