from __future__ import annotations

import copy
import hashlib
import json
import unittest

from quad_brain import evaluation


PROJECT = "release-project"


def _document_ref(document: dict) -> tuple[dict, bytes]:
    content = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return ({
        "id": document["artifact_id"],
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
        "project": PROJECT,
    }, content)


def trusted_release_fixture(pair_outcomes: list[tuple[bool, bool]] | None = None) -> tuple[dict, object]:
    report = {
        "evidence_class": "observed",
        "project": PROJECT,
        "seed": 20261208,
        "confidence": 0.95,
        "measurement_provenance": {
            "source_id": "run-2026-12-08",
            "collection_method": "captured runtime events and independently replayed checks",
            "environment": {"runtime": "test harness"},
            "git_revision": "b" * 40,
            "commands": ["python -m quad_brain.release_eval"],
            "recorder": "operator-a",
            "independent_verifier": "reviewer-b",
            "artifact_refs": [],
        },
        "zero_invariant_evidence": {},
        "metrics": {
            "critical_delivery_rate": {"delivered": 3000, "total": 3000},
            "critical_comprehension_rate": {"verified": 300, "total": 300},
            "critical_info_discovery_rate": {"discovered": 60, "planted": 60},
            "semantic_recovery_rate": {"recovered": 60, "injected": 60},
            "unintentional_redundant_work_rate": {"redundant_turns": 0, "total_turns": 60},
            **{metric: 0 for metric in evaluation._HARMONY_COUNT_METRICS},
        },
        "budget_definition": {"tokens": "tokens", "wall_seconds": "seconds"},
        "paired_vs_solo": [
            {
                "pair_id": f"pair-{index}",
                "quad_passed": outcomes[0],
                "solo_passed": outcomes[1],
                "quad_budget_used": {"tokens": 1000, "wall_seconds": 50},
                "solo_budget_used": {"tokens": 1000, "wall_seconds": 50},
            }
            for index, outcomes in enumerate(pair_outcomes or [(True, False)] * 40)
        ],
    }
    metric_ids = {
        "critical_delivery_rate": [f"delivery-{i}" for i in range(3000)],
        "critical_comprehension_rate": [f"comprehension-{i}" for i in range(300)],
        "critical_info_discovery_rate": [f"discovery-{i}" for i in range(60)],
        "semantic_recovery_rate": [f"recovery-{i}" for i in range(60)],
        "unintentional_redundant_work_rate": [f"redundancy-{i}" for i in range(60)],
    }
    eligible_ids = [item for values in metric_ids.values() for item in values]
    pair_ids = [row["pair_id"] for row in report["paired_vs_solo"]]
    digest_payload = {
        "project": report["project"],
        "seed": report["seed"],
        "confidence": report["confidence"],
        "metrics": report["metrics"],
        "paired_vs_solo": report["paired_vs_solo"],
        "budget_definition": report["budget_definition"],
        "budget_tolerance_ratio": report.get("budget_tolerance_ratio", 1.05),
    }
    provenance_payload = {
        key: report["measurement_provenance"][key]
        for key in ("source_id", "collection_method", "environment", "git_revision", "commands", "recorder", "independent_verifier")
    }
    manifest = {
        "artifact_id": "trusted-measurement-manifest",
        "kind": "quad.harmony.measurement_manifest.v1",
        "project": PROJECT,
        "source_id": "run-2026-12-08",
        "recorder": "operator-a",
        "independent_verifier": "reviewer-b",
        "measurement_payload_sha256": evaluation._canonical_digest(digest_payload),
        "provenance_payload_sha256": evaluation._canonical_digest(provenance_payload),
        "verification_statement": "All eligible source measurements for this run are represented below.",
        "independent_verification_statement": "A separate reviewer reconciled the included sample manifest to the source run.",
        "eligible_measurement_ids": eligible_ids,
        "included_measurement_ids": copy.deepcopy(eligible_ids),
        "metric_measurement_ids": metric_ids,
        "eligible_pair_ids": pair_ids,
        "included_pair_ids": copy.deepcopy(pair_ids),
    }
    manifest_ref, manifest_bytes = _document_ref(manifest)
    report["measurement_provenance"]["artifact_refs"] = [manifest_ref]
    source = {manifest_ref["id"]: manifest_bytes}

    for metric in evaluation._HARMONY_COUNT_METRICS:
        invariant = {
            "artifact_id": f"trusted-zero-{metric}",
            "kind": "quad.harmony.zero_invariant.v1",
            "project": PROJECT,
            "metric": metric,
            "observed_count": 0,
            "enforcement": f"guard:{metric}",
            "independent_verifier": "reviewer-b",
            "adversarial_cases": 12,
            "verification_statement": f"Independent adversarial replay verified zero {metric}.",
        }
        ref, content = _document_ref(invariant)
        report["zero_invariant_evidence"][metric] = {
            "enforcement": invariant["enforcement"],
            "independent_verifier": invariant["independent_verifier"],
            "adversarial_cases": invariant["adversarial_cases"],
            "evidence_refs": [ref],
        }
        source[ref["id"]] = content

    def trusted_resolver(ref: dict) -> bytes | None:
        return source.get(ref.get("id"))

    return report, trusted_resolver


class HarmonyReleaseEvaluationTests(unittest.TestCase):
    def test_only_trusted_independently_verified_fixture_clears_gates(self) -> None:
        report, resolver = trusted_release_fixture()
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertTrue(result["all_gates_passed"], result["failed_gates"])
        self.assertTrue(result["gates"]["collective_benefit_over_solo"]["passed"])
        self.assertTrue(result["release_eligible_evidence"])
        self.assertTrue(result["trusted_evidence_resolver_supplied"])
        self.assertGreater(result["gates"]["critical_delivery_rate"]["confidence_bound"], 0.999)

    def test_labels_booleans_and_hash_shaped_refs_without_resolver_are_not_proof(self) -> None:
        report, _ = trusted_release_fixture()
        report["measurement_provenance"]["verified"] = True
        report["zero_invariant_evidence"]["duplicate_side_effects"]["verified"] = True
        result = evaluation.evaluate_harmony_benchmark(report)
        self.assertFalse(result["gates"]["measurement_provenance"]["passed"])
        self.assertEqual(result["gates"]["measurement_provenance"]["reason"], "trusted_evidence_resolver_not_supplied")
        self.assertFalse(result["gates"]["zero_invariant_evidence"]["passed"])
        self.assertFalse(result["all_gates_passed"])
        self.assertIsNotNone(result["metrics"]["critical_delivery_rate"]["rate"])

    def test_spoofed_manifest_and_digest_mismatch_fail_closed(self) -> None:
        report, resolver = trusted_release_fixture()
        report["measurement_provenance"]["artifact_refs"][0]["sha256"] = "0" * 64
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["gates"]["measurement_provenance"]["passed"])
        self.assertEqual(result["gates"]["measurement_provenance"]["reason"], "evidence_digest_mismatch")

        report, resolver = trusted_release_fixture()
        report["measurement_provenance"]["artifact_refs"][0]["size"] += 1
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["gates"]["measurement_provenance"]["passed"])

    def test_rate_gate_uses_exact_bounds_and_fails_when_measurements_are_cherry_picked(self) -> None:
        report, resolver = trusted_release_fixture()
        report["metrics"]["critical_delivery_rate"] = {"delivered": 1000, "total": 1000}
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["gates"]["critical_delivery_rate"]["passed"])
        self.assertEqual(result["gates"]["critical_delivery_rate"]["minimum_sample_size"], 2995)
        self.assertFalse(result["gates"]["measurement_provenance"]["passed"])
        self.assertIn("measurement_manifest_binding_mismatch", result["gates"]["measurement_provenance"]["reason"])

    def test_low_confidence_and_unmatched_or_cherry_picked_pairs_fail(self) -> None:
        report, resolver = trusted_release_fixture()
        report["confidence"] = 0.90
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["gates"]["confidence_level"]["passed"])

        report, resolver = trusted_release_fixture()
        report["paired_vs_solo"].pop()
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["gates"]["measurement_provenance"]["passed"])
        self.assertFalse(result["gates"]["collective_benefit_over_solo"]["passed"])

        report, trusted_resolver = trusted_release_fixture()
        original_ref = report["measurement_provenance"]["artifact_refs"][0]
        manifest = json.loads(trusted_resolver(original_ref))
        manifest["included_measurement_ids"].pop()
        spoof_ref, spoof_bytes = _document_ref(manifest)
        report["measurement_provenance"]["artifact_refs"] = [spoof_ref]

        def cherry_picked_resolver(ref: dict) -> bytes | None:
            if ref.get("id") == spoof_ref["id"]:
                return spoof_bytes
            return trusted_resolver(ref)

        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=cherry_picked_resolver)
        self.assertFalse(result["gates"]["measurement_provenance"]["passed"])
        self.assertEqual(
            result["gates"]["measurement_provenance"]["reason"],
            "measurement_manifest_incomplete_or_cherry_picked",
        )

    def test_missing_or_malformed_budgets_fail_closed(self) -> None:
        report, resolver = trusted_release_fixture()
        del report["paired_vs_solo"][0]["quad_budget_used"]
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["paired_vs_solo"]["budget_parity_ok"])
        self.assertFalse(result["gates"]["collective_benefit_over_solo"]["passed"])

        report, resolver = trusted_release_fixture()
        report["paired_vs_solo"][0]["solo_budget_used"]["tokens"] = float("nan")
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["paired_vs_solo"]["budget_measurements_valid"])

        report, resolver = trusted_release_fixture()
        report["paired_vs_solo"][0]["solo_budget_used"]["tokens"] = 0
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["paired_vs_solo"]["budget_measurements_valid"])

    def test_positive_but_insignificant_matched_difference_does_not_pass(self) -> None:
        outcomes = [(True, False)] * 20 + [(False, True)] * 15 + [(True, True)] * 5
        report, resolver = trusted_release_fixture(outcomes)
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        benefit = result["gates"]["collective_benefit_over_solo"]
        self.assertTrue(result["gates"]["measurement_provenance"]["passed"])
        self.assertGreater(benefit["paired_diff"], 0)
        self.assertGreater(benefit["mcnemar_p_value"], 0.05)
        self.assertFalse(benefit["passed"])

    def test_zero_invariant_requires_resolved_independent_statement(self) -> None:
        report, resolver = trusted_release_fixture()
        report["zero_invariant_evidence"]["duplicate_side_effects"]["adversarial_cases"] = 0
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertFalse(result["gates"]["zero_invariant_evidence"]["passed"])
        self.assertFalse(result["gates"]["duplicate_side_effects"]["passed"])

    def test_malformed_rate_counts_remain_exploratory_unknowns(self) -> None:
        report, resolver = trusted_release_fixture()
        report["metrics"]["critical_delivery_rate"] = {"delivered": "3000", "total": 3000}
        result = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
        self.assertIsNone(result["metrics"]["critical_delivery_rate"]["rate"])
        self.assertFalse(result["gates"]["critical_delivery_rate"]["passed"])

    def test_exact_binomial_bounds_remain_finite_and_tight_for_thousands(self) -> None:
        n = 5000
        all_successes = evaluation.binomial_ci_exact(n, n, confidence=0.95)
        expected_lower = 0.025 ** (1 / n)
        self.assertAlmostEqual(all_successes["lower"], expected_lower, places=10)
        near_perfect = evaluation.binomial_ci_exact(4990, n, confidence=0.95)
        self.assertTrue(0 <= near_perfect["lower"] < near_perfect["rate"] < near_perfect["upper"] <= 1)
        self.assertTrue(all(value == value for value in (near_perfect["lower"], near_perfect["upper"])))


if __name__ == "__main__":
    unittest.main()
