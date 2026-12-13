from __future__ import annotations

import copy
import unittest

from quad_brain import evaluation


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scenario = evaluation.synthetic_scenario()

    def test_synthetic_scenario_is_repeatable_and_compares_all_modes(self) -> None:
        self.assertEqual(self.scenario, evaluation.synthetic_scenario())
        report = evaluation.run_scenario(self.scenario)
        self.assertEqual(report["seed"], evaluation.DEFAULT_SEED)
        self.assertEqual(report["evidence_label"]["evidence_class"], "simulation")
        self.assertFalse(report["provider_performance_inferred"])
        self.assertEqual(report["matched_replicates"], ["0", "1", "2", "3"])
        self.assertEqual(set(report["modes"]), set(evaluation.MODES))

        expected = {
            "solo": (4, 0, 0.0),
            "isolated_parallel": (8, 0, 0.0),
            "interconnected": (12, 4, 1.0),
        }
        for mode, (accepted, peers, outcome_rate) in expected.items():
            metrics = report["modes"][mode]
            self.assertEqual(metrics["budget"], report["budget"])
            self.assertEqual(metrics["accepted_evidence_results"]["total"], accepted)
            self.assertEqual(metrics["peer_contributions"]["total"], peers)
            self.assertEqual(metrics["outcome_rate"]["value"], outcome_rate)
            self.assertEqual(metrics["delivery_latency_ms"]["sample_size"], 12)
            self.assertIsNotNone(metrics["delivery_latency_ms"]["p50"])
            self.assertIsNotNone(metrics["delivery_latency_ms"]["p95"])
            self.assertEqual(metrics["wake_volume"]["sample_size"], 4)

    def test_seed_controls_synthetic_fixture(self) -> None:
        self.assertEqual(evaluation.synthetic_scenario(9), evaluation.synthetic_scenario(9))
        self.assertNotEqual(evaluation.synthetic_scenario(9), evaluation.synthetic_scenario(10))

    def test_nearest_rank_percentiles_and_empty_input(self) -> None:
        self.assertEqual(evaluation.percentile([40, 10, 30, 20], 50), 20)
        self.assertEqual(evaluation.percentile([40, 10, 30, 20], 95), 40)
        self.assertIsNone(evaluation.percentile([], 50))
        with self.assertRaises(ValueError):
            evaluation.percentile([1], 101)

    def test_missing_observations_remain_missing_instead_of_becoming_zero(self) -> None:
        cases = (
            ("accepted_results", "accepted_evidence_results", "sample_size", 0),
            ("peer_contributions", "peer_contributions", "sample_size", 0),
            ("delivery_latencies_ms", "delivery_latency_ms", "sample_size", 4),
            ("wakes", "wake_volume", "sample_size", 4),
        )
        for field, metric, count_key, outcome_sample_size in cases:
            with self.subTest(field=field):
                scenario = copy.deepcopy(self.scenario)
                for row in scenario["trials"]:
                    if row["mode"] == "solo":
                        row.pop(field, None)
                summary = evaluation.run_scenario(scenario)["modes"]["solo"]
                self.assertEqual(summary[metric][count_key], 0)
                for value_key in ("total", "p50", "mean_per_trial"):
                    if value_key in summary[metric]:
                        self.assertIsNone(summary[metric][value_key])
                self.assertEqual(summary["outcome_rate"]["sample_size"], outcome_sample_size)
                if outcome_sample_size == 0:
                    self.assertIsNone(summary["outcome_rate"]["value"])

    def test_empty_observed_list_is_zero_while_missing_list_is_unknown(self) -> None:
        scenario = copy.deepcopy(self.scenario)
        for row in scenario["trials"]:
            if row["mode"] == "solo":
                row["accepted_results"] = []
                row["peer_contributions"] = []
        summary = evaluation.run_scenario(scenario)["modes"]["solo"]
        self.assertEqual(summary["accepted_evidence_results"]["total"], 0)
        self.assertEqual(summary["peer_contributions"]["total"], 0)
        self.assertEqual(summary["outcome_rate"]["sample_size"], 4)
        self.assertEqual(summary["outcome_rate"]["value"], 0.0)

    def test_comparison_excludes_unmatched_or_unequal_budget_replicates_for_every_mode(self) -> None:
        for mutation, expected_reason in (
            ("remove_mode", "missing_or_duplicate_mode"),
            ("duplicate_mode", "missing_or_duplicate_mode"),
            ("budget", "budget_mismatch"),
        ):
            with self.subTest(mutation=mutation):
                scenario = copy.deepcopy(self.scenario)
                target = next(row for row in scenario["trials"] if row["replicate"] == 3 and row["mode"] == "solo")
                if mutation == "remove_mode":
                    scenario["trials"].remove(next(
                        row for row in scenario["trials"]
                        if row["replicate"] == 3 and row["mode"] == "interconnected"
                    ))
                elif mutation == "duplicate_mode":
                    scenario["trials"].append(copy.deepcopy(target))
                else:
                    target["budget"]["tokens"] += 1
                report = evaluation.run_scenario(scenario)
                self.assertEqual(report["matched_replicates"], ["0", "1", "2"])
                self.assertTrue(any(item.get("reason") == expected_reason for item in report["excluded"]))
                self.assertEqual({row["matched_trials"] for row in report["modes"].values()}, {3})

    def test_only_accepted_same_project_results_with_valid_evidence_count(self) -> None:
        scenario = copy.deepcopy(self.scenario)
        row = next(row for row in scenario["trials"] if row["mode"] == "interconnected")
        row["accepted_results"].extend([
            {"id": "foreign", "accepted": True, "author": "agent-x", "evidence": {
                "id": "foreign", "sha256": "0" * 64, "size": 1, "project": "other-project",
            }},
            {"id": "bad-hash", "accepted": True, "author": "agent-x", "evidence": {
                "id": "bad", "sha256": "not-a-hash", "size": 1, "project": scenario["project"],
            }},
        ])
        report = evaluation.run_scenario(scenario)
        self.assertEqual(report["modes"]["interconnected"]["accepted_evidence_results"]["total"], 12)

    def test_peer_contribution_requires_a_known_different_author(self) -> None:
        scenario = copy.deepcopy(self.scenario)
        row = next(row for row in scenario["trials"]
                   if row["mode"] == "interconnected" and row["replicate"] == 0)
        row["accepted_results"][0].pop("author")
        report = evaluation.run_scenario(scenario)
        self.assertEqual(report["modes"]["interconnected"]["peer_contributions"]["total"], 3)

    def test_table_with_no_trials_returns_unknown_metrics(self) -> None:
        scenario = copy.deepcopy(self.scenario)
        scenario["trials"] = []
        report = evaluation.run_scenario(scenario)
        for mode in evaluation.MODES:
            self.assertIsNone(report["modes"][mode]["outcome_rate"]["value"])
            self.assertIsNone(report["modes"][mode]["wake_volume"]["total"])

    def test_domain_command_emits_project_scoped_fact_and_reducer_records_it(self) -> None:
        command = {
            "v": 1,
            "id": "evaluation-command-1",
            "project": self.scenario["project"],
            "actor": "owner-1",
            "generation": 1,
            "kind": "evaluation.run",
            "at": "2026-12-08T12:30:00+03:00",
            "body": {"scenario": self.scenario},
        }
        facts = evaluation.decide({}, command)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["kind"], "evaluation.scenario_recorded")
        fact = {"v": 1, "seq": 1, "project": command["project"], "command_id": command["id"],
                "actor": command["actor"], "generation": 1, "at": command["at"], **facts[0]}
        state = evaluation.reduce({}, fact)
        self.assertIn(command["id"], state["evaluations"])
        self.assertIs(evaluation.reduce(state, {"kind": "unrelated.fact"}), state)
        wrong_project_fact = dict(fact, project="other-project")
        with self.assertRaisesRegex(ValueError, "event project"):
            evaluation.reduce({}, wrong_project_fact)

    def test_domain_rejects_cross_project_or_observed_provider_assertions(self) -> None:
        command = {
            "v": 1, "id": "eval-1", "project": "project-a", "actor": "owner-1",
            "generation": 1, "kind": "evaluation.run", "at": "2026-12-08T00:00:00Z",
            "body": {"scenario": self.scenario},
        }
        with self.assertRaisesRegex(ValueError, "scenario project"):
            evaluation.decide({}, command)
        scenario = copy.deepcopy(self.scenario)
        scenario["project"] = "project-a"
        scenario["model_runtime"]["evidence_class"] = "observed"
        command["body"]["scenario"] = scenario
        with self.assertRaisesRegex(ValueError, "cannot assert observed"):
            evaluation.decide({}, command)


if __name__ == "__main__":
    unittest.main()
