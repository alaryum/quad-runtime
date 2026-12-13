"""Live Harmony metrics move when their behaviour happens (Phase 1, step 2)."""
from __future__ import annotations

import unittest
from typing import Any

from quad_brain import metrics, plain
from tests.brain.test_adaptive_round2 import EngineHarness


def _rec(i: int, status: str, *, kind: str = "task", repair_of: str | None = None, error: str = "",
         note: str = "", prompt_chars: int = 900) -> dict[str, Any]:
    ctx = {"task_id": f"T{i}"} | ({"repair_of": repair_of} if repair_of else {})
    return {"dispatch_id": f"d{i}", "dispatch_kind": kind, "status": status, "closed_at": f"2026-12-08T12:{i:02d}:00",
            "context": ctx, "error": error, "note": note, "prompt_chars": prompt_chars}


def _snap(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"dispatch": {"dispatches": {r["dispatch_id"]: r for r in records}}}


class MetricUnitTests(unittest.TestCase):
    def test_empty_ledger_reports_no_value_not_a_fake_zero(self) -> None:
        m = metrics.interaction(_snap([]))
        self.assertIsNone(m["first_pass_rate"]["value"])
        self.assertIsNone(m["first_pass_rate"]["ok"])
        self.assertEqual(m["first_pass_rate"]["n"], 0)
        self.assertTrue(m["instruction_burden"]["contract_chars_max"]["ok"])

    def test_rates_repairs_ambiguity_and_honesty_markers(self) -> None:
        recs = [
            _rec(1, "replied"),
            _rec(2, "rejected", error="ContractError: end with one status line: DONE, PARTIAL, FAILED or BLOCKED"),
            _rec(3, "replied", repair_of="d2"),
            _rec(4, "replied", note="inferred: status=partial (context request only; no result is recorded)"),
            _rec(5, "replied", note="unresolved citation not used as evidence: artifact:nope"),
            _rec(6, "rejected", kind="review", error="ContractError: contradictory decision: accept and revise"),
        ]
        m = metrics.interaction(_snap(recs))
        self.assertEqual(m["first_pass_rate"]["value"], round(3 / 5, 4))  # originals: d1 d2 d4 d5 d6
        self.assertEqual(m["first_pass_rate"]["by_kind"]["task"]["repairs"], 1)
        self.assertEqual(m["repair_rate"]["value"], round(1 / 5, 4))
        self.assertEqual(m["repair_success_rate"]["value"], 1.0)
        self.assertEqual(m["ambiguity_rate"]["value"], round(2 / 5, 4))
        self.assertEqual(m["ambiguity_rate"]["by_issue"], {"end with one": 1, "contradictory": 1})
        self.assertEqual(m["inferred_field_rate"]["value"], round(1 / 4, 4))  # replied: d1 d3 d4 d5
        self.assertEqual(m["unresolved_citation_rate"]["value"], round(1 / 4, 4))
        self.assertEqual(m["instruction_burden"]["prompt_chars"]["task"]["median"], 900)
        live = metrics.live(_snap(recs))
        self.assertIn("interaction.first_pass_rate", live["off_target"])
        self.assertIn("interaction.ambiguity_rate", live["off_target"])
        self.assertNotIn("interaction.instruction_burden.contract_chars_max", live["off_target"])

    def test_trend_compares_recent_with_older_half(self) -> None:
        recs = [_rec(i, "rejected", error="x") for i in range(4)] + [_rec(i, "replied") for i in range(4, 8)]
        self.assertEqual(metrics.interaction(_snap(recs))["first_pass_rate"]["trend"], 1.0)
        self.assertNotIn("trend", metrics.interaction(_snap(recs[:7]))["first_pass_rate"])  # too few samples

    def test_contract_burden_is_measured_against_its_target(self) -> None:
        burden = metrics.interaction(_snap([]))["instruction_burden"]
        self.assertEqual(burden["contract_chars"]["task"], len(plain.contract("task")))
        self.assertEqual(burden["contract_chars_max"]["value"], max(len(plain.contract(k)) for k in plain.CONTRACTS))


class MetricEngineTests(EngineHarness):
    def _run(self, replies: list[str], ticks: int = 2) -> dict[str, Any]:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        it = iter(replies)
        eng = self.engine({"Q07": lambda d: next(it)})
        for _ in range(ticks):
            self.clock.advance(5)
            eng.step()
        return eng.status()["harmony_metrics"]["interaction"]

    def test_clean_plain_reply_is_first_pass(self) -> None:
        m = self._run(["Measured 40 ms/token (bench:lat).\nDONE"], ticks=1)
        self.assertEqual(m["first_pass_rate"]["by_kind"]["task"], {"first_pass_rate": 1.0, "n": 1, "repairs": 0})
        self.assertEqual(m["ambiguity_rate"]["by_issue"], {})
        self.assertGreater(m["instruction_burden"]["prompt_chars"]["task"]["median"], 0)

    def test_ambiguous_reply_moves_ambiguity_repair_and_first_pass(self) -> None:
        m = self._run(["Measured 40 ms/token.", "Measured 40 ms/token.\nDONE"])
        # Other kinds (e.g. supervisor audits) may run too: judge the task kind itself.
        self.assertEqual(m["first_pass_rate"]["by_kind"]["task"], {"first_pass_rate": 0.0, "n": 1, "repairs": 1})
        self.assertEqual(m["ambiguity_rate"]["by_issue"], {"end with one": 1})
        self.assertEqual(m["repair_success_rate"]["value"], 1.0)
        self.assertGreater(m["repair_rate"]["value"], 0.0)

    def test_unresolved_citation_is_counted_never_used(self) -> None:
        m = self._run(["See artifact:does-not-exist for the run.\nDONE"], ticks=1)
        self.assertEqual(m["unresolved_citation_rate"]["value"], 1.0)
        self.assertEqual(next(iter(self.snap()["research"]["results"].values()))["evidence"], [])


if __name__ == "__main__":
    unittest.main()
