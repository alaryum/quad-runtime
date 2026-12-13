"""Adaptive progress watchdog (Phase 1, step 3): expected vs observed progress -> incidents."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from quad_brain import adaptive, harmony
from tests.brain.test_adaptive_round2 import EngineHarness


def _kinds(snapshot: dict[str, Any], now) -> list[str]:
    return sorted(a["issue_kind"] for a in harmony.progress_watchdog(snapshot, now=now))


def _replied(i: int, kind: str, seconds: float) -> dict[str, Any]:
    return {"dispatch_id": f"x{i}", "dispatch_kind": kind, "status": "replied", "duration_s": seconds,
            "closed_at": f"2026-12-08T10:{i:02d}:00+00:00", "context": {}}


class WindowTests(EngineHarness):
    def test_cold_start_uses_the_conservative_prior(self) -> None:
        w = adaptive.progress_window(self.snap())
        self.assertEqual((w["value"], w["source"]), (7200, "prior"))

    def test_window_is_learned_from_reply_times_and_capped(self) -> None:
        snap = self.snap()
        snap["dispatch"]["dispatches"] = {f"x{i}": _replied(i, "task", 600) for i in range(3)}
        snap["dispatch"]["dispatches"].update({f"y{i}": _replied(10 + i, "review", 300) for i in range(3)})
        w = adaptive.progress_window(snap)
        self.assertEqual(w["source"], "observed")
        self.assertEqual(w["value"], 3 * (600 + 300))  # depth 1, no uncertainty yet
        self.assertIn("task 600s + review 300s", w["basis"])
        huge = {f"x{i}": _replied(i, "task", 10 * 86400) for i in range(3)}
        snap["dispatch"]["dispatches"] = huge
        self.assertEqual(adaptive.progress_window(snap)["value"], 86400)  # hard maximum, never extended


class StagnationTests(EngineHarness):
    def setUp(self) -> None:
        super().setUp()
        self.submit("control.set_objective", {"objective": "Cut decode latency"})
        self.submit("control.resume", {})

    def test_stall_fires_only_beyond_the_window_of_running_time(self) -> None:
        start = self.clock()
        self.assertEqual(_kinds(self.snap(), start + timedelta(seconds=7000)), [])
        self.assertEqual(_kinds(self.snap(), start + timedelta(seconds=7300)), ["stagnation"])
        anomaly = harmony.progress_watchdog(self.snap(), now=start + timedelta(seconds=7300))[0]
        self.assertIn("No verified progress for", anomaly["reason"])
        self.assertIn("objective_set:rev1", anomaly["reason"])  # compact progress ledger for the diagnoser
        self.assertEqual((anomaly["window_s"], anomaly["elapsed_s"]), (7200, 7300))

    def test_paused_time_is_never_a_stall(self) -> None:
        self.clock.advance(3600)
        self.submit("control.pause", {})
        self.clock.advance(5 * 3600)
        self.submit("control.resume", {})
        self.clock.advance(1800)
        self.assertEqual(_kinds(self.snap(), self.clock()), [])  # 1.5 h running, 5 h paused
        self.submit("control.pause", {})
        self.assertEqual(_kinds(self.snap(), self.clock() + timedelta(days=3)), [])  # paused: no detection at all

    def test_a_new_objective_restarts_the_clock(self) -> None:
        self.clock.advance(7300)
        self.assertEqual(_kinds(self.snap(), self.clock()), ["stagnation"])
        self.submit("control.set_objective", {"objective": "Cut decode latency further"})
        self.assertEqual(_kinds(self.snap(), self.clock()), [])

    def test_stagnation_opens_an_incident_that_clears_with_progress(self) -> None:
        self.add_agent("D1")
        prompts: list[str] = []
        eng = self.engine({"D1": lambda d: (prompts.append(d["wire_text"]), "Waiting on work.")[1]})
        self.clock.advance(7300)
        eng.step()
        incidents = self.snap()["control"]["incidents"]
        stall = [i for i in incidents.values() if i["issue_kind"] == "stagnation"]
        self.assertEqual(len(stall), 1)
        self.assertEqual(stall[0]["measurements"]["window_s"], 7200)
        self.assertTrue(any("No verified progress for" in p for p in prompts))  # the diagnoser sees the ledger
        self.submit("control.set_objective", {"objective": "A revised objective"})
        for _ in range(3):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(self.snap()["control"]["incidents"][stall[0]["id"]]["status"], "resolved")
        progress = eng.status()["harmony_metrics"]["progress"]
        self.assertEqual(progress["incidents_by_kind"], {"stagnation": 1})
        self.assertEqual(progress["watchdog_detect_lag_s"]["value"], 100.0)
        self.assertEqual(progress["watchdog_false_alarm_rate"]["value"], 1.0)  # cleared without a recovery


class TaskLevelDetectorTests(EngineHarness):
    def setUp(self) -> None:
        super().setUp()
        self.submit("control.set_objective", {"objective": "o"})
        self.submit("control.resume", {})

    def test_capability_nobody_holds(self) -> None:
        self.add_agent("Q07", caps=["research"])
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o", "required_capabilities": ["gpu"]})
        found = harmony.progress_watchdog(self.snap(), now=self.clock())
        self.assertEqual([(a["issue_kind"], a["task_id"]) for a in found], [("capability_unavailable", "T1")])
        self.assertIn("'gpu'", found[0]["reason"])
        self.add_agent("G1", caps=["gpu"])
        self.assertEqual(_kinds(self.snap(), self.clock()), [])

    def test_task_that_spent_its_attempt_budget(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Q19")
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: "Could not reproduce.\nFAILED", "Q19": lambda d: "Could not reproduce.\nFAILED"})
        for _ in range(int(adaptive.value(self.snap(), "attempt_ceiling")) + 1):
            self.clock.advance(5)
            eng.step()
        self.assertEqual(self.snap()["research"]["tasks"]["T1"]["status"], "open")
        found = [a for a in harmony.progress_watchdog(self.snap(), now=self.clock()) if a["issue_kind"] == "repeated_unsuccessful_work"]
        self.assertEqual([a["task_id"] for a in found], ["T1"])
        self.assertIn("spent its attempt budget", found[0]["reason"])
        # It entered the incident loop: diagnosed within its bounded budget, then escalated to the owner.
        inc = next(i for i in self.snap()["control"]["incidents"].values() if i["issue_kind"] == "repeated_unsuccessful_work")
        self.assertIn(inc["status"], {"diagnosing", "verifying", "waiting", "escalated"})

    def test_met_objective_is_never_a_stall(self) -> None:
        snap = self.snap()
        snap["research"]["project_closure"] = {"objective_revision": snap["control"]["objective_revision"]}
        self.assertEqual(_kinds(snap, self.clock() + timedelta(days=2)), [])


class RepairChainAttemptTests(EngineHarness):
    def test_a_reply_and_its_repair_are_one_attempt(self) -> None:
        snap = self.snap()
        snap["dispatch"]["dispatches"] = {
            "a": {"dispatch_id": "a", "dispatch_kind": "task", "status": "rejected", "context": {"task_id": "T1"}},
            "b": {"dispatch_id": "b", "dispatch_kind": "task", "status": "rejected", "context": {"task_id": "T1", "repair_of": "a"}},
        }
        self.assertEqual(adaptive.task_attempts(snap, "T1")["failures"], 1)
