"""Recovery without agents, hard incident deadlines, degraded mode, and harmless priority (Phase 1, step 5)."""
from __future__ import annotations

import unittest
from datetime import timedelta

from quad_brain import adaptive, sessions
from quad_brain.adapters.live import LiveCarrierQueue
from tests.brain.test_adaptive_round2 import EngineHarness


class ReflexAndDeadlineTests(EngineHarness):
    def _register_in_pool(self, agent_id: str, pool: str) -> None:
        self.submit("control.grant", {"id": agent_id, "role": "quadron", "generation": 1})
        self.submit("sessions.register", {
            "agent_id": agent_id, "generation": 1, "transport": "chat", "persistent": False,
            "endpoint_ref": f"chat:{agent_id}", "roles": ["quadron"], "capabilities": ["research"],
            "pool": pool, "challenge_id": f"ch-{agent_id}", "challenge": f"OK-{agent_id}",
        })
        self.submit("sessions.prove", {
            "agent_id": agent_id, "generation": 1, "challenge_id": f"ch-{agent_id}", "response": f"OK-{agent_id}",
            "identity": agent_id, "understood": "ready", "memory": "clean",
        })

    def test_hard_incident_deadline_escalates_unconditionally_without_any_agent(self) -> None:
        # Zero agents registered: no model can diagnose or review.
        self.submit("control.set_objective", {"objective": "Cut latency"})
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T0", "title": "Old", "objective": "Old"})
        self.submit("research.open", {"task_id": "T1", "title": "Dead", "objective": "Dead", "dependencies": ["T0"]})
        self.submit("research.retire_task", {"task_id": "T0", "reason": "obsolete"})

        eng = self.engine({})
        self.clock.advance(5)
        eng.step()
        inc = next(iter(self.snap()["control"]["incidents"].values()))
        self.assertEqual(inc["status"], "open")

        # Paused time never triggers the hard deadline.
        self.submit("control.pause", {})
        self.clock.advance(20 * 3600)
        self.submit("control.resume", {})
        eng.step()
        inc = next(iter(self.snap()["control"]["incidents"].values()))
        self.assertEqual(inc["status"], "open")

        # Running time past the 4h (14400s) cold-start prior escalates unconditionally with zero models.
        self.clock.advance(14500)
        out = eng.step()
        self.assertTrue(any(a.startswith("incident_escalated_deadline:") for a in out["actions"]), out["actions"])
        inc = next(iter(self.snap()["control"]["incidents"].values()))
        self.assertEqual(inc["status"], "escalated")
        rec_m = eng.status()["harmony_metrics"]["recovery"]
        self.assertGreaterEqual(rec_m["reflex_count"]["breakdown"]["deadline_escalations"], 1)

    def test_incident_deadline_adapts_within_hard_cap(self) -> None:
        # Cold start uses prior 14400s.
        d0 = adaptive.incident_deadline(self.snap())
        self.assertEqual((d0["value"], d0["source"]), (14400, "prior"))
        # 3 resolved incidents of 1000s running time -> learned deadline 3000s.
        snap = self.snap()
        snap["control"]["incidents"] = {
            f"inc-{i}": {
                "id": f"inc-{i}", "status": "resolved", "created_at": "2026-12-08T10:00:00+00:00",
                "history": [{"status": "resolved", "at": "2026-12-08T10:16:40+00:00"}],
            } for i in range(3)
        }
        d1 = adaptive.incident_deadline(snap)
        self.assertEqual((d1["value"], d1["source"]), (3000, "observed"))
        # Huge resolved times never extend past the 24h (86400s) hard maximum (P6).
        snap["control"]["incidents"] = {
            f"inc-{i}": {
                "id": f"inc-{i}", "status": "resolved", "created_at": "2026-12-01T10:00:00+00:00",
                "history": [{"status": "resolved", "at": "2026-12-08T10:00:00+00:00"}],
            } for i in range(3)
        }
        self.assertEqual(adaptive.incident_deadline(snap)["value"], 86400)

    def test_reflex_releases_expired_hold_without_model_and_moves_metric(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("sessions.hold", {"agent_id": "Q07", "seconds": 600, "reason": "temporary cooldown"})
        self.assertFalse(sessions.is_eligible(self.snap()["sessions"]["agents"]["Q07"], now=self.clock())[0])

        eng = self.engine({})
        self.clock.advance(300)
        out = eng.step()
        self.assertFalse(any(a.startswith("reflex_hold_released:") for a in out["actions"]))
        self.assertIsNotNone(self.snap()["sessions"]["agents"]["Q07"].get("hold"))

        # Advance past hold expiry: autonomic reflex releases the hold with zero model turns.
        self.clock.advance(310)
        out2 = eng.step()
        self.assertIn("reflex_hold_released:Q07", out2["actions"])
        self.assertIsNone(self.snap()["sessions"]["agents"]["Q07"].get("hold"))
        self.assertTrue(sessions.is_eligible(self.snap()["sessions"]["agents"]["Q07"], now=self.clock())[0])
        self.assertEqual(eng.status()["harmony_metrics"]["recovery"]["reflex_count"]["breakdown"]["expired_holds"], 1)

    def test_half_open_breaker_allows_single_probe_and_recovers_and_routes_around_open_pool(self) -> None:
        self._register_in_pool("A_bad", "pool_a")
        self._register_in_pool("B_good", "pool_b")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T0", "title": "Old", "objective": "Old"})
        self.submit("research.open", {"task_id": "T1", "title": "Dead", "objective": "Dead", "dependencies": ["T0"]})
        self.submit("research.retire_task", {"task_id": "T0", "reason": "obsolete"})

        seen: list[str] = []
        eng = self.engine({
            "A_bad": lambda _d: (seen.append("A_bad"), "RETIRE: T1 :: deadlocked\n")[1],
            "B_good": lambda _d: (seen.append("B_good"), "RETIRE: T1 :: deadlocked\n")[1],
        })
        # Trip pool_a's circuit breaker before the tick.
        for _ in range(3):
            eng._circuit_breaker.record_failure("in_process_responder:pool_a", self.clock(), "503")
        self.assertTrue(eng._circuit_breaker.is_open("in_process_responder:pool_a", self.clock()))

        # Incident diagnosis automatically routes around open pool_a to healthy pool_b!
        self.clock.advance(5)
        eng.step()
        self.assertEqual(seen, ["B_good"])

        # After cooldown, reflex moves pool_a to half_open; the live probe through A_bad recovers it.
        # Also verify on a quiet pool that half_open allows strictly ONE probe at a time.
        for _ in range(3):
            eng._circuit_breaker.record_failure("carrier_queue:pool_quiet", self.clock(), "503")
        self.clock.advance(130)
        out = eng.step()
        self.assertIn("reflex_breaker_half_open:in_process_responder:pool_a", out["actions"])
        self.assertIn("reflex_breaker_half_open:carrier_queue:pool_quiet", out["actions"])
        ok1, st1 = eng._circuit_breaker.allow("carrier_queue:pool_quiet", self.clock())
        ok2, st2 = eng._circuit_breaker.allow("carrier_queue:pool_quiet", self.clock())
        self.assertEqual((ok1, st1), (True, "half_open"))
        self.assertEqual((ok2, st2), (False, "half_open_busy"))
        eng._circuit_breaker.record_success("carrier_queue:pool_quiet")
        self.assertGreaterEqual(eng._circuit_breaker.metrics()["recoveries"], 1)
        self.assertGreaterEqual(eng.status()["harmony_metrics"]["recovery"]["reflex_count"]["breakdown"]["breaker_recoveries"], 1)

    def test_degraded_mode_reports_missing_agents_open_breakers_waiting_review_and_stall(self) -> None:
        self.add_agent("D1")
        self.submit("control.set_objective", {"objective": "Cut latency"})
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T0", "title": "Old", "objective": "Old"})
        self.submit("research.open", {"task_id": "T1", "title": "Dead", "objective": "Dead", "dependencies": ["T0"]})
        self.submit("research.retire_task", {"task_id": "T0", "reason": "obsolete"})

        # Only D1 exists: after D1 diagnoses, no independent reviewer is available -> degraded!
        eng = self.engine({"D1": lambda _d: "RETIRE: T1 :: deadlocked\n"})
        self.clock.advance(5)
        eng.step()
        deg = eng.status()["degraded"]
        self.assertTrue(deg["on"])
        self.assertTrue(any("reviewer" in r.lower() for r in deg["reasons"]), deg["reasons"])

        # Open all breakers -> degraded reports open circuit breakers.
        for _ in range(3):
            eng._circuit_breaker.record_failure("in_process_responder:default", self.clock(), "down")
        deg2 = eng.status()["degraded"]
        self.assertTrue(any("circuit_breakers" in r for r in deg2["reasons"]), deg2["reasons"])

        # Advance past stall window -> degraded reports stall_ratio > 1.0.
        self.clock.advance(7500)
        deg3 = eng.status()["degraded"]
        self.assertTrue(any("stall_ratio" in r for r in deg3["reasons"]), deg3["reasons"])


class PriorityWithoutHarmTests(EngineHarness):
    def test_recovery_priority_never_preempts_live_work_or_exceeds_capacity(self) -> None:
        """P4 invariant: a single-capacity agent busy with a live task is never interrupted or
        cancelled by a priority-95 incident; recovery uses idle agents or spare capacity only."""
        self.add_agent("Busy1")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T-live", "title": "Live", "objective": "Important active work"})
        self.submit("research.open", {"task_id": "T0", "title": "Old", "objective": "Old"})
        self.submit("research.open", {"task_id": "T-dead", "title": "Dead", "objective": "Dead", "dependencies": ["T0"]})
        self.submit("research.retire_task", {"task_id": "T0", "reason": "replaced"})
        # Busy1 (capacity 1) holds an active assignment on T-live.
        self.submit("research.assign", {
            "task_id": "T-live", "assignment_id": "asgn-live", "agent_id": "Busy1",
            "lease_until": (self.clock() + timedelta(hours=1)).isoformat(),
        })

        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        self.clock.advance(5)
        eng.step()
        snap = self.snap()
        # Busy1's active assignment was NEVER cancelled, and NO incident dispatch exceeded Busy1's capacity!
        self.assertEqual(snap["research"]["assignments"]["asgn-live"]["status"], "active")
        self.assertEqual(self.dispatches("incident_recovery"), [])
        self.assertEqual(eng.status()["harmony_metrics"]["recovery"]["preemptions"]["value"], 0.0)
        self.assertTrue(eng.status()["harmony_metrics"]["recovery"]["preemptions"]["ok"])

        # A capacity-2 agent holding 1 live task has spare capacity (rank_agents selects it
        # without preempting live work), whereas single-capacity Busy1 (load 1 / cap 1) is excluded.
        snap_cap = self.snap()
        snap_cap["sessions"]["agents"]["Busy1"]["capacity"] = 2
        ranked_with_spare = adaptive.rank_agents(snap_cap, "researcher", now=self.clock(), family="recovery")
        self.assertEqual([a["id"] for a in ranked_with_spare], ["Busy1"])
        self.assertEqual(ranked_with_spare[0]["load"], 1)

        # Adding an idle agent lets recovery dispatch to Idle2 without touching Busy1's live work.
        self.add_agent("Idle2")
        self.clock.advance(5)
        eng.step()
        snap2 = self.snap()
        self.assertEqual(snap2["research"]["assignments"]["asgn-live"]["status"], "active")
        diag = self.dispatches("incident_recovery")
        self.assertEqual(len(diag), 1)
        self.assertEqual(diag[0]["agent_id"], "Idle2")
        # MTTR moves when an incident resolves.
        self.submit("research.retire_task", {"task_id": "T-dead", "reason": "cleared"})
        for _ in range(2):
            self.clock.advance(30)
            eng.step()
        mttr = eng.status()["harmony_metrics"]["recovery"]["mttr_s"]
        self.assertIsNotNone(mttr["value"])
        self.assertGreater(mttr["value"], 0)
        self.assertTrue(mttr["ok"])
        self.assertEqual(eng.status()["harmony_metrics"]["recovery"]["preemptions"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
