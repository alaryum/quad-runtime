"""WS-9 tests: cost-aware ranking, multi-agent local execution, circular_wait, INSPECT, multi-surface improvement, reformulation."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

from quad_brain import adaptive, harmony, organization


def _now() -> datetime:
    return datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)


def _ag(aid: str, *, provider: str, caps: list[str]) -> dict:
    return {
        "agent_id": aid, "provider": provider, "transport": "chat" if provider == "chatgpt" else "local",
        "state": "ready", "readiness": "verified", "readiness_level": "ready", "generation": 1,
        "endpoint_ref": f"ep:{aid}", "capabilities": caps, "pool": provider,
    }


class WS9OrganizationTests(unittest.TestCase):
    def test_cost_aware_ranking_penalizes_claude_for_routine_research_but_exempts_sole_capability(self) -> None:
        view = {
            "sessions": {"agents": {
                "Codex1": _ag("Codex1", provider="codex", caps=["research"]),
                "Claude1": _ag("Claude1", provider="claude", caps=["research", "local_exec"]),
            }},
            "research": {}, "dispatch": {"dispatches": {}}, "learning": {}, "scheduling": {}, "supervision": {},
        }
        # Routine research: Codex1 beats Claude1 due to expensive_model_penalty (prior 1.0)
        ranked_res = adaptive.rank_agents(view, "research", now=_now(), seed_key="s1")
        self.assertEqual(ranked_res[0]["id"], "Codex1")
        self.assertGreater(ranked_res[1]["selection"]["cost_penalty"], 0.0)

        # Sole agent with local_exec: Claude1 selected with 0 penalty!
        ranked_ex = adaptive.rank_agents(view, "executor", now=_now(), required_capabilities=["local_exec"], seed_key="s1")
        self.assertEqual([a["id"] for a in ranked_ex], ["Claude1"])
        self.assertEqual(ranked_ex[0]["selection"]["cost_penalty"], 0.0)

    def test_multi_agent_local_executor_supports_codex_claude_and_neon(self) -> None:
        for prov, expected_iso in (("codex", "codex-sandbox"), ("claude", "claude-allowed-tools"), ("neon", "agy-sandbox")):
            view = {
                "sessions": {"agents": {"Exec1": _ag("Exec1", provider=prov, caps=["research", "local_exec"])}},
                "research": {}, "dispatch": {"dispatches": {}}, "learning": {}, "scheduling": {}, "supervision": {},
            }
            chosen = organization.select_local_executor(view, adaptive.rank_agents, now=_now())
            assert chosen is not None
            self.assertEqual(chosen["provider"], prov)
            self.assertIn(expected_iso, chosen["isolation"])

    def test_circular_wait_cycle_detection(self) -> None:
        snap = {
            "research": {
                "help_requests": {
                    "h1": {"status": "claimed", "requester_id": "Q01", "claimant_id": "Q02", "task_id": "T1"},
                    "h2": {"status": "claimed", "requester_id": "Q02", "claimant_id": "Q01", "task_id": "T2"},
                },
                "results": {
                    "r1": {"author_id": "Q01", "task_id": "T1", "status": "blocked"},
                    "r2": {"author_id": "Q02", "task_id": "T2", "status": "blocked"},
                },
            }
        }
        anomalies = harmony.detect_circular_wait(snap)
        self.assertEqual(len(anomalies), 1)
        self.assertEqual(anomalies[0]["issue_kind"], "circular_wait")
        self.assertEqual(anomalies[0]["severity"], "hard")
        self.assertEqual(set(anomalies[0]["members"]), {"Q01", "Q02"})

    def test_inspect_op_validation_and_incident_gate(self) -> None:
        with self.assertRaises(PermissionError):
            organization.validate_inspect_op("INSPECT: Q01 [turns 2] :: check", in_incident=False)
        parsed = organization.validate_inspect_op("INSPECT: Q01 [turns 3] :: check silent loop", in_incident=True)
        self.assertEqual(parsed["agent_id"], "Q01")
        self.assertEqual(parsed["turns"], 3)
        with self.assertRaises(ValueError):
            organization.validate_inspect_op("INSPECT: Q01 [turns 9] :: too many", in_incident=True)

    def test_multi_surface_improvement_and_canary_evaluation_and_reformulation(self) -> None:
        snap = {
            "control": {"incidents": {
                "i1": {"issue_kind": "circular_wait", "opened_at": "2026-12-08T10:00:00Z"},
                "i2": {"issue_kind": "circular_wait", "opened_at": "2026-12-09T10:00:00Z"},
            }},
            "supervision": {"audits": {}},
            "dispatch": {"dispatches": {
                "d1": {"dispatch_kind": "task", "status": "rejected"},
                "d2": {"dispatch_kind": "task", "status": "rejected"},
                "d3": {"dispatch_kind": "task", "status": "rejected"},
            }},
        }
        cands = organization.detect_weakness_candidates(snap, now=_now())
        surfaces = {organization.map_weakness_to_surface(c)["surface"] for c in cands}
        self.assertIn("ORG_STRUCTURE", surfaces)
        self.assertIn("PROMPT_AMENDMENT", surfaces)
        self.assertEqual(organization.map_weakness_to_surface({"kind": "code_defect:router"})["surface"], "SOURCE_CODE")
        self.assertEqual(organization.map_weakness_to_surface({"kind": "transport_latency"})["surface"], "PROTOCOL_PROCEDURE")

        keep = organization.evaluate_improvement_canary({"repair_rate": 0.25}, {"repair_rate": 0.10}, metric="repair_rate", direction="down")
        self.assertEqual(keep["decision"], "keep")
        rb = organization.evaluate_improvement_canary({"repair_rate": 0.10}, {"repair_rate": 0.30}, metric="repair_rate", direction="down")
        self.assertEqual(rb["decision"], "rollback")

        # Reformulation once, then reassess
        p_same = [{"summary": "still deriving bound"}, {"summary": "still deriving bound"}]
        self.assertEqual(organization.plan_reformulation(p_same, already_reformulated=False)["action"], "reformulate")
        self.assertEqual(organization.plan_reformulation(p_same, already_reformulated=True)["action"], "reassess")


if __name__ == "__main__":
    unittest.main()
