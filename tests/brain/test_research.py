from __future__ import annotations

import unittest

from quad_brain import research


PROJECT = "theory-demo"


def agent(generation: int = 1, *, capabilities: list[str] | None = None,
          state: str = "Ready", capacity: int = 1) -> dict:
    return {"generation": generation, "state": state,
            "capabilities": list(capabilities or []), "capacity": capacity}


class ResearchStateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state: dict = {}
        self.sessions = {
            "agents": {
                "alice": agent(capabilities=["analysis"]),
                "bob": agent(capabilities=["analysis", "review"]),
                "carol": agent(capabilities=["analysis"]),
                "critic": agent(capabilities=["review"]),
                "math": agent(capabilities=["math"]),
                "data": agent(capabilities=["data"]),
                "allrounder": agent(capabilities=["math", "data"]),
                "offline": agent(capabilities=["math"], state="offline"),
            }
        }
        self.minute = 0

    def send(self, kind: str, actor: str, body: dict, *, generation: int = 1,
             at: str | None = None) -> list[dict]:
        if at is None:
            self.minute += 1
            at = f"2026-12-08T10:{self.minute:02d}:00+00:00"
        command = {"v": 1, "id": f"c-{self.minute}-{kind}", "project": PROJECT,
                   "actor": actor, "generation": generation, "kind": f"research.{kind}",
                   "at": at, "body": body}
        view = {"research": self.state, "sessions": self.sessions}
        facts = research.decide(view, command)
        for fact in facts:
            fact = {**fact, "project": PROJECT}
            self.state = research.reduce(self.state, fact)
        return facts

    def open_task(self, task_id: str, *, opportunity_id: str | None = None,
                  branch_id: str | None = None, approach: str | None = None,
                  capabilities: list[str] | None = None, dependencies: list[str] | None = None) -> None:
        body = {"task_id": task_id, "title": task_id, "objective": f"Study {task_id}",
                "required_capabilities": capabilities or [], "dependencies": dependencies or []}
        if opportunity_id:
            body["opportunity_id"] = opportunity_id
        if branch_id:
            body["branch_id"] = branch_id
            body["approach"] = approach
        self.send("open", "owner", body)

    def test_independent_branches_and_peer_driven_revision(self) -> None:
        self.send("open", "owner", {"record_type": "opportunity", "opportunity_id": "O-1",
                                    "title": "Symmetry question", "objective": "Find invariant"})
        self.open_task("T-a", opportunity_id="O-1", branch_id="B-a", approach="algebraic proof")
        self.open_task("T-b", opportunity_id="O-1", branch_id="B-b", approach="counterexample search")
        self.send("assign", "owner", {"task_id": "T-a", "assignment_id": "A-a", "agent_id": "alice"})
        with self.assertRaisesRegex(ValueError, "different researchers"):
            self.send("assign", "owner", {"task_id": "T-b", "assignment_id": "A-b", "agent_id": "alice"})
        self.send("assign", "owner", {"task_id": "T-b", "assignment_id": "A-b", "agent_id": "bob"})

        self.send("result", "alice", {"assignment_id": "A-a", "result_id": "R-a",
                                      "summary": "The boundary term cancels under reflection.",
                                      "evidence": ["derivation:reflection-cancellation"], "status": "complete"})
        self.send("result", "bob", {"assignment_id": "A-b", "result_id": "R-b",
                                    "summary": "The search was changed to test the boundary case directly.",
                                    "influenced_by": ["R-a"],
                                    "revision_reason": "Alice's cancellation identifies the boundary condition.",
                                    "plan_revision": "Add a boundary-only counterexample search.",
                                    "evidence": ["search:boundary-case"], "status": "complete"})
        revised = self.state["results"]["R-b"]
        self.assertEqual(revised["influenced_by"], ["R-a"])
        self.assertIn("boundary-only", revised["plan_revision"])

        with self.assertRaises(PermissionError):
            self.send("review", "bob", {"review_id": "RV-self", "result_id": "R-b",
                                        "decision": "challenge", "critique": "Self review."})
        self.send("review", "critic", {"review_id": "RV-1", "result_id": "R-b",
                                       "decision": "revise", "critique": "The search does not cover zero amplitude.",
                                       "evidence": ["counterexample:zero-amplitude"]})
        self.assertEqual(self.state["reviews"]["RV-1"]["reviewer_id"], "critic")
        self.assertNotEqual(self.state["reviews"]["RV-1"]["author_id"], "critic")
        self.send("close_opportunity", "owner", {"opportunity_id": "O-1"})
        self.assertEqual(self.state["opportunities"]["O-1"]["status"], "closed")
        with self.assertRaisesRegex(ValueError, "closed opportunity"):
            self.open_task("T-late", opportunity_id="O-1", branch_id="B-late", approach="numeric check")

    def test_dependency_cycle_is_rejected_and_dependencies_gate_assignment(self) -> None:
        self.open_task("T-1")
        self.open_task("T-2")
        self.send("add_dependency", "owner", {"task_id": "T-1", "dependency_id": "T-2"})
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.send("add_dependency", "owner", {"task_id": "T-2", "dependency_id": "T-1"})
        with self.assertRaisesRegex(ValueError, "not complete"):
            self.send("assign", "owner", {"task_id": "T-1", "assignment_id": "A-1", "agent_id": "alice"})

    def test_help_expiry_reassignment_failure_and_requester_resolution(self) -> None:
        self.open_task("T-help")
        self.send("request_help", "alice", {"help_id": "H-1", "task_id": "T-help",
                                             "capabilities": ["analysis"], "question": "Check the edge case."})
        self.send("claim_help", "bob", {"help_id": "H-1"},
                  at="2026-12-08T10:10:00+00:00")
        with self.assertRaisesRegex(ValueError, "has not expired"):
            self.send("expire_help", "scheduler", {"help_id": "H-1"},
                      at="2026-12-08T10:14:59+00:00")
        self.send("expire_help", "scheduler", {"help_id": "H-1"},
                  at="2026-12-08T10:15:00+00:00")
        self.assertEqual(self.state["help_requests"]["H-1"]["status"], "open")

        self.send("claim_help", "carol", {"help_id": "H-1"},
                  at="2026-12-08T10:16:00+00:00")
        self.send("reply_help", "carol", {"help_id": "H-1", "outcome": "failed",
                                          "text": "I could not verify the edge case."},
                  at="2026-12-08T10:17:00+00:00")
        self.assertEqual(self.state["help_requests"]["H-1"]["status"], "open")
        self.assertEqual(self.state["help_requests"]["H-1"]["replies"][-1]["outcome"], "failed")

        self.send("claim_help", "bob", {"help_id": "H-1"},
                  at="2026-12-08T10:18:00+00:00")
        self.send("reply_help", "bob", {"help_id": "H-1", "outcome": "answered",
                                        "text": "The edge value is excluded by the stated premise."},
                  at="2026-12-08T10:19:00+00:00")
        self.assertEqual(self.state["help_requests"]["H-1"]["status"], "awaiting_requester")
        with self.assertRaises(PermissionError):
            self.send("resolve_help", "bob", {"help_id": "H-1", "resolution": "resolved"})
        self.send("resolve_help", "alice", {"help_id": "H-1", "resolution": "resolved",
                                             "note": "Verified against the premise."})
        self.assertEqual(self.state["help_requests"]["H-1"]["status"], "resolved")

    def test_team_uses_only_ready_available_capabilities(self) -> None:
        self.open_task("T-team", capabilities=["math", "data"])
        facts = self.send("propose_team", "owner", {"team_id": "TEAM-1", "task_id": "T-team"})
        team = facts[0]["body"]["team"]
        self.assertEqual({member["agent_id"] for member in team["members"]}, {"allrounder"})
        assignment_id = facts[0]["body"]["assignments"][0]["assignment_id"]
        self.assertEqual(self.state["assignments"][assignment_id]["generation"], 1)
        self.assertEqual(self.state["tasks"]["T-team"]["status"], "active")

    def test_generation_and_project_scoping(self) -> None:
        self.open_task("T-gen", capabilities=["analysis"])
        self.send("assign", "owner", {"task_id": "T-gen", "assignment_id": "A-gen", "agent_id": "alice"})
        with self.assertRaises(PermissionError):
            self.send("result", "alice", {"assignment_id": "A-gen", "result_id": "R-stale",
                                          "summary": "stale", "status": "complete"}, generation=2)
        with self.assertRaises(ValueError):
            research.reduce(self.state, {"project": "other-project", "kind": "research.opened",
                                         "body": {"task": {"id": "foreign"}}})


if __name__ == "__main__":
    unittest.main()
