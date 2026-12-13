from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from quad_brain import sessions


PROJECT = "project-one"
START = datetime(2026, 12, 8, tzinfo=timezone.utc)


def at(seconds: int = 0) -> str:
    return (START + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def command(kind: str, body: dict, *, seconds: int = 0, actor: str = "owner") -> dict:
    return {"v": 1, "id": f"cmd-{kind}-{seconds}", "project": PROJECT,
            "actor": actor, "principal": {"id": actor, "generation": 1,
                                            "role": "owner" if actor == "owner" else "carrier",
                                            "project": PROJECT},
            "generation": 1, "kind": kind, "at": at(seconds), "body": body}


class SessionDomainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state: dict = {}

    def apply(self, kind: str, body: dict, *, seconds: int = 0, actor: str = "owner") -> list[dict]:
        events = sessions.decide(self.state, command(kind, body, seconds=seconds, actor=actor))
        for seq, fact in enumerate(events, start=1):
            self.state = sessions.reduce(self.state, {"v": 1, "seq": seq, "project": PROJECT,
                                                       "kind": fact["kind"], "body": fact["body"]})
        return events

    def register_chat(self) -> dict:
        self.apply("sessions.register", {
            "agent_id": "Q07", "generation": 1, "transport": "chat", "endpoint_ref": "thread-7",
            "roles": ["researcher"], "capabilities": ["derive"], "challenge_id": "onboard-1",
            "challenge": "OK-ABC123",
        })
        return self.state["agents"]["Q07"]

    def prove(self, *, generation: int = 1, challenge_id: str = "onboard-1",
              response: str = "OK-ABC123", identity: str = "Q07") -> list[dict]:
        return self.apply("sessions.prove", {
            "agent_id": "Q07", "generation": generation, "challenge_id": challenge_id,
            "response": response, "identity": identity,
            "understood": "I continue the research line.", "memory": "fresh start",
        })

    def test_registration_requires_challenge_and_proof_for_readiness(self) -> None:
        self.register_chat()
        agent = self.state["agents"]["Q07"]
        self.assertEqual(agent["state"], "challenging")
        self.assertEqual(agent["readiness"], "unverified")
        self.assertFalse(sessions.ready_agents(self.state))
        self.assertNotIn("OK-ABC123", repr(agent))

        with self.assertRaisesRegex(ValueError, "challenge response"):
            self.prove(response="wrong-code")
        self.assertEqual(agent["state"], "challenging")
        events = self.prove()
        self.assertEqual([event["kind"] for event in events], ["sessions.ready"])
        self.assertTrue(sessions.is_ready(self.state["agents"]["Q07"]))
        self.assertEqual(sessions.ready_agents(self.state)[0]["agent_id"], "Q07")

    def test_generation_replacement_keeps_old_generation_until_verified(self) -> None:
        self.register_chat()
        self.prove()
        self.apply("sessions.replace", {
            "agent_id": "Q07", "generation": 2, "endpoint_ref": "thread-7-new",
            "challenge_id": "onboard-2", "challenge": "OK-NEW456",
        })
        current = self.state["agents"]["Q07"]
        self.assertEqual((current["generation"], current["state"]), (1, "ready"))
        self.assertEqual(current["replacement"]["state"], "challenging")
        self.assertEqual([agent["generation"] for agent in sessions.ready_agents(self.state)], [1])

        self.apply("sessions.observe", {"agent_id": "Q07", "generation": 2,
                                         "observation": "disconnected"}, seconds=2)
        self.assertEqual(self.state["agents"]["Q07"]["generation"], 1)
        self.assertEqual(self.state["agents"]["Q07"]["replacement"]["state"], "disconnected")
        self.assertTrue(sessions.is_ready(self.state["agents"]["Q07"]))

        events = self.apply("sessions.prove", {
            "agent_id": "Q07", "generation": 2, "challenge_id": "onboard-2",
            "response": "OK-NEW456", "identity": "Q07", "understood": "Continuing.", "memory": "restored",
        }, seconds=3)
        self.assertEqual([event["kind"] for event in events], ["sessions.replaced"])
        current = self.state["agents"]["Q07"]
        self.assertEqual((current["generation"], current["state"]), (2, "ready"))
        self.assertEqual(current["endpoint_ref"], "thread-7-new")
        self.assertEqual(current["stale_fallback"]["generation"], 1)
        self.assertEqual(current["stale_fallback"]["state"], "stale")
        with self.assertRaisesRegex(ValueError, "stale or unknown"):
            self.apply("sessions.observe", {"agent_id": "Q07", "generation": 1,
                                             "observation": "idle"}, seconds=4)

    def test_busy_is_reachable_but_not_assignable_and_disconnected_is_separate(self) -> None:
        self.register_chat()
        self.prove()
        self.apply("sessions.observe", {"agent_id": "Q07", "observation": "busy"}, seconds=1)
        agent = self.state["agents"]["Q07"]
        self.assertEqual((agent["state"], agent["reachability"], agent["activity"]),
                         ("busy", "reachable", "busy"))
        self.assertFalse(sessions.ready_agents(self.state))
        self.apply("sessions.observe", {"agent_id": "Q07", "observation": "disconnected"}, seconds=2)
        agent = self.state["agents"]["Q07"]
        self.assertEqual((agent["state"], agent["reachability"]), ("disconnected", "disconnected"))
        self.assertEqual(agent["retry_count"], 1)
        self.assertEqual(agent["next_retry_at"], at(7))

    def test_recovery_claim_is_exclusive_actor_bound_and_uses_capped_backoff(self) -> None:
        self.register_chat()
        self.prove()
        self.apply("sessions.observe", {"agent_id": "Q07", "observation": "disconnected"}, seconds=1)
        with self.assertRaisesRegex(ValueError, "backoff"):
            self.apply("sessions.claim_recovery", {"agent_id": "Q07", "claim_id": "claim-early"}, seconds=5,
                       actor="worker-a")

        second = 2
        while True:
            retry_at = self.state["agents"]["Q07"]["next_retry_at"]
            due = int((datetime.fromisoformat(retry_at) - START).total_seconds())
            claim_id = f"claim-{second}"
            self.apply("sessions.claim_recovery", {"agent_id": "Q07", "claim_id": claim_id},
                       seconds=due, actor="worker-a")
            with self.assertRaisesRegex(ValueError, "active recovery claim"):
                self.apply("sessions.claim_recovery", {"agent_id": "Q07", "claim_id": "claim-other"},
                           seconds=due + 1, actor="worker-b")
            with self.assertRaises(PermissionError):
                self.apply("sessions.release_recovery", {"agent_id": "Q07", "claim_id": claim_id,
                                                           "outcome": "failed"}, seconds=due + 1,
                           actor="worker-b")
            self.apply("sessions.release_recovery", {"agent_id": "Q07", "claim_id": claim_id,
                                                       "outcome": "failed"}, seconds=due + 1,
                       actor="worker-a")
            agent = self.state["agents"]["Q07"]
            self.assertEqual(agent["state"], "disconnected")
            if agent["next_retry_at"] == at(due + 1 + sessions.BACKOFF_CAP_SECONDS):
                break
            second += 1
        self.assertEqual(agent["retry_count"], 7)
        self.assertEqual(agent["next_retry_at"], at(due + 1 + 300))

    def test_expired_recovery_claim_is_recorded_before_another_claim(self) -> None:
        self.register_chat()
        self.prove()
        self.apply("sessions.observe", {"agent_id": "Q07", "observation": "disconnected"}, seconds=1)
        self.apply("sessions.claim_recovery", {"agent_id": "Q07", "claim_id": "claim-1"},
                   seconds=6, actor="worker-a")
        events = self.apply("sessions.claim_recovery", {"agent_id": "Q07", "claim_id": "claim-2"},
                            seconds=67, actor="worker-b")
        self.assertEqual([event["kind"] for event in events], ["sessions.recovery_expired"])
        self.assertIsNone(self.state["agents"]["Q07"]["recovery_claim"])
        self.assertEqual(self.state["agents"]["Q07"]["retry_count"], 2)

    def test_project_scope_and_local_persistence_are_enforced(self) -> None:
        self.register_chat()
        with self.assertRaises(PermissionError):
            sessions.decide({"sessions": self.state}, {**command("sessions.observe", {
                "agent_id": "Q07", "observation": "idle"}), "project": "project-two"})
        with self.assertRaisesRegex(ValueError, "persistent"):
            sessions.decide({}, command("sessions.register", {
                "agent_id": "Claude-1", "transport": "local", "persistent": False,
                "endpoint_ref": "claude-session", "challenge_id": "c", "challenge": "code",
            }))

        with self.assertRaises(PermissionError):
            sessions.decide({}, command("sessions.register", {
                "agent_id": "Q08", "endpoint_ref": "thread-8", "challenge_id": "c", "challenge": "code",
            }, actor="carrier"))
        with self.assertRaisesRegex(ValueError, "headless"):
            sessions.decide({}, command("sessions.register", {
                "agent_id": "Neon-1", "transport": "local", "persistent": True, "headless": True,
                "endpoint_ref": "neon-session", "challenge_id": "c", "challenge": "code",
            }))
        with self.assertRaisesRegex(ValueError, "generation"):
            sessions.decide({}, command("sessions.register", {
                "agent_id": "Q08", "generation": True, "endpoint_ref": "thread-8",
                "challenge_id": "c", "challenge": "code",
            }))
        with self.assertRaisesRegex(ValueError, "transport"):
            sessions.decide({}, command("sessions.register", {
                "agent_id": "Q08", "transport": [], "endpoint_ref": "thread-8",
                "challenge_id": "c", "challenge": "code",
            }))

    def test_unknown_events_are_ignored(self) -> None:
        self.assertEqual(sessions.reduce({}, {"kind": "research.opened", "project": PROJECT, "body": {}}), {})
        self.assertEqual(sessions.reduce({}, {"kind": "sessions.future_fact", "project": PROJECT, "body": {}}), {})


if __name__ == "__main__":
    unittest.main()
