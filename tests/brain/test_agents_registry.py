"""WS-1 tests: agent capability/provider registry, readiness levels, and evidence enforcement."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from quad_brain import agents, control, sessions
from quad_brain.runtime import Runtime


def _now_iso() -> str:
    return datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc).isoformat()


def _owner(project: str = "p1") -> dict[str, object]:
    return {"id": "owner-1", "generation": 1, "role": "owner", "project": project}


class AgentsRegistryTests(unittest.TestCase):
    def _rt(self) -> Runtime:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return Runtime(Path(td.name) / "rt.sqlite3", {"control": control, "sessions": sessions})

    def _submit(self, rt: Runtime, cid: str, kind: str, body: dict[str, object]) -> None:
        rt.submit({"v": 1, "id": cid, "project": "p1", "actor": "owner-1", "generation": 1,
                   "kind": kind, "at": _now_iso(), "body": body}, principal=_owner())

    def test_provider_profiles_and_url_detection(self) -> None:
        self.assertEqual(agents.provider_of({"provider": "codex"}), "codex")
        self.assertEqual(agents.provider_of({"roles": ["claude"]}), "claude")
        self.assertEqual(agents.provider_of({"roles": ["local_luna"]}), "codex")
        self.assertEqual(agents.provider_of({"roles": ["neon"]}), "neon")
        self.assertEqual(agents.provider_of({"roles": ["quadron"]}), "chatgpt")
        self.assertEqual(agents.tier({"provider": "chatgpt"}), 0)
        self.assertEqual(agents.tier({"provider": "codex"}), 1)
        self.assertEqual(agents.tier({"provider": "claude"}), 3)
        self.assertEqual(agents.tier({"provider": "neon"}), 3)
        self.assertTrue(agents.is_url_like("https://chatgpt.com/c/1234"))
        self.assertTrue(agents.is_url_like("chatgpt.com/c/abcd"))
        self.assertFalse(agents.is_url_like("thread-abc-123"))

    def test_evidence_caps_filtered_on_register_and_require_evidence_on_grant(self) -> None:
        rt = self._rt()
        self._submit(rt, "r1", "sessions.register", {
            "agent_id": "Q01", "provider": "chatgpt", "transport": "chat", "persistent": True,
            "endpoint_ref": "pending:abc123", "roles": ["quadron"],
            "capabilities": ["research", "drive_read", "drive_write"],
            "challenge_id": "c1", "challenge": "ok-1",
        })
        ag = rt.snapshot("p1")["sessions"]["agents"]["Q01"]
        self.assertEqual(ag["readiness_level"], "registered")
        self.assertEqual(ag["capabilities"], ["research"])
        with self.assertRaises(ValueError):
            self._submit(rt, "g1", "sessions.grant_capability", {
                "agent_id": "Q01", "capability": "drive_read", "evidence": None,
            })
        with self.assertRaises(ValueError):
            self._submit(rt, "g2", "sessions.grant_capability", {
                "agent_id": "Q01", "capability": "drive_read",
                "evidence": {"kind": "wrong_kind", "ref": "x", "at": _now_iso()},
            })
        self._submit(rt, "g3", "sessions.grant_capability", {
            "agent_id": "Q01", "capability": "drive_read",
            "evidence": {"kind": "drive_challenge", "ref": "sha:123", "at": _now_iso()},
        })
        ag2 = rt.snapshot("p1")["sessions"]["agents"]["Q01"]
        self.assertIn("drive_read", ag2["capabilities"])
        self.assertEqual(ag2["capability_evidence"]["drive_read"]["kind"], "drive_challenge")

    def test_readiness_progression_and_eligibility(self) -> None:
        rt = self._rt()
        self._submit(rt, "r1", "sessions.register", {
            "agent_id": "Q02", "provider": "chatgpt", "transport": "chat", "persistent": True,
            "endpoint_ref": "pending:tok1", "roles": ["quadron"], "capabilities": ["research"],
            "challenge_id": "c2", "challenge": "ok nonce1",
        })
        ag = rt.snapshot("p1")["sessions"]["agents"]["Q02"]
        ok, reason = sessions.is_eligible(ag)
        self.assertFalse(ok)
        self.assertEqual(reason, "agent_not_ready:registered")

        # URL endpoint must be rejected for chat bind
        with self.assertRaises(ValueError):
            self._submit(rt, "b-bad", "sessions.bind_endpoint", {
                "agent_id": "Q02", "generation": 1,
                "endpoint_ref": "https://chatgpt.com/c/999",
                "evidence": {"kind": "discover", "ref": "ev1"},
            })

        # Valid bind -> bound
        self._submit(rt, "b1", "sessions.bind_endpoint", {
            "agent_id": "Q02", "generation": 1,
            "endpoint_ref": "thread-real-001",
            "evidence": {"kind": "discover", "ref": "ev1"},
        })
        ag = rt.snapshot("p1")["sessions"]["agents"]["Q02"]
        self.assertEqual(ag["readiness_level"], "bound")
        ok, reason = sessions.is_eligible(ag)
        self.assertFalse(ok)
        self.assertEqual(reason, "agent_not_ready:bound")

        # Cannot prove before transport_verified
        with self.assertRaises(ValueError):
            self._submit(rt, "p-early", "sessions.prove", {
                "agent_id": "Q02", "generation": 1, "challenge_id": "c2",
                "response": "ok nonce1", "identity": "Q02",
            })

        # Mark transport verified -> prove -> ready
        self._submit(rt, "tv1", "sessions.mark_transport_verified", {
            "agent_id": "Q02", "generation": 1,
            "evidence": {"transport": "carrier_handshake", "job_id": "cj-1"},
        })
        ag = rt.snapshot("p1")["sessions"]["agents"]["Q02"]
        self.assertEqual(ag["readiness_level"], "transport_verified")
        ok, reason = sessions.is_eligible(ag)
        self.assertFalse(ok)
        self.assertEqual(reason, "agent_not_ready:transport_verified")

        self._submit(rt, "p1", "sessions.prove", {
            "agent_id": "Q02", "generation": 1, "challenge_id": "c2",
            "response": "ok nonce1", "identity": "Q02",
            "evidence": {"transport": "carrier_handshake"},
        })
        ag = rt.snapshot("p1")["sessions"]["agents"]["Q02"]
        self.assertEqual(ag["readiness_level"], "ready")
        ok, reason = sessions.is_eligible(ag)
        self.assertTrue(ok, reason)

    def test_legacy_record_without_readiness_level_remains_eligible(self) -> None:
        rt = self._rt()
        self._submit(rt, "r1", "sessions.register", {
            "agent_id": "Legacy1", "transport": "chat", "persistent": True,
            "endpoint_ref": "legacy-ref", "roles": ["quadron"], "capabilities": ["research"],
            "challenge_id": "cl1", "challenge": "code",
        })
        self._submit(rt, "p1", "sessions.prove", {
            "agent_id": "Legacy1", "generation": 1, "challenge_id": "cl1",
            "response": "code", "identity": "Legacy1", "understood": "yes", "memory": "yes",
        })
        ag = rt.snapshot("p1")["sessions"]["agents"]["Legacy1"]
        self.assertNotIn("readiness_level", ag)
        ok, _ = sessions.is_eligible(ag)
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
