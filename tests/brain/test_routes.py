"""WS-1 tests: strict routing (no fallback), local wire budget, cross-process endpoint lock, CLI error classification."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from quad_brain import (
    control, dispatch, expertise, knowledge, learning, research, scheduling, sessions, signals, supervision,
)
from quad_brain.adapters.live import LiveCarrierQueue, _EndpointLock, classify_cli_error
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.runtime import Runtime


def _now() -> datetime:
    return datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)


def _owner(project: str = "p1") -> dict[str, object]:
    return {"id": "owner-1", "generation": 1, "role": "owner", "project": project}


class RouteAndHygieneTests(unittest.TestCase):
    def _setup(self, *, carrier: LiveCarrierQueue | None = None, local_ports: dict | None = None):
        domains = {
            "control": control, "sessions": sessions, "signals": signals, "scheduling": scheduling,
            "research": research, "knowledge": knowledge, "expertise": expertise,
            "learning": learning, "dispatch": dispatch, "supervision": supervision,
        }
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        db_path = Path(td.name) / "rt.sqlite3"
        rt = Runtime(db_path, domains)
        owner = _owner()
        rt.submit({"v": 1, "id": "obj", "project": "p1", "actor": "owner-1", "generation": 1,
                   "kind": "control.set_objective", "at": _now().isoformat(), "body": {"objective": "Test"}}, principal=owner)
        rt.submit({"v": 1, "id": "res", "project": "p1", "actor": "owner-1", "generation": 1,
                   "kind": "control.resume", "at": _now().isoformat(), "body": {}}, principal=owner)
        cq = LiveCarrierQueue(db_path) if carrier is True else carrier
        eng = QuadOrganizationEngine(
            rt, "p1", owner_principal=owner, ports={}, carrier_queue=cq, local_ports=local_ports or {}, clock=_now,
        )
        return rt, eng, owner

    def _register_ready(self, rt: Runtime, owner: dict, agent_id: str, *, transport: str, provider: str, role: str):
        rt.submit({"v": 1, "id": f"gr-{agent_id}", "project": "p1", "actor": "owner-1", "generation": 1,
                   "kind": "control.grant", "at": _now().isoformat(),
                   "body": {"id": agent_id, "role": role, "generation": 1}}, principal=owner)
        rt.submit({"v": 1, "id": f"reg-{agent_id}", "project": "p1", "actor": "owner-1", "generation": 1,
                   "kind": "sessions.register", "at": _now().isoformat(),
                   "body": {"agent_id": agent_id, "provider": provider, "transport": transport, "persistent": True,
                            "endpoint_ref": f"ep-{agent_id}", "roles": [role], "capabilities": ["research"],
                            "challenge_id": f"ch-{agent_id}", "challenge": "ok-1"}}, principal=owner)
        if transport == "chat":
            rt.submit({"v": 1, "id": f"bind-{agent_id}", "project": "p1", "actor": "owner-1", "generation": 1,
                       "kind": "sessions.bind_endpoint", "at": _now().isoformat(),
                       "body": {"agent_id": agent_id, "generation": 1, "endpoint_ref": f"th-{agent_id}",
                                "evidence": {"kind": "discover", "ref": "ev"}}}, principal=owner)
        rt.submit({"v": 1, "id": f"tv-{agent_id}", "project": "p1", "actor": "owner-1", "generation": 1,
                   "kind": "sessions.mark_transport_verified", "at": _now().isoformat(),
                   "body": {"agent_id": agent_id, "generation": 1, "evidence": {"transport": "ok"}}}, principal=owner)
        rt.submit({"v": 1, "id": f"pr-{agent_id}", "project": "p1", "actor": "owner-1", "generation": 1,
                   "kind": "sessions.prove", "at": _now().isoformat(),
                   "body": {"agent_id": agent_id, "generation": 1, "challenge_id": f"ch-{agent_id}",
                            "response": "ok-1", "identity": agent_id, "evidence": {"transport": "ok"}}}, principal=owner)

    def test_local_agent_without_port_is_unavailable_and_never_falls_back_to_carrier(self) -> None:
        rt, eng, owner = self._setup(carrier=True, local_ports={})
        self._register_ready(rt, owner, "Luna1", transport="local", provider="codex", role="local_luna")
        snap = rt.snapshot("p1")
        ag = snap["sessions"]["agents"]["Luna1"]
        self.assertEqual(eng._route_for("Luna1", ag), "unavailable")
        with self.assertRaises(PermissionError):
            eng._dispatch_to_agent(
                snap, agent_id="Luna1", role="local_luna", subject="s",
                instruction="hello", dispatch_kind="task", context_meta={},
            )
        # Refused before any dispatch ledger write!
        self.assertEqual(rt.snapshot("p1")["dispatch"]["dispatches"], {})

    def test_chat_agent_route_with_and_without_carrier(self) -> None:
        rt, eng, owner = self._setup(carrier=None)
        self._register_ready(rt, owner, "Q1", transport="chat", provider="chatgpt", role="quadron")
        ag = rt.snapshot("p1")["sessions"]["agents"]["Q1"]
        self.assertEqual(eng._route_for("Q1", ag), "unavailable")
        rt2, eng2, owner2 = self._setup(carrier=True)
        self._register_ready(rt2, owner2, "Q1", transport="chat", provider="chatgpt", role="quadron")
        ag2 = rt2.snapshot("p1")["sessions"]["agents"]["Q1"]
        self.assertEqual(eng2._route_for("Q1", ag2), "carrier_queue")

    def test_local_compose_allows_9000_chars_without_staging_while_chat_stages(self) -> None:
        rt, eng, _owner = self._setup()
        snap = rt.snapshot("p1")
        big_material = "x" * 8500
        text_local, meta_local = eng._compose(
            snap, route="local_port", instruction="Do the task.", briefing_args=None, material=big_material,
        )
        self.assertIsNone(meta_local["staged_material"])
        self.assertGreater(len(text_local), 8500)

        _text_chat, meta_chat = eng._compose(
            snap, route="carrier_queue", instruction="Do the task.", briefing_args=None, material=big_material,
        )
        self.assertIsNotNone(meta_chat["staged_material"])

    def test_endpoint_lock_mutual_exclusion_and_stale_reclaim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            lock1 = _EndpointLock(ws, "codex", "local:codex:L1")
            ok1, holder1 = lock1.acquire()
            self.assertTrue(ok1)
            self.assertIsNone(holder1)

            lock2 = _EndpointLock(ws, "codex", "local:codex:L1")
            ok2, holder2 = lock2.acquire()
            self.assertFalse(ok2)
            self.assertEqual(holder2, os.getpid())
            lock1.release()

            # Simulate stale lock with a dead PID
            lock1.path.write_text(json.dumps({"pid": 999999, "started_at": "2026-01-01T00:00:00Z"}), encoding="utf-8")
            ok3, holder3 = lock2.acquire()
            self.assertTrue(ok3)
            self.assertIsNone(holder3)
            lock2.release()

    def test_cli_error_classification(self) -> None:
        self.assertEqual(classify_cli_error("Error: thread already has an active writer"), "SESSION_LOCKED")
        self.assertEqual(classify_cli_error("Request failed: prompt is too long for context window"), "CONTEXT_EXHAUSTED")
        self.assertEqual(classify_cli_error("HTTP 401 Unauthorized: login required"), "AUTH_REQUIRED")
        self.assertEqual(classify_cli_error("HTTP 429 Too Many Requests: usage limit exceeded"), "RATE_LIMITED")
        self.assertEqual(classify_cli_error("unexpected segfault"), "ERROR")


if __name__ == "__main__":
    unittest.main()
