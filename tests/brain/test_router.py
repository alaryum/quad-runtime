"""WS-7 tests: message router, receipt vs. processing/resolution, agent urgent, F8 signals folding, general ASK."""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone

from quad_brain import research, router, signals


def _now() -> datetime:
    return datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)


def _agent(aid: str, *, provider: str, caps: list[str] | None = None) -> dict:
    return {
        "agent_id": aid, "provider": provider, "transport": "chat" if provider == "chatgpt" else "local",
        "state": "ready", "readiness": "verified", "readiness_level": "ready", "generation": 1,
        "endpoint_ref": f"ep:{aid}", "capabilities": caps or ["research"],
    }


class RouterAndLifecycleTests(unittest.TestCase):
    def _snap(self) -> dict:
        return {
            "sessions": {"agents": {
                "Q01": _agent("Q01", provider="chatgpt", caps=["research"]),
                "Q02": _agent("Q02", provider="chatgpt", caps=["research", "review"]),
                "Luna1": _agent("Luna1", provider="codex", caps=["research", "local_exec"]),
                "Claude1": _agent("Claude1", provider="claude", caps=["research", "review", "supervision"]),
            }},
            "research": {"teams": {"T1": {"id": "T1", "members": ["Q01", "Q02", "Luna1"]}}},
            "signals": {"messages": {}, "deliveries": {}},
        }

    def test_recipient_resolution_and_all_forbidden_for_agents(self) -> None:
        snap = self._snap()
        self.assertEqual(router.resolve_recipients(snap, "Q02", sender="Q01"), (["Q02"], None))
        self.assertEqual(router.resolve_recipients(snap, "owner", sender="Q01"), (["owner"], None))
        self.assertEqual(router.resolve_recipients(snap, "cap:local_exec", sender="Q01"), (["Luna1"], None))
        self.assertEqual(router.resolve_recipients(snap, "kind:claude", sender="Q01"), (["Claude1"], None))
        self.assertEqual(router.resolve_recipients(snap, "team:T1", sender="Q01"), (["Q02", "Luna1"], None))
        snap["research"]["teams"]["T1"]["members"] = [{"agent_id": "Q01", "generation": 1},
                                                       {"agent_id": "Luna1", "generation": 1}]
        self.assertEqual(router.resolve_recipients(snap, "team:T1", sender="Q01"), (["Luna1"], None))
        recips, err = router.resolve_recipients(snap, "all", sender="Q01")
        self.assertEqual(recips, [])
        self.assertEqual(err, "broadcast_all_forbidden_for_agents")
        recips_own, err_own = router.resolve_recipients(snap, "all", sender="owner", is_owner_sender=True)
        self.assertIsNone(err_own)
        self.assertEqual(len(recips_own), 4)

    def test_team_address_keeps_all_twenty_registered_members(self) -> None:
        members = [f"Q{index:02d}" for index in range(1, 21)]
        snap = {"sessions": {"agents": {aid: _agent(aid, provider="chatgpt") for aid in members}},
                "research": {"teams": {"full-roster": {"members": members + ["Q02", "unknown"]}}}}
        self.assertEqual(router.resolve_recipients(snap, "team:full-roster", sender="Q01"), (members[1:], None))

    def test_thresholds_urgent_wakeup_and_busy_interrupt_policy(self) -> None:
        snap = self._snap()
        now = _now()
        # Low-salience SAY (40) to Claude (threshold 70) is held (not woken immediately)
        snap["signals"]["messages"]["m1"] = {
            "id": "m1", "sender": "Q01", "kind": "say", "priority": 40, "origin": "agent_reply",
            "created_at": now.isoformat(), "content": {"text": "minor update"},
        }
        snap["signals"]["deliveries"]["m1:Claude1"] = {
            "message_id": "m1", "recipient": "Claude1", "state": "pending", "created_at": now.isoformat(),
        }
        plan1 = router.plan_routing(snap, now=now, route_for=lambda aid, a: "local_port" if a["transport"] == "local" else "carrier_queue")
        self.assertEqual(plan1["standalone_batches"], [])

        # Agent-initiated URGENT (90) wakes Claude immediately!
        snap["signals"]["messages"]["m2"] = {
            "id": "m2", "sender": "Q01", "kind": "urgent", "priority": 90, "origin": "agent_reply",
            "created_at": (now - timedelta(seconds=400)).isoformat(), "content": {"text": "critical flaw in lemma 2"},
        }
        snap["signals"]["deliveries"]["m2:Claude1"] = {
            "message_id": "m2", "recipient": "Claude1", "state": "pending",
            "created_at": (now - timedelta(seconds=400)).isoformat(),
        }
        plan2 = router.plan_routing(snap, now=now, route_for=lambda aid, a: "local_port")
        self.assertEqual(len(plan2["standalone_batches"]), 1)
        self.assertEqual(plan2["standalone_batches"][0]["recipient"], "Claude1")
        self.assertIn("m2:Claude1", plan2["standalone_batches"][0]["delivery_ids"])

        # Busy Quadron + agent URGENT: alerts if wait >300s when interrupt disabled; interrupts when enabled!
        snap["signals"]["deliveries"]["m2:Q02"] = {
            "message_id": "m2", "recipient": "Q02", "state": "pending",
            "created_at": (now - timedelta(seconds=400)).isoformat(),
        }
        plan_busy_no_int = router.plan_routing(
            snap, now=now, route_for=lambda aid, a: "carrier_queue", busy_agents={"Q02", "Claude1"},
            allow_agent_urgent_interrupt=False,
        )
        self.assertEqual(len(plan_busy_no_int["urgent_busy_alerts"]), 2)
        plan_busy_int = router.plan_routing(
            snap, now=now, route_for=lambda aid, a: "local_port" if a["transport"] == "local" else "carrier_queue",
            busy_agents={"Q02", "Claude1"},
            allow_agent_urgent_interrupt=True,
        )
        self.assertEqual(len(plan_busy_int["standalone_batches"]), 1)
        self.assertTrue(plan_busy_int["standalone_batches"][0]["interrupt"])

    def test_receipt_does_not_equal_processing_or_resolution(self) -> None:
        snap = self._snap()
        snap["signals"]["messages"]["m-ask"] = {"id": "m-ask", "sender": "Q01", "kind": "ask", "origin": "agent_reply", "content": {"text": "check X"}}
        snap["signals"]["messages"]["m-say"] = {"id": "m-say", "sender": "Q01", "kind": "say", "origin": "agent_reply", "content": {"text": "FYI"}}
        snap["signals"]["deliveries"]["m-ask:Q02"] = {"message_id": "m-ask", "recipient": "Q02", "state": "pending"}
        snap["signals"]["deliveries"]["m-say:Q02"] = {"message_id": "m-say", "recipient": "Q02", "state": "pending"}

        # Work reply does NOT address m-ask -> m-ask stays `received` (NOT completed!), m-say is receipt_only
        outcomes1 = router.classify_inbox_outcomes(
            "task", ["m-ask:Q02", "m-say:Q02"],
            {"status": "complete", "summary": "Finished my own task."}, snap,
        )
        by_id = {o["delivery_id"]: o for o in outcomes1}
        self.assertEqual(by_id["m-ask:Q02"]["state"], "received")
        self.assertTrue(by_id["m-ask:Q02"]["needs_explicit_resolution"])
        self.assertFalse(by_id["m-ask:Q02"]["processed_explicit"])
        self.assertEqual(by_id["m-say:Q02"]["state"], "completed")
        self.assertEqual(by_id["m-say:Q02"]["ack_kind"], "receipt_only")

        # REPLY reports progress. It cannot close the request.
        outcomes2 = router.classify_inbox_outcomes(
            "task", ["m-ask:Q02"],
            {"status": "complete", "summary": "Done.", "messages": [{"kind": "reply", "re": "m-ask", "body": "Received."}]}, snap,
        )
        self.assertEqual(outcomes2[0]["state"], "received")
        self.assertFalse(outcomes2[0]["processed_explicit"])
        outcomes3 = router.classify_inbox_outcomes(
            "task", ["m-ask:Q02"],
            {"messages": [{"kind": "reply", "re": "m-ask", "body": "Measured X=7", "resolution": "resolved"}]},
            snap,
        )
        self.assertEqual(outcomes3[0]["state"], "completed")
        self.assertTrue(outcomes3[0]["processed_explicit"])

    def test_piggyback_keeps_complete_utf8_body_for_unanswered_and_pending_messages(self) -> None:
        body = "CASE-17: " + ("café Δ evidence " * 32) + "\nartifact:sha256:tail-ref  "
        for state, include_pending in (("received", False), ("pending", True)):
            with self.subTest(state=state):
                snap = self._snap()
                did = f"m-{state}:Q02"
                snap["signals"]["messages"][f"m-{state}"] = {
                    "id": f"m-{state}", "sender": "Q01", "kind": "ask", "origin": "owner_panel",
                    "content": {"text": body},
                }
                snap["signals"]["deliveries"][did] = {
                    "message_id": f"m-{state}", "recipient": "Q02", "state": state,
                    "needs_explicit_resolution": state == "received",
                }

                result = router.select_piggyback(
                    snap, "Q02", include_pending=include_pending, max_chars=1400,
                )
                line = next(line for line in result["text"].splitlines() if line.startswith(f"[{did}]"))
                prefix = f"[{did}] from Q01 (ask): "

                self.assertEqual(result["delivery_ids"], [did])
                self.assertEqual(set(result), {"text", "delivery_ids"})
                self.assertTrue(line.startswith(prefix))
                self.assertEqual(json.loads(line[len(prefix):]), body)
                self.assertLessEqual(len(result["text"]), 1400)
                self.assertIn("artifact:sha256:tail-ref", line)

    def test_piggyback_skips_oversized_message_whole_and_tries_shorter_one(self) -> None:
        snap = self._snap()
        for mid, kind, body in (("large", "ask", "CASE-99 " + "x" * 500),
                                ("small", "say", "evidence:ref-2")):
            snap["signals"]["messages"][mid] = {
                "id": mid, "sender": "Q01", "kind": kind, "origin": "owner_panel",
                "content": {"text": body},
            }
            snap["signals"]["deliveries"][f"{mid}:Q02"] = {
                "message_id": mid, "recipient": "Q02", "state": "received",
                "needs_explicit_resolution": True,
            }

        result = router.select_piggyback(snap, "Q02", max_chars=240)

        self.assertEqual(result["delivery_ids"], ["small:Q02"])
        self.assertIn("evidence:ref-2", result["text"])
        self.assertNotIn("CASE-99", result["text"])
        self.assertIn("CASE-99", snap["signals"]["messages"]["large"]["content"]["text"])

    def test_f8_signals_folding_bounds_engine_deliveries_and_preserves_pending(self) -> None:
        state = {"messages": {}, "deliveries": {}, "message_order": [], "delivery_order": []}
        for i in range(2050):
            mid = f"eng-{i}"
            did = f"{mid}:Q01"
            state["messages"][mid] = {"id": mid, "origin": "engine"}
            state["deliveries"][did] = {"message_id": mid, "state": "completed"}
            state["message_order"].append(mid)
            state["delivery_order"].append(did)
        # Add one pending engine delivery and one completed agent message (must NEVER be folded)
        state["messages"]["eng-open"] = {"id": "eng-open", "origin": "engine"}
        state["deliveries"]["eng-open:Q01"] = {"message_id": "eng-open", "state": "pending"}
        state["delivery_order"].append("eng-open:Q01")
        state["messages"]["ag-1"] = {"id": "ag-1", "origin": "agent_reply"}
        state["deliveries"]["ag-1:Q02"] = {"message_id": "ag-1", "state": "completed"}
        state["delivery_order"].append("ag-1:Q02")

        signals._fold_completed_engine_deliveries(state, keep=2000)
        self.assertEqual(state["folded_engine_deliveries"], 50)
        self.assertIn("eng-open:Q01", state["deliveries"])
        self.assertIn("ag-1:Q02", state["deliveries"])
        self.assertEqual(len(state["deliveries"]), 2002)

    def test_general_non_task_help_request_with_target_agent(self) -> None:
        ev = research._request_help(
            {"tasks": {}, "help_requests": {}}, "Q01", 1, _now(),
            {"help_id": "h-gen-1", "task_id": None, "target_agent": "Q02", "question": "Which prior paper?"},
        )
        hr = ev[0]["body"]["help_request"]
        self.assertIsNone(hr["task_id"])
        self.assertEqual(hr["scope"], "general")
        self.assertEqual(hr["target_agent"], "Q02")


if __name__ == "__main__":
    unittest.main()
