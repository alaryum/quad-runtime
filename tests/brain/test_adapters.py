from __future__ import annotations

import unittest

from quad_brain.adapters.fakes import FakeChatPort, FakeLocalSessionPort
from quad_brain.adapters.specifications import REAL_INTEGRATION_SPECS


class FakeAdapterTests(unittest.TestCase):
    def test_chat_fake_preserves_thread_and_distinguishes_busy_from_disconnected(self) -> None:
        chat = FakeChatPort()
        chat.set_reply("Q07", 1, "thread-7", {"identity": "Q07", "code": "OK-1"})
        result = chat.send(agent_id="Q07", generation=1, thread_ref="thread-7",
                           message="onboarding", idempotency_key="send-1")
        self.assertEqual(result["outcome"], "SENT")
        self.assertEqual(chat.latest_reply(agent_id="Q07", generation=1,
                                           thread_ref="thread-7")["code"], "OK-1")
        self.assertEqual(chat.send(agent_id="Q07", generation=1, thread_ref="thread-7",
                                   message="changed retry", idempotency_key="send-1")["outcome"], "SENT")
        self.assertEqual(len(chat.sent), 1)

        chat.set_status("Q07", 1, "busy")
        self.assertEqual(chat.send(agent_id="Q07", generation=1, thread_ref="thread-7",
                                   message="pulse", idempotency_key="send-busy")["outcome"], "THREAD_BUSY")
        chat.set_status("Q07", 1, "disconnected")
        self.assertEqual(chat.send(agent_id="Q07", generation=1, thread_ref="thread-7",
                                   message="pulse", idempotency_key="send-down")["outcome"], "NO_ROLLOUT_FOUND")
        self.assertIsNone(chat.latest_reply(agent_id="Q07", generation=1, thread_ref="thread-7"))

    def test_local_fake_only_addresses_existing_persistent_endpoint(self) -> None:
        local = FakeLocalSessionPort()
        local.set_status("claude-session", "busy")
        observation = local.observe_existing(agent_id="Claude-1", generation=3,
                                             endpoint_ref="claude-session")
        self.assertEqual(observation["reachability"], "reachable")
        self.assertEqual(observation["activity"], "busy")
        self.assertEqual(local.send_to_existing(agent_id="Claude-1", generation=3,
                                                endpoint_ref="claude-session", request_id="pulse-1",
                                                payload="work")["outcome"], "BUSY")
        local.set_status("claude-session", "ready")
        self.assertEqual(local.send_to_existing(agent_id="Claude-1", generation=3,
                                                endpoint_ref="claude-session", request_id="pulse-2",
                                                payload="work")["outcome"], "QUEUED")
        local.set_status("claude-session", "disconnected")
        self.assertEqual(local.send_to_existing(agent_id="Claude-1", generation=3,
                                                endpoint_ref="claude-session", request_id="pulse-3",
                                                payload="work")["outcome"], "DISCONNECTED")
        self.assertEqual(len(local.deliveries), 1)
        self.assertFalse(hasattr(local, "launch"))

    def test_real_integration_specs_are_explicitly_prepared_not_live(self) -> None:
        by_id = {spec["id"]: spec for spec in REAL_INTEGRATION_SPECS}
        self.assertIn("quad_v2/onboarding.py:quadron_onboarding", by_id["chat-onboarding-proof"]["baseline"])
        self.assertIn("THREAD_BUSY", by_id["carrier-thread-outcomes"]["contract"])
        self.assertIn("headless", by_id["persistent-claude-neon-callback"]["contract"])
        self.assertIn("--resume", by_id["provider-session-persistence"]["contract"])
        self.assertTrue(all("real" not in spec.get("live_call", "") for spec in REAL_INTEGRATION_SPECS))


if __name__ == "__main__":
    unittest.main()
