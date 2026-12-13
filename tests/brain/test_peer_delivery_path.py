from uuid import uuid4

from tests.brain.test_adaptive_round2 import EngineHarness


class PeerDeliveryTests(EngineHarness):
    def local(self, name):
        principal = {"id": name, "generation": 1, "role": "local_luna", "project": "org1"}
        self.submit("control.grant", {"id": name, "role": "local_luna", "generation": 1})
        self.submit("sessions.register", {
            "agent_id": name, "generation": 1, "transport": "local", "provider": "codex",
            "persistent": True, "endpoint_ref": f"local:codex:{name}", "roles": ["local_luna"],
            "capabilities": ["research"], "pool": "default", "challenge_id": f"ch-{name}", "challenge": "OK",
        })
        self.submit("sessions.mark_transport_verified", {"agent_id": name, "generation": 1,
                                                         "evidence": {"transport": "offline test"}})
        self.submit("sessions.prove", {"agent_id": name, "generation": 1, "challenge_id": f"ch-{name}",
                                     "response": "OK", "identity": name, "understood": "ready", "memory": "clean"})
        return principal

    def test_authored_signal_commits_then_wakes_its_own_native_queue(self):
        author = self.local("Sol")
        self.local("Luna")
        self.submit("control.resume", {})
        engine = self.engine()
        threads = {name: str(uuid4()) for name in ("Luna", "Sol")}
        engine.ports["codex_peer_binding"] = lambda snap, src, dst: {
            "sender_id": src, "sender_generation": 1, "sender_thread_id": threads[src],
            "sender_endpoint_ref": f"local:codex:{src}", "agent_id": dst, "generation": 1,
            "thread_id": threads[dst], "endpoint_ref": f"local:codex:{dst}",
        }
        visible = []
        engine.carrier_queue.codex_peer_wakeup = lambda: visible.extend(self.dispatches("message"))
        self.submit("signals.publish", {"message_id": "coord", "recipients": ["Luna"], "kind": "say",
                                       "origin": "agent_message", "priority": 5, "subject": "Evidence",
                                       "content": {"text": "Which benchmark?"}}, author)
        engine._route_new_peer_messages(["peer_message_published:coord"])
        record, = visible
        job = engine.carrier_queue.get_job_by_effect("org1", record["effect_id"])
        self.assertEqual((record["transport_identity"], job["transport"]), ("codex_peer", "codex_peer"))
        self.assertEqual((job["endpoint_ref"], job["priority"]), ("local:codex:Luna", 90))
        self.assertIn("Codex peer message from Sol to Luna", job["message_text"])
        self.assertIn("Which benchmark?", job["message_text"])
        engine._route_new_peer_messages(["peer_message_published:coord"])
        self.assertEqual(len(self.dispatches("message")), 1)
        engine.ports["codex_peer_binding"] = lambda *_: None
        self.submit("signals.publish", {"message_id": "missing", "recipients": ["Luna"], "kind": "say",
                                       "origin": "agent_message", "subject": "Missing route",
                                       "content": {"text": "Check availability"}}, author)
        engine._route_new_peer_messages(["peer_message_published:missing"])
        self.assertEqual(len(self.dispatches("message")), 1)
