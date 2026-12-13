"""Verify the plain file handoff and shared memory against the real local ledger."""

from quad_brain.drive import FolderDrive
from quad_brain.research_memory import COMPACTION_SECONDS, EMPTY, MAX_MEMORY_BYTES, MEMORY_PATH, TITLE
from tests.brain.test_adaptive_round2 import EngineHarness


class ResearchMemoryTests(EngineHarness):
    def register_local_codex(self, name, model, role):
        self.submit("control.grant", {"id": name, "role": role, "generation": 1})
        self.submit("sessions.register", {
            "agent_id": name, "generation": 1, "provider": "codex", "transport": "local",
            "persistent": True, "endpoint_ref": f"local:codex:{name}", "roles": [role],
            "capabilities": ["research"], "challenge_id": name, "challenge": "ready",
            "cli_options": {"model": model},
        })
        self.submit("sessions.mark_transport_verified", {
            "agent_id": name, "generation": 1, "evidence": {"transport": "test fixture"},
        })
        self.submit("sessions.prove", {
            "agent_id": name, "generation": 1, "challenge_id": name, "response": "ready",
            "identity": name, "understood": "ready", "memory": "clean",
        })

    def test_result_wakes_a_luna_on_the_collection_tick_and_first_finisher_compacts(self):
        self.add_agent("Quadron-01", caps=["research", "drive_write"])
        self.add_agent("Quadron-02", caps=["research", "drive_write"])
        self.register_local_codex("Luna-01", "gpt-6-luna", "local_luna")
        self.register_local_codex("Sol-01", "gpt-6-sol", "local_sol")
        self.submit("control.set_objective", {"objective": "Compare current strategies"})
        self.submit("control.resume", {})
        reviews = []

        def review(turn):
            reviews.append(turn)
            return "Üç bağımsız tekrar aynı sonucu verdi. İncelenen girdilerle sınırlı."

        engine = self.engine({"Luna-01": review, "Sol-01": lambda _: self.fail("Sol was sent a review")})
        drive = FolderDrive(self.root / "drive")
        engine.ports.update(drive=drive, quadron_drive_results=True, shared_research=True)
        initial = engine.step()
        self.assertNotIn("errors", initial)
        path = drive.project_path("org1", MEMORY_PATH)
        self.assertEqual(path.read_text(encoding="utf-8"), TITLE + EMPTY)
        self.assertEqual(len(self.dispatches()), 2)

        def sender():
            job = engine.carrier_queue.claim_next("org1", carrier_id="luna", mode="cli")
            self.assertNotIn("QUAD-END", job["message_text"])
            engine.carrier_queue.report_done(job["job_id"], outcome="SENT", carrier_id="luna",
                                             claim_token=job["claim_token"], claim_generation=job["claim_generation"])
            record = self.snap()["dispatch"]["dispatches"][job["delivery_id"]]
            contract = record["parameters"]["quadron_drive_result"]
            return job["recipient"], contract["path"]

        quad, result_path = sender()
        other_quad, other_path = sender()
        self.clock.advance(10)
        drive.put("org1", result_path, b"Three independent replicates agreed in this sample.")
        engine._read_quadron_drive_replies()
        self.assertFalse(engine._pending_drive_replies)
        self.clock.advance(1)
        engine._read_quadron_drive_replies()
        tick = engine.step()
        self.assertNotIn("errors", tick)
        self.assertIn("research_memory:curate:Luna-01", tick["actions"])
        self.assertEqual(len(reviews), 1)
        self.assertIn(result_path.rsplit("/", 1)[1], reviews[0]["wire_text"])
        self.assertNotIn("QUAD-END", reviews[0]["wire_text"])
        engine.step()
        self.assertIn("Üç bağımsız tekrar", path.read_text(encoding="utf-8"))
        self.assertEqual(len(reviews), 1)

        self.clock.advance(COMPACTION_SECONDS)
        drive.put("org1", other_path, b"The second observation confirms the trend.")
        engine._read_quadron_drive_replies()
        self.clock.advance(1)
        engine._read_quadron_drive_replies()
        tick = engine.step()
        self.assertNotIn("errors", tick)
        self.assertIn(f"research_memory:compact:{other_quad}", tick["actions"])
        self.assertNotEqual(quad, other_quad)
        packet = [record for record in self.dispatches() if record["context"].get("memory_work") == "compact"]
        self.assertEqual(len(packet), 1)
        self.assertEqual(packet[0]["agent_id"], other_quad)
        compact = packet[0]
        ctx = compact["context"]
        self.assertEqual(len(reviews), 2)
        result = engine.ingest_agent_reply(delivery_id=compact["dispatch_id"], agent_id=other_quad, generation=1,
                                           raw_text="Üç doğrulama aynı sonucu verdi.")
        self.assertTrue(result["applied"])
        engine.step()
        updated = path.read_text(encoding="utf-8")
        self.assertIn("Üç doğrulama", updated)
        self.assertIn(other_path, updated)
        self.assertNotIn(result_path, updated)
        raw, state, _, overflow = engine._shared_memory()._view(ctx["objective_revision"], self.clock())
        self.assertEqual(state["generation"], 1)
        self.assertFalse(overflow)
        self.assertLessEqual(len(raw), MAX_MEMORY_BYTES)
