"""Offline Luna send and Drive reply handoff through the real queue and engine."""
import hashlib
import json
import time
from pathlib import Path
from threading import Event
from unittest.mock import patch

from quad_brain import quadron_results
from quad_brain.drive import FolderDrive
from tests.brain.test_adaptive_round2 import EngineHarness


class QuadronDriveResultTests(EngineHarness):
    def test_luna_send_and_verified_drive_receipt_are_bound_and_deduplicated(self):
        self.add_agent("Quadron", caps=["research", "drive_write"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Compare methods", "objective": "Use matched runs"})
        eng = self.engine()
        drive = FolderDrive(self.root / "drive")
        eng.ports.update(drive=drive, quadron_drive_results=True)
        eng._step_schedule_and_dispatch([])

        record, = self.dispatches("task")
        contract = record["parameters"]["quadron_drive_result"]
        self.assertIsNone(eng.carrier_queue.claim_next("org1", carrier_id="desktop", mode="desktop"))
        self.assertIsNone(eng.carrier_queue.claim_next("org1", carrier_id="external"))
        sent = eng.carrier_queue.claim_next("org1", carrier_id="luna", mode="cli")
        self.assertEqual(sent["action"], "send")
        self.assertIn(contract["path"], sent["message_text"])
        reply = ("Both matched runs reproduced the baseline.\nEVIDENCE: bench:replay\n"
                 "COMPARE: Both settings matched under identical conditions.\n"
                 "FALSIFY: A divergent repeat with the same seed would overturn this.\n"
                 f"DONE\nQUAD-END:{record['marker']}")
        raw = (quadron_results._header(contract) + "\n\n" + reply).encode("utf-8")
        invalid = raw.replace(b"PROJECT org1", b"PROJECT other")
        with self.assertRaises(ValueError):
            quadron_results.parse(invalid, "org1", record)
        drive.put("other", contract["path"], raw)
        drive.put("org1", contract["path"], raw)

        eng._read_quadron_drive_replies()
        eng._harvest_quadron_drive_replies([])
        self.assertEqual(self.snap()["research"]["results"], {})
        eng.carrier_queue.report_done(sent["job_id"], outcome="SENT", carrier_id="luna",
                                      claim_token=sent["claim_token"], claim_generation=sent["claim_generation"])
        self.clock.advance(100)
        self.assertIsNone(eng.carrier_queue.claim_next("org1", carrier_id="luna", mode="cli"))
        file_on_drive = drive.project_path("org1", contract["path"])
        file_on_drive.write_bytes(invalid)
        eng._read_quadron_drive_replies()
        error_count = eng._error_seq
        eng._read_quadron_drive_replies()
        self.assertEqual(eng._error_seq, error_count)
        self.assertFalse(eng._pending_drive_replies)
        file_on_drive.write_bytes(raw)
        for _ in range(2):
            eng._read_quadron_drive_replies()
            eng._harvest_quadron_drive_replies([])

        self.assertEqual(len(self.snap()["research"]["results"]), 1)
        self.assertEqual(eng.carrier_queue.get_job_by_effect("org1", sent["effect_id"])["state"], "consumed")
        receipt, = eng.carrier_queue.drive_reply_receipts("org1")
        self.assertEqual(receipt["delivery_id"], record["dispatch_id"])
        self.assertEqual(receipt["assignment_id"], record["context"]["assignment_id"])
        self.assertEqual(receipt["file_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertLessEqual(receipt["first_observed_at"], receipt["verified_at"])
        self.assertLessEqual(receipt["verified_at"], receipt["collected_at"])
        self.assertEqual(eng.carrier_queue.drive_reply_receipts("other"), [])

        eng._step_drive([])
        collection = eng.status()["quadron_result_collection"]
        self.assertEqual(collection["location"], "mounted_drive")
        entry, = [json.loads(line) for line in Path(collection["path"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(entry["assignment_id"], record["context"]["assignment_id"])
        self.assertEqual(entry["file_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(entry["reply_text"], reply)
        self.assertEqual(entry["dispatch_status"], "replied")
        self.assertTrue(drive.project_path("org1", contract["path"]).is_file())

        duplicate = eng.ingest_agent_reply(delivery_id=record["dispatch_id"], agent_id="Quadron", generation=1,
                                           raw_text=reply, marker=record["marker"], strict_wire=True)
        self.assertEqual(duplicate["reason"], "dispatch_already_replied")
        self.assertEqual(len(eng.carrier_queue.drive_reply_receipts("org1")), 1)

    def test_retry_uses_a_different_file_and_challenge(self):
        first = quadron_results.make_contract("org1", "Q01", 2, "assignment-1")
        second = quadron_results.make_contract("org1", "Q01", 2, "assignment-1")
        self.assertNotEqual(first["challenge"], second["challenge"])
        self.assertNotEqual(first["path"], second["path"])

    def test_drive_reply_and_aggregate_publish_while_bulk_drive_worker_is_stalled(self):
        self.add_agent("Quadron", caps=["research", "drive_write"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Compare methods", "objective": "Use matched runs"})
        eng = self.engine(poll_interval_seconds=6)
        drive = FolderDrive(self.root / "drive")
        eng.ports.update(drive=drive, quadron_drive_results=True)
        eng._step_schedule_and_dispatch([])
        record, = self.dispatches("task")
        contract = record["parameters"]["quadron_drive_result"]
        sent = eng.carrier_queue.claim_next("org1", carrier_id="luna", mode="cli")
        eng.carrier_queue.report_done(sent["job_id"], outcome="SENT", carrier_id="luna",
                                      claim_token=sent["claim_token"], claim_generation=sent["claim_generation"])

        bulk_started = Event()
        release_bulk = Event()
        bulk_calls = []

        def slow_bulk_publish(_actions):
            bulk_calls.append(time.monotonic())
            bulk_started.set()
            release_bulk.wait(5)

        raw = (quadron_results._header(contract) + "\n\nRepeated runs matched.\nEVIDENCE: bench:replay\n"
               "COMPARE: Both settings matched.\nFALSIFY: A divergent repeat would overturn the result.\n"
               f"DONE\nQUAD-END:{record['marker']}").encode("utf-8")
        with patch.object(eng, "_publish_drive_memory", slow_bulk_publish):
            eng.start()
            try:
                self.assertTrue(bulk_started.wait(2))
                with patch.object(drive, "write_managed", side_effect=OSError("mounted Drive write unavailable")):
                    drive.put("org1", contract["path"], raw)
                    deadline = time.monotonic() + 2.5
                    while time.monotonic() < deadline and eng._quadron_result_view.get("drive_status") != "unavailable":
                        time.sleep(0.02)
                    view = eng._quadron_result_view
                    self.assertEqual(view["count"], 1, view)
                    self.assertEqual(view["location"], "local")
                    self.assertEqual(view["drive_status"], "unavailable")
                    self.assertEqual(len(bulk_calls), 1)
                    exported, = Path(view["path"]).read_text(encoding="utf-8").splitlines()
                    self.assertEqual(json.loads(exported)["delivery_id"], record["dispatch_id"])
                    self.assertEqual(len(eng.carrier_queue.drive_reply_receipts("org1")), 1)
                    receipt, = eng.carrier_queue.drive_reply_receipts("org1")
                    self.assertEqual(eng.read_reply_archive(eng._reply_archive_uri(receipt["file_sha256"]),
                                                            max_bytes=quadron_results.MAX_RESULT_BYTES), raw)
            finally:
                release_bulk.set()
                eng.stop()
