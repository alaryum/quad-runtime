"""Tests for WS-10 self-sustainability: archival, verified transient cleanup, tick instrumentation, F8 prompt refs."""
from __future__ import annotations

import contextlib
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quad_brain import artifacts, engine, sustainability
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.ui.composition import compose_profile


class SustainabilityTests(unittest.TestCase):
    def test_carrier_archive_terminal_jobs_and_latency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "quad.db"
            t0 = [datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)]
            q = LiveCarrierQueue(db_path, clock=lambda: t0[0])

            # Enqueue two jobs at t0: one will become consumed (terminal), one stays queued (non-terminal).
            j1 = q.enqueue_send(
                project="p1", effect_id="fx-1", delivery_id="d-1", recipient="Q01",
                generation=1, endpoint_ref="th-1", marker="M1", message_text="secret prompt payload",
            )
            j2 = q.enqueue_send(
                project="p1", effect_id="fx-2", delivery_id="d-2", recipient="Q02",
                generation=1, endpoint_ref="th-2", marker="M2", message_text="active prompt",
            )

            # Simulate lifecycle with advancing clock so latency metrics are non-zero.
            t0[0] += timedelta(seconds=5)
            # Bypass preflight by moving directly via sqlite? No: test _claim_one_tx requires runtime tables
            # when project tables exist; without runtime tables, we can test archive + latency directly on DB
            # or with a real Runtime. Let's use a real Runtime!
            with contextlib.closing(sqlite3.connect(db_path)) as db:
                db.execute(
                    "UPDATE carrier_jobs SET state='consumed', outcome='REPLY_READY', "
                    "claimed_at=?, sent_at=?, replied_at=?, consumed_at=?, reply_text='scientific reply', updated_at=? "
                    "WHERE job_id=?",
                    (
                        (t0[0]).isoformat(timespec="microseconds"),
                        (t0[0] + timedelta(seconds=3)).isoformat(timespec="microseconds"),
                        (t0[0] + timedelta(seconds=33)).isoformat(timespec="microseconds"),
                        (t0[0] + timedelta(seconds=35)).isoformat(timespec="microseconds"),
                        (t0[0] + timedelta(seconds=35)).isoformat(timespec="microseconds"),
                        j1["job_id"],
                    ),
                )
                db.commit()

            lat = q.latency_metrics("p1")
            self.assertEqual(lat["created_to_claimed"]["median_s"], 5.0)
            self.assertEqual(lat["claimed_to_sent"]["median_s"], 3.0)
            self.assertEqual(lat["sent_to_reply"]["median_s"], 30.0)
            self.assertEqual(lat["reply_to_applied"]["median_s"], 2.0)

            # At +10 days: too recent, nothing archived.
            t0[0] += timedelta(days=10)
            res_early = q.archive_terminal_jobs(older_than_days=30, project="p1")
            self.assertEqual(res_early["archived"], 0)

            # At +35 days: j1 archived, j2 (queued) untouched!
            t0[0] += timedelta(days=25)
            res = q.archive_terminal_jobs(older_than_days=30, project="p1")
            self.assertEqual(res["archived"], 1)
            self.assertEqual(res["remaining_active"], 1)
            self.assertEqual(res["total_archived"], 1)

            with contextlib.closing(sqlite3.connect(db_path)) as db:
                db.row_factory = sqlite3.Row
                active = db.execute("SELECT job_id FROM carrier_jobs").fetchall()
                self.assertEqual([r["job_id"] for r in active], [j2["job_id"]])
                arch = db.execute("SELECT * FROM carrier_jobs_archive WHERE job_id=?", (j1["job_id"],)).fetchone()
                self.assertIsNotNone(arch)
                self.assertEqual(arch["message_sha256"], j1["message_sha256"])
                self.assertNotIn("message_text", arch.keys())
                self.assertNotIn("reply_text", arch.keys())

    def test_cleanup_transient_io_refuses_unverified_and_protected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            io_dir = root / "engine_io"
            io_dir.mkdir()
            store = artifacts.ArtifactStore(root / "artifacts")
            now = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
            old_ts = (now - timedelta(days=10)).timestamp()
            recent_ts = (now - timedelta(days=1)).timestamp()

            # 1. Old transient file VERIFIED in ArtifactStore -> deleted
            f_ok = io_dir / "transient-1.txt"
            f_ok.write_bytes(b"verified transient bytes")
            store.put_compact("p1", b"verified transient bytes")
            os.utime(f_ok, (old_ts, old_ts))

            # 2. Old transient file NOT in ArtifactStore -> refused
            f_unver = io_dir / "transient-unverified.txt"
            f_unver.write_bytes(b"not in store")
            os.utime(f_unver, (old_ts, old_ts))

            # 3. Old scientific reply archive (even if in ArtifactStore) -> protected
            f_prot = io_dir / "reply_archive_001.md"
            f_prot.write_bytes(b"scientific reply")
            store.put_compact("p1", b"scientific reply")
            os.utime(f_prot, (old_ts, old_ts))

            # 4. Recent transient file -> skipped
            f_rec = io_dir / "transient-recent.txt"
            f_rec.write_bytes(b"verified transient bytes")
            os.utime(f_rec, (recent_ts, recent_ts))

            res = sustainability.cleanup_transient_io(io_dir, store, project="p1", older_than_days=7, now=now)
            self.assertEqual(res["deleted"], ["transient-1.txt"])
            self.assertEqual(res["skipped_unverified"], ["transient-unverified.txt"])
            self.assertEqual(res["skipped_protected"], ["reply_archive_001.md"])
            self.assertEqual(res["skipped_recent"], ["transient-recent.txt"])
            self.assertFalse(f_ok.exists())
            self.assertTrue(f_unver.exists())
            self.assertTrue(f_prot.exists())
            self.assertTrue(f_rec.exists())

    def test_tick_instrumentation_and_f8_prompt_refs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = compose_profile(Path(td) / "prof", enable_live_actions=True)
            rt, store = prof.runtime, prof.ports["artifact_store"]
            owner = {"id": "owner", "role": "owner", "generation": 1, "project": "p1"}
            rt.submit({
                "v": 1, "id": "init-1", "project": "p1", "actor": "owner", "generation": 1,
                "kind": "control.resume", "at": "2026-01-01T00:00:00+00:00", "body": {},
            }, principal=owner)
            rt.submit({
                "v": 1, "id": "grant-1", "project": "p1", "actor": "owner", "generation": 1,
                "kind": "control.grant", "at": "2026-01-01T00:00:01+00:00",
                "body": {"id": "Q01", "role": "researcher", "generation": 1},
            }, principal=owner)
            rt.submit({
                "v": 1, "id": "reg-1", "project": "p1", "actor": "owner", "generation": 1,
                "kind": "sessions.register", "at": "2026-01-01T00:00:02+00:00",
                "body": {
                    "agent_id": "Q01", "roles": ["researcher"], "capabilities": ["research"],
                    "transport": "chat", "endpoint_ref": "th-1", "readiness_level": "ready",
                    "challenge_id": "ch-1", "challenge": "verify-q01",
                },
            }, principal=owner)

            q = LiveCarrierQueue(rt.db_path)
            eng = engine.QuadOrganizationEngine(
                rt, "p1", owner_principal=owner,
                ports={"artifact_store": store},
                carrier_queue=q,
                agent_responders={"Q01": lambda rec: f"DONE: ok\nQUAD-END:{rec['marker']}"},
            )
            eng.step()
            st = eng.status()
            self.assertIn("tick_ms", st)
            self.assertIn("snapshot_ms", st)
            self.assertIn("drive_cycle_ms", st)
            self.assertEqual(st["tick_ms"]["n"], 1)
            self.assertIsNotNone(st["tick_ms"]["p95"])
            self.assertIn("carrier_latency", st["harmony_metrics"]["transport"])

            # Verify F8 prompt-ref helper uses ArtifactStore compact ref instead of inline text.
            sig = eng._signal_content_for_dispatch("d-1:Q01", "task", "A" * 5000)
            self.assertLess(len(sig["text"]), 100)
            self.assertEqual(len(sig["refs"]), 1)
            recovered = store.get_compact(sig["refs"][0], project="p1", max_bytes=10000)
            self.assertEqual(recovered.decode("utf-8"), "A" * 5000)


if __name__ == "__main__":
    unittest.main()
