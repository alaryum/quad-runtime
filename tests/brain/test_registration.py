"""WS-5 tests: QUADREG registration, Drive proofs, handshake, replacement memory check, enrollment, legacy migration."""
from __future__ import annotations

import tempfile
import multiprocessing
import os
import sqlite3
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quad_brain import control, dispatch, drive_memory, registration, sessions
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.drive import FolderDrive
from quad_brain.runtime import Runtime


def _start_quadron_process(db_path: str, drive_path: str, barrier: Any, result_queue: Any) -> None:
    """Child-process entry point for the registration lock regression."""
    try:
        db = Path(db_path)
        owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": "p1"}
        runtime = Runtime(db, {"control": control, "sessions": sessions, "dispatch": dispatch})
        drive = FolderDrive(Path(drive_path))
        publisher = drive_memory.DriveMemoryPublisher(db)
        carrier = LiveCarrierQueue(db)
        manager = registration.RegistrationManager(db)
        barrier.wait(timeout=15)
        started = manager.start_quadron(
            runtime, owner, "p1", agent_id="Q-process-race", drive=drive,
            publisher=publisher, carrier_queue=carrier,
        )
        result_queue.put(("ok", started["token"]))
    except Exception as exc:
        result_queue.put(("error", str(exc)))


def _crash_while_holding_start_lock(lock_path: str, locked_event: Any) -> None:
    db = sqlite3.connect(lock_path, timeout=10)
    db.execute("BEGIN IMMEDIATE")
    locked_event.set()
    os._exit(0)


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


class RegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-reg-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.db = self.root / "profile.sqlite3"
        self.drive = FolderDrive(self.root / "QUAD")
        self.clock = _Clock()
        self.owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": "p1"}
        self.rt = Runtime(self.db, {"control": control, "sessions": sessions, "dispatch": dispatch}, clock=self.clock)
        self.pub = drive_memory.DriveMemoryPublisher(self.db, clock=self.clock)
        self.cq = LiveCarrierQueue(self.db, clock=self.clock)
        self.rm = registration.RegistrationManager(self.db, clock=self.clock)

    def test_quadron_happy_path_discover_drive_proofs_handshake_ready_and_enrollment(self) -> None:
        started = self.rm.start_quadron(
            self.rt, self.owner, "p1", agent_id="Q01",
            drive=self.drive, publisher=self.pub, carrier_queue=self.cq,
        )
        tok = started["token"]
        self.assertTrue(tok.startswith("QUADREG-"))
        self.assertTrue(self.drive.root_path("ORG/ROLES/QUADRON.md").is_file())
        self.assertIsNotNone(started["discover_job_id"])

        # URL binding rejected
        with self.assertRaises(ValueError):
            self.rm.bind_discovered(self.rt, self.owner, tok, thread_id="https://chatgpt.com/c/123", evidence={"k": "v"})

        # Real thread id bound
        bound = self.rm.bind_discovered(self.rt, self.owner, tok, thread_id="thread-real-42",
                                        evidence={"discover_job": started["discover_job_id"]}, carrier_queue=self.cq)
        self.assertEqual(bound["state"], "bound")
        self.assertIsNotNone(bound["onboarding_poll_job_id"])

        # Quadron creates HELLO file and appends edit-ok to EDIT_TEST.md
        reg = self.rm.get(tok)
        assert reg is not None
        self.drive.project_path("p1", f"agents/Q01/{reg['hello_name']}").write_text(reg["hello_code"] + "\n", encoding="utf-8")
        ed = self.drive.project_path("p1", "agents/Q01/EDIT_TEST.md")
        ed.write_text(ed.read_text(encoding="utf-8") + "edit-ok\n", encoding="utf-8")

        onboard_reply = (
            f"identity: Q01\n"
            f"drive\\_read: {reg['drive_read_code']}\n"
            "drive\\_write: done\n"
            "drive_edit: done\n"
            "understood: I research and publish evidence to Drive.\n"
            f"QUAD-END:{reg['onboard_marker']}"
        )
        ov = self.rm.verify_onboarding(self.rt, self.owner, tok, onboard_reply, drive=self.drive)
        self.assertTrue(ov["ok"])
        self.assertEqual(set(ov["granted"]), {"drive_read", "drive_write", "drive_edit"})

        # Handshake missing nonce fails
        bad_hs = self.rm.verify_handshake(self.rt, self.owner, tok, "hello there")
        self.assertFalse(bad_hs["ok"])

        # Matching handshake promotes to ready & saves to org_agents
        good_hs = self.rm.verify_handshake(self.rt, self.owner, tok, f"ok {reg['handshake_nonce']}", job_id="cj-hs1", carrier_id="C1")
        self.assertTrue(good_hs["ok"])
        self.assertEqual(good_hs["state"], "ready")
        ag = self.rt.snapshot("p1")["sessions"]["agents"]["Q01"]
        self.assertEqual(ag["readiness_level"], "ready")
        self.assertTrue(sessions.is_eligible(ag)[0])

        # Enroll into a second project p2 reusing fresh evidence (<=7d)
        owner_p2 = {**self.owner, "project": "p2"}
        enr = self.rm.enroll_in_project(self.rt, owner_p2, "p2", "Q01", skip_handshake_if_24h=True)
        self.assertEqual(enr["state"], "ready")
        self.assertIn("drive_edit", enr["capabilities"])

        # Replacement flow with memory grounding check
        rep = self.rm.start_quadron(
            self.rt, self.owner, "p1", agent_id="Q01",
            drive=self.drive, publisher=self.pub, carrier_queue=self.cq,
            purpose="replace", active_summary="Verify scaling exponent on benchmark B2",
        )
        self.assertEqual(rep["generation"], 2)
        self.assertTrue(self.drive.root_path("AGENTS/Q01/PROFILE.md").is_file())
        self.assertTrue(self.drive.project_path("p1", "agents/Q01/WORKING.md").is_file())
        rep_reg = self.rm.get(rep["token"])
        assert rep_reg is not None
        self.rm.bind_discovered(self.rt, self.owner, rep["token"], thread_id="thread-real-99", evidence={"k": "v"})
        self.drive.project_path("p1", f"agents/Q01/{rep_reg['hello_name']}").write_text(rep_reg["hello_code"] + "\n", encoding="utf-8")
        bad = self.rm.verify_onboarding(
            self.rt, self.owner, rep["token"],
            f"identity: Q01\ndrive_read: {rep_reg['drive_read_code']}\ndrive_write: done\n"
            "continue: Plan a flower arrangement.\nunderstood: continuing.\n",
            drive=self.drive,
        )
        self.assertFalse(bad["memory_verified"])
        blocked = self.rm.verify_handshake(self.rt, self.owner, rep["token"], f"ok {rep_reg['handshake_nonce']}")
        self.assertEqual(blocked["reason"], "replacement_memory_unverified")
        snapshot = self.rt.snapshot("p1")
        self.assertEqual(snapshot["sessions"]["agents"]["Q01"]["endpoint_ref"], "thread-real-42")
        self.assertEqual(snapshot["control"]["grants"]["Q01"]["generation"], 1)
        ov_rep = self.rm.verify_onboarding(
            self.rt, self.owner, rep["token"],
            f"identity: Q01\ndrive_read: {rep_reg['drive_read_code']}\ndrive_write: done\ndrive_edit: done\n"
            "continue: Verify scaling exponent on benchmark B2 next.\nunderstood: continuing.\n",
            drive=self.drive, checkpoint_summary="Verify scaling exponent on benchmark B2",
        )
        self.assertTrue(ov_rep["memory_verified"])
        ready = self.rm.verify_handshake(self.rt, self.owner, rep["token"], f"ok {rep_reg['handshake_nonce']}")
        self.assertTrue(ready["ok"])
        snapshot = self.rt.snapshot("p1")
        self.assertEqual(snapshot["sessions"]["agents"]["Q01"]["endpoint_ref"], "thread-real-99")
        self.assertEqual(snapshot["control"]["grants"]["Q01"]["generation"], 2)

    def test_wrong_identity_drive_fail_phrase_expiry_and_legacy_migration(self) -> None:
        started = self.rm.start_quadron(self.rt, self.owner, "p1", agent_id="Q02", drive=self.drive, publisher=self.pub, manual_mode=True)
        tok = started["token"]
        # Wrong identity fails
        res_bad = self.rm.bind_manual(self.rt, self.owner, tok, reply_text="identity: Q99\ndrive_read: DR-000\n", drive=self.drive)
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["reason"], "identity_mismatch")

        # Expired token rejected
        started2 = self.rm.start_quadron(self.rt, self.owner, "p1", agent_id="Q03", drive=self.drive, publisher=self.pub)
        self.clock.advance(25 * 3600)
        with self.assertRaises(ValueError):
            self.rm.bind_discovered(self.rt, self.owner, started2["token"], thread_id="th-late", evidence={"k": "v"})

        # Legacy URL agent migrated to require_reregistration
        self.rt.submit({
            "v": 1, "id": "leg1", "project": "p1", "actor": "owner-1", "generation": 1,
            "kind": "sessions.register", "at": self.clock().isoformat(),
            "body": {"agent_id": "OldQ", "transport": "chat", "persistent": True,
                     "endpoint_ref": "chatgpt:abc123", "roles": ["quadron"], "capabilities": ["research"],
                     "challenge_id": "c1", "challenge": "ok"},
        }, principal=self.owner)
        migrated = self.rm.migrate_legacy_agents(self.rt, self.owner, "p1")
        self.assertEqual(migrated, ["require_reregistration:OldQ"])
        old_ag = self.rt.snapshot("p1")["sessions"]["agents"]["OldQ"]
        self.assertEqual(old_ag["readiness_level"], "registered")
        self.assertFalse(sessions.is_eligible(old_ag)[0])

    def test_concurrent_controllers_cannot_overwrite_active_onboarding_challenge(self) -> None:
        other_manager = registration.RegistrationManager(self.db, clock=self.clock)
        barrier = threading.Barrier(2)

        def begin(manager: registration.RegistrationManager):
            barrier.wait(timeout=5)
            return manager.start_quadron(
                self.rt, self.owner, "p1", agent_id="Q-race", drive=self.drive,
                publisher=self.pub, carrier_queue=self.cq,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(begin, manager) for manager in (self.rm, other_manager)]
            results = []
            errors = []
            for future in futures:
                try:
                    results.append(future.result(timeout=15))
                except ValueError as exc:
                    errors.append(str(exc))

        self.assertEqual(len(results), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("active QUADREG registration", errors[0])
        reg = self.rm.get(results[0]["token"])
        assert reg is not None
        challenge = self.drive.project_path("p1", "agents/Q-race/CHALLENGE.txt").read_text(encoding="utf-8")
        self.assertIn(reg["drive_read_code"], challenge)
        with self.rm._connect() as db:
            rows = db.execute("SELECT count(*) FROM registrations WHERE project='p1' AND agent_id='Q-race'").fetchone()
        self.assertEqual(rows[0], 1)

    def test_separate_processes_cannot_overwrite_active_onboarding_challenge(self) -> None:
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(2)
        result_queue = context.Queue()
        args = (str(self.db), str(self.drive.root), barrier, result_queue)
        processes = [context.Process(target=_start_quadron_process, args=args) for _ in range(2)]
        for process in processes:
            process.start()
        results = [result_queue.get(timeout=40) for _ in processes]
        for process in processes:
            process.join(timeout=40)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            self.assertEqual(process.exitcode, 0)

        successes = [value for kind, value in results if kind == "ok"]
        errors = [value for kind, value in results if kind == "error"]
        self.assertEqual(len(successes), 1, results)
        self.assertEqual(len(errors), 1, results)
        self.assertIn("active QUADREG registration", errors[0])
        manager = registration.RegistrationManager(self.db, clock=self.clock)
        reg = manager.get(successes[0])
        assert reg is not None
        challenge = self.drive.project_path("p1", "agents/Q-process-race/CHALLENGE.txt").read_text(encoding="utf-8")
        self.assertIn(reg["drive_read_code"], challenge)
        with manager._connect() as db:
            rows = db.execute(
                "SELECT count(*) FROM registrations WHERE project='p1' AND agent_id='Q-process-race'"
            ).fetchone()
        self.assertEqual(rows[0], 1)

    def test_start_lock_is_released_after_holder_process_crashes(self) -> None:
        context = multiprocessing.get_context("spawn")
        locked = context.Event()
        lock_path = registration._registration_start_lock_path(self.db, "p1", "Q-crash-retry")
        holder = context.Process(target=_crash_while_holding_start_lock, args=(str(lock_path), locked))
        holder.start()
        self.assertTrue(locked.wait(timeout=15))
        holder.join(timeout=15)
        self.assertEqual(holder.exitcode, 0)

        started = self.rm.start_quadron(
            self.rt, self.owner, "p1", agent_id="Q-crash-retry", drive=self.drive,
            publisher=self.pub, carrier_queue=self.cq,
        )
        reg = self.rm.get(started["token"])
        assert reg is not None
        challenge = self.drive.project_path("p1", "agents/Q-crash-retry/CHALLENGE.txt").read_text(encoding="utf-8")
        self.assertIn(reg["drive_read_code"], challenge)

    def test_discovery_outbox_failure_rolls_back_registration_and_allows_retry(self) -> None:
        class FailingCarrierQueue:
            @staticmethod
            def enqueue_discover_tx(*_args: Any, **_kwargs: Any) -> None:
                raise RuntimeError("simulated discovery outbox failure")

        with self.assertRaisesRegex(RuntimeError, "simulated discovery outbox failure"):
            self.rm.start_quadron(
                self.rt, self.owner, "p1", agent_id="Q-atomic", drive=self.drive,
                publisher=self.pub, carrier_queue=FailingCarrierQueue(),
            )

        snapshot = self.rt.snapshot("p1")
        self.assertNotIn("Q-atomic", snapshot.get("sessions", {}).get("agents", {}))
        with self.rm._connect() as db:
            count = db.execute(
                "SELECT count(*) FROM registrations WHERE project='p1' AND agent_id='Q-atomic'"
            ).fetchone()[0]
        self.assertEqual(count, 0)
        self.assertEqual(self.cq.list_jobs("p1"), [])

        retried = self.rm.start_quadron(
            self.rt, self.owner, "p1", agent_id="Q-atomic", drive=self.drive,
            publisher=self.pub, carrier_queue=self.cq,
        )
        reg = self.rm.get(retried["token"])
        self.assertIsNotNone(reg)
        with self.rm._connect() as db:
            job = db.execute("SELECT token FROM carrier_jobs WHERE kind='discover' AND project='p1'").fetchone()
        self.assertEqual(job["token"], retried["token"])
        self.assertIn("Q-atomic", self.rt.snapshot("p1")["sessions"]["agents"])


if __name__ == "__main__":
    unittest.main()
