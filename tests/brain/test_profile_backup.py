from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timezone
from pathlib import Path

from quad_brain import context_archive
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.artifacts import ArtifactStore
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.profile_backup import backup_profile, main as restore_main, restore_profile
from quad_brain.ui.composition import compose_profile


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


class ProfileBackupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="quad-profile-backup-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = "pbackup"
        self.clock = _Clock()
        self.owner = {"id": "owner", "generation": 1, "role": "owner", "project": self.project}
        self.db = self.root / "profile.sqlite3"
        self.profile = compose_profile(self.db, enable_live_actions=True,
                                       artifact_root=self.root / "artifacts", clock=self.clock)
        self.runtime = self.profile.runtime
        self.store = self.profile.ports["artifact_store"]
        self.queue = LiveCarrierQueue(self.db, clock=self.clock)
        self._seq = 0

    def submit(self, kind: str, body: dict) -> None:
        self._seq += 1
        cmd = {"v": 1, "id": f"cmd-{self._seq}", "project": self.project, "actor": "owner",
               "generation": 1, "kind": kind, "at": self.clock().isoformat(), "body": body}
        self.runtime.submit(cmd, principal=self.owner)

    def make_dispatch(self) -> str:
        self.submit("control.set_objective", {"objective": "Improve the result using project evidence."})
        self.submit("control.resume", {})
        self.submit("control.grant", {"id": "A", "role": "quadron", "generation": 1})
        self.submit("sessions.register", {
            "agent_id": "A", "generation": 1, "transport": "chat", "persistent": False,
            "endpoint_ref": "chat:A", "roles": ["quadron"], "capabilities": ["research"],
            "pool": "default", "challenge_id": "challenge-A", "challenge": "OK-A"})
        self.submit("sessions.prove", {"agent_id": "A", "generation": 1, "challenge_id": "challenge-A",
                                       "response": "OK-A", "identity": "A", "understood": "ready",
                                       "memory": "stateless"})
        ids = []
        for index in range(45):
            cid = f"C{index:02d}"
            text = ("Rare zebra catalyst calibration confirms higher throughput when the configured "
                    f"measurement batch is {index}; condition {index} remains checkable. " + "detail " * 14)
            self.submit("knowledge.claim", {"claim_id": cid, "revision": 1, "text": text,
                                            "uncertainty": {"level": "low", "basis": "measured"}})
            ids.append(cid)
        self.submit("research.open", {"record_type": "opportunity", "opportunity_id": "OP",
                                      "title": "Shared blind study", "objective": "Study evidence branches"})
        self.submit("research.open", {"task_id": "T1", "title": "Compact context test",
                                      "objective": "Use measured project evidence for the result.",
                                      "claim_ids": ids, "branch_id": "own-branch",
                                      "approach": "baseline method", "opportunity_id": "OP"})
        self.submit("research.assign", {"task_id": "T1", "assignment_id": "AS1", "agent_id": "A"})
        engine = QuadOrganizationEngine(self.runtime, self.project, owner_principal=self.owner,
                                        ports=self.profile.ports, carrier_queue=self.queue, clock=self.clock)
        result = engine._dispatch_to_agent(
            self.runtime.snapshot(self.project), agent_id="A", role="quadron",
            subject="Run the assigned research task", instruction="Complete the assigned task.",
            dispatch_kind="task", context_meta={"task_id": "T1", "assignment_id": "AS1"},
            briefing_args={"agent_id": "A", "role": "quadron", "task_id": "T1", "assignment_id": "AS1"})
        return result["delivery_id"]

    def test_restore_serves_exact_archived_context_from_restored_profile(self) -> None:
        did = self.make_dispatch()
        record = self.runtime.snapshot(self.project)["dispatch"]["dispatches"][did]
        archive = record["context"]["context_archive"]
        backup = self.root / "backup #1"
        meta = backup_profile(self.runtime, self.store, backup)
        self.assertTrue((backup / "profile_backup_manifest.json").is_file())
        self.assertGreater(meta["artifact_catalog_items"], 0)

        runtime2, store2, _manifest = restore_profile(
            backup, self.root / "restored #1", self.runtime.domains, clock=self.clock)
        restored = runtime2.snapshot(self.project)
        rec2 = restored["dispatch"]["dispatches"][did]
        archive2 = rec2["context"]["context_archive"]
        self.assertEqual(archive2, archive)
        catalog = json.loads(store2.get_compact(archive2["archive_ref"], project=self.project,
                                                max_bytes=16 * 1024 * 1024))
        entry = catalog["entries"][0]
        page = context_archive.fetch_context_page(
            store2, archive2["archive_ref"], project=self.project, dispatch_id=did, agent_id="A",
            generation=1, catalog_sha256=archive2["catalog_sha256"],
            blind_isolated=archive2["blind_isolated"], requested_refs=[entry["ref"]],
            snapshot=restored, limit=1, max_bytes=65_536)
        self.assertEqual(len(page["items"]), 1)
        original = self.store.get_compact(entry["artifact_ref"], project=self.project, max_bytes=4 * 1024 * 1024)
        self.assertEqual(_json_bytes(page["items"][0]["record"]), original)
        self.assertEqual(store2.get_compact(entry["artifact_ref"], project=self.project,
                                            max_bytes=4 * 1024 * 1024), original)

    def test_tampering_is_detected(self) -> None:
        self.make_dispatch()
        self.store.put(self.project, b"legacy raw object bytes")
        backup = self.root / "backup"
        backup_profile(self.runtime, self.store, backup)

        def flipped(rel: str, name: str) -> Path:
            copy = self.root / name
            shutil.copytree(backup, copy)
            path = copy / rel
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 0x01
            path.write_bytes(bytes(data))
            return copy

        obj = next(p for p in (backup / "artifacts" / "objects").rglob("*") if p.is_file())
        rel = obj.relative_to(backup).as_posix()
        with self.assertRaises(Exception):
            restore_profile(flipped(rel, "t1"), self.root / "r1", self.runtime.domains, clock=self.clock)
        with self.assertRaises(Exception):
            restore_profile(flipped("artifacts/catalog/compact_catalog.sqlite3", "t2"),
                            self.root / "r2", self.runtime.domains, clock=self.clock)
        with self.assertRaises(Exception):
            restore_profile(flipped("runtime/runtime_backup.sqlite3", "t3"),
                            self.root / "r3", self.runtime.domains, clock=self.clock)
        extra = self.root / "t4"
        shutil.copytree(backup, extra)
        (extra / "artifacts" / "objects" / "ff").mkdir(parents=True, exist_ok=True)
        (extra / "artifacts" / "objects" / "ff" / ("f" * 64)).write_bytes(b"extra")
        with self.assertRaises(Exception):
            restore_profile(extra, self.root / "r4", self.runtime.domains, clock=self.clock)
        # An untampered copy still restores.
        restore_profile(backup, self.root / "ok", self.runtime.domains, clock=self.clock)

    def test_restore_serves_exact_scoped_fallback_reply(self) -> None:
        self.submit("control.set_objective", {"objective": "Keep the exact measured result."})
        engine = QuadOrganizationEngine(self.runtime, self.project, owner_principal=self.owner,
                                        ports=self.profile.ports, clock=self.clock)
        raw = "Kanıt: ölçüm. 🙂\r\nİkinci satır.\n"
        expected = raw.encode("utf-8")
        digest = hashlib.sha256(expected).hexdigest()
        with patch.object(self.store, "put_compact", side_effect=OSError("catalog unavailable")), \
             patch.object(self.store, "put", side_effect=OSError("object storage unavailable")):
            self.assertEqual(engine._preserve_reply(raw, required=True), digest)
        uri = f"archive://replies/{self.project}/{digest}"
        self.assertEqual(engine._reply_archive_uri(digest), uri)
        archive = engine.io_dir / "replies"
        scoped, = archive.iterdir()
        (archive / f"{digest}.txt").write_bytes(expected)  # Legacy, unscoped fallback.

        backup = self.root / "b"
        meta = backup_profile(self.runtime, self.store, backup)
        relative, = meta["support_files"]
        self.assertEqual(meta["support_files"][relative], {
            "sha256": digest, "size": len(expected), "reply_project": self.project,
        })
        bundled = backup / "support" / relative
        self.assertEqual(bundled.read_bytes(), expected)

        restored_root = self.root / "r"
        runtime, store, report = restore_profile(backup, restored_root, self.runtime.domains, clock=self.clock)
        self.assertEqual(report["restored_reply_count"], 1)
        restored = QuadOrganizationEngine(runtime, self.project, owner_principal=self.owner,
                                         ports={"artifact_store": store}, clock=self.clock)
        restored_file, = (restored_root / "engine_io" / "replies").iterdir()
        self.assertEqual(restored_file.name, scoped.name)
        self.assertEqual(restored.read_reply_archive(uri, max_bytes=len(expected)), expected)
        wrong_project = self.project.upper()
        isolated = QuadOrganizationEngine(runtime, wrong_project,
                                          owner_principal={**self.owner, "project": wrong_project},
                                          ports={"artifact_store": store}, clock=self.clock)
        with self.assertRaises(PermissionError):
            isolated.read_reply_archive(uri, max_bytes=len(expected))

        bundled.write_bytes(expected[:-1] + b"!")
        broken_restore = self.root / "bad"
        with self.assertRaisesRegex(ValueError, "support file failed verification"):
            restore_profile(backup, broken_restore, self.runtime.domains, clock=self.clock)
        self.assertFalse(broken_restore.exists())

    def test_backup_missing_artifacts_part_fails(self) -> None:
        self.make_dispatch()
        backup = self.root / "backup"
        backup_profile(self.runtime, self.store, backup)
        shutil.rmtree(backup / "artifacts")
        with self.assertRaises(Exception):
            restore_profile(backup, self.root / "restored", self.runtime.domains, clock=self.clock)

    def test_failed_backup_cleans_staging_and_can_be_retried(self) -> None:
        from unittest.mock import patch

        self.make_dispatch()
        backup = self.root / "retryable-backup"
        with patch.object(self.store, "backup_to", side_effect=OSError("simulated artifact snapshot failure")):
            with self.assertRaisesRegex(OSError, "simulated artifact snapshot failure"):
                backup_profile(self.runtime, self.store, backup)
        self.assertFalse(backup.exists())
        self.assertEqual(list(self.root.glob(".s-*")), [])
        backup_profile(self.runtime, self.store, backup)
        _runtime, _store, report = restore_profile(
            backup, self.root / "retry-restored", self.runtime.domains, clock=self.clock)
        self.assertIsNone(report["support_files_location"])

    def test_restore_command_restores_data_but_does_not_reconnect_drive(self) -> None:
        short_work = Path.cwd() / "work"
        short_work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="restore-", dir=short_work) as temp:
            root = Path(temp)
            backup = root / "backup #1"
            restored = root / "restore #1"
            evidence = b"synthetic recovered evidence"
            ref = self.store.put(self.project, evidence)
            drive_config = self.root / "drive.json"
            drive_config.write_text('{"root":"C:/old-drive"}\n', encoding="utf-8")
            backup_profile(self.runtime, self.store, backup, support_files={"drive.json": drive_config})

            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                self.assertEqual(restore_main(["--backup-dir", str(backup), "--restore-dir", str(restored)]), 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["status"], "restored")
            self.assertEqual(result["artifact_root"], str(restored / "artifacts"))
            self.assertFalse(result["support_files"]["copied_into_restored_profile"])
            self.assertFalse(result["support_files"]["drive_reconnected"])
            self.assertEqual(Path(result["support_files"]["retained_in_backup"]), backup / "support")
            self.assertTrue((backup / "support" / "drive.json").is_file())
            self.assertFalse((restored / "drive.json").exists())
            restored_store = ArtifactStore(restored / "artifacts")
            self.assertEqual(restored_store.get(ref, project=self.project), evidence)

            stderr = io.StringIO()
            with patch("sys.stderr", stderr):
                self.assertEqual(restore_main(["--backup-dir", str(backup), "--restore-dir", str(restored)]), 2)
            self.assertIn("must be empty", stderr.getvalue())
            self.assertFalse((restored / "drive.json").exists())


class OffsetFetchTests(unittest.TestCase):
    def setUp(self) -> None:
        from quad_brain.briefing import compile_briefing
        self.temp = tempfile.TemporaryDirectory(prefix="quad-offset-")
        self.addCleanup(self.temp.cleanup)
        self.store = ArtifactStore(Path(self.temp.name))
        text = "".join(f"é中{i:04d} " for i in range(1500))  # multi-byte UTF-8
        claims = {"BIG": {"current_revision": 1, "revisions": {"1": {
            "claim_id": "BIG", "revision": 1, "project": "P", "status": "supported", "text": text}}}}
        for i in range(3):
            claims[f"S{i}"] = {"current_revision": 1, "revisions": {"1": {
                "claim_id": f"S{i}", "revision": 1, "project": "P", "status": "supported", "text": f"small {i}"}}}
        self.snapshot = {"control": {"objective": "Improve measured throughput", "objective_revision": 1},
                         "research": {"tasks": {}, "assignments": {}, "results": {}},
                         "knowledge": {"claims": claims, "evidence": {}, "contradictions": {}, "checkpoints": {}}}
        brief = compile_briefing(self.snapshot, project="P", agent_id="A", role="claude", max_chars=300)
        self.archive = context_archive.archive_context_catalog(
            self.store, brief, project="P", dispatch_id="D", agent_id="A", generation=1)
        catalog = json.loads(self.store.get_compact(self.archive["archive_ref"], project="P",
                                                    max_bytes=16 * 1024 * 1024))
        entries = {e["id"]: e for e in catalog["entries"]}
        self.big = entries["BIG"]
        self.small = entries["S0"]

    def fetch(self, refs, **kw):
        return context_archive.fetch_context_page(
            self.store, self.archive["archive_ref"], project="P", dispatch_id="D", agent_id="A",
            generation=1, catalog_sha256=self.archive["catalog_sha256"], blind_isolated=False,
            requested_refs=refs, snapshot=self.snapshot, **kw)

    def test_oversized_record_is_retrieved_in_offset_pages(self) -> None:
        ref = self.big["ref"]
        with self.assertRaises(ValueError):
            self.fetch([ref, self.small["ref"]], max_bytes=2048)
        exact = self.store.get_compact(self.big["artifact_ref"], project="P", max_bytes=4 * 1024 * 1024)
        self.assertGreater(len(exact), 4096)
        collected, offset, pages = b"", 0, 0
        while offset is not None:
            page = self.fetch([ref], max_bytes=2048, offset=offset)
            (item,) = page["items"]
            self.assertLessEqual(page["page_bytes"], 2048)
            self.assertEqual(item["offset"], offset)
            self.assertEqual(item["total_size"], len(exact))
            self.assertEqual(item["source_sha256"], self.big["source_sha256"])
            piece = base64.b64decode(item["bytes_b64"])
            self.assertEqual(len(piece), item["length"])
            collected += piece
            offset = item["next_offset"]
            pages += 1
        self.assertGreater(pages, 2)
        self.assertEqual(collected, exact)
        import hashlib
        self.assertEqual(hashlib.sha256(collected).hexdigest(), self.big["source_sha256"])

    def test_normal_record_unchanged_and_invalid_offsets_rejected(self) -> None:
        page = self.fetch([self.small["ref"]], max_bytes=4096)
        self.assertEqual(page["items"][0]["record"]["claim_id"], "S0")
        with self.assertRaises(ValueError):
            self.fetch([self.big["ref"], self.small["ref"]], offset=1)
        with self.assertRaises(ValueError):
            context_archive.fetch_context_page(
                self.store, self.archive["archive_ref"], project="P", dispatch_id="D", agent_id="A",
                generation=1, catalog_sha256=self.archive["catalog_sha256"], blind_isolated=False,
                query="small", snapshot=self.snapshot, offset=1)
        exact = self.store.get_compact(self.big["artifact_ref"], project="P", max_bytes=4 * 1024 * 1024)
        with self.assertRaises(ValueError):
            self.fetch([self.big["ref"]], max_bytes=2048, offset=len(exact))
        with self.assertRaises(ValueError):
            self.fetch([self.big["ref"]], max_bytes=2048, offset=-1)


if __name__ == "__main__":
    unittest.main()
