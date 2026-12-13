from __future__ import annotations

import hashlib
import shutil
import unittest
import uuid
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch

from quad_brain import artifacts
from quad_brain.drive import DriveImporter, FolderDrive


@contextmanager
def _temporary_directory(prefix: str):
    workspace = Path(__file__).resolve().parents[2]
    path = workspace / f"{prefix}{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        if path.resolve().is_relative_to(workspace.resolve()):
            shutil.rmtree(path)


class FolderDriveTests(unittest.TestCase):
    def test_project_scope_atomic_publish_and_no_overwrite_or_delete(self):
        with _temporary_directory("quad-drive-") as tmp:
            drive = FolderDrive(Path(tmp) / "drive")
            record = drive.put("p1", "results/evidence.bin", b"data")
            self.assertEqual(record["project"], "p1")
            self.assertEqual(drive.read("p1", "results/evidence.bin"), b"data")
            with self.assertRaises(FileExistsError):
                drive.put("p1", "results/evidence.bin", b"replacement")
            with self.assertRaises(FileNotFoundError):
                drive.read("p2", "results/evidence.bin")
            with self.assertRaises(ValueError):
                drive.read("p1", "../p2/results/evidence.bin")
            with self.assertRaises(ValueError):
                drive.put("p1", "results/file.gdoc", b"{}")
            self.assertEqual((drive.root / "projects" / "p1" / "results" / "evidence.bin").read_bytes(), b"data")

    def test_partial_files_are_invisible_until_atomic_final_name_exists(self):
        with _temporary_directory("quad-drive-partial-") as tmp:
            base = Path(tmp)
            drive = FolderDrive(base / "drive")
            store = artifacts.ArtifactStore(base / "store")
            importer = DriveImporter(drive, store, base / "progress.sqlite")
            partial = drive.project_root("p1", create=True) / "results" / "trial.bin.partial"
            partial.parent.mkdir()
            partial.write_bytes(b"half")
            self.assertEqual(list(drive.scan("p1")), [])
            self.assertEqual(importer.next_batch("p1"), [])
            drive.put("p1", "results/trial.bin", b"complete")
            self.assertEqual([item["path"] for item in drive.scan("p1")], ["results/trial.bin"])
            imported = importer.next_batch("p1")
            self.assertEqual(len(imported), 1)
            self.assertEqual(store.get(imported[0]["reference"], project="p1"), b"complete")

    def test_symlink_and_reparse_escape_paths_are_rejected_or_skipped(self):
        with _temporary_directory("quad-drive-links-") as tmp:
            base = Path(tmp)
            drive = FolderDrive(base / "drive")
            link = drive.project_root("p1", create=True) / "linked"
            root_link = base / "drive-alias"
            link.mkdir()
            (link / "secret.bin").write_bytes(b"secret")
            is_reparse = lambda path: Path(path) in {link, root_link}
            with patch("quad_brain.drive._is_reparse", side_effect=is_reparse):
                with self.assertRaises(PermissionError):
                    drive.read("p1", "linked/secret.bin")
                self.assertEqual(list(drive.scan("p1")), [])
                with self.assertRaises(PermissionError):
                    FolderDrive(root_link)

    def test_progress_database_is_bound_to_root_and_project(self):
        with _temporary_directory("quad-drive-id-") as tmp:
            base = Path(tmp)
            store = artifacts.ArtifactStore(base / "store")
            first = FolderDrive(base / "one")
            state = base / "progress.sqlite"
            importer = DriveImporter(first, store, state)
            first.put("p1", "a.bin", b"a")
            item = importer.next_batch("p1")[0]
            with self.assertRaises(KeyError):
                importer.ack("p2", item["import_id"])
            replacement = FolderDrive(base / "two")
            with self.assertRaises(ValueError):
                DriveImporter(replacement, store, state)
            self.assertEqual(first.read("p1", "a.bin"), b"a")

    def test_import_uses_content_checksum_and_stable_id_after_restart(self):
        with _temporary_directory("quad-drive-restart-") as tmp:
            base = Path(tmp)
            drive = FolderDrive(base / "drive")
            store = artifacts.ArtifactStore(base / "store")
            progress = base / "progress.sqlite"
            data = b"long scientific evidence\x00"
            drive.put("p1", "results/evidence.dat", data)
            first = DriveImporter(drive, store, progress).next_batch("p1")[0]
            self.assertEqual(first["reference"]["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(first["source"]["sha256"], first["reference"]["sha256"])
            self.assertNotIn("attribution", first)
            self.assertEqual(first["source"]["root_id"], drive.root_id)
            again = DriveImporter(drive, store, progress).next_batch("p1")[0]
            self.assertEqual(first["import_id"], again["import_id"])
            self.assertEqual(first["command_id"], again["command_id"])
            self.assertTrue(DriveImporter(drive, store, progress).ack("p1", first["import_id"]))
            self.assertFalse(DriveImporter(drive, store, progress).ack("p1", first["import_id"]))
            self.assertEqual(DriveImporter(drive, store, progress).pending_count("p1"), 0)
            self.assertEqual(drive.read("p1", "results/evidence.dat"), data)
            self.assertEqual(store.get(first["reference"], project="p1"), data)

    def test_fifo_rotation_and_durable_fairness_across_more_than_500_arrivals(self):
        with _temporary_directory("quad-drive-fairness-") as tmp:
            base = Path(tmp)
            drive = FolderDrive(base / "drive")
            store = artifacts.ArtifactStore(base / "store")
            progress = base / "progress.sqlite"
            total = 537
            for index in range(total):
                drive.put("p1", f"arrivals/{index:04d}.bin", f"evidence-{index}".encode())

            importer = DriveImporter(drive, store, progress)
            unacked = importer.next_batch("p1", limit=31)
            later = importer.next_batch("p1", limit=31)
            self.assertEqual(len(unacked), 31)
            self.assertEqual(len(later), 31)
            self.assertTrue({x["import_id"] for x in unacked}.isdisjoint({x["import_id"] for x in later}))

            # Save record facts and ack only after the simulated runtime commit.
            state: dict = {}
            recorded_ids: set[str] = set()
            event_seq = 0

            def commit_batch(batch):
                nonlocal state, event_seq
                for item in batch:
                    command = {
                        "v": 1,
                        "id": item["command_id"],
                        "project": "p1",
                        "actor": "trusted-importer",
                        "generation": 1,
                        "kind": "artifacts.record",
                        "at": "2026-12-08T00:00:00+00:00",
                        "body": {"ref": item["reference"], "source": item["source"]},
                    }
                    fact = artifacts.decide({}, command)[0]
                    event_seq += 1
                    state = artifacts.reduce(state, {**fact, "seq": event_seq})
                    recorded_ids.add(item["import_id"])
                    importer.ack("p1", item["import_id"])

            commit_batch(later)
            # Simulate process restart. Pending first and later arrivals remain in the DB queue.
            importer = DriveImporter(drive, store, progress)
            commit_batch(unacked)
            while importer.pending_count("p1"):
                batch = importer.next_batch("p1", limit=31)
                self.assertTrue(batch, "pending imports must keep making progress")
                commit_batch(batch)

            self.assertEqual(len(recorded_ids), total)
            self.assertEqual(len(state["items"]), total)
            self.assertEqual(importer.pending_count("p1"), 0)
            self.assertEqual(len(list(drive.scan("p1"))), total)
            self.assertEqual(len(list((base / "drive" / "projects" / "p1" / "arrivals").glob("*.bin"))), total)


if __name__ == "__main__":
    unittest.main()
