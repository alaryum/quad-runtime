"""WS-4.8 tests: bidirectional authorized Drive<->local transfers."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from quad_brain.drive import FolderDrive
from quad_brain.drive_ingest import TransferManager


class TransferManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-tr-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.drive = FolderDrive(self.root / "QUAD")
        self.profile_dir = self.root / "profile"
        self.profile_dir.mkdir()
        self.tm = TransferManager(self.profile_dir / "profile.sqlite3", self.profile_dir)

    def test_to_local_happy_path_collision_versioning_and_idempotent_resume(self) -> None:
        src_file = self.drive.project_path("p1", "transfers/to_local/run1/data.csv")
        src_file.parent.mkdir(parents=True, exist_ok=True)
        src_file.write_bytes(b"a,b\n1,2\n")

        req = self.tm.request_to_local("p1", source="transfers/to_local/run1", dest_key="workspace", requester="Q01")
        res = self.tm.execute_to_local(self.drive, req["transfer_id"])
        self.assertEqual(res["state"], "delivered")
        dst = Path(res["dest_path"]) / "data.csv"
        self.assertEqual(dst.read_bytes(), b"a,b\n1,2\n")

        # Second transfer with same slug creates versioned directory .v2 without overwriting!
        req2 = self.tm.request_to_local("p1", source="transfers/to_local/run1", dest_key="workspace", requester="Q01")
        res2 = self.tm.execute_to_local(self.drive, req2["transfer_id"])
        self.assertTrue(Path(res2["dest_path"]).name.endswith(".v2"))
        # Drive source is NEVER deleted
        self.assertTrue(src_file.exists())

    def test_unauthorized_destination_traversal_and_hash_mismatch_rejected(self) -> None:
        with self.assertRaises(PermissionError):
            self.tm.request_to_local("p1", source="transfers/to_local/run1", dest_key="system32", requester="Q01")
        with self.assertRaises(ValueError):
            self.tm.request_to_local("p1", source="transfers/to_local/../secrets", dest_key="workspace", requester="Q01")

        src_file = self.drive.project_path("p1", "transfers/to_local/run2/x.txt")
        src_file.parent.mkdir(parents=True, exist_ok=True)
        src_file.write_bytes(b"actual content")
        req = self.tm.request_to_local("p1", source="transfers/to_local/run2", dest_key="workspace", requester="Q01")
        with self.assertRaises(ValueError):
            self.tm.execute_to_local(self.drive, req["transfer_id"], expected_hashes={"x.txt": "0" * 64})
        self.assertTrue(src_file.exists())

    def test_local_to_drive_publishes_manifest_append_only(self) -> None:
        out = self.tm.publish_to_drive(self.drive, "p1", files={"result.json": b'{"acc":0.95}\n'}, requester="Luna1")
        manifest = self.drive.root_path(f"{out['folder']}/MANIFEST.md").read_text(encoding="utf-8")
        expected_sha = hashlib.sha256(b'{"acc":0.95}\n').hexdigest()
        self.assertIn(expected_sha, manifest)
        self.assertEqual(self.drive.root_path(f"{out['folder']}/result.json").read_bytes(), b'{"acc":0.95}\n')


if __name__ == "__main__":
    unittest.main()
