from __future__ import annotations

import hashlib
import shutil
import unittest
import uuid
from unittest.mock import patch
from pathlib import Path
from contextlib import contextmanager

from quad_brain import artifacts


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


class ArtifactStoreTests(unittest.TestCase):
    def test_reply_lookup_accepts_a_short_windows_temp_path_without_creating_it(self):
        # resolve() expands Windows 8.3 names even when the final file is missing.
        # Model that behavior on every OS without requiring NTFS short names.
        with _temporary_directory("quad-short-name-") as base:
            short = base / "RUNNER~1"
            long = base / "Runner account"
            long.mkdir()
            original = Path.resolve

            def expand(path, strict=False):
                if path.is_relative_to(short):
                    path = long / path.relative_to(short)
                return original(path, strict=strict)

            raw = b"completed"
            digest = hashlib.sha256(raw).hexdigest()
            with patch.object(Path, "resolve", expand):
                # Backup restore also checks children directly, without going
                # through the fallback reply helper. Exercise both directions.
                nested = Path("support/replies/entry.txt")
                self.assertEqual(artifacts._safe_child(short, nested), long / nested)
                with self.assertRaises(PermissionError):
                    artifacts._safe_child(short, Path("../outside.txt"))
                root = short / "replies"
                self.assertFalse(artifacts.reply_fallback_available(root, "demo", digest))
                self.assertFalse((long / "replies").exists())
                artifacts.write_reply_fallback(root, "demo", digest, raw)
                self.assertEqual(artifacts.read_reply_fallback(long / "replies", "demo", digest,
                                                               max_bytes=len(raw)), raw)
                self.assertFalse(artifacts.reply_fallback_available(root, "other", digest))

    def test_reply_lookup_rejects_links_before_expanding_the_root(self):
        with _temporary_directory("quad-reparse-") as base:
            link = base / "junction"
            with patch.object(artifacts, "_is_reparse", side_effect=lambda path: path == link):
                with self.assertRaisesRegex(PermissionError, "reparse point"):
                    artifacts.reply_fallback_available(link / "replies", "demo", "a" * 64)

    def test_content_addressed_bytes_are_immutable_and_project_scoped(self):
        with _temporary_directory("quad-artifacts-") as tmp:
            store = artifacts.ArtifactStore(Path(tmp) / "objects")
            data = b"measured result\x00\xff"
            ref = store.put("project-a", data)
            self.assertEqual(ref, {
                "id": f"sha256:{hashlib.sha256(data).hexdigest()}",
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
                "project": "project-a",
            })
            duplicate = store.put("project-b", data, expected_sha256=ref["sha256"])
            self.assertEqual(duplicate["id"], ref["id"])
            self.assertEqual(store.get(ref, project="project-a"), data)
            with self.assertRaises(ValueError):
                store.get(ref, project="project-b")
            with self.assertRaises(ValueError):
                store.put("project-a", data, expected_sha256="0" * 64)

    def test_record_preserves_trusted_attribution_and_ignores_drive_authorship_text(self):
        data = b"artifact"
        sha = hashlib.sha256(data).hexdigest()
        ref = {"id": f"sha256:{sha}", "sha256": sha, "size": len(data), "project": "p1"}
        command = {
            "v": 1,
            "id": "record-1",
            "project": "p1",
            "actor": "trusted-importer",
            "generation": 3,
            "kind": "artifacts.record",
            "at": "2026-12-08T00:00:00+00:00",
            "body": {
                "ref": ref,
                "source": {"kind": "folder_drive", "path": "results/a.bin"},
                "author": "claimed-researcher-from-file",
            },
        }
        fact = artifacts.decide({}, command)[0]
        self.assertEqual(fact["kind"], "artifacts.recorded")
        self.assertEqual(fact["body"]["attribution"], {"actor": "trusted-importer", "generation": 3})
        self.assertNotIn("author", fact["body"])
        state = artifacts.reduce({}, {**fact, "seq": 1})
        item = state["items"][ref["id"]]
        self.assertEqual(item["ref"], ref)
        self.assertEqual(item["attributions"], [{"actor": "trusted-importer", "generation": 3}])
        self.assertEqual(item["sources"], [{"kind": "folder_drive", "path": "results/a.bin"}])

    def test_receipt_requires_record_and_carries_receiver_attribution(self):
        sha = hashlib.sha256(b"evidence").hexdigest()
        ref = {"id": f"sha256:{sha}", "sha256": sha, "size": 8, "project": "p1"}
        receipt = {
            "v": 1, "id": "receipt-1", "project": "p1", "actor": "receiver", "generation": 2,
            "kind": "artifacts.receipt", "at": "2026-12-08T00:00:00+00:00",
            "body": {"ref": ref, "assignment_id": "assignment-7"},
        }
        with self.assertRaises(KeyError):
            artifacts.decide({}, receipt)
        state = artifacts.reduce({}, {"kind": "artifacts.recorded", "body": {
            "ref": ref, "attribution": {"actor": "author", "generation": 1}, "source": None,
        }})
        delivered = artifacts.decide({"artifacts": state}, receipt)[0]
        self.assertEqual(delivered["kind"], "artifacts.delivered")
        self.assertEqual(delivered["body"]["attribution"], {"actor": "receiver", "generation": 2})
        state = artifacts.reduce(state, {**delivered, "seq": 2})
        self.assertEqual(state["deliveries"][0]["assignment_id"], "assignment-7")

    def test_reducer_ignores_unknown_events_without_mutating_input(self):
        original = {"kept": {"value": 4}}
        result = artifacts.reduce(original, {"kind": "other.changed", "body": {}})
        self.assertEqual(result, original)
        self.assertEqual(original, {"kept": {"value": 4}})

    def test_refs_reject_wrong_project_size_and_digest(self):
        sha = hashlib.sha256(b"x").hexdigest()
        base = {"id": f"sha256:{sha}", "sha256": sha, "size": 1, "project": "p1"}
        command = {"project": "p1", "actor": "a", "generation": 1, "kind": "artifacts.record", "body": {"ref": base}}
        with self.assertRaises(ValueError):
            artifacts.decide({}, {**command, "project": "p2"})
        with self.assertRaises(ValueError):
            artifacts.decide({}, {**command, "body": {"ref": {**base, "size": True}}})
        with self.assertRaises(ValueError):
            artifacts.decide({}, {**command, "body": {"ref": {**base, "sha256": "A" * 64}}})

    def test_store_rejects_symlink_roots_and_object_links(self):
        with _temporary_directory("quad-artifact-links-") as tmp:
            base = Path(tmp)
            alias = base / "alias"
            with patch("quad_brain.artifacts._is_reparse", side_effect=lambda path: Path(path) == alias):
                with self.assertRaises(PermissionError):
                    artifacts.ArtifactStore(alias)

            store = artifacts.ArtifactStore(base / "store")
            ref = store.put("p1", b"safe")
            object_path = store.objects / ref["sha256"][:2] / ref["sha256"]
            with patch("quad_brain.artifacts._is_reparse", side_effect=lambda path: Path(path) == object_path):
                with self.assertRaises(PermissionError):
                    store.get(ref, project="p1")


if __name__ == "__main__":
    unittest.main()
