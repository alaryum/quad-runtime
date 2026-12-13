"""WS-8 tests: cross-project library, refuted claim preservation, checkpoint fields, ## You block, CLI session reset."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from quad_brain import control, expertise, knowledge, library, research, sessions
from quad_brain.runtime import Runtime


def _now_iso() -> str:
    return datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc).isoformat()


class LibraryAndContinuityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-lib-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.db = self.root / "profile.sqlite3"
        self.rt = Runtime(
            self.db,
            {"control": control, "sessions": sessions, "research": research, "knowledge": knowledge, "expertise": expertise},
        )
        self.lib = library.CrossProjectLibrary(self.db)

    def test_cross_project_library_indexes_and_preserves_refuted_claims(self) -> None:
        o1 = {"id": "owner-1", "generation": 1, "role": "owner", "project": "projA"}
        o2 = {"id": "owner-1", "generation": 1, "role": "owner", "project": "projB"}
        self.rt.submit({
            "v": 1, "id": "c1", "project": "projA", "actor": "owner-1", "generation": 1,
            "kind": "knowledge.claim", "at": _now_iso(),
            "body": {"claim_id": "CA1", "revision": 1, "text": "Sparse attention reduces transformer latency by 40%",
                     "status": "supported", "uncertainty": {"level": "low", "basis": "bench"}},
        }, principal=o1)
        self.rt.submit({
            "v": 1, "id": "c2", "project": "projA", "actor": "owner-1", "generation": 1,
            "kind": "knowledge.claim", "at": _now_iso(),
            "body": {"claim_id": "CA2", "revision": 1, "text": "Unbounded quantization improves transformer accuracy",
                     "status": "refuted", "uncertainty": {"level": "low", "basis": "disproved"}},
        }, principal=o1)
        self.rt.submit({
            "v": 1, "id": "cp1", "project": "projB", "actor": "owner-1", "generation": 1,
            "kind": "knowledge.checkpoint", "at": _now_iso(),
            "body": {"checkpoint_id": "cp-1", "title": "Step 1", "summary": "Tested baseline",
                     "next_action": "Run ablation", "evidence_refs": ["drive:projects/projB/reports/r1.md"],
                     "notebook_path": "projects/projB/agents/Q01/NOTEBOOK-20261209-1000.md"},
        }, principal=o2)

        snaps = {"projA": self.rt.snapshot("projA"), "projB": self.rt.snapshot("projB")}
        n = self.lib.sync_from_snapshots(snaps)
        self.assertGreaterEqual(n, 2)

        # Search from projB finds projA's refuted claim with status preserved
        hits = self.lib.search("quantization transformer accuracy", exclude_project="projB")
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["record_id"], "CA2")
        self.assertEqual(hits[0]["status"], "refuted")
        self.assertEqual(hits[0]["kind"], "negative")

        idx_md = self.lib.render_index_md()
        self.assertIn("projA/CA1", idx_md)
        self.assertIn("projA/CA2", idx_md)
        self.assertIn("(refuted)", idx_md)

        # Checkpoint optional fields persisted
        cp = snaps["projB"]["knowledge"]["checkpoints"]["cp-1"]
        self.assertEqual(cp["evidence_refs"], ["drive:projects/projB/reports/r1.md"])
        self.assertEqual(cp["notebook_path"], "projects/projB/agents/Q01/NOTEBOOK-20261209-1000.md")

    def test_claim_status_change_updates_one_index_entry(self):
        fields = {"project": "p", "record_id": "C1", "title": "Optical contrast",
                  "excerpt": "Rival contrast hypothesis", "drive_path": "projects/p/knowledge/claims/C1.md"}
        self.lib.upsert_entry(kind="claim", status="proposed", **fields)
        self.lib.upsert_entry(kind="negative", status="refuted", **fields)
        hits = self.lib.search("contrast")
        self.assertEqual([(hit["kind"], hit["status"]) for hit in hits], [("negative", "refuted")])
