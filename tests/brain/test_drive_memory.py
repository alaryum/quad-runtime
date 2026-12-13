"""WS-4 & WS-11.3 tests: Drive memory publication, collaborative editing, conflict preservation, paging, prompts."""
from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier

from quad_brain import control, drive_memory, expertise, knowledge, learning, prompts, research, sessions, signals
from quad_brain.drive import FolderDrive
from quad_brain.runtime import Runtime


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


class DriveMemoryAndPromptsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-dm-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.drive = FolderDrive(self.root / "QUAD")
        self.db = self.root / "profile.sqlite3"
        self.clock = _Clock()
        self.owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": "p1"}
        self.rt = Runtime(
            self.db,
            {"control": control, "sessions": sessions, "signals": signals, "research": research,
             "knowledge": knowledge, "expertise": expertise, "learning": learning},
            clock=self.clock,
        )
        self.pub = drive_memory.DriveMemoryPublisher(self.db, clock=self.clock)

    def test_prompts_have_no_unfilled_placeholders_and_onboarding_within_budget(self) -> None:
        docs = prompts.render_org_docs()
        self.assertIn("ORG/ROLES/QUADRON.md", docs)
        self.assertIn("ORG/START_HERE.md", docs)
        self.assertIn("shared/", docs["ORG/START_HERE.md"])
        onboard = prompts.render_quadron_onboarding(
            token="QUADREG-1122334455667788", agent_id="Q01", project="p1",
            drive_root_label="QUAD", hello_name="HELLO-AABB1122.md",
            hello_code="HW-1122334455", onboard_marker="QUAD-END-REG-1122334455",
        )
        self.assertLessEqual(len(onboard), 2200)
        self.assertTrue(onboard.startswith("QUADREG-1122334455667788\n"))
        boot = prompts.render_carrier_bootstrap(
            carrier_id="Carrier-1", project="p1", python_exe="python", profile_db="C:\\db.sqlite3",
        )
        self.assertIn("--timeout 1200", boot)

    def test_managed_write_preserves_foreign_edit_and_collaborative_editing_works(self) -> None:
        p = self.drive.project_path("p1", "PROJECT.md")
        r1 = self.drive.write_managed(p, b"v1\n")
        # Simulate external edit
        p.write_bytes(b"human note\n")
        r2 = self.drive.write_managed(p, b"v2\n", last_sha=r1["sha256"], conflict_root=self.drive.project_root("p1"))
        self.assertIsNotNone(r2["conflict_path"])
        conflict_file = self.drive.root / str(r2["conflict_path"])
        self.assertEqual(conflict_file.read_bytes(), b"human note\n")

        # Collaborative edit on shared/ file
        sp = self.drive.project_path("p1", "shared/theory_notes.md")
        c1 = self.drive.write_collaborative(sp, b"Q01: initial proof\n", author="Q01")
        c2 = self.drive.write_collaborative(
            sp, b"Q01: initial proof\nQ02: refined bound\n",
            author="Q02", expected_sha=c1["sha256"], conflict_root=self.drive.project_root("p1"),
        )
        self.assertIsNone(c2["conflict_path"])
        self.assertEqual(c2["mode"], "collaborative")

    def test_first_publisher_write_preserves_preexisting_manual_content(self) -> None:
        path = self.drive.project_path("p1", "PROJECT.md")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"manual cloud note\n")
        self.rt.submit({
            "v": 1, "id": "obj-first-publish", "project": "p1", "actor": "owner-1", "generation": 1,
            "kind": "control.set_objective", "at": self.clock().isoformat(),
            "body": {"objective": "Publish the project brief"},
        }, principal=self.owner)

        result = self.pub.publish_cycle(self.drive, self.rt, ["p1"])

        self.assertGreater(result["written"], 0)
        self.assertIn("Publish the project brief", path.read_text(encoding="utf-8"))
        conflicts = list(self.drive.project_root("p1").glob("_conflicts/PROJECT.*.md"))
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].read_bytes(), b"manual cloud note\n")

        # Rewriting identical managed content remains an idempotent no-op.
        same = self.drive.write_managed(path, path.read_bytes(), last_sha=None,
                                        conflict_root=self.drive.project_root("p1"))
        self.assertTrue(same["unchanged"])
        self.assertEqual(len(list(self.drive.project_root("p1").glob("_conflicts/PROJECT.*.md"))), 1)

    def test_partial_project_publication_does_not_clear_another_project(self) -> None:
        other = "projects/p2/PROJECT.md"
        p2_owner = {**self.owner, "project": "p2"}
        self.rt.submit({"v": 1, "id": "objective-p2", "project": "p2", "actor": p2_owner["id"],
                        "generation": 1, "kind": "control.set_objective", "at": self.clock().isoformat(),
                        "body": {"objective": "Retain second project's pending publication"}}, principal=p2_owner)
        self.pub.mark_dirty(other, scope="project", project="p2", reason="test")
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        with self.pub._connect() as db:
            self.assertIsNotNone(db.execute("SELECT 1 FROM drive_dirty WHERE path=?", (other,)).fetchone())
        self.pub.publish_cycle(self.drive, self.rt, ["p2"])
        self.assertIn("Retain second project's pending publication", self.drive.root_path(other).read_text("utf-8"))

    def test_org_publish_and_event_driven_project_claim_publication(self) -> None:
        res_org = self.pub.publish_org_docs(self.drive)
        self.assertGreaterEqual(res_org["written"], 9)
        self.assertEqual(res_org["errors"], [])
        # Second publish is idempotent (all unchanged)
        res_org2 = self.pub.publish_org_docs(self.drive)
        self.assertEqual(res_org2["written"], 0)

        self.rt.submit({
            "v": 1, "id": "obj1", "project": "p1", "actor": "owner-1", "generation": 1,
            "kind": "control.set_objective", "at": self.clock().isoformat(),
            "body": {"objective": "Prove scaling law"},
        }, principal=self.owner)
        self.rt.submit({
            "v": 1, "id": "cl1", "project": "p1", "actor": "owner-1", "generation": 1,
            "kind": "knowledge.claim", "at": self.clock().isoformat(),
            "body": {"claim_id": "C1", "revision": 1, "text": "Loss scales as N^-0.34", "status": "proposed",
                     "uncertainty": {"level": "moderate", "basis": "initial fit"}},
        }, principal=self.owner)
        out = self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        self.assertGreaterEqual(out["written"], 3)
        proj_md = self.drive.project_path("p1", "PROJECT.md").read_text(encoding="utf-8")
        self.assertIn("Prove scaling law", proj_md)
        claim_md = self.drive.project_path("p1", "knowledge/claims/C1.md").read_text(encoding="utf-8")
        self.assertIn("Loss scales as N^-0.34", claim_md)

    def test_compact_claim_card_preserves_full_revision_history_in_linked_record(self) -> None:
        for revision in range(1, 9):
            self.rt.submit({
                "v": 1, "id": f"claim-r{revision}", "project": "p1", "actor": "owner-1", "generation": 1,
                "kind": "knowledge.claim", "at": self.clock().isoformat(),
                "body": {"claim_id": "C1", "revision": revision, "text": f"Measurement revision {revision}",
                         "status": "supported", "uncertainty": {"level": "low", "basis": "matched run"}},
            }, principal=self.owner)
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        card_path = self.drive.project_path("p1", "knowledge/claims/C1.md")
        audit_path = self.drive.project_path("p1", "knowledge/claim-audit/C1.json")
        card = card_path.read_text(encoding="utf-8")
        self.assertEqual(card.count("Measurement revision 8"), 1)
        self.assertIn("## Prior revisions (last 5 of 7)", card)
        self.assertIn("../claim-audit/C1.json", card)
        self.assertNotIn("Measurement revision 1", card)
        expected = self.rt.snapshot("p1")["knowledge"]["claims"]["C1"]
        self.assertEqual(json.loads(audit_path.read_text(encoding="utf-8")), expected)

        # A profile already at the event cursor also gets the linked exact record.
        audit_path.unlink()
        with self.pub._connect() as db:
            db.execute("DELETE FROM drive_meta WHERE key=?", ("claim_card_format:2:p1",))
        self.assertEqual(self.pub.publish_cycle(self.drive, self.rt, ["p1"])["failed"], 0)
        self.assertEqual(json.loads(audit_path.read_text(encoding="utf-8")), expected)
        self.assertEqual(self.pub.publish_cycle(self.drive, self.rt, ["p1"])["written"], 0)

    def test_concurrent_writers_preserve_competing_local_edit(self) -> None:
        target = self.drive.project_path("p1", "shared/note.md")
        initial_sha = self.drive.write_collaborative(target, b"start", author="Q01")["sha256"]
        writers = Barrier(2, timeout=5)

        def write(author: str) -> dict:
            drive = FolderDrive(self.drive.root)
            writers.wait()
            return drive.write_collaborative(target, author.encode(), author=author, expected_sha=initial_sha)

        with ThreadPoolExecutor(max_workers=2) as pool:
            reports = list(pool.map(write, ["Q01", "Q02"]))

        conflict, = [r["conflict_path"] for r in reports if r["conflict_path"]]
        self.assertEqual({target.read_bytes(), self.drive.root_path(conflict).read_bytes()}, {b"Q01", b"Q02"})

    def test_runtime_claim_evidence_and_retraction_update_published_memory(self) -> None:
        def submit(kind: str, command_id: str, body: dict) -> list[dict]:
            return self.rt.submit({
                "v": 1, "id": command_id, "project": "p1", "actor": "owner-1", "generation": 1,
                "kind": kind, "at": self.clock().isoformat(), "body": body,
            }, principal=self.owner)

        uncertainty = {"level": "moderate", "basis": "limited observations"}
        claim = {"type": "claim", "project": "p1", "claim_id": "c1", "revision": 1}
        events = submit("knowledge.claim", "claim-c1", {
            "claim_id": "c1", "revision": 1, "status": "supported", "text": "Model fits regime A.",
            "uncertainty": uncertainty,
        })
        path = self.drive.project_path("p1", "knowledge/claims/c1.md")
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        self.assertIn("**supported**", path.read_text(encoding="utf-8"))

        evidence = {"type": "evidence", "project": "p1", "id": "e1", "revision": 1}
        submit("knowledge.evidence", "record-e1", {
            "evidence_id": "e1", "claim": claim, "evidence_kind": "negative_result", "result": "negative",
            "statement": "Replicate misses the bound.", "method": "Repeat fit", "conditions": "Same seed",
            "uncertainty": uncertainty,
            "source_links": [{"target": {"type": "event", "project": "p1", "seq": events[0]["seq"]},
                              "relation": "replicates"}],
        })
        submit("knowledge.contradict", "record-x1", {
            "contradiction_id": "x1", "claim": claim, "evidence": evidence, "explanation": "Independent miss",
        })
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        claim_md = path.read_text(encoding="utf-8")
        self.assertIn("Replicate misses the bound.", claim_md)
        self.assertIn("`x1`: `c1@1` --contradicts--> `evidence e1@1`", claim_md)
        graph = self.drive.project_path("p1", "knowledge/CLAIMS_GRAPH.md")
        self.assertIn("`c1@1` --contradicts--> `evidence e1@1`", graph.read_text(encoding="utf-8"))
        negative = self.drive.project_path("p1", "knowledge/NEGATIVE.md")
        self.assertIn("Method: Repeat fit | Conditions: Same seed", negative.read_text(encoding="utf-8"))

        submit("knowledge.retract", "record-r1", {
            "retraction_id": "r1", "target": claim, "reason": "Unsupported outside the original sample",
        })
        submit("knowledge.retract", "record-r2", {
            "retraction_id": "r2", "target": evidence, "reason": "Fixture was biased",
        })
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        self.assertEqual(self.rt.snapshot("p1")["knowledge"]["claims"]["c1"]["revisions"]["1"]["status"], "withdrawn")
        self.assertIn("**withdrawn**", path.read_text(encoding="utf-8"))
        self.assertIn("Evidence `e1` (claim `c1@1`) [withdrawn]", negative.read_text(encoding="utf-8"))

    def test_runtime_lessons_and_inbox_updates_reach_drive(self) -> None:
        def submit(kind: str, command_id: str, body: dict) -> None:
            self.rt.submit({
                "v": 1, "id": command_id, "project": "p1", "actor": "owner-1", "generation": 1,
                "kind": kind, "at": self.clock().isoformat(), "body": body,
            }, principal=self.owner)

        submit("expertise.record_lesson", "lesson-c1", {
            "agent_id": "Q01", "lesson_id": "l1", "lesson_kind": "proven_method",
            "title": "Persistent method", "guidance": "Replicate with matched conditions", "evidence_refs": ["result-ref"],
        })
        submit("signals.publish", "notice-q1", {
            "kind": "ask", "recipients": ["Q01"], "content": {"text": "Verify the simulation."},
        })
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        self.assertIn("Persistent method", self.drive.org_path("LESSONS.md").read_text(encoding="utf-8"))
        profile = self.drive.agent_path("Q01", "PROFILE.md").read_text(encoding="utf-8")
        self.assertIn("[PROVEN] Persistent method", profile)
        working = self.drive.project_path("p1", "agents/Q01/WORKING.md").read_text(encoding="utf-8")
        self.assertIn("pending/unanswered inbox messages: 1", working)

    def test_runtime_review_refreshes_existing_result_page(self) -> None:
        def submit(kind: str, command_id: str, body: dict, principal: dict | None = None) -> None:
            caller = principal or self.owner
            self.rt.submit({
                "v": 1, "id": command_id, "project": "p1", "actor": caller["id"], "generation": 1,
                "kind": kind, "at": self.clock().isoformat(), "body": body,
            }, principal=caller)

        workers = {}
        for agent in ("Q01", "Q02"):
            workers[agent] = {"id": agent, "role": "quadron", "generation": 1, "project": "p1"}
            submit("control.grant", f"grant-{agent}", {"id": agent, "role": "quadron", "generation": 1})
            submit("sessions.register", f"register-{agent}", {
                "agent_id": agent, "transport": "chat", "persistent": True, "endpoint_ref": f"thread-{agent}",
                "roles": ["quadron"], "capabilities": ["research"], "challenge_id": f"check-{agent}",
                "challenge": "ok",
            })
            submit("sessions.prove", f"ready-{agent}", {
                "agent_id": agent, "challenge_id": f"check-{agent}", "response": "ok", "identity": agent,
                "understood": "Verify claims", "memory": "Scope p1",
            })
        submit("research.open", "open-t1", {
            "task_id": "t1", "title": "Boundary condition", "objective": "Check a boundary condition",
        })
        submit("research.assign", "assign-a1", {"task_id": "t1", "assignment_id": "a1", "agent_id": "Q01"})
        submit("research.result", "submit-r1", {
            "assignment_id": "a1", "result_id": "r1", "summary": "The boundary term vanishes.",
        }, workers["Q01"])
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        result = self.drive.project_path("p1", "results/r1.md")
        self.assertNotIn("Independent Reviews", result.read_text(encoding="utf-8"))
        submit("research.review", "review-v1", {
            "result_id": "r1", "review_id": "v1", "decision": "accept", "critique": "I checked the boundary term.",
        }, workers["Q02"])
        self.pub.publish_cycle(self.drive, self.rt, ["p1"])
        self.assertIn("`Q02` -> **accept**: I checked the boundary term.", result.read_text(encoding="utf-8"))

    def test_index_pagination_at_200_and_working_archive_overflow(self) -> None:
        fake_snap = {
            "knowledge": {"claims": {f"C{i:03d}": {"status": "proposed", "text": f"Claim {i}"} for i in range(250)}},
            "research": {"results": {}},
        }
        pages = drive_memory.render_knowledge_index_pages(fake_snap, "p1", now="2026-12-09T10:00:00+00:00")
        self.assertIn("INDEX.md", pages)
        self.assertIn("INDEX-2.md", pages)
        self.assertIn("Next: `INDEX-2.md`", pages["INDEX.md"])

        big_cps = {
            f"cp-{i}": {"researcher_id": "Q01", "at": f"2026-12-09T10:{i:02d}:00Z",
                        "failed_methods": [f"method-{i}-" + ("x" * 300)]}
            for i in range(55)
        }
        w_snap = {"sessions": {"agents": {"Q01": {"generation": 1}}}, "knowledge": {"checkpoints": big_cps}, "research": {}, "signals": {}}
        w_txt, arch_txt = drive_memory.render_working_md(w_snap, "p1", "Q01", now="2026-12-09T10:00:00+00:00")
        self.assertLessEqual(len(w_txt), 12500)
        self.assertIsNotNone(arch_txt)
        self.assertIn("WORKING-ARCHIVE-1.md", w_txt)


if __name__ == "__main__":
    unittest.main()
