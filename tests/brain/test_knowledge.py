from __future__ import annotations

from copy import deepcopy
import json
import unittest

from quad_brain import harmony, knowledge


PROJECT = "project-a"
UNCERTAINTY = {"level": "moderate", "basis": "One local run; no independent replication."}
ARTIFACT = {
    "type": "artifact",
    "project": PROJECT,
    "id": "run-1",
    "sha256": "a" * 64,
    "size": 18,
}


class KnowledgeDomainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = knowledge.empty_state()
        self.seq = 0

    def send(self, kind: str, body: dict, *, project: str = PROJECT) -> dict:
        command = {
            "v": 1,
            "id": f"cmd-{self.seq + 1}",
            "project": project,
            "actor": "researcher-1",
            "generation": 1,
            "kind": kind,
            "at": "2026-12-08T10:00:00+00:00",
            "body": body,
        }
        facts = knowledge.decide({"knowledge": self.state}, command)
        self.assertEqual(len(facts), 1)
        self.seq += 1
        event = {
            "v": 1,
            "seq": self.seq,
            "project": project,
            "command_id": command["id"],
            "actor": command["actor"],
            "generation": command["generation"],
            "at": command["at"],
            **facts[0],
        }
        self.state = knowledge.reduce(self.state, event)
        return event

    def claim(self, claim_id: str = "H-1", revision: int = 1) -> None:
        self.send("knowledge.claim", {
            "claim_id": claim_id,
            "revision": revision,
            "claim_kind": "hypothesis",
            "text": "The cache reduces repeated reads.",
            "uncertainty": UNCERTAINTY,
        })

    def negative_evidence(self, evidence_id: str = "E-1") -> None:
        self.send("knowledge.evidence", {
            "evidence_id": evidence_id,
            "claim": {"project": PROJECT, "claim_id": "H-1", "revision": 1},
            "evidence_kind": "negative_result",
            "result": "negative",
            "statement": "No reduction was observed in the measured run.",
            "method": "Compare cold and warm read counts.",
            "conditions": "Single process; 100 reads; local fixture.",
            "uncertainty": UNCERTAINTY,
            "source_links": [{"target": ARTIFACT, "relation": "records run output"}],
        })

    def test_claim_revisions_preserve_history_and_pin_superseded_revision(self) -> None:
        self.claim()
        first = self.state["claims"]["H-1"]["revisions"]["1"]
        self.send("knowledge.claim", {
            "claim_id": "H-1",
            "revision": 2,
            "claim_kind": "claim",
            "status": "uncertain",
            "text": "The cache may reduce reads only for repeated keys.",
            "uncertainty": {"level": "high", "basis": "The initial test did not control key reuse."},
        })
        slot = self.state["claims"]["H-1"]
        self.assertEqual(slot["current_revision"], 2)
        self.assertEqual(slot["revisions"]["1"], first)
        self.assertEqual(slot["revisions"]["2"]["source_links"][0]["target"]["revision"], 1)
        self.assertEqual(slot["revisions"]["2"]["source_links"][0]["relation"], "supersedes")

    def test_negative_evidence_contradiction_and_project_bound_search(self) -> None:
        self.claim()
        self.negative_evidence()
        self.send("knowledge.contradict", {
            "contradiction_id": "X-1",
            "claim": {"project": PROJECT, "claim_id": "H-1", "revision": 1},
            "evidence": {"project": PROJECT, "id": "E-1", "revision": 1},
            "explanation": "The recorded run challenges the proposed cache benefit.",
        })
        hits = knowledge.search(self.state, "no reduction", project=PROJECT)
        self.assertEqual(hits["total"], 1)
        self.assertEqual(hits["hits"][0]["evidence_id"], "E-1")
        self.assertEqual(knowledge.search(self.state, "no reduction", project="project-b")["hits"], [])
        packet = knowledge.build_restore_packet(self.state, project=PROJECT)
        self.assertEqual(packet["open_contradictions"][0]["contradiction_id"], "X-1")
        self.assertEqual(packet["negative_results"][0]["evidence_id"], "E-1")

    def test_saved_evidence_closes_only_the_pinned_conflict_and_retraction_reopens_it(self) -> None:
        self.claim()
        self.negative_evidence()
        self.send("knowledge.contradict", {
            "contradiction_id": "X-1",
            "claim": {"project": PROJECT, "claim_id": "H-1", "revision": 1},
            "evidence": {"project": PROJECT, "id": "E-1", "revision": 1},
            "explanation": "The original claim exceeds the tested scope.",
        })
        correction = {"type": "contradiction", "project": PROJECT, "contradiction_id": "X-1"}
        self.send("knowledge.claim", {
            "claim_id": "H-1", "revision": 2, "status": "supported",
            "text": "The cache reduces reads when there are repeated keys.",
            "uncertainty": UNCERTAINTY, "source_links": [{"target": correction, "relation": "resolves"}],
        })
        gaps = lambda: harmony.detect_epistemic_gaps({"knowledge": self.state})
        self.assertEqual(gaps()[0]["id"], "X-1")
        self.send("knowledge.evidence", {
            "evidence_id": "E-2", "claim": {"project": PROJECT, "claim_id": "H-1", "revision": 2},
            "evidence_kind": "experiment", "result": "positive",
            "statement": "One reduction was observed for repeated keys.",
            "uncertainty": UNCERTAINTY, "source_links": [{"target": ARTIFACT, "relation": "records"}],
        })
        self.assertFalse(gaps())
        evidence_ref = {"type": "evidence", "project": PROJECT, "id": "E-2", "revision": 1}
        self.send("knowledge.retract", {"retraction_id": "R-evidence", "target": evidence_ref, "reason": "Run input invalid."})
        self.assertEqual(gaps()[0]["id"], "X-1")
        claim_ref = {"type": "claim", "project": PROJECT, "claim_id": "H-1", "revision": 1}
        self.send("knowledge.retract", {"retraction_id": "R-claim", "target": claim_ref, "reason": "Superseded claim withdrawn."})
        self.assertFalse(gaps())
        self.assertIn("X-1", self.state["contradictions"])
        self.assertFalse(knowledge.build_restore_packet(self.state, project=PROJECT)["open_contradictions"])
        self.assertFalse(harmony.validate_evidence_entries({"knowledge": self.state}, ["claim:H-1@r1"])[0])
        self.claim(revision=3)
        self.assertTrue(harmony.validate_evidence_entries({"knowledge": self.state}, ["claim:H-1@r3"])[0])

    def test_negative_result_requires_method_conditions_uncertainty_and_pinned_source(self) -> None:
        self.claim()
        body = {
            "evidence_id": "E-bad",
            "claim": {"project": PROJECT, "claim_id": "H-1", "revision": 1},
            "evidence_kind": "negative_result",
            "result": "negative",
            "statement": "The result was negative.",
            "conditions": "Fixture run.",
            "uncertainty": UNCERTAINTY,
            "source_links": [{"target": ARTIFACT, "relation": "records"}],
        }
        with self.assertRaisesRegex(ValueError, "require method and conditions"):
            knowledge.decide({"knowledge": self.state}, {
                "project": PROJECT, "kind": "knowledge.evidence", "body": body,
            })
        body["method"] = "Measured once."
        body["source_links"][0]["target"] = {**ARTIFACT, "project": "project-b"}
        with self.assertRaises(PermissionError):
            knowledge.decide({"knowledge": self.state}, {
                "project": PROJECT, "kind": "knowledge.evidence", "body": body,
            })

    def test_checkpoint_packet_restores_next_action_dependencies_and_assumptions(self) -> None:
        self.claim()
        self.negative_evidence()
        self.send("knowledge.contradict", {
            "contradiction_id": "X-1",
            "claim": {"project": PROJECT, "claim_id": "H-1", "revision": 1},
            "evidence": {"project": PROJECT, "id": "E-1", "revision": 1},
            "explanation": "The run did not show the claimed benefit.",
        })
        self.send("knowledge.checkpoint", {
            "checkpoint_id": "CP-1",
            "title": "Cache claim follow-up",
            "summary": "One controlled fixture run challenges the initial hypothesis.",
            "next_action": "Repeat with multiple keys and an independent run.",
            "dependencies": [
                {"type": "claim", "project": PROJECT, "claim_id": "H-1", "revision": 1},
                {"type": "evidence", "project": PROJECT, "id": "E-1", "revision": 1},
                {"type": "contradiction", "project": PROJECT, "contradiction_id": "X-1"},
            ],
            "assumptions": ["Fixture represents the intended read path."],
        })
        packet = knowledge.build_restore_packet(self.state, project=PROJECT, max_chars=1200)
        self.assertEqual(packet["checkpoint_id"], "CP-1")
        self.assertEqual(packet["next_action"], "Repeat with multiple keys and an independent run.")
        self.assertEqual(len(packet["dependencies"]), 3)
        self.assertEqual(packet["assumptions"], ["Fixture represents the intended read path."])
        self.assertLessEqual(len(json.dumps(packet, separators=(",", ":"))), 1200)

        # A tight budget never cuts the checkpoint itself: related context that does not fit is
        # named in ``omitted`` (ids to fetch) and the overrun is reported, not hidden.
        tight = knowledge.build_restore_packet(self.state, project=PROJECT, max_chars=512)
        self.assertEqual(tight["summary"], "One controlled fixture run challenges the initial hypothesis.")
        self.assertEqual(len(tight["dependencies"]), 3)
        omitted = tight["omitted"]["open_contradictions"] + tight["omitted"]["negative_results"]
        self.assertTrue(omitted)
        self.assertTrue(set(omitted) <= {"X-1", "E-1"})
        self.assertEqual(tight["over_budget"], len(json.dumps(tight, separators=(",", ":"))) > 512)
        unbounded = knowledge.build_restore_packet(self.state, project=PROJECT)
        self.assertEqual(unbounded["omitted"], {"open_contradictions": [], "negative_results": []})

        incomplete = deepcopy(self.state)
        del incomplete["claims"]["H-1"]["revisions"]["1"]
        missing_packet = knowledge.build_restore_packet(incomplete, project=PROJECT)
        self.assertTrue(missing_packet["dependencies"][0]["missing"])

    def test_revision_order_project_lock_and_unknown_events(self) -> None:
        self.claim()
        before = self.state
        unknown = knowledge.reduce(self.state, {"project": "other", "kind": "research.opened", "body": {}})
        self.assertEqual(unknown, before)
        with self.assertRaises(PermissionError):
            knowledge.reduce(self.state, {
                "project": "project-b", "kind": "knowledge.claim_recorded", "seq": 2,
                "body": {"claim": {"project": "project-b", "claim_id": "x", "revision": 1}},
            })
        with self.assertRaisesRegex(ValueError, "claim revision must be 2"):
            knowledge.decide({"knowledge": self.state}, {
                "project": PROJECT,
                "kind": "knowledge.claim",
                "body": {"claim_id": "H-1", "revision": 3, "text": "Skipped a revision.", "uncertainty": UNCERTAINTY},
            })

    def test_search_includes_current_claim_by_default_and_can_include_history(self) -> None:
        self.claim()
        self.send("knowledge.claim", {
            "claim_id": "H-1", "revision": 2, "text": "A revised cache claim.",
            "uncertainty": UNCERTAINTY,
        })
        default_hits = knowledge.search(self.state, "cache", project=PROJECT)
        history_hits = knowledge.search(self.state, "cache", project=PROJECT, include_superseded=True)
        self.assertEqual([hit["revision"] for hit in default_hits["hits"]], [2])
        self.assertEqual({hit["revision"] for hit in history_hits["hits"]}, {1, 2})


if __name__ == "__main__":
    unittest.main()
