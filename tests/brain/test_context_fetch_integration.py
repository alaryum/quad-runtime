from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from quad_brain import briefing, protocol
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.ui.composition import compose_profile


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


class ContextFetchIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="quad-context-fetch-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = "ctxfetch"
        self.clock = _Clock()
        self.owner = {"id": "owner", "generation": 1, "role": "owner", "project": self.project}
        self.db = self.root / "profile.sqlite3"
        self.artifact_root = self.root / "artifacts"
        self.profile = compose_profile(self.db, enable_live_actions=True, artifact_root=self.artifact_root, clock=self.clock)
        self.runtime = self.profile.runtime
        self.queue = LiveCarrierQueue(self.db, clock=self.clock)
        self._seq = 0

    def submit(self, kind: str, body: dict) -> None:
        self._seq += 1
        cmd = {"v": 1, "id": f"cmd-{self._seq}", "project": self.project,
               "actor": self.owner["id"], "generation": 1, "kind": kind,
               "at": self.clock().isoformat(), "body": body}
        self.runtime.submit(cmd, principal=self.owner)

    def setup_task(self, extra_claims: dict[str, str] | None = None, *, branched: bool = True) -> tuple[str, str, str]:
        self.submit("control.set_objective", {"objective": "Improve the result using project evidence."})
        self.submit("control.resume", {})
        self.submit("control.grant", {"id": "A", "role": "quadron", "generation": 1})
        self.submit("sessions.register", {
            "agent_id": "A", "generation": 1, "transport": "chat", "persistent": False,
            "endpoint_ref": "chat:A", "roles": ["quadron"], "capabilities": ["research"],
            "pool": "default", "challenge_id": "challenge-A", "challenge": "OK-A",
        })
        self.submit("sessions.prove", {"agent_id": "A", "generation": 1,
                     "challenge_id": "challenge-A", "response": "OK-A", "identity": "A",
                     "understood": "ready", "memory": "stateless"})
        claim_ids = []
        for index in range(45):
            cid = f"C{index:02d}"
            text = ("Rare zebra catalyst calibration confirms higher throughput when the configured "
                    f"measurement batch is {index}; condition {index} remains independently checkable. " + "detail " * 14)
            if index == 37:
                text = "rare-zebra hidden query marker: independently measured throughput at 913 units with calibration source."
            self.submit("knowledge.claim", {"claim_id": cid, "revision": 1, "text": text,
                        "uncertainty": {"level": "low", "basis": "measured"}})
            claim_ids.append(cid)
        for cid, text in (extra_claims or {}).items():
            self.submit("knowledge.claim", {"claim_id": cid, "revision": 1, "text": text,
                        "uncertainty": {"level": "low", "basis": "measured"}})
            claim_ids.append(cid)
        self.submit("research.open", {"record_type": "opportunity", "opportunity_id": "OP",
                    "title": "Shared blind study", "objective": "Study evidence branches"})
        self.submit("research.open", {"task_id": "T1", "title": "Compact context test",
                    "objective": "Use measured project evidence for the result.", "claim_ids": claim_ids,
                    **({"branch_id": "own-branch", "approach": "baseline method", "opportunity_id": "OP"} if branched else {})})
        self.submit("research.assign", {"task_id": "T1", "assignment_id": "AS1", "agent_id": "A"})
        return "T1", "AS1", "C37"

    def engine(self, runtime=None, profile=None) -> QuadOrganizationEngine:
        profile = profile or self.profile
        return QuadOrganizationEngine(runtime or self.runtime, self.project, owner_principal=self.owner,
                                      ports=profile.ports, carrier_queue=self.queue, clock=self.clock)

    def test_stateless_carrier_fetch_survives_restart_and_returns_exact_current_source(self) -> None:
        task_id, assignment_id, hidden_claim = self.setup_task()
        engine = self.engine()
        snapshot = self.runtime.snapshot(self.project)
        dispatch_result = engine._dispatch_to_agent(
            snapshot, agent_id="A", role="quadron", subject="Run the assigned research task",
            instruction="Complete the assigned task and provide grounded evidence.", dispatch_kind="task",
            context_meta={"task_id": task_id, "assignment_id": assignment_id},
            briefing_args={"agent_id": "A", "role": "quadron", "task_id": task_id,
                           "assignment_id": assignment_id},
        )
        did = dispatch_result["delivery_id"]
        first = self.runtime.snapshot(self.project)["dispatch"]["dispatches"][did]
        self.assertFalse(self.runtime.snapshot(self.project)["sessions"]["agents"]["A"]["persistent"])
        self.assertFalse(any(e["kind"] == "dispatch.stage_opened" for e in self.runtime.events(self.project)))
        archive = first["context"]["context_archive"]

        # Reopen the same durable profile and artifact root: no in-memory catalog is used.
        restarted = compose_profile(self.db, enable_live_actions=True, artifact_root=self.artifact_root, clock=self.clock)
        engine2 = self.engine(restarted.runtime, restarted)
        manifest = first["context_manifest"]
        payload = {
            "status": "partial", "summary": "Need the hidden calibration record before finalizing.",
            "evidence": [f"claim:{hidden_claim}"],
            "actions": [{"type": "fetch_context", "query": "rare-zebra hidden query marker", "limit": 1}],
            "semantic_ack": {"objective_revision": manifest["objective_revision"], "task_id": task_id,
                             "scope": "Find measured project evidence for the task.",
                             "constraints_acknowledged": True},
            "commitment": {"objective_revision": manifest["objective_revision"], "task_id": task_id},
        }
        reply = engine2.ingest_agent_reply(delivery_id=did, agent_id="A", generation=1,
                                           raw_text=json.dumps(payload, separators=(",", ":")))
        self.assertTrue(reply["applied"], reply)
        followups = [d for d in engine2._snapshot()["dispatch"]["dispatches"].values()
                     if d.get("context", {}).get("context_fetch_parent") == did]
        self.assertEqual(len(followups), 1)
        follow = followups[0]
        self.assertEqual(follow["context"]["context_fetch_cursor"], None)
        job = self.queue.get_job_by_effect(self.project, follow["effect_id"])
        self.assertIn("rare-zebra hidden query marker", job["message_text"])
        self.assertNotIn("STAGED MATERIAL", job["message_text"])
        self.assertFalse(any(e["kind"] == "dispatch.stage_opened" for e in engine2.runtime.events(self.project)))

        catalog_raw = restarted.ports["artifact_store"].get_compact(
            archive["archive_ref"], project=self.project, max_bytes=16 * 1024 * 1024)
        self.assertEqual(hashlib.sha256(catalog_raw).hexdigest(), archive["catalog_sha256"])
        catalog = json.loads(catalog_raw)
        row = next(x for x in catalog["entries"] if x["id"] == hidden_claim)
        record_bytes = restarted.ports["artifact_store"].get_compact(
            row["artifact_ref"], project=self.project, max_bytes=4 * 1024 * 1024)
        exact_current = self.runtime.snapshot(self.project)["knowledge"]["claims"][hidden_claim]["revisions"]["1"]
        self.assertEqual(record_bytes, json.dumps(exact_current, ensure_ascii=False, sort_keys=True,
                                                   separators=(",", ":"), allow_nan=False).encode("utf-8"))

        # Actual prompt budget remains below the wire item hard cap and no stage digest is used.
        self.assertLess(int(first["parameters"]["context_budget"]["value"]), protocol.MAX_ITEM_CHARS)
        self.assertLessEqual(first["prompt_chars"], first["parameters"]["context_budget"]["value"])

    def test_plain_get_with_required_partial_fetches_context_without_recording_a_result(self) -> None:
        task_id, assignment_id, claim_id = self.setup_task()
        engine = self.engine()
        sent = engine._dispatch_to_agent(
            self.runtime.snapshot(self.project), agent_id="A", role="quadron", subject="Run the assigned research task",
            instruction="Complete the assigned task and provide grounded evidence.", dispatch_kind="task",
            context_meta={"task_id": task_id, "assignment_id": assignment_id},
            briefing_args={"agent_id": "A", "role": "quadron", "task_id": task_id,
                           "assignment_id": assignment_id},
        )
        did = sent["delivery_id"]
        first = engine._snapshot()["dispatch"]["dispatches"][did]
        archive = first["context"]["context_archive"]
        catalog_raw = self.profile.ports["artifact_store"].get_compact(
            archive["archive_ref"], project=self.project, max_bytes=16 * 1024 * 1024)
        catalog = json.loads(catalog_raw)
        ref = next(row["ref"] for row in catalog["entries"] if row.get("id") == claim_id)

        reply = engine.ingest_agent_reply(
            delivery_id=did, agent_id="A", generation=1,
            raw_text=f"GET: {ref}\nPARTIAL",
        )

        self.assertTrue(reply["applied"], reply)
        snapshot = engine._snapshot()
        self.assertEqual(snapshot["research"]["results"], {})
        followups = [d for d in snapshot["dispatch"]["dispatches"].values()
                     if d.get("context", {}).get("context_fetch_parent") == did]
        self.assertEqual(len(followups), 1)
        job = self.queue.get_job_by_effect(self.project, followups[0]["effect_id"])
        self.assertIn(claim_id, job["message_text"])

    def test_next_page_is_served_from_a_followup_turn_with_stable_root_catalog_and_blind_scope(self) -> None:
        task_id, assignment_id, _ = self.setup_task()
        engine = self.engine()
        first_send = engine._dispatch_to_agent(
            self.runtime.snapshot(self.project), agent_id="A", role="quadron", subject="Run the assigned research task",
            instruction="Complete the assigned task and provide grounded evidence.", dispatch_kind="task",
            context_meta={"task_id": task_id, "assignment_id": assignment_id},
            # The caller "forgets" blind isolation; the engine enforces it for a branch task anyway.
            briefing_args={"agent_id": "A", "role": "quadron", "task_id": task_id, "assignment_id": assignment_id},
        )
        root_did = first_send["delivery_id"]

        def dispatches():
            return engine._snapshot()["dispatch"]["dispatches"]

        root = dispatches()[root_did]
        self.assertTrue(root["context"]["context_archive"]["blind_isolated"])
        seen_items: list[str] = []
        did, cursor = root_did, 0
        for page_no in range(2):
            payload = {"status": "partial", "summary": f"Need calibration page {page_no}.", "evidence": [],
                       "actions": [{"type": "fetch_context", "query": "Rare zebra catalyst calibration", "limit": 1,
                                    **({"cursor": cursor} if cursor else {})}]}
            reply = engine.ingest_agent_reply(delivery_id=did, agent_id="A", generation=1,
                                              raw_text=json.dumps(payload, separators=(",", ":")))
            self.assertTrue(reply["applied"], reply)
            (follow,) = [d for d in dispatches().values() if d.get("context", {}).get("context_fetch_parent") == did]
            ctx = follow["context"]
            # Every page is pinned to the ROOT catalog the original briefing was built from.
            self.assertEqual(ctx["context_fetch_root"]["dispatch_id"], root_did)
            self.assertEqual(ctx["context_fetch_root"]["catalog_sha256"], root["context"]["context_archive"]["catalog_sha256"])
            self.assertTrue(ctx["context_fetch_root"]["blind_isolated"])
            if ctx.get("context_archive"):
                self.assertTrue(ctx["context_archive"]["blind_isolated"])  # a re-briefing stays blind too
            text = self.queue.get_job_by_effect(self.project, follow["effect_id"])["message_text"]
            ids = sorted({cid for cid in (f"C{i:02d}" for i in range(45)) if f'"id":"{cid}"' in text})
            self.assertEqual(len(ids), 1, ids)
            seen_items.extend(ids)
            cursor = ctx["context_fetch_cursor"]
            self.assertIsNotNone(cursor)
            did = follow["dispatch_id"]
        self.assertEqual(len(set(seen_items)), 2)  # page 2 is a different record, not page 1 again

    def test_oversized_record_is_read_by_offset_across_turns_and_reassembles_exactly(self) -> None:
        import base64
        big = ("oversized-ledger " + " ".join(f"row{i}:measured={i * 7}" for i in range(400)))[:2990]
        task_id, assignment_id, _ = self.setup_task({"BIG": big})
        engine = self.engine()
        engine._context_page_bytes = lambda record: 1500  # a record larger than one page
        sent = engine._dispatch_to_agent(
            self.runtime.snapshot(self.project), agent_id="A", role="quadron", subject="Read the ledger",
            instruction="Complete the task.", dispatch_kind="task",
            context_meta={"task_id": task_id, "assignment_id": assignment_id},
            briefing_args={"agent_id": "A", "role": "quadron", "task_id": task_id, "assignment_id": assignment_id})
        did = sent["delivery_id"]
        root = engine._snapshot()["dispatch"]["dispatches"][did]["context"]["context_archive"]
        catalog = json.loads(self.profile.ports["artifact_store"].get_compact(
            root["archive_ref"], project=self.project, max_bytes=16 * 1024 * 1024))
        ref = next(e["ref"] for e in catalog["entries"] if e["id"] == "BIG")
        chunks: list[bytes] = []
        offset, turns = 0, 0
        while offset is not None:
            turns += 1
            self.assertLess(turns, 20)
            action = {"type": "fetch_context", "refs": [ref], **({"offset": offset} if offset else {})}
            payload = {"status": "partial", "summary": "Reading the ledger.", "evidence": [], "actions": [action]}
            reply = engine.ingest_agent_reply(delivery_id=did, agent_id="A", generation=1,
                                              raw_text=json.dumps(payload, separators=(",", ":")))
            self.assertTrue(reply["applied"], reply)
            (follow,) = [d for d in engine._snapshot()["dispatch"]["dispatches"].values()
                         if d.get("context", {}).get("context_fetch_parent") == did]
            text = self.queue.get_job_by_effect(self.project, follow["effect_id"])["message_text"]
            start = text.index('{"items":')
            page, _ = json.JSONDecoder().raw_decode(text[start:])
            (item,) = page["items"]
            self.assertEqual(item["offset"], offset)
            chunks.append(base64.b64decode(item["bytes_b64"]))
            offset = item["next_offset"]
            did = follow["dispatch_id"]
        self.assertGreater(turns, 1)  # it really was sliced
        whole = b"".join(chunks)
        self.assertEqual(hashlib.sha256(whole).hexdigest(), item["source_sha256"])
        self.assertEqual(json.loads(whole)["text"], big)

    def test_explicit_blind_scope_survives_branchless_stateless_follow_up(self) -> None:
        task_id, assignment_id, _ = self.setup_task(branched=False)
        engine = self.engine()
        scope = {"task_id": task_id, "assignment_id": assignment_id}
        sent = engine._dispatch_to_agent(
            self.runtime.snapshot(self.project), agent_id="A", role="quadron", subject="Run a blind audit",
            instruction="Verify the estimates.", dispatch_kind="task", context_meta=scope,
            briefing_args={**scope, "agent_id": "A", "role": "quadron", "blind_peer_isolation": True},
        )
        did = sent["delivery_id"]
        reply = engine.ingest_agent_reply(delivery_id=did, agent_id="A", generation=1,
                                          raw_text="FIND: rare-zebra hidden query marker\nPARTIAL")
        self.assertTrue(reply["applied"], reply)
        follow, = (d for d in engine._snapshot()["dispatch"]["dispatches"].values()
                   if d.get("context", {}).get("context_fetch_parent") == did)
        self.assertTrue(follow["context"]["context_fetch_root"]["blind_isolated"])
        self.assertNotIn("context_archive", follow["context"])
        prompt = self.queue.get_job_by_effect(self.project, follow["effect_id"])["message_text"]
        self.assertIn("blind_isolated=yes", prompt)
        self.assertIn("rare-zebra hidden query marker", prompt)

    def test_generation_and_blind_peer_scope_cannot_read_another_catalog(self) -> None:
        task_id, assignment_id, _ = self.setup_task()
        # Add a peer branch and a secret record; a blind briefing must omit the peer record entirely.
        self.submit("research.open", {"task_id": "Tpeer", "title": "Peer branch", "objective": "private branch",
                    "branch_id": "peer-branch", "approach": "alternative method", "opportunity_id": "OP"})
        self.submit("knowledge.claim", {"claim_id": "PEER_SECRET", "revision": 1,
                    "text": "zebra-exclusive peer secret", "task_id": "Tpeer", "branch_id": "peer-branch",
                    "opportunity_id": "OP", "uncertainty": {"level": "low", "basis": "test"}})
        snap = self.runtime.snapshot(self.project)
        brief = briefing.compile_briefing(snap, project=self.project, agent_id="A", role="quadron",
                                          task_id=task_id, assignment_id=assignment_id,
                                          max_chars=500, blind_peer_isolation=True)
        from quad_brain.context_archive import archive_context_catalog, fetch_context_page
        archive = archive_context_catalog(self.profile.ports["artifact_store"], brief, project=self.project,
                                          dispatch_id="Dblind", agent_id="A", generation=1, blind_isolated=True)
        self.assertNotIn("PEER_SECRET", json.dumps(brief["context_catalog"]))
        with self.assertRaises(PermissionError):
            fetch_context_page(self.profile.ports["artifact_store"], archive["archive_ref"],
                               project=self.project, dispatch_id="Dblind", agent_id="A", generation=2,
                               catalog_sha256=archive["catalog_sha256"], blind_isolated=True,
                               requested_refs=[], snapshot=snap)
        hidden = fetch_context_page(self.profile.ports["artifact_store"], archive["archive_ref"],
                                    project=self.project, dispatch_id="Dblind", agent_id="A", generation=1,
                                    catalog_sha256=archive["catalog_sha256"], blind_isolated=True,
                                    query="zebra-exclusive peer secret", snapshot=snap)
        self.assertEqual(hidden["items"], [])

    def test_offset_intent_needs_exactly_one_ref_and_a_valid_integer(self) -> None:
        from quad_brain.intents import normalize_task_reply
        base = {"status": "partial", "summary": "s", "evidence": []}
        ok = normalize_task_reply({**base, "actions": [{"type": "fetch_context", "refs": ["r"], "offset": 10}]})
        self.assertEqual(ok["fetch_context"]["offset"], 10)
        for bad in ({"refs": ["a", "b"], "offset": 5}, {"query": "q", "offset": 5},
                    {"refs": ["a"], "offset": -1}, {"refs": ["a"], "offset": True}):
            with self.assertRaises(ValueError):
                normalize_task_reply({**base, "actions": [{"type": "fetch_context", **bad}]})


if __name__ == "__main__":
    unittest.main()
