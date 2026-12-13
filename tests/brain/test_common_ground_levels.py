"""Three-level Common Ground (accepted, incorporated, comprehended), critical/capped deltas,
blind isolation, folding survival, and Common Ground Harmony metrics (Phase 1, step 6)."""
from __future__ import annotations

import json
import unittest

from quad_brain import dispatch as dispatch_ledger, harmony, metrics
from quad_brain.adapters.live import LiveCarrierQueue
from tests.brain.test_adaptive_round2 import EngineHarness


class CommonGroundLevelsTests(EngineHarness):
    def test_workspace_kind_and_usage_record_support_measured_and_unavailable_values(self) -> None:
        state = dispatch_ledger.initial_state()
        state["dispatches"]["d1"] = {"dispatch_id": "d1", "dispatch_kind": "workspace"}
        command = {"principal": {"role": "owner"}, "runtime_at": self.clock().isoformat(),
                   "kind": "dispatch.record_usage", "body": {
                       "dispatch_id": "d1", "provider": "codex",
                       "usage": {"input_tokens": 20, "output_tokens": 4, "cache_read_input_tokens": None},
                   }}
        event = dispatch_ledger.decide({"dispatch": state}, command)[0]
        state = dispatch_ledger.reduce(state, event)
        measured = state["dispatches"]["d1"]["usage"]
        self.assertEqual(measured["n_measured"], 2)
        self.assertEqual(measured["coverage"], 2 / 3)
        self.assertEqual(measured["input_tokens"], 20)
        self.assertIsNone(measured["cache_read_input_tokens"])

        command["body"] = {"dispatch_id": "d1", "provider": "codex", "usage": None}
        event = dispatch_ledger.decide({"dispatch": state}, command)[0]
        state = dispatch_ledger.reduce(state, event)
        unavailable = state["dispatches"]["d1"]["usage"]
        self.assertEqual(unavailable["n_measured"], 0)
        self.assertEqual(unavailable["coverage"], 0)
        self.assertEqual(unavailable["status"], "unavailable")

    def _approve_strategy(self, sid: str = "S1", assumptions: list[str] | None = None) -> None:
        self.submit("research.propose_strategy", {
            "strategy_id": sid, "bottleneck": "latency", "baseline": "100ms",
            "solution_layers": ["L1"], "assumptions": assumptions or ["stable input"],
            "acceptance_checks": [
                {"check_id": "K1", "title": "Core check", "weight": 80},
                {"check_id": "KF", "title": "Final check", "weight": 20, "is_final_review": True},
            ],
        })
        self.submit("research.approve_strategy", {"strategy_id": sid})

    def test_three_levels_separate_accepted_incorporated_and_comprehended(self) -> None:
        self.add_agent("Q07", caps=["analysis"])
        self.add_agent("Critic", role="independent_critic", caps=["review"])
        self.submit("control.set_objective", {"objective": "Initial baseline objective"})
        self.submit("control.resume", {})
        self._approve_strategy("S1")
        self.submit("research.open", {"task_id": "T1", "title": "Baseline", "objective": "Run baseline",
                                      "required_capabilities": ["analysis"]})

        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        d1 = self.dispatches("task")[0]
        # 1. Rejected reply advances NONE of the three Common Ground levels.
        res_bad = eng.ingest_agent_reply(
            delivery_id=d1["dispatch_id"], agent_id="Q07", generation=1,
            raw_text="Ambiguous answer with no status line.",
        )
        self.assertFalse(res_bad["applied"])
        cg0 = harmony.common_ground_cursor(self.snap(), agent_id="Q07")
        self.assertIsNone(cg0["accepted"])
        self.assertIsNone(cg0["incorporated"])
        self.assertEqual(cg0["comprehended"], {})

        # 2. Repair turn completes T1 -> advances accepted AND incorporated (objective_revision=1).
        d1_rep = next(d for d in self.dispatches("task") if d["status"] == "open")
        res_ok = eng.ingest_agent_reply(
            delivery_id=d1_rep["dispatch_id"], agent_id="Q07", generation=1,
            raw_text=("Baseline measured at 100ms.\nCOMPARE: The baseline was 100ms against the 120ms control.\n"
                      "FALSIFY: A matched rerun that exceeds 120ms overturns the claim.\nEVIDENCE: event:1\nDONE"),
        )
        self.assertTrue(res_ok["applied"])
        cg1 = harmony.common_ground_cursor(self.snap(), agent_id="Q07")
        self.assertEqual(cg1["accepted"]["dispatch_id"], d1_rep["dispatch_id"])
        self.assertEqual(cg1["incorporated"]["dispatch_id"], d1_rep["dispatch_id"])
        self.assertNotIn("objective:rev1", cg1["comprehended"])

        # Let Critic finish reviewing T1 now so Critic's single slot is free for T3 later.
        self.clock.advance(5)
        eng.step()
        rev1 = next(d for d in self.dispatches("review") if d["context"].get("task_id") == "T1")
        eng.ingest_agent_reply(
            delivery_id=rev1["dispatch_id"], agent_id="Critic", generation=1,
            raw_text=("Baseline looks good.\nVERIFY: I checked the logged baseline against the control.\n"
                      "EVIDENCE: event:1\nACCEPT"),
        )

        # 3. Objective pivots to v2; open T2, then pivot to v3 mid-flight -> well-formed stale reply
        #    advances ACCEPTED only, NEVER INCORPORATED, and moves stale_context_rate!
        self.submit("control.set_objective", {"objective": "Objective v2 intermediate"})
        self.submit("research.open", {"task_id": "T2", "title": "Mid", "objective": "Mid work",
                                      "required_capabilities": ["analysis"]})
        self.clock.advance(5)
        eng.step()
        d2 = next(d for d in self.dispatches("task") if d["context"].get("task_id") == "T2")
        long_obj_v3 = (
            "Objective v3 critical requirement: preserve exact numerical accuracy across every "
            "sparse kernel path, keep p99 latency under 25ms, verify reproducibility on three "
            "independent seeds, and retain full audit provenance for every benchmark artifact "
            "WITHOUT-TRUNCATION-TAIL-MARKER-998877"
        )
        self.submit("control.set_objective", {"objective": long_obj_v3})
        res_stale = eng.ingest_agent_reply(
            delivery_id=d2["dispatch_id"], agent_id="Q07", generation=1,
            raw_text=("Finished mid work under v2.\nCOMPARE: The updated method matched the control at 100ms.\n"
                      "FALSIFY: A repeated measurement over 100ms would overturn the match.\nEVIDENCE: event:1\nDONE"),
        )
        self.assertFalse(res_stale["applied"])
        self.assertEqual(res_stale["reason"], "stale_context_preserved")
        cg2 = harmony.common_ground_cursor(self.snap(), agent_id="Q07")
        self.assertEqual(cg2["accepted"]["dispatch_id"], d2["dispatch_id"])
        self.assertEqual(cg2["incorporated"]["dispatch_id"], d1_rep["dispatch_id"])  # unchanged!
        self.assertNotIn("objective:rev2", cg2["comprehended"])
        self.assertNotIn("objective:rev3", cg2["comprehended"])

        # 4. Cancel and retire obsolete v2 task T2 so Q07 picks up T3; deltas for T3 are computed
        #    from INCORPORATED (rev 1) -> CRITICAL objective:rev3 sent WHOLE!
        self.submit("research.cancel_assignment", {
            "assignment_id": d2["context"]["assignment_id"], "reason": "superseded by objective v3",
        })
        self.submit("research.retire_task", {"task_id": "T2", "reason": "superseded by objective v3"})
        self.submit("research.open", {"task_id": "T3", "title": "Under v3", "objective": "Run v3 check",
                                      "required_capabilities": ["analysis"]})
        self.clock.advance(10)
        eng.step()
        d3 = next(d for d in self.dispatches("task") if d["context"].get("task_id") == "T3")
        self.assertIn("objective:rev3", d3["parameters"].get("delta_critical_keys") or [])
        self.assertGreater(d3["parameters"].get("delta_chars", 0), len(long_obj_v3))
        # Verify the FULL tail marker made it into the queued Carrier wire message without truncation!
        queued = queue.claim_next("org1", carrier_id="C1")
        while queued and queued["delivery_id"] != d3["dispatch_id"]:
            queued = queue.claim_next("org1", carrier_id="C1")
        self.assertIsNotNone(queued)
        self.assertIn("WITHOUT-TRUNCATION-TAIL-MARKER-998877", queued["message_text"])

        # 5. Q07 replies to T3 with prose echoing words from v3 (lexical overlap ONLY, no ref/ACK/review):
        #    incorporated advances to T3, yet comprehended MUST STAY FALSE (P2: no lexical guessing!).
        self.clock.advance(40)
        res3 = eng.ingest_agent_reply(
            delivery_id=d3["dispatch_id"], agent_id="Q07", generation=1,
            raw_text=("Preserved exact numerical accuracy and p99 latency under 25ms.\n"
                      "COMPARE: All three seeds matched the reference while p99 fell from 30ms to 24ms.\n"
                      "FALSIFY: Any seed mismatch or p99 at least 25ms overturns the result.\nEVIDENCE: event:1\nDONE"),
        )
        self.assertTrue(res3["applied"])
        cg3 = harmony.common_ground_cursor(self.snap(), agent_id="Q07")
        self.assertEqual(cg3["incorporated"]["dispatch_id"], d3["dispatch_id"])
        self.assertNotIn("objective:rev3", cg3["comprehended"])
        self.assertIn("objective:rev3", cg3["pending_critical"])
        # Because objective:rev3 is still NOT comprehended, deltas STILL repeat it WHOLE!
        deltas_before_review = harmony.build_context_deltas(self.snap(), agent_id="Q07")
        self.assertTrue(any(c["key"] == "objective:rev3" and "WITHOUT-TRUNCATION-TAIL-MARKER-998877" in c["text"]
                            for c in deltas_before_review["critical"]), deltas_before_review)

        # 6. Independent reviewer accepts T3 -> confirms Q07's comprehension of objective:rev3 & records lag!
        #    (T1's earlier review under rev1 may also be open; specifically answer T3's review.)
        self.clock.advance(50)
        rev_step = eng.step()
        rev_d = next((d for d in self.dispatches("review")
                      if d["status"] == "open" and d["context"].get("task_id") == "T3"), None)
        self.assertIsNotNone(rev_d, f"rev_step={rev_step}, reviews={self.dispatches('review')}, blocked={eng.status()['blocked']}")
        self.clock.advance(30)
        rev_res = eng.ingest_agent_reply(
            delivery_id=rev_d["dispatch_id"], agent_id="Critic", generation=1,
            raw_text=("CONTEXT: objective:rev3 :: The required accuracy, latency, seed, and provenance constraints are covered.\n"
                      "CONTEXT: invented:key :: This key was not in the assigned task delta.\n"
                      "VERIFY: I audited the separate seed runs and the recorded latency threshold.\n"
                      "EVIDENCE: event:1\nACCEPT"),
        )
        self.assertTrue(rev_res["applied"], rev_res)
        cg4 = harmony.common_ground_cursor(self.snap(), agent_id="Q07")
        self.assertIn("objective:rev3", cg4["comprehended"])
        self.assertTrue(cg4["comprehended"]["objective:rev3"]["basis"].startswith("reviewer_confirmed:"))
        self.assertEqual(cg4["comprehended"]["objective:rev3"]["evidence_version"], 2)
        self.assertNotIn("invented:key", cg4["comprehended"])
        self.assertNotIn("objective:rev3", cg4["pending_critical"])
        # Critical delta stops repeating once comprehended!
        deltas_after_review = harmony.build_context_deltas(self.snap(), agent_id="Q07")
        self.assertFalse(any(c["key"] == "objective:rev3" for c in deltas_after_review["critical"]))

        # 7. Harmony Common Ground metrics all moved!
        cg_m = eng.status()["harmony_metrics"]["common_ground"]
        self.assertGreater(cg_m["delta_chars_median"]["value"], 0)
        self.assertGreaterEqual(cg_m["stale_context_rate"]["stale_rejections"], 1)
        self.assertGreater(cg_m["stale_context_rate"]["value"], 0.0)
        self.assertIsNotNone(cg_m["comprehension_lag_s"]["value"])
        self.assertGreater(cg_m["comprehension_lag_s"]["value"], 0.0)
        self.assertIn("Q07", cg_m["comprehension_lag_s"]["by_agent"])
        self.assertGreater(cg_m["comprehension_lag_s"]["by_agent"]["Q07"]["lag_median_s"], 0.0)

    def test_citations_do_not_prove_comprehension_but_validated_semantic_commitment_does(self) -> None:
        self.add_agent("Q07")
        self.submit("control.set_objective", {"objective": "Track claims"})
        self.submit("control.resume", {})
        self._approve_strategy("S1")
        self.submit("knowledge.claim", {
            "claim_id": "C-old", "revision": 1, "text": "Old hypothesis",
            "uncertainty": {"level": "low", "basis": "initial"}, "task_id": "T1",
        })
        self.submit("knowledge.claim", {
            "claim_id": "C-dep", "revision": 1, "text": "Dependent hypothesis",
            "uncertainty": {"level": "low", "basis": "initial"}, "task_id": "T1",
        })
        self.submit("research.open", {
            "task_id": "T1", "title": "T1", "objective": "Use claims", "claim_ids": ["C-old", "C-dep"],
        })
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        d1 = self.dispatches("task")[0]
        baseline = eng.ingest_agent_reply(
            delivery_id=d1["dispatch_id"], agent_id="Q07", generation=1,
            raw_text=("Checked baseline.\nCOMPARE: The baseline hypotheses predict different outcomes at the boundary.\n"
                      "FALSIFY: A boundary measurement that contradicts the predictions warrants revision.\n"
                      "EVIDENCE: claim:C-old, claim:C-dep\nDONE"),
        )
        self.assertTrue(baseline["applied"], baseline)

        # Retract C-old and add contradiction on C-dep + new objective v2.
        self.submit("knowledge.retract", {
            "retraction_id": "ret-1",
            "target": {"type": "claim", "project": "org1", "claim_id": "C-old", "revision": 1},
            "reason": "Measurement artifact invalidated C-old",
        })
        self.submit("knowledge.evidence", {
            "evidence_id": "E-contra", "evidence_kind": "counterexample", "result": "negative",
            "claim": {"type": "claim", "project": "org1", "claim_id": "C-dep", "revision": 1},
            "statement": "Counterexample disproves C-dep", "method": "direct test", "conditions": "n=50",
            "uncertainty": {"level": "low", "basis": "measured"},
            "source_links": [{"target": {"type": "event", "project": "org1", "seq": 1}, "relation": "observed_in"}],
        })
        self.submit("knowledge.contradict", {
            "contradiction_id": "con-1",
            "claim": {"type": "claim", "project": "org1", "claim_id": "C-dep", "revision": 1},
            "evidence": {"type": "evidence", "project": "org1", "id": "E-contra", "revision": 1},
            "explanation": "Direct counterexample at n=50",
        })
        self.submit("control.set_objective", {"objective": "Track claims v2"})

        delta = harmony.build_context_deltas(self.snap(), agent_id="Q07")
        crit_keys = {c["key"] for c in delta["critical"]}
        self.assertIn("retraction:claim:C-old", crit_keys)
        self.assertIn("contradiction:con-1", crit_keys)
        self.assertIn("objective:rev2", crit_keys)

        # Open T2 and reply citing retraction:ret-1, contradiction:con-1, plus valid semantic commitment!
        self.submit("research.open", {"task_id": "T2", "title": "T2", "objective": "Resolve updates"})
        self.clock.advance(25)
        step_out = eng.step()
        d2 = next((d for d in self.dispatches("task") if d["context"].get("task_id") == "T2"), None)
        self.assertIsNotNone(d2, f"step_out={step_out}, dispatches={self.dispatches()}, blocked={eng.status()['blocked']}")
        self.clock.advance(15)
        res2 = eng.ingest_agent_reply(
            delivery_id=d2["dispatch_id"], agent_id="Q07", generation=1,
            raw_text=json.dumps({
                "status": "complete",
                "summary": "Dropped C-old per retraction:ret-1 and resolved contradiction:con-1.",
                "comparison": "The n=50 result contradicts the old prediction, whereas the updated claim admits it.",
                "falsifier": "A matched repeat consistent with the old prediction would reopen the contradiction.",
                "evidence": ["evidence:E-contra"],
                "semantic_ack": {
                    "objective_revision": 2, "task_id": "T2",
                    "scope": "Resolve retraction and contradiction under objective v2",
                    "constraints_acknowledged": True,
                },
                "commitment": {"objective_revision": 2, "task_id": "T2", "strategy_id": "S1"},
            }),
        )
        self.assertTrue(res2["applied"])
        cg = harmony.common_ground_cursor(self.snap(), agent_id="Q07")
        self.assertNotIn("retraction:claim:C-old", cg["comprehended"])
        self.assertNotIn("contradiction:con-1", cg["comprehended"])
        self.assertEqual(cg["comprehended"]["objective:rev2"]["basis"], "semantic_commitment")
        # Citation-only milestones do not suppress the retraction and contradiction deltas.
        delta_after = harmony.build_context_deltas(self.snap(), agent_id="Q07")
        remains = {c["key"] for c in delta_after["critical"]}
        self.assertIn("retraction:claim:C-old", remains)
        self.assertIn("contradiction:con-1", remains)
        self.assertNotIn("objective:rev2", remains)

    def test_legacy_weak_comprehension_does_not_suppress_a_critical_delta(self) -> None:
        self.add_agent("Q07")
        self.submit("control.set_objective", {"objective": "Current v1"})
        self.submit("control.resume", {})
        self._approve_strategy("S1")
        self.submit("research.open", {"task_id": "T1", "title": "T1", "objective": "work"})
        self.submit("control.set_objective", {"objective": "Critical current v2 requirement"})
        view = self.snap()
        cg = view.setdefault("dispatch", {}).setdefault("common_ground", {}).setdefault("Q07", {})
        cg["incorporated"] = {"dispatch_id": "old", "manifest": {"objective_revision": 1}}
        cg["comprehended"] = {
            "objective:rev2": {"basis": "cited_ref", "at": self.clock().isoformat()}}
        delta = harmony.build_context_deltas(view, agent_id="Q07")
        self.assertTrue(any(row["key"] == "objective:rev2" for row in delta["critical"]))
        self.assertNotIn("objective:rev2", harmony.common_ground_cursor(view, agent_id="Q07")["comprehended"])

    def test_other_changes_capped_at_8_with_get_hint_and_blind_isolation(self) -> None:
        self.add_agent("Q07")
        self.submit("control.set_objective", {"objective": "Parallel branches"})
        self.submit("control.resume", {})
        self._approve_strategy("S1")
        self.submit("research.open", {
            "record_type": "opportunity", "opportunity_id": "opp1",
            "title": "Opp1", "objective": "Compare approaches",
        })
        self.submit("research.open", {
            "task_id": "T-A", "title": "Branch A", "objective": "Try A",
            "opportunity_id": "opp1", "branch_id": "brA", "approach": "method A",
        })
        self.submit("research.open", {
            "task_id": "T-B", "title": "Branch B", "objective": "Try B",
            "opportunity_id": "opp1", "branch_id": "brB", "approach": "method B",
        })
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        d1 = next(d for d in self.dispatches("task") if d["context"].get("task_id") in {"T-A", "T-B"})
        own_task = d1["context"]["task_id"]
        peer_branch = "brB" if own_task == "T-A" else "brA"
        progress = eng.ingest_agent_reply(
            delivery_id=d1["dispatch_id"], agent_id="Q07", generation=1,
            raw_text="Partial progress on the assigned branch.\nPARTIAL",
        )
        self.assertTrue(progress["applied"], progress)

        # Add 12 shared claims + 2 peer-branch claims on brB.
        for i in range(1, 13):
            self.submit("knowledge.claim", {
                "claim_id": f"C{i:02d}", "revision": 1, "text": f"Shared finding {i}",
                "uncertainty": {"level": "low", "basis": "measured"},
            })
        for j in range(1, 3):
            self.submit("knowledge.claim", {
                "claim_id": f"C-peer-{j}", "revision": 1, "text": f"Secret sibling branch B finding {j}",
                "uncertainty": {"level": "low", "basis": "measured"},
                "opportunity_id": "opp1", "branch_id": peer_branch,
            })

        delta = harmony.build_context_deltas(
            self.snap(), agent_id="Q07", task_id=own_task, blind_peer_isolation=True,
        )
        self.assertEqual(len(delta["other"]), 8)
        self.assertEqual(delta["other_omitted"], 4)
        self.assertTrue(delta["rules"][-1].startswith("+4 more changes (GET "), delta["rules"][-1])
        self.assertIn("claim:C09", delta["rules"][-1])
        # Sibling branch claims NEVER leak into brA deltas!
        joined = "\n".join(delta["rules"])
        self.assertNotIn("C-peer-1", joined)
        self.assertNotIn("C-peer-2", joined)
        self.assertNotIn("claim:C-peer-1", delta["other_omitted_refs"])

    def test_common_ground_survives_1500_closed_dispatch_folding(self) -> None:
        state = dispatch_ledger.initial_state()
        base_manifest = {
            "manifest_version": 2, "agent_id": "Q07", "agent_generation": 1,
            "dispatch_kind": "task", "control_epoch": 1, "objective_revision": 1,
            "active_strategy_id": "S1", "criteria_revision": 1, "assumptions_hash": "abcd",
            "included_claims": {"C1": 1}, "included_evidence": [], "included_artifacts": {},
            "retraction_count": 0, "retraction_ids": [], "contradiction_ids": [],
            "task_id": "T1", "manifest_hash": "mh-1",
        }
        # Record Q07's incorporated baseline first.
        state = dispatch_ledger.reduce(state, {"kind": "dispatch.opened", "body": {"dispatch": {
            "dispatch_id": "d-q07-first", "dispatch_kind": "task", "agent_id": "Q07",
            "sent_at": "2026-12-08T10:00:00+00:00", "status": "open",
            "context": {"task_id": "T1"}, "parameters": {}, "context_manifest": base_manifest,
        }}})
        state = dispatch_ledger.reduce(state, {"kind": "dispatch.closed", "body": {"closure": {
            "dispatch_id": "d-q07-first", "outcome": "replied", "closed_at": "2026-12-08T10:01:00+00:00",
            "reply_chars": 50, "reply_well_formed": True,
        }}})
        # Now fold > RETAINED_CLOSED_PER_KIND (1500) newer task dispatches so d-q07-first is popped!
        total = dispatch_ledger.RETAINED_CLOSED_PER_KIND + 5
        for i in range(total):
            did = f"d-other-{i:04d}"
            ts = f"2026-12-08T11:{(i // 60) % 60:02d}:{i % 60:02d}.{i:06d}+00:00"
            state = dispatch_ledger.reduce(state, {"kind": "dispatch.opened", "body": {"dispatch": {
                "dispatch_id": did, "dispatch_kind": "task", "agent_id": "Other",
                "sent_at": ts, "status": "open", "context": {}, "parameters": {},
            }}})
            state = dispatch_ledger.reduce(state, {"kind": "dispatch.closed", "body": {"closure": {
                "dispatch_id": did, "outcome": "replied", "closed_at": ts,
                "reply_chars": 20, "reply_well_formed": True,
            }}})
        self.assertNotIn("d-q07-first", state["dispatches"])
        self.assertGreater(state["archived"].get("task|replied", 0), 0)
        # Q07's incorporated baseline SURVIVED folding intact!
        snap = {
            "control": {"objective_revision": 2, "objective": "New objective after 1500 turns"},
            "research": {"criteria_revision": 1, "active_strategy_id": "S1", "strategies": {}},
            "knowledge": {"claims": {}, "evidence": {}, "retractions": {}, "contradictions": {}},
            "dispatch": state,
        }
        delta = harmony.build_context_deltas(snap, agent_id="Q07")
        self.assertEqual(delta["baseline_source"], "incorporated")
        self.assertEqual(delta["baseline_dispatch_id"], "d-q07-first")
        self.assertTrue(any(c["key"] == "objective:rev2" for c in delta["critical"]))
        # Metrics read the same durable common_ground state cleanly.
        m = metrics.live(snap)["common_ground"]
        self.assertEqual(m["comprehension_lag_s"]["by_agent"]["Q07"]["incorporated_dispatch_id"], "d-q07-first")


if __name__ == "__main__":
    unittest.main()
