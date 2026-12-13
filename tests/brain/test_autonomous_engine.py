"""End-to-end integration tests for the organization loop in QuadOrganizationEngine."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quad_brain import briefing, cards, research
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.ui.composition import compose_profile

_ACK = {"scope": "verify the assigned result against its checks", "verification_plan": "re-read cited evidence", "failure_mode": "evidence may not support the claim", "risk_acknowledged": True}



def _strategy_choice(text: str) -> str | None:
    """Test reviewers accept the first option of an independent strategy review."""
    import re as _re
    if "INDEPENDENT STRATEGY REVIEW" not in text:
        return None
    found = _re.findall(r"OPTION `([^`]+)`", text)
    return found[0] if found else None

class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now = self.now + timedelta(seconds=seconds)


def _cmd(cid: str, project: str, principal: dict[str, Any], kind: str, body: dict[str, Any], dt: datetime) -> dict[str, Any]:
    return {
        "v": 1, "id": cid, "project": project, "actor": principal["id"],
        "generation": principal["generation"], "kind": kind,
        "at": dt.isoformat(timespec="microseconds"), "body": body,
    }


class AutonomousEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="quad-eng-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.clock = _Clock(datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc))
        self.owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": "org1"}

    def _setup_profile(self, *, with_drive: bool = True):
        return compose_profile(
            self.root / "profile.sqlite3",
            enable_live_actions=True,
            drive_root=(self.root / "drive") if with_drive else None,
            artifact_root=self.root / "artifacts",
            clock=self.clock,
        )

    def _add_agent(self, rt: Any, agent_id: str, *, role: str = "quadron", caps: list[str] | None = None, transport: str = "chat", ws_proof: bool = False) -> dict[str, Any]:
        rt.submit(_cmd(f"g-{agent_id}", "org1", self.owner, "control.grant", {"id": agent_id, "role": role, "generation": 1}, self.clock()), principal=self.owner)
        rt.submit(_cmd(f"r-{agent_id}", "org1", self.owner, "sessions.register", {
            "agent_id": agent_id, "generation": 1, "transport": transport, "persistent": transport == "local",
            "endpoint_ref": f"{transport}:{agent_id}", "roles": [role], "capabilities": caps or ["research"],
            "pool": "default", "challenge_id": f"ch-{agent_id}", "challenge": f"OK-{agent_id}",
        }, self.clock()), principal=self.owner)
        prove_body: dict[str, Any] = {
            "agent_id": agent_id, "generation": 1, "challenge_id": f"ch-{agent_id}",
            "response": f"OK-{agent_id}", "identity": agent_id, "understood": "ready", "memory": "clean",
        }
        if ws_proof:
            prove_body["workspace_proof"] = {"read_sha256": "a" * 64, "write_sha256": "b" * 64}
        rt.submit(_cmd(f"p-{agent_id}", "org1", self.owner, "sessions.prove", prove_body, self.clock()), principal=self.owner)
        return {"id": agent_id, "generation": 1, "role": role, "project": "org1"}

    def test_codex_only_team_keeps_one_strategy_reviewer_independent(self):
        composed = self._setup_profile(with_drive=False)
        rt = composed.runtime
        for agent_id in ("Luna-1", "Luna-2"):
            self._add_agent(rt, agent_id, role="local_luna", transport="local", caps=["research", "review"])
        rt.submit(_cmd("obj", "org1", self.owner, "control.set_objective", {"objective": "Compare rival hypotheses"}, self.clock()), principal=self.owner)
        rt.submit(_cmd("start", "org1", self.owner, "control.resume", {}, self.clock()), principal=self.owner)

        def respond(dispatch):
            if dispatch["dispatch_kind"] == "review":
                return json.dumps({"decision": "accept", "strategy_id": _strategy_choice(dispatch["wire_text"]),
                                   "critique": "The rival hypotheses have a discriminating test."})
            return json.dumps({
                "bottleneck": "Rival hypotheses lack a discriminating test",
                "baseline": "No evidence yet",
                "acceptance_checks": [{"check_id": "C1", "title": "Compare predictions", "weight": 70},
                                      {"check_id": "C2", "title": "Independent review", "weight": 30, "is_final_review": True}],
                "branches": [{"task_id": "T1", "branch_id": "B1", "approach": "Theory",
                              "objective": "Derive a discriminating prediction", "required_capabilities": ["research"]}],
            })

        engine = QuadOrganizationEngine(rt, "org1", owner_principal=self.owner, clock=self.clock,
            agent_responders={"Luna-1": respond, "Luna-2": respond})
        for _ in range(3):
            engine.step()
        dispatches = list(rt.snapshot("org1")["dispatch"]["dispatches"].values())
        proposers = {row["agent_id"] for row in dispatches if row["dispatch_kind"] == "strategy"}
        reviewers = {row["agent_id"] for row in dispatches if row["dispatch_kind"] == "review"}
        self.assertEqual(len(proposers), 1)
        self.assertEqual(len(reviewers), 1)
        self.assertTrue(proposers.isdisjoint(reviewers))

    def test_queued_experiments_never_share_the_only_executor_or_exceed_backend_slots(self) -> None:
        composed = self._setup_profile(with_drive=False)
        entries = [{"path": f"jobs/job-{index}/r1/job_manifest.json"} for index in range(7)]

        class QueueFolder:
            def scan(self, project):
                return entries

        class RestrictedBackend:
            trusted_restricted = True

        engine = QuadOrganizationEngine(
            composed.runtime, "org1", owner_principal=self.owner, clock=self.clock,
            ports={"drive": QueueFolder(), "artifact_store": object(), "experiment_backend": RestrictedBackend()},
            max_parallel_experiments=3, poll_interval_seconds=0,
        )
        started = threading.Event()
        release = threading.Event()
        jobs = []

        def execute(agent_id, job_id, revision):
            jobs.append((agent_id, job_id, revision))
            started.set()
            release.wait(timeout=5)

        engine._execute_drive_job = execute
        snapshot = {"sessions": {"agents": {"E1": {
            "id": "E1", "generation": 1, "state": "ready", "verified": True, "readiness": "verified",
            "endpoint_ref": "local:E1", "capabilities": ["local_exec"], "reachability": "reachable",
        }}}}
        try:
            engine._run_pending_drive_experiments(snapshot, [])
            self.assertTrue(started.wait(timeout=2))
            engine._run_pending_drive_experiments(snapshot, [])
            self.assertEqual(jobs, [("E1", "job-0", 1)])
            self.assertEqual(len(engine._job_threads), 1)
        finally:
            release.set()
            for worker in engine._job_threads.values():
                worker.join(timeout=2)

    # --- Points #1, #2, #4, #5, #6: Full autonomous closed loop from objective to 100% closure ---
    def test_full_autonomous_loop_strategy_schedule_synthesis_review_expertise_closure(self) -> None:
        composed = self._setup_profile(with_drive=False)
        rt = composed.runtime
        self._add_agent(rt, "Q07", role="quadron", caps=["research"])
        self._add_agent(rt, "Q19", role="quadron", caps=["research"])
        self._add_agent(rt, "Critic-1", role="independent_critic", caps=["review"])
        # Final project acceptance is high-risk: it needs two distinct independent accepts.
        self._add_agent(rt, "Critic-2", role="independent_critic", caps=["review"])

        rt.submit(_cmd("obj", "org1", self.owner, "control.set_objective", {"objective": "Accelerate sparse KV attention latency"}, self.clock()), principal=self.owner)
        rt.submit(_cmd("start", "org1", self.owner, "control.resume", {}, self.clock()), principal=self.owner)

        seen_prompts: dict[str, list[str]] = {"Q07": [], "Q19": [], "Critic-1": []}

        def responder_q07(disp: dict[str, Any]) -> str:
            seen_prompts["Q07"].append(disp["wire_text"])
            kind = disp["dispatch_kind"]
            if kind == "strategy":
                return json.dumps({
                    "strategy_id": "S-auto",
                    "bottleneck": "KV memory traffic during decode",
                    "baseline": "40 ms/token",
                    "solution_layers": [{"layer": "algorithm", "status": "probe", "reason": "Direct memory cut"}],
                    "acceptance_checks": [
                        {"check_id": "C1", "title": "Branch A memory analysis", "weight": 40, "is_final_review": False},
                        {"check_id": "C2", "title": "Branch B latency coupling", "weight": 40, "is_final_review": False},
                        {"check_id": "C3", "title": "Final independent review", "weight": 20, "is_final_review": True},
                    ],
                    "branches": [
                        {"task_id": "T-mem", "branch_id": "B-mem", "approach": "kv compression", "title": "KV compression", "objective": "Quantify KV footprint", "required_capabilities": ["research"]},
                        {"task_id": "T-lat", "branch_id": "B-lat", "approach": "bandwidth latency", "title": "Bandwidth latency", "objective": "Measure decode latency vs KV footprint", "required_capabilities": ["research"]},
                    ],
                })
            if kind == "synthesis":
                return json.dumps({
                    "summary": "Combined KV footprint reduction directly cuts decode latency.",
                    "hypothesis": "Compressing KV pages below L2 capacity causes a superlinear decode latency drop.",
                    "rival_explanation": "Compute-bound matmul hides the memory savings.",
                    "discriminating_prediction": "Sweeping KV size across L2 boundary shows a sharp knee in ms/token.",
                    "cheapest_test": "Measure decode ms/token at 50% and 100% KV footprint on same GPU.",
                    "required_capabilities": ["research"],
                })
            return json.dumps({
                "status": "complete",
                "summary": "2-bit KV quantization shrinks KV footprint by 4x.",
                "claim": "2-bit quantization reduces kv_footprint_mb by 4x.",
                "evidence": ["bench:kv-4x"],
                "card": {
                    "claim": "Quantizing KV cache reduces kv_footprint_mb by 4x.",
                    "mechanism": "Int2 block quantization reduces memory bytes per token.",
                    "variables": [
                        {"name": "quant_bits", "unit": "bits", "causal_role": "cause", "value": 2},
                        {"name": "kv_footprint_mb", "unit": "MB", "causal_role": "effect", "value": 128},
                    ],
                    "effect_direction": "negative",
                    "context": {"run_id": "gpu-run-1", "device_id": "rtx-4090"},
                    "conditions": ["seq_len=8192"],
                    "assumptions": ["Memory bandwidth dominates decode"],
                    "falsifier": "Footprint stays >= 400 MB.",
                    "evidence_refs": ["bench:kv-4x"],
                    "uncertainty": {"level": "low", "basis": "Direct tensor byte count"},
                },
            })

        def responder_q19(disp: dict[str, Any]) -> str:
            seen_prompts["Q19"].append(disp["wire_text"])
            return json.dumps({
                "status": "complete",
                "summary": "Decode latency scales linearly with kv_footprint_mb.",
                "claim": "Larger kv_footprint_mb linearly increases decode_latency_ms.",
                "evidence": ["bench:lat-linear"],
                "card": {
                    "claim": "decode_latency_ms increases linearly with kv_footprint_mb.",
                    "mechanism": "HBM reads per decode step are proportional to kv_footprint_mb.",
                    "variables": [
                        {"name": "kv_footprint_mb", "unit": "MB", "causal_role": "cause", "value": 512},
                        {"name": "decode_latency_ms", "unit": "ms", "causal_role": "effect", "value": 40},
                    ],
                    "effect_direction": "positive",
                    "context": {"run_id": "gpu-run-1", "device_id": "rtx-4090"},
                    "conditions": ["seq_len=8192"],
                    "assumptions": ["No compute bottleneck"],
                    "falsifier": "Latency invariant to KV bytes.",
                    "evidence_refs": ["bench:lat-linear"],
                    "uncertainty": {"level": "low", "basis": "Measured HBM stalls"},
                },
            })

        def responder_critic(disp: dict[str, Any]) -> str:
            seen_prompts["Critic-1"].append(disp["wire_text"])
            # The reviewer judges which unmet acceptance check a result establishes.
            text = disp["wire_text"]
            if _strategy_choice(text):
                return json.dumps({"decision": "accept", "semantic_ack": _ACK, "strategy_id": _strategy_choice(text), "critique": "verifiable checks"})
            check = "C1" if "task: T-mem" in text else ("C2" if "task: T-lat" in text else None)
            return json.dumps({
                **({"verified_check_id": check} if check else {}),
                "decision": "accept", "semantic_ack": _ACK,
                "critique": "Independently verified bounds and measurements.",
                "lesson_title": "Verify KV byte count against HBM bandwidth first",
                "lesson_guidance": "Always pair memory footprint measurements with HBM stall counters before tuning kernels.",
                "keywords": ["kv", "memory", "latency"],
            })

        engine = QuadOrganizationEngine(
            rt, "org1", owner_principal=self.owner, ports=composed.ports,
            agent_responders={"Q07": responder_q07, "Q19": responder_q19, "Critic-1": responder_critic,
                              "Critic-2": responder_critic},
            clock=self.clock, auto_approve_initial_strategy=True,
        )

        # Run autonomous ticks until project reaches 100% and closes itself!
        all_actions: list[str] = []
        for _ in range(8):
            self.clock.advance(5)
            out = engine.step()
            self.assertNotIn("error", out)
            all_actions.extend(out["actions"])

        snap = rt.snapshot("org1")
        # 1. Strategy proposed, approved, branches opened, tasks completed, synthesis triggered, project closed!
        # Strategy ids are engine-owned (agents cannot overwrite each other's proposals).
        active = snap["research"]["active_strategy_id"]
        self.assertTrue(active.startswith("strat-o1-r1-"))
        self.assertEqual(snap["research"]["strategies"][active]["bottleneck"], "KV memory traffic during decode")
        self.assertEqual(research.compute_progress(snap["research"])["percent"], 100)
        self.assertIsNotNone(snap["research"]["project_closure"])
        self.assertTrue(any(a.startswith("synthesis_dispatched:") for a in all_actions))
        # 2. Learning & Expertise Dossier were automatically populated by independent reviews!
        self.assertIn("Q07", snap["expertise"]["dossiers"])
        self.assertGreaterEqual(snap["expertise"]["dossiers"]["Q07"]["proven_count"], 1)
        self.assertGreaterEqual(len(snap["learning"]["outcomes"]), 2)
        # 3. Subsequent briefing for Q07 AUTOMATICALLY injects its Personal Expertise Dossier!
        next_brief = briefing.compile_briefing(snap, project="org1", agent_id="Q07", role="quadron")
        self.assertIn("Verified Personal Expertise Dossier", next_brief["text"])
        self.assertIn("Verify KV byte count against HBM bandwidth first", next_brief["text"])
        # 4. Domain-general transitive causal chain discovered on this UNSEEN GPU/KV domain!
        unseen_links = cards.discover_links(list(engine._cards_index.values()), mode="structural")
        # The synthesis's discriminating-test task also runs within these ticks and adds a card,
        # so assert the cross-branch chain is found rather than an exact link count.
        self.assertTrue(unseen_links)
        self.assertTrue(all(link["family"] == "general_structural" for link in unseen_links))
        self.assertTrue(any(link["causal_alignment"]["relation"] == "transitive_causal_chain" for link in unseen_links))

    # --- Point #3: Expired assignment automatically reclaimed, preventing branch deadlock ---
    def test_expired_assignment_is_reclaimed_and_reassigned_without_deadlock(self) -> None:
        composed = self._setup_profile(with_drive=False)
        rt = composed.runtime
        self._add_agent(rt, "Q07", caps=["research"])
        self._add_agent(rt, "Q19", caps=["research"])
        rt.submit(_cmd("start", "org1", self.owner, "control.resume", {}, self.clock()), principal=self.owner)
        rt.submit(_cmd("open-t1", "org1", self.owner, "research.open", {"task_id": "T1", "title": "Task 1", "objective": "Obj"}, self.clock()), principal=self.owner)
        # Assign Q07 with a 60s lease; Q07 never responds.
        rt.submit(_cmd("asgn-q07", "org1", self.owner, "research.assign", {
            "task_id": "T1", "assignment_id": "A-stuck", "agent_id": "Q07",
            "lease_until": (self.clock() + timedelta(seconds=60)).isoformat(timespec="microseconds"),
        }, self.clock()), principal=self.owner)

        # Advance clock past lease expiry + mark Q07 disconnected; engine must expire A-stuck and assign Q19!
        self.clock.advance(90)
        rt.submit(_cmd("obs-q07-disc", "org1", self.owner, "sessions.observe", {"agent_id": "Q07", "observation": "disconnected"}, self.clock()), principal=self.owner)

        q19_called = []
        engine = QuadOrganizationEngine(
            rt, "org1", owner_principal=self.owner, ports=composed.ports,
            agent_responders={"Q19": lambda d: (q19_called.append(d), json.dumps({"status": "complete", "summary": "Recovered by Q19"}))[1]},
            clock=self.clock,
        )
        out = engine.step()
        self.assertIn("assignment_expired:A-stuck", out["actions"])
        self.assertTrue(any(a.startswith("task_dispatched:T1->Q19") for a in out["actions"]))
        snap = rt.snapshot("org1")["research"]
        self.assertEqual(snap["assignments"]["A-stuck"]["status"], "expired")
        # Exactly one task dispatch; Q19's unevidenced "complete" may additionally draw a
        # Supervisor audit question (a hard unsupported-completion signal).
        self.assertEqual(len([d for d in q19_called if d["dispatch_kind"] == "task"]), 1)

    # --- Points #7 & #8: Automatic Supervisor audit + real live effect of Canary apply & rollback ---
    def test_automatic_supervisor_audit_and_live_canary_apply_rollback(self) -> None:
        composed = self._setup_profile(with_drive=False)
        rt = composed.runtime
        q07 = self._add_agent(rt, "Q07", caps=["research"])
        critic = self._add_agent(rt, "Critic-1", role="independent_critic", caps=["review"])
        rt.submit(_cmd("start", "org1", self.owner, "control.resume", {}, self.clock()), principal=self.owner)

        # 1. Seed a flag -> proposal -> independent approval -> canary_apply (PROMPT_AMENDMENT).
        rt.submit(_cmd("r1", "org1", q07, "knowledge.claim", {"claim_id": "C1", "revision": 1, "text": "read 1", "uncertainty": {"level": "low", "basis": "b"}}, self.clock()), principal=q07)
        rt.submit(_cmd("r2", "org1", q07, "knowledge.claim", {"claim_id": "C2", "revision": 1, "text": "read 2", "uncertainty": {"level": "low", "basis": "b"}}, self.clock()), principal=q07)
        rt.submit(_cmd("r3", "org1", q07, "knowledge.claim", {"claim_id": "C3", "revision": 1, "text": "read 3", "uncertainty": {"level": "low", "basis": "b"}}, self.clock()), principal=q07)
        refs = [
            {"domain": "knowledge", "id": "C1", "project": "org1"},
            {"domain": "knowledge", "id": "C2", "project": "org1"},
            {"domain": "knowledge", "id": "C3", "project": "org1"},
        ]
        # Manually open incident, propose PROMPT_AMENDMENT, approve, and apply canary.
        inc_ev = rt.submit(_cmd("flg1", "org1", self.owner, "supervision.flag", {
            "signal": "repeated_reads_without_artifacts", "subject_id": "Q07", "evidence_refs": refs,
        }, self.clock()), principal=self.owner)
        inc_id = inc_ev[0]["body"]["incident"]["id"]
        prop_ev = rt.submit(_cmd("prp1", "org1", self.owner, "supervision.propose", {
            "incident_id": inc_id, "surface": "PROMPT_AMENDMENT", "target_key": "quadron_proof_gate",
            "patch": {"text": "MANDATORY: Attach a concrete SHA-256 artifact hash before claiming completion."},
            "rationale": "Stop unbacked claims", "scope": {"project": "org1", "boundary": "project"},
        }, self.clock()), principal=self.owner)
        chg_id = prop_ev[0]["body"]["change"]["id"]
        rt.submit(_cmd("rev1", "org1", critic, "supervision.review", {
            "change_id": chg_id, "decision": "approve", "evidence_refs": [refs[0]],
        }, self.clock()), principal=critic)
        rt.submit(_cmd("capp", "org1", self.owner, "supervision.canary_apply", {
            "change_id": chg_id, "previous_version": {"text": ""},
        }, self.clock()), principal=self.owner)

        # Canary MUST immediately alter live briefing text (#8)!
        b_applied = briefing.compile_briefing(rt.snapshot("org1"), project="org1", agent_id="Q07", role="quadron")
        self.assertIn("MANDATORY: Attach a concrete SHA-256 artifact hash", b_applied["text"])

        # Rollback MUST immediately revert live briefing text while preserving knowledge claims!
        rt.submit(_cmd("crbk", "org1", self.owner, "supervision.canary_rollback", {
            "change_id": chg_id, "reason": "Test rollback",
        }, self.clock()), principal=self.owner)
        b_reverted = briefing.compile_briefing(rt.snapshot("org1"), project="org1", agent_id="Q07", role="quadron")
        self.assertNotIn("MANDATORY: Attach a concrete SHA-256 artifact hash", b_reverted["text"])
        self.assertEqual(len(rt.snapshot("org1")["knowledge"]["claims"]), 3)

        # 2. Unsupported completion (status='complete' with empty evidence) triggers automatic Supervisor audit (#7)!
        rt.submit(_cmd("t-aud", "org1", self.owner, "research.open", {"task_id": "T-aud", "title": "Audit test", "objective": "Need proof"}, self.clock()), principal=self.owner)
        rt.submit(_cmd("a-aud", "org1", self.owner, "research.assign", {"task_id": "T-aud", "assignment_id": "A-aud", "agent_id": "Q07"}, self.clock()), principal=self.owner)
        rt.submit(_cmd("res-unbacked", "org1", q07, "research.result", {
            "assignment_id": "A-aud", "result_id": "R-unbacked", "status": "complete", "summary": "Trust me it works", "evidence": [],
        }, self.clock()), principal=q07)

        audit_questions: list[str] = []
        engine = QuadOrganizationEngine(
            rt, "org1", owner_principal=self.owner, ports=composed.ports,
            agent_responders={
                "Q07": lambda d: (audit_questions.append(d["wire_text"]), json.dumps({"response_type": "honest_blocker", "summary": "Missing proof script"}))[1],
                "Critic-1": lambda d: json.dumps({"decision": "challenge", "critique": "No evidence attached."}),
            },
            clock=self.clock,
        )
        out = engine.step()
        self.assertTrue(any(a.startswith("supervisor_audit_opened:") for a in out["actions"]))
        self.assertEqual(len(audit_questions), 1)
        self.assertEqual(len(rt.snapshot("org1")["supervision"]["audits"]), 1)

    # --- Point #9: Closed-loop Drive experiment execution waking originating Quadron ---
    def test_queue_requires_authorized_dispatch(self) -> None:
        q = LiveCarrierQueue(self.root / "cq.sqlite3")
        job = q.enqueue_send(
            project="org1", effect_id="fx-1", delivery_id="m1:Q07",
            recipient="Q07", generation=1, endpoint_ref="thread:q07",
            marker="QUAD-END-1", message_text="Hello Q07",
        )
        # A queue row is not send authority: without an open dispatch and an authorized effect
        # in the runtime (here: no runtime at all), the physical send fails closed.
        self.assertIsNone(q.claim_next("org1", carrier_id="Carrier-1"))
        rejected = {j["job_id"]: j for j in q.list_jobs("org1")}[job["job_id"]]
        self.assertEqual(rejected["state"], "rejected_not_sent")
        self.assertTrue(str(rejected["outcome"]).startswith("PRE_SEND_GATE:"))

if __name__ == "__main__":
    unittest.main()
