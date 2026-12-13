"""Offline tests for the owner panel queue and engine-step drain contract."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import unittest
from unittest.mock import patch

from quad_brain import research, signals
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.context_archive import fetch_context_page
from quad_brain.owner import OwnerController
from quad_brain.outbound_messages import drain_pending_owner_messages
from tests.brain.test_adaptive_round2 import EngineHarness


class MemoryRuntime:
    """Runtime-like persisted state: signals and dispatch facts survive controller recreation."""

    def __init__(self) -> None:
        self.view = {
            "project": "alpha", "signals": {}, "sessions": {"agents": {
                "Q1": {"generation": 2, "roles": ["quadron"], "transport": "chat"},
                "Q2": {"generation": 1, "roles": ["reviewer"], "transport": "chat"},
            }}, "control": {"mode": "running"},
            "dispatch": {"dispatches": {}, "owner_message_sources": {}},
            "runtime": {"effects": {}},
        }
        self.events_log: list[dict] = []

    def snapshot(self, project: str) -> dict:
        if project != "alpha":
            raise PermissionError("wrong project")
        return self.view

    def submit(self, command: dict, *, principal: dict) -> list[dict]:
        command = {**command, "principal": principal}
        facts = signals.decide(self.view, command)
        saved = []
        for fact in facts:
            event = {"seq": len(self.events_log) + 1, "project": "alpha", "command_id": command["id"],
                     "actor": principal["id"], "generation": principal["generation"], "at": command["at"], **fact}
            self.events_log.append(event)
            self.view["signals"] = signals.reduce(self.view.get("signals", {}), event)
            saved.append(event)
        return saved

    def events(self, project: str, *, after: int = 0, limit: int = 100) -> list[dict]:
        return [event for event in self.events_log if event["seq"] > after][:limit]


class FakeEngine:
    """Models the durable source index the real engine dispatch path must provide."""

    project = "alpha"
    owner_principal = {"id": "owner", "generation": 1, "role": "owner", "project": "alpha"}

    def __init__(self, runtime: MemoryRuntime) -> None:
        self.runtime = runtime
        self.calls: list[dict] = []

    def _snapshot(self) -> dict:
        return self.runtime.snapshot(self.project)

    def _submit(self, principal: dict, command_id: str, kind: str, body: dict) -> list[dict]:
        return self.runtime.submit({"v": 1, "id": command_id, "project": self.project, "actor": principal["id"],
                                    "generation": principal["generation"], "kind": kind,
                                    "at": "2026-12-08T00:00:00+00:00", "body": body}, principal=principal)

    def wake(self) -> None:
        pass

    def _dispatch_to_agent(self, snapshot: dict, **kwargs: dict) -> dict:
        source_id = kwargs["context_meta"]["source_delivery_id"]
        self.assert_owner_message_contract(kwargs)
        dispatch_state = self.runtime.view["dispatch"]
        prior_id = dispatch_state["owner_message_sources"].get(source_id)
        if prior_id:
            record = dispatch_state["dispatches"][prior_id]
            return {"delivery_id": prior_id, "effect_id": record["effect_id"],
                    "delivery_mode": "carrier_queue", "carrier_job_id": f"job-{prior_id}"}
        self.calls.append(kwargs)
        dispatch_id = f"dispatch-{len(self.calls)}"
        record = {"dispatch_id": dispatch_id, "effect_id": f"effect-{dispatch_id}", "route": "carrier_queue",
                  "context": dict(kwargs["context_meta"]), "dispatch_kind": kwargs["dispatch_kind"]}
        dispatch_state["dispatches"][dispatch_id] = record
        dispatch_state["owner_message_sources"][source_id] = dispatch_id
        return {"delivery_id": dispatch_id, "effect_id": record["effect_id"],
                "delivery_mode": "carrier_queue", "carrier_job_id": f"job-{dispatch_id}"}

    def _route_for(self, recipient: str, agent: dict) -> str:
        return "carrier_queue"

    @staticmethod
    def assert_owner_message_contract(kwargs: dict) -> None:
        assert kwargs["dispatch_kind"] == "owner_message"
        assert kwargs["context_meta"]["origin"] == "owner_panel"
        assert "concise receipt" in kwargs["instruction"]


class OwnerOutboundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = MemoryRuntime()
        self.engine = FakeEngine(self.runtime)
        self.principal = {"id": "owner", "generation": 1, "role": "owner", "project": "alpha"}
        self.ids = iter(f"cmd-{n}" for n in range(100))

    def controller(self, *, engine=None) -> OwnerController:
        return OwnerController(self.runtime, self.principal, "alpha", available_domains={"signals"},
                               engine=self.engine if engine is None else engine,
                               now=lambda: datetime(2026, 12, 8, tzinfo=timezone.utc),
                               new_id=lambda: next(self.ids))

    def drain(self, *, after_seq=0, limit=16) -> dict:
        return drain_pending_owner_messages(self.engine, after_seq=after_seq, limit=limit)

    def test_publish_only_queues_and_wakes_without_constructor_send(self) -> None:
        ctl = self.controller()
        self.assertEqual(self.engine.calls, [])
        result = ctl.execute("message", {"to": "Q1", "text": "Check this"})
        self.assertEqual(result["outbound"][0]["status"], "queued")
        self.assertEqual(self.engine.calls, [])
        self.assertTrue(result["events"][-1]["kind"].startswith("signals."))

    def test_same_source_drain_is_idempotent_across_restart(self) -> None:
        result = self.controller().execute("message", {"to": "Q1", "text": "Check this"})
        source_id = result["outbound"][0]["source_delivery_id"]
        first = self.drain()
        self.assertEqual(first["items"][0]["status"], "queued")
        self.assertEqual(len(self.engine.calls), 1)
        # Recreate the owner surface over the same durable runtime projection.
        self.controller()
        second = self.drain()
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(second["items"][0]["dispatch_id"], "dispatch-1")
        self.assertEqual(self.runtime.view["dispatch"]["owner_message_sources"][source_id], "dispatch-1")

    def test_invalid_recipient_waits_and_is_rescanned(self) -> None:
        result = self.controller().execute("message", {"to": "missing", "text": "Hello"})
        self.assertEqual(result["outbound"][0]["status"], "queued")
        first = self.drain()
        self.assertEqual(first["items"][0]["status"], "waiting")
        self.assertIn("not currently a registered agent", first["items"][0]["detail"])
        self.assertEqual(len(self.engine.calls), 0)
        self.runtime.view["sessions"]["agents"]["missing"] = {"generation": 1, "roles": ["quadron"]}
        self.drain()
        self.assertEqual(len(self.engine.calls), 1)

    def test_multiple_recipient_sources_are_unique_and_bounded(self) -> None:
        result = self.controller().execute("message", {"to": "Q1,Q2", "text": "Review"})
        source_ids = [item["source_delivery_id"] for item in result["outbound"]]
        self.assertEqual(len(set(source_ids)), 2)
        first = self.drain(limit=1)
        self.assertTrue(first["has_more"])
        second = self.drain(after_seq=first["next_cursor"], limit=1)
        self.assertEqual(len(self.engine.calls), 2)
        self.assertEqual({call["context_meta"]["source_delivery_id"] for call in self.engine.calls}, set(source_ids))
        self.assertEqual(len(second["items"]), 1)

    def test_paused_project_keeps_message_waiting(self) -> None:
        self.controller().execute("message", {"to": "Q1", "text": "Hello"})
        self.runtime.view["control"]["mode"] = "paused"
        result = self.drain()
        self.assertEqual(result["items"][0]["status"], "waiting")
        self.assertEqual(self.engine.calls, [])

    def test_new_messages_do_not_keep_the_sweep_from_revisiting_waiting_delivery(self) -> None:
        controller = self.controller()
        source = controller.execute("message", {"to": "missing", "text": "First"})["outbound"][0]["source_delivery_id"]
        controller.execute("message", {"to": "Q1", "text": "Second"})
        first = self.drain(limit=1)
        self.assertTrue(first["has_more"])
        self.runtime.view["sessions"]["agents"]["missing"] = {"generation": 1, "roles": ["quadron"]}
        for _ in range(4):
            controller.execute("message", {"to": "Q2", "text": "Continuous new arrival"})
        last = drain_pending_owner_messages(self.engine, after_seq=first["next_cursor"],
                                            through_seq=first["through_seq"], limit=1)
        self.assertFalse(last["has_more"])
        self.drain(limit=1)
        self.assertEqual(self.engine.calls[-1]["context_meta"]["source_delivery_id"], source)

    def test_uncertain_effect_is_never_resubmitted(self) -> None:
        self.controller().execute("message", {"to": "Q1", "text": "Hello"})
        self.drain()
        dispatch = self.runtime.view["dispatch"]["dispatches"]["dispatch-1"]
        self.runtime.view["runtime"]["effects"][dispatch["effect_id"]] = {"state": "uncertain"}
        self.drain()
        self.drain()
        self.assertEqual(len(self.engine.calls), 1)
        source = dispatch["context"]["source_delivery_id"]
        self.assertEqual(self.runtime.view["signals"]["outbound"][source]["status"], "uncertain")

    def test_unrelated_signal_stream_is_not_drained(self) -> None:
        command = {"v": 1, "id": "external", "project": "alpha", "actor": "owner", "generation": 1,
                   "kind": "signals.publish", "at": "2026-12-08T00:00:00+00:00",
                   "body": {"recipients": ["Q1"], "content": {"text": "external"}, "origin": "chat"}}
        self.runtime.submit(command, principal=self.principal)
        self.assertEqual(self.drain()["items"], [])
        self.assertEqual(self.engine.calls, [])


class StagedPeerOutboundTests(EngineHarness):
    def test_equivalent_say_lines_route_once_and_offer_a_linked_reply(self) -> None:
        self.add_agent("Q07")
        self.add_agent("Q19")
        self.submit("control.resume", {})
        message = "SAY: Q19 :: Please check result 5."
        engine = self.engine({"Q07": lambda _: f"{message}\n{message}"})
        engine._dispatch_to_agent(self.snap(), agent_id="Q07", role="quadron", subject="Peer evidence",
                                  instruction="Send the result to Q19", dispatch_kind="message", context_meta={})
        engine.step()
        signal, = [row for row in self.snap()["signals"]["deliveries"].values()
                   if row["recipient"] == "Q19" and row["message_id"].startswith("peer-")]
        job = engine.carrier_queue.claim_next("org1", carrier_id="fixture")
        self.assertEqual(job["recipient"], "Q19")
        self.assertIn(f"REPLY: {signal['delivery_id']} :: <answer>", job["message_text"])

    def begin_staged_peer_message(self):
        self.add_agent("Q07")
        self.submit("control.grant", {"id": "Q19", "role": "quadron", "generation": 1})
        self.submit("sessions.register", {
            "agent_id": "Q19", "generation": 1, "transport": "chat", "persistent": True,
            "endpoint_ref": "chat:Q19", "roles": ["quadron"], "capabilities": ["research"],
            "pool": "default", "challenge_id": "ch-Q19", "challenge": "OK-Q19",
        })
        self.submit("sessions.prove", {
            "agent_id": "Q19", "generation": 1, "challenge_id": "ch-Q19", "response": "OK-Q19",
            "identity": "Q19", "understood": "ready", "memory": "clean",
        })
        self.submit("control.resume", {})
        material = "Count exact assembly operations. " * 180 + "Son kanıt: Çığ 🙂"
        engine = self.engine({"Q07": lambda _: f"SAY: Q19 :: {material}"})
        engine._dispatch_to_agent(self.snap(), agent_id="Q07", role="quadron", subject="Peer evidence",
                                  instruction="Relay evidence to Q19", dispatch_kind="message", context_meta={})
        engine.step()
        state = self.snap()
        source = next(row["delivery_id"] for row in state["signals"]["deliveries"].values()
                      if row["recipient"] == "Q19" and row["message_id"].startswith("peer-"))
        return engine, source, material

    def complete_carrier_turn(self, queue, engine, reply):
        job = queue.claim_next("org1", carrier_id="fixture")
        self.assertEqual(job["action"], "send")
        self.assertEqual(job["recipient"], "Q19")
        queue.report_done(job["job_id"], outcome="SENT", carrier_id="fixture", claim_token=job["claim_token"],
                          claim_generation=job["claim_generation"])
        self.clock.advance(25)
        poll = queue.claim_next("org1", carrier_id="fixture")
        self.assertEqual((poll["job_id"], poll["action"]), (job["job_id"], "read_reply"))
        queue.report_done(poll["job_id"], outcome="REPLY_READY", carrier_id="fixture", claim_token=poll["claim_token"],
                          claim_generation=poll["claim_generation"], reply_text=f"{reply}\nQUAD-END:{job['marker']}")
        engine.step()
        return job

    def test_long_peer_delivery_keeps_one_stage_through_ticks_and_restart(self) -> None:
        engine, source, material = self.begin_staged_peer_message()
        stage, = self.snap()["dispatch"]["stages"].values()
        self.assertGreater(len(stage["parts"]), 1)
        self.assertEqual("".join(stage["parts"]), material)
        self.assertEqual(self.snap()["signals"]["outbound"][source]["status"], "dispatching")
        self.assertNotIn(source, self.snap()["dispatch"]["source_index"])
        engine.step()
        engine.step()
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        restarted = self.engine(carrier_queue=queue)
        restarted.step()
        self.assertEqual(list(self.snap()["dispatch"]["stages"]), [stage["stage_id"]])
        self.assertEqual(len(queue.list_jobs("org1")), 1)

        relayed = []
        total = len(stage["parts"])
        for index in range(1, total + 1):
            job = self.complete_carrier_turn(queue, restarted, "OK")
            body = job["message_text"].split(f"---BEGIN PART {index}/{total}---\n", 1)[1]
            relayed.append(body.split(f"\n---END PART {index}/{total}---", 1)[0])
        self.assertEqual("".join(relayed), material)
        job = self.complete_carrier_turn(queue, restarted, "Evidence received.")
        state = self.snap()
        self.assertEqual(state["dispatch"]["source_index"][source]["dispatch_id"], job["delivery_id"])
        self.assertEqual(state["dispatch"]["stages"][stage["stage_id"]]["status"], "completed")
        self.assertEqual(state["signals"]["deliveries"][source]["state"], "received")
        self.assertEqual(len(queue.list_jobs("org1")), total + 1)

    def test_old_objective_material_does_not_resume_after_restart(self) -> None:
        _engine, source, _material = self.begin_staged_peer_message()
        stage, = self.snap()["dispatch"]["stages"].values()
        self.submit("control.set_objective", {"objective": "A separate objective"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        restarted = self.engine(carrier_queue=queue)
        restarted.step()
        restarted.step()
        staged_jobs = [job for job in queue.list_jobs("org1") if job["delivery_id"].startswith("eng-context-")]
        stale_job, = staged_jobs
        with queue._connect() as db:
            row = db.execute("SELECT * FROM carrier_jobs WHERE job_id=?", (stale_job["job_id"],)).fetchone()
            self.assertFalse(queue._send_preflight_tx(db, row)[0])
        state = self.snap()
        self.assertEqual(list(state["dispatch"]["stages"]), [stage["stage_id"]])
        self.assertEqual(state["dispatch"]["stages"][stage["stage_id"]]["status"], "failed")
        self.assertEqual(state["signals"]["outbound"][source]["status"], "undelivered")

    def test_restart_after_final_enqueue_closes_stage_without_resending(self) -> None:
        engine, source, _material = self.begin_staged_peer_message()
        stage, = self.snap()["dispatch"]["stages"].values()
        queue = engine.carrier_queue
        for _ in stage["parts"][:-1]:
            self.complete_carrier_turn(queue, engine, "OK")
        real_submit = engine._submit

        def crash_before_close(principal, command_id, kind, body, **kwargs):
            if kind == "dispatch.close_stage" and body["status"] == "completed":
                raise KeyboardInterrupt
            return real_submit(principal, command_id, kind, body, **kwargs)

        with patch.object(engine, "_submit", side_effect=crash_before_close), self.assertRaises(KeyboardInterrupt):
            self.complete_carrier_turn(queue, engine, "OK")
        before = self.snap()
        final_id = before["dispatch"]["source_index"][source]["dispatch_id"]
        self.assertEqual(before["dispatch"]["stages"][stage["stage_id"]]["status"], "open")
        restarted = self.engine(carrier_queue=LiveCarrierQueue(self.rt.db_path, clock=self.clock))
        restarted.step()
        restarted.step()
        stages = self.snap()["dispatch"]["stages"]
        self.assertEqual(stages[stage["stage_id"]]["final_dispatch_id"], final_id)
        self.assertEqual(stages[stage["stage_id"]]["status"], "completed")
        self.assertEqual(len(queue.list_jobs("org1")), len(stage["parts"]) + 1)


class ResearchHandoffTests(EngineHarness):
    def test_normal_task_result_preserves_verified_peer_influence(self) -> None:
        self.add_agent("Q07", caps=["research"])
        self.add_agent("Q19", caps=["code"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "source", "title": "Proof", "objective": "Check initial evidence",
                                      "required_capabilities": ["research"]})
        source_engine = self.engine({"Q07": lambda _: "Confirmed the cold assembly counter.\nDONE"})
        source_engine.step()
        peer, = self.snap()["research"]["results"].values()
        self.submit("research.open", {"task_id": "consumer", "title": "Use proof", "objective": "Apply the result",
                                      "required_capabilities": ["code"], "dependencies": ["source"]})
        reason = "Use the measured cold count to avoid counting coefficient setup twice."
        consumer_engine = self.engine({"Q19": lambda _: json.dumps({
            "status": "complete", "summary": "Applied the peer result", "influenced_by": [peer["result_id"]],
            "revision_reason": reason,
        })})
        consumer_engine.step()
        results = self.snap()["research"]["results"]
        consumer, = (row for row in results.values() if row["task_id"] == "consumer")
        self.assertEqual(consumer["author_id"], "Q19")
        self.assertEqual(consumer["influenced_by"], [peer["result_id"]])
        self.assertEqual(consumer["revision_reason"], reason)

    def approve_branch_strategy(self, strategy_id, branches):
        self.submit("research.propose_strategy", {
            "strategy_id": strategy_id, "bottleneck": "exact coverage", "baseline": "before changes", "branches": branches,
            "acceptance_checks": [{"check_id": "check", "title": "Inspect both branches", "weight": 80},
                                  {"check_id": "final", "title": "Independent acceptance", "weight": 20,
                                   "is_final_review": True}],
        })
        self.submit("research.approve_strategy", {"strategy_id": strategy_id})

    def test_strategy_branches_open_topologically_and_keep_assignment_hints(self) -> None:
        self.add_agent("Q19")
        self.submit("control.resume", {})
        self.approve_branch_strategy("S1", [
            {"task_id": "consumer", "title": "Apply", "objective": "Use measured result", "dependencies": ["2"],
             "team_hint": {"research": 2}, "delegate_to": "Q19"},
            {"task_id": "producer", "title": "Measure", "objective": "Collect evidence"},
        ])
        engine = self.engine()
        actions = []
        engine._open_strategy_branches(self.snap(), actions)
        self.assertEqual(actions, ["strategy_task_opened:producer", "strategy_task_opened:consumer"])
        consumer = self.snap()["research"]["tasks"]["consumer"]
        self.assertEqual(consumer["dependencies"], ["producer"])
        self.assertEqual(consumer["team_hint"], {"research": 2})
        self.assertEqual(consumer["delegate_to"], "Q19")

    def test_invalid_branch_dependencies_open_no_opportunity_or_partial_tasks(self) -> None:
        self.submit("control.resume", {})
        engine = self.engine()
        bad_cases = [("Unknown", ["absent"], "unknown"), ("Cyclic", ["consumer"], "cycle")]
        for strategy_id, producer_deps, expected in bad_cases:
            with self.subTest(strategy_id=strategy_id):
                self.approve_branch_strategy(strategy_id, [
                    {"task_id": "independent", "title": "Independent", "objective": "Separate work"},
                    {"task_id": "consumer", "title": "Apply", "objective": "Use measured result", "dependencies": ["producer"]},
                    {"task_id": "producer", "title": "Measure", "objective": "Collect evidence", "dependencies": producer_deps},
                ])
                actions = []
                engine._open_strategy_branches(self.snap(), actions)
                self.assertEqual(actions, [])
                self.assertEqual(self.snap()["research"]["tasks"], {})
                self.assertEqual(self.snap()["research"]["opportunities"], {})
                self.assertIn(expected, engine._blocked[f"strategy_branches:{strategy_id}"])


class TeamReviewGateTests(EngineHarness):
    def begin_team(self, *, third_member=False):
        members = ["Q07", "Q19", "Q23"] if third_member else ["Q07", "Q19"]
        principals = {name: self.add_agent(name) for name in members}
        principals["Critic"] = self.add_agent("Critic", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "team-work", "title": "Measure", "objective": "Integrate both findings",
                                      "required_capabilities": ["research"], "require_independent_review": True})
        self.submit("research.propose_team", {"task_id": "team-work", "team_id": "team-one", "members": members})
        return principals

    def submit_team_result(self, principals, author, *, evidence=None):
        self.submit("research.result", {"assignment_id": f"team-one/{author}", "result_id": f"result-{author}",
                                        "status": "complete", "summary": f"Evidence from {author}",
                                        "evidence": evidence or []}, principal=principals[author])

    def review_member(self, principals, author, decision):
        self.submit("research.review", {"review_id": f"review-{author}", "result_id": f"result-{author}",
                                        "decision": decision, "critique": f"{decision} {author}"}, principal=principals["Critic"])

    def test_deferred_member_revision_blocks_team_and_requests_rework(self) -> None:
        people = self.begin_team()
        self.submit_team_result(people, "Q07")
        self.review_member(people, "Q07", "revise")
        self.assertEqual(self.snap()["research"]["tasks"]["team-work"]["status"], "active")
        self.submit_team_result(people, "Q19")
        self.review_member(people, "Q19", "accept")
        self.assertEqual(self.snap()["research"]["tasks"]["team-work"]["status"], "awaiting_review")
        engine = self.engine()
        actions = []
        engine._step_independent_reviews(self.snap(), actions)
        task = self.snap()["research"]["tasks"]["team-work"]
        self.assertEqual(task["status"], "open")
        self.assertEqual(task["rework"][0]["review_id"], "review-Q07")
        self.assertIn("rework_requested:team-work", actions)
        self.submit("research.assign", {"task_id": "team-work", "agent_id": "Q07", "assignment_id": "solo-rework"})
        self.submit("research.result", {"assignment_id": "solo-rework", "result_id": "revised-result",
                                        "summary": "Addressed independent review"}, principal=people["Q07"])
        self.submit("research.review", {"result_id": "revised-result", "review_id": "review-revised", "decision": "accept",
                                        "critique": "Revision accepted"}, principal=people["Critic"])
        contributions = research.completed_dependency_results(self.snap()["research"], "team-work")
        self.assertEqual([result["result_id"] for result in contributions], ["revised-result"])

    def test_live_team_reviews_can_arrive_out_of_order_and_ignore_cancelled_member(self) -> None:
        people = self.begin_team(third_member=True)
        self.submit("research.cancel_assignment", {"assignment_id": "team-one/Q23", "reason": "member unavailable"})
        self.submit_team_result(people, "Q07")
        self.submit_team_result(people, "Q19")
        self.review_member(people, "Q19", "accept")
        self.assertEqual(self.snap()["research"]["tasks"]["team-work"]["status"], "awaiting_review")
        self.review_member(people, "Q07", "accept")
        state = self.snap()["research"]
        self.assertEqual(state["tasks"]["team-work"]["status"], "completed")
        self.assertEqual(state["teams"]["team-one"]["status"], "completed")
        self.assertEqual(state["assignments"]["team-one/Q23"]["status"], "cancelled")

    def test_dependent_task_can_fetch_every_accepted_team_contribution(self) -> None:
        people = self.begin_team()
        consumer = self.add_agent("Consumer")
        store = self.composed.ports["artifact_store"]
        evidence = {author: store.put("org1", f"full evidence from {author}".encode()) for author in ("Q07", "Q19")}
        for author, artifact in evidence.items():
            self.submit_team_result(people, author, evidence=[artifact])
            self.review_member(people, author, "accept")

        self.submit("research.open", {"record_type": "opportunity", "opportunity_id": "blind", "title": "Audit",
                                      "objective": "Keep sibling evidence independent"})
        self.submit("research.open", {"task_id": "secret-peer", "title": "Blind peer", "objective": "Independent", "approach": "Peer check",
                                      "branch_id": "peer", "opportunity_id": "blind"})
        self.submit("research.assign", {"task_id": "secret-peer", "assignment_id": "secret-asgn", "agent_id": "Q07"})
        self.submit("research.result", {"assignment_id": "secret-asgn", "result_id": "secret-result", "summary": "SECRET"},
                    principal=people["Q07"])
        self.submit("research.open", {"task_id": "consumer", "title": "Use evidence", "objective": "Combine both findings", "approach": "Combine",
                                      "branch_id": "own", "opportunity_id": "blind", "dependencies": ["team-work"]})
        self.submit("research.assign", {"task_id": "consumer", "assignment_id": "consumer-asgn", "agent_id": "Consumer"})

        engine = self.engine()
        context = {"task_id": "consumer", "assignment_id": "consumer-asgn"}
        dispatch = engine._dispatch_to_agent(self.snap(), agent_id="Consumer", role="quadron", subject="Consume evidence",
            instruction="Finish the assigned task.", dispatch_kind="task", context_meta=context,
            briefing_args={**context, "agent_id": "Consumer", "role": "quadron"})
        record = self.snap()["dispatch"]["dispatches"][dispatch["delivery_id"]]
        job = engine.carrier_queue.get_job_by_effect("org1", record["effect_id"])
        archive = record["context"]["context_archive"]
        self.assertTrue(archive["blind_isolated"])
        self.assertIn("result:result-Q07#sha256:", job["message_text"])
        self.assertIn("result:result-Q19#sha256:", job["message_text"])
        self.assertNotIn("secret-result", job["message_text"])
        self.assertNotIn(evidence["Q07"]["sha256"], job["message_text"])

        def retrieve(snapshot):
            return fetch_context_page(store, archive["archive_ref"], project="org1", dispatch_id=archive["dispatch_id"],
                agent_id="Consumer", generation=consumer["generation"], catalog_sha256=archive["catalog_sha256"],
                blind_isolated=True, query="prerequisite", snapshot=snapshot)

        fetched = retrieve(self.snap())
        self.assertEqual({row["id"] for row in fetched["items"]}, {"result-Q07", "result-Q19"})
        for row in fetched["items"]:
            author = row["record"]["author_id"]
            self.assertEqual(row["record"]["evidence"], [evidence[author]])
            self.assertEqual(store.get(evidence[author], project="org1"), f"full evidence from {author}".encode())
        get_request = json.dumps({
            "status": "partial", "summary": "Fetch both prerequisite results.",
            "actions": [{"type": "fetch_context", "refs": [row["ref"] for row in fetched["items"]]}],
            "commitment": {"objective_revision": record["context_manifest"]["objective_revision"], "task_id": "consumer"},
        })
        result = engine.ingest_agent_reply(delivery_id=record["dispatch_id"], agent_id="Consumer", generation=1,
                                         raw_text=get_request)
        self.assertTrue(result["applied"], result)
        # The evidence can exceed the route limit. Acknowledge each piece before
        # checking the resumed task, and verify what was actually sent over the queue.
        def replies(kind):
            return [row for row in self.dispatches(kind) if row["status"] == "open"
                    and row["context"].get("context_fetch_parent") == record["dispatch_id"]]

        delivered = []
        while pending := replies("context"):
            part, = pending
            ctx = part["context"]
            self.assertEqual(ctx["part"], len(delivered) + 1)
            chunk = self.snap()["dispatch"]["stages"][ctx["stage_id"]]["parts"][ctx["part"] - 1]
            message = engine.carrier_queue.get_job_by_effect("org1", part["effect_id"])["message_text"]
            self.assertIn(chunk, message)
            self.assertNotIn("secret-result", message)
            delivered.append(chunk)
            ack = {"part": ctx["part"]}
            if ctx.get("digest_required"):
                ack["digest"] = " ".join(chunk.split())[:300]
            receipt = engine.ingest_agent_reply(delivery_id=part["dispatch_id"], agent_id="Consumer",
                                                generation=1, raw_text=json.dumps(ack))
            self.assertTrue(receipt["applied"], receipt)
            engine._step_stages([])
        followup, = replies("task")
        followup_job = engine.carrier_queue.get_job_by_effect("org1", followup["effect_id"])
        self.assertNotIn("secret-result", followup_job["message_text"])
        for ref in evidence.values():
            self.assertIn(ref["sha256"], "".join(delivered) + followup_job["message_text"])

        stale = self.snap()
        stale["research"]["tasks"]["team-work"]["status"] = "open"
        with self.assertRaisesRegex(PermissionError, "no longer current"):
            retrieve(stale)
        from quad_brain import harmony
        self.assertEqual(followup["context_manifest"]["dependency_results"],
                         record["context_manifest"]["dependency_results"])
        self.assertIn("dependency_result_changed:team-work",
                      harmony.check_context_freshness(stale, record["context_manifest"],
                                                      context_meta=record["context"])["reasons"])

    def test_staged_dependent_task_keeps_its_exact_context_archive(self) -> None:
        source = self.add_agent("Source")
        self.add_agent("Consumer")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "source", "title": "Measure", "objective": "Check the count"})
        self.submit("research.assign", {"task_id": "source", "agent_id": "Source", "assignment_id": "measure-asgn"})
        self.submit("research.result", {"assignment_id": "measure-asgn", "result_id": "measure result, exact",
                    "summary": "Measured exactly 17 operations.", "evidence": ["run:measured-17"]}, principal=source)
        self.submit("research.open", {"task_id": "consumer", "title": "Use measurement", "objective": "Use count",
                                      "dependencies": ["source"]})
        context = {"task_id": "consumer", "assignment_id": "consumer-asgn"}
        self.submit("research.assign", {**context, "agent_id": "Consumer"})
        engine = self.engine()
        answer = engine._dispatch_to_agent(self.snap(), agent_id="Consumer", role="quadron", subject="Consume count",
            instruction="Finish the assigned task.", material="Required long experiment fixture. " * 180,
            dispatch_kind="task", context_meta=context, briefing_args={**context, "agent_id": "Consumer", "role": "quadron"})
        snapshot = self.snap()
        stage = snapshot["dispatch"]["stages"][answer["staged"]]
        final = stage["final"]
        self.assertIn("FIND: prerequisite", final["instruction"])
        self.assertIn("result:measure%20result%2C%20exact#sha256:", "".join(stage["parts"]))
        archive = final["context_meta"]["context_archive"]
        page = fetch_context_page(self.composed.ports["artifact_store"], archive["archive_ref"], project="org1",
            dispatch_id=archive["dispatch_id"], agent_id="Consumer", generation=1, catalog_sha256=archive["catalog_sha256"],
            blind_isolated=False, query="prerequisite", snapshot=snapshot)
        item, = page["items"]
        self.assertEqual(item["record"]["evidence"], ["run:measured-17"])


if __name__ == "__main__":
    unittest.main()
