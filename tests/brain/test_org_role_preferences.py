from __future__ import annotations

import pytest

from quad_brain import org_roles, scheduling
from quad_brain.drive import FolderDrive
from quad_brain.drive_memory import DriveMemoryPublisher
from quad_brain.owner import OwnerController
from quad_brain.ui.composition import compose_profile
from tests.brain.test_adaptive_round2 import EngineHarness


class OrgRolePreferenceTests(EngineHarness):
    def _owner(self):
        return OwnerController(self.rt, self.owner, "org1", available_domains=self.rt.domains, now=self.clock)

    def test_owner_decision_is_profile_wide_and_keeps_project_content_private(self):
        self.submit("control.set_objective", {"objective": "Private project-only work"})
        self._owner().execute("role-preferences", {"preferences": {"planning": "sol", "coordination": "luna"},
                                                    "scores": org_roles.PILOT_SCORES})
        restarted = compose_profile(self.rt.db_path, enable_live_actions=True, clock=self.clock)
        fresh = restarted.runtime.snapshot("org2")
        self.assertEqual(fresh["control"]["objective"], "")
        policy = org_roles.effective_policy(fresh)
        self.assertEqual(policy["preferences"], {"planning": "sol", "coordination": "luna"})
        self.assertEqual(policy["scores"], {"sol_medium": 55, "quadron": 57, "luna": 28})
        drive = FolderDrive(self.root / "drive")
        publisher = DriveMemoryPublisher(self.root / "memory.sqlite3", clock=self.clock)
        self.assertEqual(publisher.publish_org_docs(drive, role_policy=policy)["errors"], [])
        published = drive.root_path(org_roles.DRIVE_PATH).read_text(encoding="utf-8")
        self.assertIn("Sol for planning", published)
        self.assertIn("Sol medium 55/100", published)
        self.assertNotIn("Private project-only work", published)
        self._owner().execute("role-preferences", {"preferences": {"planning": None, "coordination": None}})
        effective = org_roles.effective_policy(restarted.runtime.snapshot("org2"), pilot=True)
        self.assertEqual(effective["preferences"], {"deep_research": "quadron"})

    def test_agent_cannot_publish_a_preference_and_owner_cannot_embed_project_notes(self):
        worker = self.add_agent("Worker")
        with pytest.raises(PermissionError):
            self.submit("control.set_org_role_preferences", {"preferences": {"planning": "quadron"}}, principal=worker)
        with pytest.raises(ValueError):
            self._owner().execute("role-preferences", {"preferences": {"planning": "sol"}, "project_notes": "private"})
        self.assertNotIn("org_role_policy", self.snap())

    def test_planning_preference_ranks_only_after_capability_and_availability(self):
        self.add_agent("Luna", caps=["strategy", "research"])
        self.add_agent("Sol", caps=["strategy", "research"])
        self._owner().execute("role-preferences", {"preferences": {"planning": "sol", "coordination": "luna"}})
        snap = self.snap()
        for aid, model in (("Luna", "gpt-6-luna"), ("Sol", "gpt-6.2-sol")):
            snap["sessions"]["agents"][aid].update(provider="codex", transport="local", cli_options={"model": model})
        engine = self.engine({"Luna": lambda _: "", "Sol": lambda _: ""})
        self.assertEqual(engine._rank(snap, "strategy", now=self.clock())[0]["id"], "Sol")
        self.assertEqual(engine._rank(snap, "researcher", family="recovery", now=self.clock())[0]["id"], "Luna")
        snap["sessions"]["agents"]["Sol"]["activity"] = "busy"
        self.assertEqual(engine._rank(snap, "strategy", now=self.clock())[0]["id"], "Luna")

    def test_pilot_assumptions_are_sent_in_normal_research_prompts_without_installing_a_planner(self):
        self.add_agent("Q1")
        self.submit("control.set_objective", {"objective": "Compare benchmark repeatability"})
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Research provenance", "objective": "Compare sources"})
        engine = self.engine()
        engine.ports["quadron_parallel_target"] = 2
        engine._step_schedule_and_dispatch([])
        dispatch, = self.dispatches("task")
        job = engine.carrier_queue.get_job_by_effect("org1", dispatch["effect_id"])
        text = job["message_text"]
        self.assertIn("Sol medium 55/100, Quadron 57/100, Luna 28/100", text)
        self.assertIn("Luna for coordination", text)
        self.assertNotIn("Sol for planning", text)

    def test_preferred_deep_research_candidate_does_not_replace_a_required_capability(self):
        self.add_agent("Q1", caps=["research"])
        self.add_agent("Luna", caps=["research", "execute_local"])
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "Multi-source benchmark", "objective": "Compare published results",
                                      "required_capabilities": ["research"], "expected_minutes": 15})
        self.submit("research.open", {"task_id": "T2", "title": "Reproduce executable", "objective": "Run the available binary",
                                      "required_capabilities": ["execute_local"], "expected_minutes": 15})
        snap = self.snap()
        snap["sessions"]["agents"]["Luna"].update(provider="codex", transport="local", cli_options={"model": "gpt-6-luna"})
        plans = scheduling.build_plan_inputs_from_view(snap, now=self.clock(), max_candidates_per_seat=1,
                                                       prefer_distinct_work=True, pilot_role_preferences=True)
        self.assertEqual({plan["task_id"]: plan["candidates"][0]["members"] for plan in plans}, {"T1": ["Q1"], "T2": ["Luna"]})

    def test_enrolled_agent_wire_decision_is_recorded_only_after_independent_acceptance(self):
        self.submit("control.grant", {"id": "Planner", "role": "local_luna", "generation": 1})
        self.submit("sessions.register", {
            "agent_id": "Planner", "generation": 1, "provider": "codex", "transport": "local", "persistent": True,
            "endpoint_ref": "local:codex:Planner", "roles": ["local_luna"], "capabilities": ["strategy"],
            "cli_options": {"model": "gpt-6-luna", "effort": "max"}, "challenge_id": "c-planner", "challenge": "yes",
        })
        self.submit("sessions.mark_transport_verified", {"agent_id": "Planner", "generation": 1,
                                                        "evidence": {"transport": "offline responder"}})
        self.submit("sessions.prove", {"agent_id": "Planner", "generation": 1, "challenge_id": "c-planner",
                                       "response": "yes", "identity": "Planner", "understood": "plan", "memory": "ready"})
        self.add_agent("Critic", role="independent_critic", caps=["review"])
        self.submit("control.set_objective", {"objective": "Private local comparison"})
        self.submit("control.resume", {})
        planner = {"id": "Planner", "role": "local_luna", "generation": 1, "project": "org1"}

        def propose(_):
            return ("BOTTLENECK: Missing reproducibility\nBASELINE: Published comparison\nCHECK: 70 Verify methods\n"
                    "FINAL: 30 Independently assess the conclusion\n"
                    "BRANCH: Verify repeatability :: Reproduce a result under a matched setup [check 1]\n"
                    "ROLE DECISION: planning=sol")

        def review(record):
            self.assertIn('"role_decisions":{"planning":"sol"}', record["wire_text"].replace(" ", ""))
            strategy_id, = record["context_meta"]["strategy_ids"]
            return (f"ACCEPT: {strategy_id}\nSCOPE: Compare repeatability against the reference.\n"
                    "VERIFY: Compare declared criteria with the measured baseline.\nRISK: Sources can disagree.")

        engine = self.engine({"Planner": propose, "Critic": review}, auto_approve_initial_strategy=True)
        engine.step()
        strategy_id, = self.snap()["research"]["strategies"]
        self.assertNotIn("org_role_policy", self.rt.snapshot("org2"))
        with pytest.raises(PermissionError, match="approved strategy"):
            self.submit("control.record_org_role_decision", {"strategy_id": strategy_id}, principal=planner)
        self.clock.advance(5)
        engine.step()
        self.clock.advance(5)
        engine.step()
        self.assertEqual(org_roles.effective_policy(self.rt.snapshot("org2"))["preferences"], {"planning": "sol"})
        event, = [e for e in self.rt.events("org1") if e["kind"] == org_roles.TEAM_EVENT]
        self.assertEqual((event["actor"], event["generation"]), ("Planner", 1))
        self.assertEqual(event["body"]["preferences"], {"planning": "sol"})
        self.assertNotIn("strategy_id", self.rt.snapshot("org2")["org_role_policy"])
        self._owner().execute("role-preferences", {"preferences": {"planning": None}})
        self.assertEqual(org_roles.effective_policy(self.rt.snapshot("org2"))["preferences"], {})
        self.assertEqual(self.submit("control.record_org_role_decision", {"strategy_id": strategy_id}, principal=planner), [])
