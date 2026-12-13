"""Regression tests for the round-6/7 critiques.

Material reaches agents without extra turns where they can read files; persistent sessions
acknowledge parts instead of summarizing them; team value depends on which expertise
profiles are paired; each provider pool has its own quota pressure; delay and coordination
costs come from measurements; forecasts are recorded with their outcomes so a wrong team
formula is replaced and miscalibration becomes evidence for reassessment; synthesis runs
per related cluster in parallel; a strategy concern counts by its evidence.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from quad_brain import adaptive, scheduling
from tests.brain.test_adaptive_round2 import EngineHarness


def _card(claim: str, role: str, variable: str = "kv_bytes") -> dict[str, Any]:
    return {"claim": claim, "mechanism": "byte traffic", "effect_direction": "positive", "falsifier": "f",
            "variables": [{"name": variable, "unit": "MB", "causal_role": role, "value": 1}],
            "context": {"run_id": f"r-{variable}-{role}"}, "conditions": ["c"], "assumptions": ["a"],
            "evidence_refs": ["e"], "uncertainty": {"level": "low", "basis": "measured"}}


class Round6Tests(EngineHarness):
    def add(self, agent_id: str, *, caps: list[str] | None = None, role: str = "quadron",
            persistent: bool = False, pool: str = "default") -> None:
        self.submit("control.grant", {"id": agent_id, "role": role, "generation": 1})
        self.submit("sessions.register", {
            "agent_id": agent_id, "generation": 1, "transport": "chat", "persistent": persistent,
            "endpoint_ref": f"chat:{agent_id}", "roles": [role], "capabilities": caps or ["research"],
            "pool": pool, "challenge_id": f"ch-{agent_id}", "challenge": f"OK-{agent_id}",
        })
        self.submit("sessions.prove", {
            "agent_id": agent_id, "generation": 1, "challenge_id": f"ch-{agent_id}", "response": f"OK-{agent_id}",
            "identity": agent_id, "understood": "ready", "memory": "clean",
        })

    def _big_findings(self, synth_caps: list[str], persistent: bool, synth) -> tuple[str, str]:
        self.add("A")
        self.add("B")
        self.add("S", caps=synth_caps, persistent=persistent)
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        big_a = "kv cache bytes dominate decode latency " * 200
        big_b = "attention reads scale with context length " * 200
        eng = self.engine({
            "A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e:a"], "card": _card(big_a, "effect")}),
            "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e:b"], "card": _card(big_b, "cause")}),
            "S": synth,
        })
        for _ in range(6):
            self.clock.advance(5)
            eng.step()
        return big_a, big_b

    # ------------------------------------------------------------------ delivery

    def test_file_capable_agent_gets_material_as_one_verified_file(self) -> None:
        received: list[str] = []

        def synth(d: dict[str, Any]) -> str:
            received.append(d["wire_text"])
            return json.dumps({"hypothesis": "decode is bandwidth bound", "test": "t", "summary": "s"})

        big_a, big_b = self._big_findings(["synthesis", "files"], False, synth)
        self.assertEqual(self.dispatches("context"), [])  # no extra activations
        rows = self.dispatches("synthesis")
        self.assertEqual(len(rows), 1)
        ref = rows[0]["parameters"]["material_file"]
        data = Path(ref["path"]).read_text(encoding="utf-8")
        self.assertIn(" ".join(big_a.split()), " ".join(data.split()))
        self.assertIn(" ".join(big_b.split()), " ".join(data.split()))
        self.assertIn(ref["sha256"], received[0])

    def test_persistent_session_acknowledges_parts_without_digests(self) -> None:
        def synth(d: dict[str, Any]) -> str:
            if d["dispatch_kind"] == "context":
                self.assertNotIn("digest", d["wire_text"].split("OUTPUT CONTRACT")[-1])
                part = int(re.search(r"STAGED MATERIAL (\d+)/", d["wire_text"]).group(1))
                return json.dumps({"part": part})
            self.assertIn("parts 1-", d["wire_text"])
            return json.dumps({"hypothesis": "h", "test": "t", "summary": "s"})

        self._big_findings(["synthesis"], True, synth)
        self.assertGreaterEqual(len(self.dispatches("context")), 2)
        self.assertTrue(all(r["status"] == "replied" for r in self.dispatches("context")))
        self.assertEqual([r["status"] for r in self.dispatches("synthesis")], ["replied"])

    # ------------------------------------------------------------------ teams and pools

    def test_complementarity_is_learned_per_expertise_pair(self) -> None:
        comp = {"value": 0.5, "pairs": {adaptive.expertise_pair(["math"], ["compiler"]): [9, 10],
                                        adaptive.expertise_pair(["math"], ["math"]): [0, 10]}}
        mixed = adaptive.pair_complementarity(comp, ["math"], ["compiler"])
        same = adaptive.pair_complementarity(comp, ["math"], ["math"])
        unseen = adaptive.pair_complementarity(comp, ["bio"], ["math"])
        self.assertGreater(mixed, 0.75)
        self.assertLess(same, 0.15)
        self.assertEqual(unseen, 0.5)  # no evidence: the organization-wide value
        self.assertGreater(adaptive.team_success([0.5, 0.5], [1.0, mixed]), adaptive.team_success([0.5, 0.5], [1.0, same]))

    def test_each_provider_pool_has_its_own_quota_pressure(self) -> None:
        self.add("F", pool="claude")
        self.add("L", pool="luna")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o", "value": 100})
        self.submit("scheduling.sample", {"pools": {"claude": {"remaining_units": 10000}}})
        plans = scheduling.build_plan_inputs_from_view(self.snap(), now=self.clock())
        pair = next(c for c in plans[0]["candidates"] if len(c["members"]) == 2)
        costs = pair["basis"]["seat_costs"]
        self.assertLess(costs["F"], costs["L"])  # abundant claude quota vs unknown luna quota

    def _with_task_history(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        snap = copy.deepcopy(self.snap())
        for i, rec in enumerate(records):
            rid = f"d{i}"
            snap["dispatch"]["dispatches"][rid] = {
                "dispatch_id": rid, "dispatch_kind": "task", "route": "in_process_responder", "family": "general",
                "status": "replied", "closed_at": f"2026-01-01T00:00:{i:02d}+00:00", "sent_at": "2026-01-01T00:00:00+00:00",
                "parameters": {}, "actions": [], **rec}
        return snap

    def test_delay_and_handoff_costs_come_from_measurements(self) -> None:
        self.add("F", pool="fast")
        self.add("S", pool="slow")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T9", "title": "t", "objective": "o", "value": 100})
        # Unmeasured: no invented delay or coordination cost.
        plans = scheduling.build_plan_inputs_from_view(self.snap(), now=self.clock())
        self.assertTrue(all(c["delay_cost"] == 0 and c["handoff_cost"] == 0 for c in plans[0]["candidates"]))
        history = []
        for k in range(4):  # F answers in 10 s, S in 100 s; team seats took 3 rounds, solo seats 1
            history.append({"agent_id": "F", "duration_s": 10.0, "context": {"task_id": f"X{k}", "assignment_id": f"a-F-{k}"}})
            history.append({"agent_id": "S", "duration_s": 100.0, "context": {"task_id": f"X{k}", "assignment_id": f"a-S-{k}"}})
            for r in range(3):
                history.append({"agent_id": "F", "duration_s": 10.0,
                                "context": {"task_id": f"Y{k}", "assignment_id": f"team-Y{k}/F", "r": r}})
        view = self._with_task_history(history)
        lat = adaptive.pool_latency(view)
        self.assertEqual((lat["pools"]["fast"], lat["pools"]["slow"]), (10.0, 100.0))
        self.assertGreater(adaptive.handoff_rounds(view)["value"], 1.0)
        plans = scheduling.build_plan_inputs_from_view(view, now=self.clock())
        by_members = {tuple(c["members"]): c for c in plans[0]["candidates"]}
        self.assertEqual(by_members[("F",)]["delay_cost"], 0.0)
        if ("S",) in by_members:
            self.assertGreater(by_members[("S",)]["delay_cost"], 0.0)
        team = by_members.get(("F", "S"))
        if team is not None:
            self.assertGreater(team["delay_cost"], 0.0)
            self.assertGreater(team["handoff_cost"], 0.0)

    # ------------------------------------------------------------------ forecasts and formulas

    def test_assignments_record_the_forecast_they_were_made_on(self) -> None:
        self.add("A")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        self.engine().step()
        asg = next(iter(self.snap()["research"]["assignments"].values()))
        self.assertIn("A", asg["prediction"]["member_p"])
        self.assertEqual(adaptive.forecast_trials(self.snap())[0]["outcome"], None)

    def test_outcomes_replace_a_wrong_team_formula_and_flag_miscalibration(self) -> None:
        teams, reviews = {}, {}
        for k in range(12):
            tid = f"team-T{k}"
            teams[tid] = {"team_id": tid, "task_id": f"T{k}", "formed_at": f"2026-01-01T00:{k:02d}:00+00:00",
                          "members": [{"agent_id": "A", "capabilities": ["x"]}, {"agent_id": "B", "capabilities": ["x"]}],
                          "status": "completed",
                          # The scheduler believed B adds a lot (c=0.9, team 0.91); in fact B never
                          # contributes accepted work: teams do only what A alone does.
                          "prediction": {"p_team": 0.91, "member_p": {"A": 0.3, "B": 0.3}, "c": {"A": 1.0, "B": 0.9}, "best": "A", "model": "pairwise"}}
            reviews[f"rv{k}"] = {"task_id": f"T{k}", "author_id": "A", "recorded_at": f"2026-01-01T01:{k:02d}:00+00:00",
                                 "decision": "accept" if k % 3 == 0 else "reject"}
        tasks = {f"T{k}": {"id": f"T{k}", "status": "completed"} for k in range(12)}
        view = {"control": {}, "research": {"teams": teams, "reviews": reviews, "assignments": {}, "tasks": tasks}}
        model = adaptive.team_model(view)
        self.assertEqual(model["value"], "best_only")
        calib = adaptive.calibration(view)
        self.assertTrue(calib["team_success"]["miscalibrated"])
        trial = adaptive.forecast_trials(view)[0]
        self.assertEqual(trial["member_outcomes"]["B"], 0)  # A's success is not credited to B
        # Consistent forecasts are not flagged.
        for t in teams.values():
            t["prediction"] = {"p_team": 0.35, "member_p": {"A": 0.3, "B": 0.3}, "c": {"A": 1.0, "B": 0.1}, "best": "A", "model": "pairwise"}
        self.assertFalse(adaptive.calibration(view)["team_success"]["miscalibrated"])
        self.assertEqual(adaptive.team_model(view)["value"], "pairwise")

    # ------------------------------------------------------------------ synthesis and concerns

    def test_unrelated_clusters_are_synthesized_in_parallel(self) -> None:
        for aid in ("A", "B", "C", "D"):
            self.add(aid)
        self.add("S1", caps=["synthesis"])
        self.add("S2", caps=["synthesis"])
        self.submit("control.resume", {})
        for tid in ("T1", "T2", "T3", "T4"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})

        def worker(claim: str, role: str, var: str):
            return lambda d: json.dumps({"status": "complete", "summary": claim, "evidence": [f"e:{claim}"],
                                         "card": _card(claim, role, var)})

        synth = lambda d: json.dumps({"hypothesis": "h", "test": "t", "summary": "s"})  # noqa: E731
        eng = self.engine({"A": worker("kv a", "cause", "kv_bytes"), "B": worker("kv b", "effect", "kv_bytes"),
                           "C": worker("heat c", "cause", "die_temp"), "D": worker("heat d", "effect", "die_temp"),
                           "S1": synth, "S2": synth})
        for _ in range(5):
            self.clock.advance(5)
            eng.step()
        rows = [r for r in self.dispatches("synthesis") if not r["context"].get("repair_of")]
        first = [r for r in rows if r["sent_at"] == rows[0]["sent_at"]]  # dispatched in the same step
        self.assertGreaterEqual(len(first), 2)
        self.assertEqual(len({r["agent_id"] for r in first}), len(first))  # one synthesizer per cluster
        self.assertEqual(len({r["context"]["cluster"] for r in first}), len(first))
        card_sets = [set(r["context"]["card_ids"]) for r in first]
        self.assertFalse(set.intersection(*card_sets))  # disjoint clusters

    def test_a_concern_counts_by_its_evidence_not_its_author(self) -> None:
        self.add("A")
        self.add("B")
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        eng = self.engine({
            "A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e:a"],
                                       "strategy_concern": {"text": "the baseline is mismeasured",
                                                            "evidence": ["run r7: baseline 3x slower than reported"]}}),
            "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e:b"],
                                       "strategy_concern": "I have a feeling the plan is wrong"}),
        })
        for _ in range(3):
            self.clock.advance(5)
            eng.step()
        acts = [a for r in self.dispatches("task") for a in (r.get("actions") or []) if a.startswith("strategy_concern:")]
        self.assertIn("strategy_concern:A:counted", acts)
        self.assertIn("strategy_concern:B:noted", acts)
