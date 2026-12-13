"""Regression tests for the round-5 critique (organization-level adaptivity).

Each test drives the real engine on SQLite: staged delivery instead of truncation, teams
sized by marginal contribution, strategy chosen by independent review and reassessed from
evidence, initiative by verified record, and evidence-estimated continuation limits.
"""
from __future__ import annotations

import json
import re
import unittest
from typing import Any

from quad_brain import adaptive, plain
from tests.brain.test_adaptive_round2 import EngineHarness
from tests.brain.test_adaptive_round3 import _card

_ACK = {"scope": "verify the assigned result against its checks", "verification_plan": "re-read cited evidence", "failure_mode": "evidence may not support the claim", "risk_acknowledged": True}

_STRATEGY = {
    "bottleneck": "b", "baseline": "b0",
    "acceptance_checks": [{"check_id": "K1", "title": "core", "weight": 60, "is_final_review": False},
                          {"check_id": "KF", "title": "final", "weight": 40, "is_final_review": True}],
    "branches": [{"task_id": "T1", "title": "t1", "objective": "first approach", "check_id": "K1"}],
}


def _options(text: str) -> list[str]:
    return re.findall(r"OPTION `([^`]+)`", text)


class Round5Tests(EngineHarness):
    # ------------------------------------------------------------------ context

    def test_findings_larger_than_a_message_reach_the_synthesizer_whole(self) -> None:
        self.add_agent("A")
        self.add_agent("B")
        self.add_agent("S", caps=["synthesis"])
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        big_a = "kv cache bytes dominate decode latency " * 200  # ~8000 chars each
        big_b = "attention reads scale with context length " * 200
        received: list[str] = []

        def synth(d: dict[str, Any]) -> str:
            received.append(d["wire_text"])
            if d["dispatch_kind"] == "context":
                part = int(re.search(r"STAGED MATERIAL (\d+)/", d["wire_text"]).group(1))
                # A digest reflects the part it digests (comprehension is checked, not assumed).
                body = re.search(r"---BEGIN PART \d+/\d+---\n(.*?)\n---END PART", d["wire_text"], re.S).group(1)
                return json.dumps({"part": part, "digest": " ".join(body.split())[:300]})
            return json.dumps({"hypothesis": "decode is bandwidth bound", "test": "t", "summary": "s"})

        eng = self.engine({
            "A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e:a"], "card": _card(big_a, "effect")}),
            "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e:b"], "card": _card(big_b, "cause")}),
            "S": synth,
        })
        for _ in range(6):
            self.clock.advance(5)
            eng.step()
        synth_rows = self.dispatches("synthesis")
        self.assertEqual(len(synth_rows), 1)
        self.assertEqual(synth_rows[0]["status"], "replied")
        self.assertTrue(synth_rows[0]["parameters"].get("staged"))
        # Reassemble the staged part payloads in order; nothing may be cut between parts.
        payloads: dict[int, str] = {}
        for text in received:
            for m in re.finditer(r"---BEGIN PART (\d+)/\d+---\n(.*?)\n---END PART \1/\d+---", text, re.S):
                payloads[int(m.group(1))] = m.group(2)
        delivered = "".join(payloads[k] for k in sorted(payloads))
        squash = lambda s: "".join(s.split())  # noqa: E731 - parts split long lines without separators
        self.assertIn(squash(big_a), squash(delivered))
        self.assertIn(squash(big_b), squash(delivered))
        budget = int(adaptive.context_budget(self.snap(), "in_process_responder")["value"])
        for row in self.dispatches():
            self.assertLessEqual(row["prompt_chars"], budget)

    # ------------------------------------------------------------------ teams

    def test_team_size_follows_marginal_contribution_and_turn_cost(self) -> None:
        for aid in ("W1", "W2", "W3"):
            self.add_agent(aid)
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o", "value": 100})
        from quad_brain import scheduling

        # Unknown quota: every seat costs what a turn currently buys, so one agent is enough.
        plans = scheduling.build_plan_inputs_from_view(self.snap(), now=self.clock())
        best = max(plans[0]["candidates"], key=lambda c: 100 * c["p_low"] - c["resource_cost"])
        self.assertEqual(len(best["members"]), 1)
        # Abundant fresh quota and idle agents: extra members are worth their seats.
        self.submit("scheduling.sample", {"pools": {"default": {"remaining_units": 10000}}})
        eng = self.engine()
        eng.step()
        teams = list(self.snap()["research"]["teams"].values())
        self.assertEqual(len(teams), 1)
        self.assertGreaterEqual(len(teams[0]["members"]), 2)
        self.assertGreaterEqual(len(self.dispatches("task")), 2)

    # ------------------------------------------------------------------ strategy

    def test_strategy_is_never_approved_without_independent_review(self) -> None:
        self.add_agent("A")
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Find X"})
        eng = self.engine({"A": lambda d: json.dumps(_STRATEGY)}, auto_approve_initial_strategy=True)
        for _ in range(3):
            self.clock.advance(5)
            eng.step()
        self.assertIsNone(self.snap()["research"]["active_strategy_id"])
        self.assertIn("strategy_review", eng.status()["blocked"])

    def test_long_strategy_titles_reach_compact_independent_review_without_staging(self) -> None:
        self.add_agent("Author", caps=["strategy"])
        self.add_agent("Critic", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Improve measured startup throughput"})

        check_title = "Compare cold-start replay against the uncached baseline: " + "criterion detail; " * 34 + "CHECK-TAIL-9F2A"
        final_title = "Independently reproduce the accepted throughput result: " + "final criterion; " * 34 + "FINAL-TAIL-72C1"
        branch_title = "Independent cache replay branch \u2014 " + "branch detail " * 24 + "BRANCH-TAIL-135B"
        proposal_text = (
            "BOTTLENECK: cold-start provider setup\n"
            "BASELINE: compare ten cold starts with ten warm starts\n"
            + "".join(f"LAYER: validated cache layer {i} preserves result identity\n" for i in range(1, 6))
            + f"CHECK 60: {check_title}\nFINAL 40: {final_title}\n"
            + f"BRANCH: {branch_title} :: compare cached and uncached replay under load [check 1]\n"
            + "".join(f"ASSUME: cache key remains stable for scope {i}\n" for i in range(1, 6))
            + "WHY: " + "Repeated cold-start measurements isolate provider setup as the dominant delay. " * 13 + "\n"
        )

        def author(_dispatch: dict[str, Any]) -> str:
            return proposal_text

        eng = self.engine({"Author": author})
        for _ in range(5):
            self.clock.advance(5)
            eng.step()
            if self.dispatches("review"):
                break

        persisted = [st for st in self.snap()["research"]["strategies"].values()
                     if st.get("strategy_round") == 1]
        self.assertEqual(len(persisted), 1)
        strategy = persisted[0]
        self.assertEqual(strategy["acceptance_checks"][0]["title"], check_title)
        self.assertEqual(strategy["acceptance_checks"][1]["title"], final_title)
        self.assertEqual(strategy["branches"][0]["title"], branch_title)

        reviews = self.dispatches("review")
        self.assertEqual(len(reviews), 1)
        review = reviews[0]
        self.assertEqual(review["agent_id"], "Critic")
        self.assertFalse(any(stage.get("status") == "open"
                             for stage in self.snap()["dispatch"]["stages"].values()))
        self.assertLessEqual(review["prompt_chars"], adaptive.ROUTE_MESSAGE_LIMIT["carrier_queue"] - 200)
        queued = eng.carrier_queue.get_job_by_effect("org1", review["effect_id"])
        self.assertIsNotNone(queued)
        review_wire = queued["message_text"]
        self.assertIn("one decision line: ACCEPT: <option id>", review_wire)
        self.assertIn("SCOPE:", review_wire)
        self.assertIn("VERIFY:", review_wire)
        self.assertIn("RISK:", review_wire)
        self.assertNotIn("Critique in plain words", review_wire)
        verdict = plain.parse(
            "review",
            f"ACCEPT {strategy['strategy_id']}\n"
            "SCOPE: compare the cold-start strategy with the baseline\n"
            "VERIFY: reproduce paired cold and warm starts\n"
            "RISK: cache drift can create a false speedup",
            {"strategy_ids": [strategy["strategy_id"]]},
        )
        self.assertEqual(verdict["decision"], "accept")
        self.assertEqual(verdict["strategy_id"], strategy["strategy_id"])
        self.assertNotIn("_issues", verdict)

        match = re.search(
            rf"## OPTION `{re.escape(strategy['strategy_id'])}` \(proposed by Author\)\n([^\r\n]+)",
            review_wire,
        )
        self.assertIsNotNone(match)
        option_json = match.group(1)
        keys = ("bottleneck", "baseline", "solution_layers", "acceptance_checks", "branches", "assumptions",
                "retire_task_ids", "activate_task_ids", "rationale")
        projection = {key: strategy.get(key) for key in keys}
        self.assertEqual(json.loads(option_json), projection)
        legacy_pretty = json.dumps(projection, ensure_ascii=False, indent=1)
        self.assertLess(len(option_json.encode("utf-8")), len(legacy_pretty.encode("utf-8")))
        legacy_prompt_chars = review["prompt_chars"] + len(legacy_pretty) - len(option_json)
        self.assertGreater(legacy_prompt_chars, adaptive.ROUTE_MESSAGE_LIMIT["carrier_queue"] - 200)

    def test_parallel_proposals_are_compared_by_an_independent_reviewer(self) -> None:
        self.add_agent("A")
        self.add_agent("B")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Find X"})

        def critic(d: dict[str, Any]) -> str:
            opts = _options(d["wire_text"])
            chosen = next(o for o in opts if "proposed by B" in d["wire_text"].split(f"OPTION `{o}`")[1][:40])
            return json.dumps({"decision": "accept", "semantic_ack": _ACK, "strategy_id": chosen, "critique": "B's checks are verifiable"})

        eng = self.engine({"A": lambda d: json.dumps(_STRATEGY), "B": lambda d: json.dumps(_STRATEGY), "C1": critic},
                          auto_approve_initial_strategy=True)
        for _ in range(3):
            self.clock.advance(5)
            eng.step()
        snap = self.snap()
        self.assertEqual(len(self.dispatches("strategy")), 2)  # uninformed prior: two perspectives
        active = snap["research"]["strategies"][snap["research"]["active_strategy_id"]]
        self.assertEqual(active["proposed_by"], "B")
        learned = {(o["agent_id"], o["accepted"]) for o in snap["learning"]["outcomes"] if o["task_family"] == "strategy"}
        self.assertEqual(learned, {("A", False), ("B", True)})
        strategy_outcomes = [o for o in snap["learning"]["outcomes"] if o["task_family"] == "strategy"]
        self.assertTrue(all(o["spend"] > 0 for o in strategy_outcomes))

    def test_exhausted_work_triggers_reassessment_that_reformulates(self) -> None:
        self.add_agent("A")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        self.submit("control.set_objective", {"objective": "Find X"})
        revision = {**_STRATEGY, "branches": [{"task_id": "T2", "title": "t2", "objective": "second approach", "check_id": "K1"}],
                    "retire_task_ids": ["T1"], "rationale": "T1's approach failed repeatedly"}
        seen: list[str] = []

        def a(d: dict[str, Any]) -> str:
            if d["dispatch_kind"] == "strategy":
                seen.append(d["wire_text"])
                return json.dumps(revision if "STRATEGY REASSESSMENT" in d["wire_text"] else _STRATEGY)
            if "second approach" in d["wire_text"]:
                return json.dumps({"status": "complete", "summary": "done", "evidence": ["run:2"]})
            return json.dumps({"status": "failed", "summary": "approach does not work", "evidence": []})

        def critic(d: dict[str, Any]) -> str:
            opts = _options(d["wire_text"])
            if opts:  # strategy review: take the newest proposal
                return json.dumps({"decision": "accept", "semantic_ack": _ACK, "strategy_id": opts[-1], "critique": "ok"})
            return json.dumps({"decision": "accept", "semantic_ack": _ACK, "critique": "ok"})

        eng = self.engine({"A": a, "C1": critic}, auto_approve_initial_strategy=True)
        for _ in range(40):
            self.clock.advance(60)
            eng.step()
        tasks = self.snap()["research"]["tasks"]
        self.assertEqual(tasks["T1"]["status"], "retired")
        self.assertIn(tasks["T2"]["status"], {"active", "awaiting_review", "completed"})
        self.assertTrue(any("exhausted:T1" in w and "approach does not work" in w for w in seen))

    def test_initiative_authority_follows_the_verified_record(self) -> None:
        self.add_agent("A")
        self.add_agent("C1", role="independent_critic", caps=["review"])
        self.submit("control.resume", {})
        n = {"i": 0}

        def a(d: dict[str, Any]) -> str:
            n["i"] += 1
            prop = {"title": f"probe Y{n['i']}", "objective": f"measure Y{n['i']} under load", "rationale": "Y explains the gap"}
            return json.dumps({"status": "complete", "summary": "done", "evidence": ["run:1"], "proposals": [prop, prop]})

        eng = self.engine({"A": a, "C1": lambda d: json.dumps({"decision": "accept", "semantic_ack": _ACK, "critique": "ok"})})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o", "require_independent_review": True})
        self.clock.advance(5)
        eng.step()
        props = {tid: t for tid, t in self.snap()["research"]["tasks"].items() if tid.startswith("T-prop-")}
        self.assertEqual([t["status"] for t in props.values()], ["proposed"])  # duplicate folded; no record: waits
        for _ in range(2):  # the review accepts A's work: A now has a verified record
            self.clock.advance(5)
            eng.step()
        self.submit("research.open", {"task_id": "T2", "title": "t2", "objective": "o2", "require_independent_review": True})
        self.clock.advance(5)
        eng.step()
        later = {tid: t for tid, t in self.snap()["research"]["tasks"].items() if tid.startswith("T-prop-") and tid not in props}
        self.assertTrue(later)
        self.assertTrue(all(t["status"] != "proposed" and t["require_independent_review"] for t in later.values()), later)

    # ------------------------------------------------------------------ limits from evidence

    def test_continuation_ceiling_is_estimated_from_comparable_work(self) -> None:
        tasks = {f"T{i}": {"status": "completed", "required_capabilities": []} for i in range(12)}
        results = {f"r{i}-{j}": {"task_id": f"T{i}", "status": "partial"} for i in range(12) for j in range(2)}
        est = adaptive.continuation_ceiling({"research": {"tasks": tasks, "results": results}}, "general")
        self.assertEqual(est["source"], "observed")
        self.assertEqual(est["value"], 4)  # 3 rounds to finish x margin 1.5 = 4.5 -> 4
        self.assertEqual(adaptive.continuation_ceiling({}, "general")["source"], "prior")


if __name__ == "__main__":
    unittest.main()
