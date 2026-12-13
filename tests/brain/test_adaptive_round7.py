"""Regression tests for the round-7 critique (GPT review of the running behaviour).

Material goes only where the agent can actually open it; every send reserves its provider
pool's quota in the shared budget; checkpoints keep everything a successor needs; link
discovery is indexed and incremental yet finds the same links as an all-pairs scan; team
search looks past single additions; the organization can propose its own team formula,
which outcomes (not authority) decide.
"""
from __future__ import annotations

import json
import hashlib
import random
import re
from threading import Event
from typing import Any
from unittest import mock

from quad_brain import adaptive, cards, drive, formulas, knowledge, scheduling
from quad_brain.owner import OwnerController
from tests.brain.test_adaptive_round2 import EngineHarness
from tests.brain.test_adaptive_round5 import _STRATEGY
from tests.brain import test_adaptive_round6 as _r6


class Round7Tests(EngineHarness):
    add = _r6.Round6Tests.add
    _big_findings = _r6.Round6Tests._big_findings

    # ------------------------------------------------------------------ 1. reachable files

    def test_stateless_chat_cannot_review_material_it_only_has_as_lossy_digests(self) -> None:
        self.add("Independent", caps=["review"], role="independent_critic", persistent=False)
        self.submit("control.resume", {})
        engine = self.engine()
        material = "Exact upper bound and counterexample to keep. " * 180
        with self.assertRaisesRegex(ValueError, "requires complete material"):
            engine._dispatch_to_agent(self.snap(), agent_id="Independent", role="independent_critic", subject="Review",
                                      instruction="Give an evidence-based verdict.", material=material,
                                      dispatch_kind="review", context_meta={})
        self.assertEqual(self.snap()["dispatch"]["stages"], {})

    def test_unavailable_drive_file_falls_back_to_the_same_complete_material(self) -> None:
        self.composed.ports["drive"] = drive.FolderDrive(self.root / "drive")
        self.add("Researcher", caps=["research", "drive_read"], persistent=True)
        self.submit("control.resume", {})
        material = "Exact condition and exception: Çığ 🙂. " * 480 + "Terminal evidence: test-case-31"
        fragments: list[str] = []
        file_requests = 0
        final_requests = 0

        def respond(item):
            nonlocal file_requests, final_requests
            wire = item["wire_text"]
            marker = f"\nQUAD-END:{item['marker']}"
            if "## REQUIRED MATERIAL (file)" in wire:
                file_requests += 1
                sha = re.search(r"MATERIAL_UNAVAILABLE: ([0-9a-f]{64})", wire)[1]
                return f"MATERIAL_UNAVAILABLE: {sha}" + marker
            if item["dispatch_kind"] == "context":
                fragment = re.search(r"---BEGIN PART \d+/\d+---\n(.*?)\n---END PART", wire, re.S)[1]
                fragments.append(fragment)
                return "OK" + marker
            final_requests += 1
            return "The complete material is now available." + marker

        engine = self.engine({"Researcher": respond})
        engine._dispatch_to_agent(self.snap(), agent_id="Researcher", role="quadron", subject="Read a finding",
                                  instruction="Acknowledge the finding.", material=material,
                                  dispatch_kind="message", context_meta={})
        for _ in range(6):
            self.clock.advance(5)
            engine.step()
        stages = self.snap()["dispatch"]["stages"]
        self.assertEqual(file_requests, 1)
        self.assertEqual(final_requests, 1, (engine.status().get("last_errors"),
                                            [(r["dispatch_kind"], r["status"], r.get("error")) for r in self.dispatches()]))
        self.assertEqual(len(stages), 1)
        self.assertEqual("".join(fragments), material)

    def test_large_owner_message_keeps_one_source_delivery_through_drive_fallback(self) -> None:
        self.composed.ports["drive"] = drive.FolderDrive(self.root / "drive")
        self.add("Researcher", caps=["research", "drive_read"], persistent=True)
        self.submit("control.resume", {})
        original = "Assembly review fixture with exact provenance. " * 327 + "Son doğrulama Çığ 🙂"
        source = ""
        observed = []

        def respond(item):
            wire = item["wire_text"]
            marker = f"\nQUAD-END:{item['marker']}"
            if item["dispatch_kind"] == "context":
                observed.append(re.search(r"---BEGIN PART \d+/\d+---\n(.*?)\n---END PART", wire, re.S)[1])
                return "OK" + marker
            if "## REQUIRED MATERIAL (file)" in wire:
                sha = re.search(r"MATERIAL_UNAVAILABLE: ([0-9a-f]{64})", wire)[1]
                return f"MATERIAL_UNAVAILABLE: {sha}" + marker
            return f"RESOLVED: {source} :: Reviewed all retained assembly evidence." + marker

        engine = self.engine({"Researcher": respond})
        controller = OwnerController(self.rt, self.owner, "org1", available_domains=self.composed.available_domains, engine=engine)
        source = controller.execute("message", {"to": "Researcher", "text": original})["outbound"][0]["source_delivery_id"]
        for _ in range(4):
            self.clock.advance(5)
            engine.step()
        snapshot = self.snap()
        self.assertEqual(snapshot["signals"]["deliveries"][source]["state"], "completed")
        self.assertEqual(len(snapshot["dispatch"]["stages"]), 1)
        self.assertEqual("".join(observed), original)
        actual = [r for r in self.dispatches("owner_message") if r["context"].get("source_delivery_id") == source]
        self.assertEqual({r["status"] for r in actual}, {"material_unavailable", "replied"})
        self.assertEqual(len(actual), 2)

    def test_old_owner_material_failure_does_not_send_after_stop_and_resume(self) -> None:
        self.composed.ports["drive"] = drive.FolderDrive(self.root / "drive")
        self.add("Researcher", caps=["research", "drive_read"], persistent=True)
        self.submit("control.resume", {})
        engine = self.engine()
        controller = OwnerController(self.rt, self.owner, "org1", available_domains=self.composed.available_domains, engine=engine)
        controller.execute("message", {"to": "Researcher", "text": "Original evidence. " * 500})
        engine.step()
        row, = self.dispatches("owner_message")
        sha = row["parameters"]["material_file"]["sha256"]
        self.submit("control.stop", {})
        self.submit("control.set_objective", {"objective": "New purpose"})
        self.submit("control.resume", {})
        result = engine.ingest_agent_reply(delivery_id=row["dispatch_id"], agent_id="Researcher", generation=1,
                                          marker=row["marker"], strict_wire=True,
                                          raw_text=f"MATERIAL_UNAVAILABLE: {sha}\nQUAD-END:{row['marker']}")
        self.assertFalse(result["applied"])
        self.assertEqual(self.snap()["dispatch"]["stages"], {})

    def test_large_strategy_review_selects_independent_reviewer_that_can_read_complete_file(self) -> None:
        folder = drive.FolderDrive(self.root / "drive")
        self.composed.ports["drive"] = folder
        self.add("Author", caps=["strategy", "review", "drive_read"])
        self.add("Text-reviewer", caps=["review"], role="independent_critic")
        self.add("File-reviewer", caps=["review", "drive_read"], role="independent_critic")
        self.submit("control.set_objective", {"objective": "Compare reproducible assembly plans"})
        self.submit("control.resume", {})
        final = {"check_id": "KF", "title": "Check all declared conditions", "weight": 20, "is_final_review": True}
        checks = [{"check_id": f"K{i}", "title": (f"Exact condition {i}: " + "Verify count and tolerance. " * 15).strip(),
                   "weight": 8, "is_final_review": False} for i in range(1, 11)]
        plan = {**_STRATEGY, "acceptance_checks": [*checks, final]}
        engine = self.engine({"Author": lambda _dispatch: json.dumps(plan)})
        rank = engine._rank

        def rank_text_first(snapshot, purpose, **kwargs):
            ranked = rank(snapshot, purpose, **kwargs)
            if kwargs.get("family") == "strategy_review":
                return sorted(ranked, key=lambda row: row["id"] != "Text-reviewer")
            return ranked

        with mock.patch.object(engine, "_rank", side_effect=rank_text_first):
            for _ in range(4):
                self.clock.advance(5)
                step = engine.step()
                self.assertFalse(step.get("errors"), step)

        review, = self.dispatches("review")
        self.assertEqual(review["agent_id"], "File-reviewer")
        self.assertEqual(self.dispatches("context"), [])
        material = review["parameters"]["material_file"]
        data = folder.read("org1", material["drive_path"].split("org1/", 1)[1])
        self.assertEqual(hashlib.sha256(data).hexdigest(), material["sha256"])
        for item in [*checks, final]:
            self.assertIn(item["title"], data.decode("utf-8"))

    def test_stage_chunks_preserve_text_without_queuing_a_heading_only(self) -> None:
        engine = self.engine()
        text = "  ## Plan\n" + "Çığ 🙂\t" * 110 + "\n\n## Next case\n" + "İkinci koşul." * 50 + "\n\n"
        parts = engine._split_material(text, 400)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(300 <= len(part) <= 400 for part in parts[:-1]), parts)
        self.assertLessEqual(len(parts[-1]), 400)
        self.assertGreater(len(parts[0]), len("  ## Plan\n"))

    def test_large_final_review_reaches_chat_reviewer_as_complete_material(self) -> None:
        folder = drive.FolderDrive(self.root / "drive")
        self.composed.ports["drive"] = folder
        self.add("Independent", caps=["review", "drive_read"], role="independent_critic")
        objective = "Prove the following assembly acceptance conditions. " * 120
        title = "Validate the numerical output and independently reconcile the count. " * 24
        self.submit("control.set_objective", {"objective": objective})
        self.submit("control.resume", {})
        self.submit("research.propose_strategy", {**_STRATEGY, "strategy_id": "S1", "acceptance_checks": [
            {"check_id": "K1", "title": title, "weight": 60, "is_final_review": False},
            {"check_id": "KF", "title": "Independent acceptance", "weight": 40, "is_final_review": True},
        ]})
        self.submit("research.approve_strategy", {"strategy_id": "S1"})
        self.submit("research.verify_check", {"check_id": "K1", "evidence_refs": ["run:assembly-fixture"]})
        engine = self.engine()
        actions: list[str] = []
        engine._step_final_review(self.snap(), actions)
        review, = self.dispatches("review")
        self.assertEqual(review["agent_id"], "Independent")
        ref = review["parameters"]["material_file"]
        data = folder.read("org1", ref["drive_path"].split("org1/", 1)[1]).decode("utf-8")
        self.assertIn(objective.strip(), data)
        self.assertIn(title.strip(), data)
        self.assertIn("run:assembly-fixture", data)

    def test_notification_during_engine_step_is_not_lost_before_wait(self) -> None:
        engine = self.engine()
        second_step = Event()
        calls = 0

        def step():
            nonlocal calls
            calls += 1
            if calls == 1:
                engine.wake()
            else:
                second_step.set()
                engine._stop_event.set()
            return {"actions": []}

        with mock.patch.object(engine, "step", side_effect=step):
            try:
                engine.start()
                self.assertTrue(second_step.wait(1.5))
            finally:
                engine.stop()

    def test_drive_agent_gets_a_drive_file_never_a_local_path(self) -> None:
        self.composed.ports["drive"] = drive.FolderDrive(self.root / "drive")
        received: list[str] = []

        def synth(d: dict[str, Any]) -> str:
            received.append(d["wire_text"])
            return json.dumps({"hypothesis": "h", "test": "t", "summary": "s"})

        big_a, _ = self._big_findings(["synthesis", "drive"], False, synth)
        ref = self.dispatches("synthesis")[0]["parameters"]["material_file"]
        self.assertEqual(ref["where"], "drive")
        self.assertNotIn(str(self.root / "artifacts"), received[0])  # no path on this computer's disk
        self.assertIn(ref["drive_path"], received[0])
        data = self.composed.ports["drive"].read("org1", ref["drive_path"].split("org1/", 1)[1]).decode("utf-8")
        self.assertIn(" ".join(big_a.split()), " ".join(data.split()))
        self.assertEqual(self.dispatches("context"), [])

    def test_verified_drive_read_capability_gets_one_byte_verified_file_pointer(self) -> None:
        folder = drive.FolderDrive(self.root / "drive")
        self.composed.ports["drive"] = folder
        received: list[str] = []
        material_bytes: list[bytes] = []
        original_put = folder.put

        def capture_put(project: str, relative_path: str, data: bytes) -> dict[str, Any]:
            if relative_path.startswith("materials/"):
                material_bytes.append(bytes(data))
            return original_put(project, relative_path, data)

        def synth(d: dict[str, Any]) -> str:
            received.append(d["wire_text"])
            return json.dumps({"hypothesis": "h", "test": "t", "summary": "s"})

        with mock.patch.object(folder, "put", side_effect=capture_put):
            self._big_findings(["synthesis", "drive_read"], False, synth)

        (record,) = self.dispatches("synthesis")
        ref = record["parameters"]["material_file"]
        self.assertEqual(ref["where"], "drive")
        self.assertEqual(ref["drive_path"], f"projects/org1/materials/{ref['sha256']}.md")
        self.assertEqual(len(material_bytes), 1)
        relative = ref["drive_path"].split("org1/", 1)[1]
        stored = folder.read("org1", relative)
        self.assertEqual(stored, material_bytes[0])
        self.assertEqual(hashlib.sha256(stored).hexdigest(), ref["sha256"])
        self.assertEqual(len(stored.decode("utf-8")), ref["chars"])
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].count("## REQUIRED MATERIAL (file)"), 1)
        self.assertIn(ref["drive_path"], received[0])
        self.assertNotIn("STAGED MATERIAL", received[0])
        self.assertNotIn("cloud_verified", ref)
        self.assertEqual(self.dispatches("context"), [])
        reused = self.engine()._material_file({"capabilities": ["drive_read"]}, "carrier_queue",
                                              material_bytes[0].decode("utf-8"))
        self.assertEqual(reused, ref)  # an existing file is reused only after the exact read/hash check

    def test_corrupt_existing_drive_material_falls_back_to_full_staging(self) -> None:
        folder = drive.FolderDrive(self.root / "drive")
        self.composed.ports["drive"] = folder
        seeded: list[str] = []
        received: list[tuple[str, str]] = []
        original_put = folder.put

        def seed_corrupt_file(project: str, relative_path: str, data: bytes) -> dict[str, Any]:
            if relative_path.startswith("materials/") and not seeded:
                seeded.append(relative_path)
                original_put(project, relative_path, b"corrupt existing content")
                raise FileExistsError(f"Drive file already exists: {relative_path}")
            return original_put(project, relative_path, data)

        def synth(d: dict[str, Any]) -> str:
            wire = d["wire_text"]
            kind = d["dispatch_kind"]
            received.append((kind, wire))
            if kind == "context":
                part = int(re.search(r"STAGED MATERIAL (\d+)/", wire).group(1))
                body = re.search(r"---BEGIN PART \d+/\d+---\n(.*?)\n---END PART", wire, re.S).group(1)
                return json.dumps({"part": part, "digest": " ".join(body.split())[:300]})
            return json.dumps({"hypothesis": "h", "test": "t", "summary": "s"})

        with mock.patch.object(folder, "put", side_effect=seed_corrupt_file):
            self._big_findings(["synthesis", "drive_read"], False, synth)

        self.assertEqual(len(seeded), 1)
        self.assertTrue(self.dispatches("context"))  # corrupt content triggers the full staged path
        staged_wire = next(wire for kind, wire in received if kind == "context")
        self.assertIn("STAGED MATERIAL 1/", staged_wire)
        self.assertNotIn("REQUIRED MATERIAL (file)", staged_wire)

    def test_remote_file_capability_is_not_given_a_local_path(self) -> None:
        eng = self.engine()
        self.assertIsNone(eng._material_file({"capabilities": ["files"]}, "carrier_queue", "x" * 10))
        self.assertEqual(eng._material_file({"capabilities": ["files"]}, "local_port", "x" * 10)["where"], "local")
        self.assertEqual(eng._material_file({"capabilities": ["local_exec"]}, "carrier_queue", "x" * 10)["where"], "local")

    # ------------------------------------------------------------------ 2. quota reservations

    def test_sends_reserve_pool_quota_and_wait_when_it_is_committed(self) -> None:
        for aid in ("A", "B"):
            self.add(aid)
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        self.submit("scheduling.sample", {"pools": {"default": {"remaining_units": 1}}})
        eng = self.engine({"A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e"]}),
                           "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e"]})})
        eng.step()
        self.assertEqual(len(self.dispatches("task")), 1)  # one unit left: one turn
        self.assertIn("quota:default", eng.status()["blocked"])
        reservations = self.snap()["scheduling"]["reservations"]
        self.assertEqual([r["state"] for r in reservations.values()], ["completed"])
        self.assertTrue(self.dispatches("task")[0]["parameters"]["quota"]["metered"])
        # A fresh sample with room releases the held work.
        self.clock.advance(5)
        self.submit("scheduling.sample", {"pools": {"default": {"remaining_units": 5}}})
        eng.step()
        self.assertIn("T2", {r["context"]["task_id"] for r in self.dispatches("task")})
        self.assertTrue(all(r["parameters"]["quota"]["metered"] for r in self.dispatches("task")))

    def test_unknown_quota_is_sent_unmetered_and_says_so(self) -> None:
        self.add("A")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        self.engine().step()
        quota = self.dispatches("task")[0]["parameters"]["quota"]
        self.assertEqual((quota["metered"], quota["reason"]), (False, "no quota telemetry for this pool"))

    # ------------------------------------------------------------------ 4. lossless checkpoints

    def test_checkpoint_keeps_everything_a_successor_needs(self) -> None:
        long_summary = "measured decode stalls at long context; " * 200
        failed = [f"method {i}: tried and failed because of reason {i}" for i in range(30)]
        body = {"checkpoint_id": "CP-big", "title": "t", "summary": long_summary, "next_action": "n " * 800,
                "assumptions": [f"assumption {i}" for i in range(20)], "failed_methods": failed,
                "working_notes": "w" * 9000, "open_requests": [f"r{i}" for i in range(15)]}
        events = knowledge.decide({"knowledge": knowledge.empty_state()},
                                  {"project": "org1", "kind": "knowledge.checkpoint", "actor": "owner-1", "body": body})
        cp = events[0]["body"]["checkpoint"]
        self.assertEqual(cp["summary"], long_summary.strip())
        self.assertEqual(cp["failed_methods"], failed)
        self.assertEqual(len(cp["assumptions"]), 20)
        self.assertEqual(len(cp["working_notes"]), 9000)

    # ------------------------------------------------------------------ 5. indexed discovery

    @staticmethod
    def _random_cards(n: int, seed: int) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        names = ["kv_bytes", "latency", "sample_rate", "queue_depth", "temp", "hit_rate", "noise", "sigma", "load"]
        units = ["MB", "s", "ms", "Hz", "kHz", "req/s", "ratio", "", "K"]
        roles = ["cause", "effect", "metric", "parameter", "condition", "rate", "capacity", "confounder"]
        claims = ["cache hit rate rises", "runtime speedup observed", "aggregate composition shift", "noise amplified",
                  "singular value small", "thermal decay", "queue backlog grows", "throughput limited"]
        out = []
        for i in range(n):
            out.append({"card_id": f"c{i}", "project": "p", "author": f"a{i % 5}", "claim": rng.choice(claims),
                        "mechanism": rng.choice(claims), "effect_direction": rng.choice(["positive", "negative"]),
                        "falsifier": "f", "conditions": [rng.choice(["group", "steady", "repeated inputs"])],
                        "assumptions": ["a"], "evidence_refs": ["e"], "uncertainty": {"level": "low", "basis": "b"},
                        "context": {"run_id": f"r{rng.randrange(3)}", **({"component": "u1"} if rng.random() < 0.2 else {})},
                        "variables": [{"name": rng.choice(names), "unit": rng.choice(units), "causal_role": rng.choice(roles),
                                       "value": round(rng.uniform(0.001, 2.0), 3)} for _ in range(rng.randint(1, 3))]})
        return out

    def test_indexed_discovery_finds_exactly_the_all_pairs_links(self) -> None:
        for seed in range(5):
            pool = self._random_cards(60, seed)
            full = cards.discover_links(pool, top_k=10_000, exhaustive=True)
            indexed = cards.discover_links(pool, top_k=10_000)
            self.assertEqual([l["pair"] for l in indexed], [l["pair"] for l in full])
            self.assertEqual(indexed, full)

    def test_incremental_discovery_scores_only_pairs_with_new_cards(self) -> None:
        pool = [{**c, "variables": [{**v, "name": f"var{i}"} for v in c["variables"]], "claim": "plain", "mechanism": "plain",
                 "conditions": ["steady"], "context": {"run_id": f"r{i}"}}
                for i, c in enumerate(self._random_cards(400, 1))]
        for c in pool:  # distinct variables, no shared dimension: nothing in common
            c["variables"] = [{**c["variables"][0], "unit": ""}]
        calls = {"n": 0}
        real = cards._score_structural

        def counting(a: dict[str, Any], b: dict[str, Any]) -> Any:
            calls["n"] += 1
            return real(a, b)

        with mock.patch.object(cards, "_score_structural", counting):
            cards.discover_links(pool, top_k=10, focus_card_ids=["c0"])
        self.assertLess(calls["n"], 400)  # an all-pairs scan would score 79,800 pairs

    # ------------------------------------------------------------------ 6. team search

    def test_team_search_finds_a_pair_worth_more_than_either_member_alone(self) -> None:
        for aid in ("W1", "W2", "W3"):
            self.add(aid)
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o", "value": 100})
        self.submit("scheduling.sample", {"pools": {"default": {"remaining_units": 10000}}})
        # A formula under which extra members contribute only as a pair (n >= 3).
        expr = "p*min(1, max(0, n-2)) + p*max(0, 1-rank)*(1-min(1, max(0, n-2)))"
        fn = formulas.compile_formula(expr)
        with mock.patch.object(adaptive, "team_model", return_value={"value": "formula:F1", "basis": "test"}), \
                mock.patch.object(adaptive, "proposed_formulas", return_value={"formula:F1": fn}):
            plans = scheduling.build_plan_inputs_from_view(self.snap(), now=self.clock())
        sizes = {len(c["members"]) for c in plans[0]["candidates"]}
        self.assertIn(3, sizes)
        self.assertNotIn(2, sizes)  # no single addition pays; the pair does

    # ------------------------------------------------------------------ 7. organization-proposed formulas

    def test_agents_propose_formulas_that_outcomes_judge(self) -> None:
        self.add("A")
        self.add("B")
        self.submit("control.resume", {})
        for tid in ("T1", "T2"):
            self.submit("research.open", {"task_id": tid, "title": tid, "objective": "o"})
        eng = self.engine({
            "A": lambda d: json.dumps({"status": "complete", "summary": "a", "evidence": ["e:1"],
                                       "team_formula": {"expression": "p * c ** 2", "rationale": "overlap grows quadratically"}}),
            "B": lambda d: json.dumps({"status": "complete", "summary": "b", "evidence": ["e:1"],
                                       "team_formula": {"expression": "__import__('os').system('x')"}}),
        })
        for _ in range(2):
            self.clock.advance(5)
            eng.step()
        recorded = self.snap()["research"]["formulas"]
        self.assertEqual([r["expression"] for r in recorded.values()], ["p * c ** 2"])
        acts = [a for r in self.dispatches("task") for a in r.get("actions") or []]
        self.assertTrue(any(a.startswith("team_formula_rejected:") for a in acts))
        self.assertIn(f"formula:{next(iter(recorded))}", adaptive.team_model(self.snap())["loglik"])

    def test_formulas_are_data_not_code(self) -> None:
        for bad in ("__import__('os')", "p.real", "[p]", "p if c else 0", "9**9**9**9 and p", "lambda: 1"):
            with self.assertRaises(ValueError):
                formulas.compile_formula(bad)
        fn = formulas.compile_formula("10.0 ** 400 * p")
        self.assertIsNone(formulas.evaluate_probability(fn, {"p": 1.0, "c": 1, "p_best": 1, "n": 2, "rank": 0}))
        self.assertEqual(formulas.evaluate_probability(formulas.compile_formula("p*c"), {"p": 0.5, "c": 0.5, "p_best": 0.5, "n": 2, "rank": 1}), 0.25)
