"""Plain reply language: models write prose plus a few verb lines; QUAD builds the structure.

Pins the two honesty rules (formatting forgiven, meaning never guessed; nothing fabricated),
the general repair turn, the lean wire, and a whole organization run in plain language.
"""
from __future__ import annotations

import hashlib
import re
import unittest
from typing import Any
from unittest.mock import patch

from quad_brain import plain, research, signals
from quad_brain.engine import QuadOrganizationEngine
from quad_brain.ui.composition import compose_profile
from tests.brain.test_adaptive_round2 import EngineHarness


class PlainParserTests(unittest.TestCase):
    def test_source_page_offset_variants_preserve_the_literal_ref(self) -> None:
        ref = "source:quad_brain/__main__.py"
        for form in (f"{ref} from 1250", f"`{ref}` offset=1250", f"`{ref}?offset=1250`"):
            with self.subTest(form=form):
                parsed = plain.parse("task", f"GET: {form}\nPARTIAL")
                self.assertNotIn("_issues", parsed)
                self.assertEqual(parsed["actions"], [{"type": "fetch_context", "refs": [ref], "offset": 1250}])
        rejected = plain.parse("task", f"GET: {ref}?offset=-1\nPARTIAL")
        self.assertIn("offset must be a nonnegative integer", rejected["_issues"][0])

    def test_formatting_variants_are_the_same_signal(self) -> None:
        for last in ("DONE", "**Done.**", "done", "Status: done", "- DONE", "Done: all checks ran"):
            with self.subTest(last=last):
                out = plain.parse("task", f"Measured 40 ms per token.\n{last}")
                self.assertEqual(out["status"], "complete")
                self.assertNotIn("_issues", out)

    def test_ordinary_sentences_stay_prose(self) -> None:
        out = plain.parse("task", "Note: the cache was cold.\nResult: accuracy 0.91 on dev.\nAPI calls were stable.\nDONE")
        self.assertIn("Note: the cache was cold.", out["summary"])
        self.assertIn("Result: accuracy 0.91 on dev.", out["summary"])
        self.assertIn("API calls were stable.", out["summary"])

    def test_missing_or_contradictory_status_is_an_issue_never_a_guess(self) -> None:
        missing = plain.parse("task", "Here is what I found about the kernel.")
        self.assertNotIn("status", missing)
        self.assertIn("status line", missing["_issues"][0])
        both = plain.parse("task", "It ran.\nDONE\nFAILED")
        self.assertNotIn("status", both)
        self.assertIn("contradictory status", both["_issues"][0])

    def test_context_request_alone_is_not_a_result(self) -> None:
        out = plain.parse("task", "I need the full log first.\nGET: research:res-1 from 300")
        self.assertEqual(out["status"], "partial")
        self.assertEqual(out["actions"], [{"type": "fetch_context", "refs": ["research:res-1"], "offset": 300}])
        self.assertIn("context request only", out["_inferred"][0])

    def test_explicit_partial_is_valid_for_context_only_get_and_preserves_path_literals(self) -> None:
        ref = "source:quad_brain/__main__.py"
        for rendered in (ref, f"`{ref}`", f"```{ref}```"):
            with self.subTest(rendered=rendered):
                out = plain.parse("task", f"GET: {rendered}\nPARTIAL")
                self.assertNotIn("_issues", out)
                self.assertEqual(out["status"], "partial")
                self.assertEqual(out["actions"], [{"type": "fetch_context", "refs": [ref]}])
                self.assertEqual(out["summary"], "")
        find = plain.parse("task", f"FIND: {ref}\nPARTIAL")
        self.assertEqual(find["actions"], [{"type": "fetch_context", "query": ref}])

    def test_evidence_is_only_what_the_model_cited(self) -> None:
        out = plain.parse("task", "Baseline from bench:kv-4x and artifact:abc; see https://x.org/p.\nEvidence: we saw it\nDONE")
        self.assertNotIn("evidence", out)  # "we saw it" names no reference
        self.assertEqual(out["_cited_refs"], ["bench:kv-4x", "artifact:abc", "https://x.org/p"])
        self.assertNotIn("semantic_ack", out)  # no commitment invented

    def test_experiment_lines(self) -> None:
        out = plain.parse("task", "Plan below.\nRUN: python bench.py --n 3\nFILE: bench.py\n```python\nprint(1)\n```\nOUT: out.json\n"
                                  "SCOPE: measure decode latency\nVERIFY: compare to baseline\nRISK: noisy GPU clocks\nPARTIAL")
        exp = next(a for a in out["actions"] if a["type"] == "experiment")
        self.assertEqual(exp, {"type": "experiment", "command": ["python", "bench.py", "--n", "3"],
                               "inputs": {"bench.py": "print(1)"}, "expected_outputs": ["out.json"]})
        self.assertNotIn("print(1)", out["summary"])  # the file is input, not answer
        self.assertTrue(out["semantic_ack"]["risk_acknowledged"])
        self.assertIn("RUN needs OUT", plain.parse("task", "RUN: make\nDONE")["_issues"][0])

    def test_review_option_and_ambiguity(self) -> None:
        ctx = {"strategy_ids": ["s-a", "s-b"]}
        self.assertEqual(plain.parse("review", "Solid.\nACCEPT 2", ctx)["strategy_id"], "s-b")
        self.assertEqual(plain.parse("review", "Solid.\nAccept: s-a", ctx)["strategy_id"], "s-a")
        unnamed = plain.parse("review", "Solid.\nACCEPT", ctx)
        self.assertNotIn("strategy_id", unnamed)
        self.assertIn("say which option", unnamed["_issues"][0])
        only = plain.parse("review", "Solid.\nACCEPT", {"strategy_ids": ["s-a"]})
        self.assertEqual(only["strategy_id"], "s-a")  # the only option is not a choice made for the model
        self.assertIn("contradictory decision", plain.parse("review", "ACCEPT\nREVISE")["_issues"][0])

    def test_strategy_structure_is_filled_and_marked_inferred(self) -> None:
        out = plain.parse("strategy", "Decode is memory bound.\nBOTTLENECK: KV traffic\nCHECK: footprint halves\n"
                                      "CHECK 30: latency drops\nBRANCH: quantize :: 2-bit KV [check 1] [needs research]\n"
                                      "BRANCH: evict :: drop cold pages")
        checks = out["acceptance_checks"]
        self.assertEqual(sum(c["weight"] for c in checks), 100)
        self.assertEqual([c["weight"] for c in checks if c["title"] == "latency drops"], [30])  # stated weight kept
        self.assertTrue(checks[-1]["is_final_review"])
        self.assertEqual(out["branches"][0]["check_id"], "c1")
        self.assertNotIn("check_id", out["branches"][1])  # two candidate checks: left unbound, not guessed
        self.assertIn("baseline not stated", out["_inferred"])
        self.assertIn("final independent review check added by policy", out["_inferred"])
        no_bottleneck = plain.parse("strategy", "CHECK: x works")
        self.assertIn("name the bottleneck", no_bottleneck["_issues"][0])

    def test_strategy_accepts_relay_escaped_branch_tag_delimiters(self) -> None:
        proposal = (
            "BOTTLENECK: Benchmark input is unverified.\n"
            "CHECK: Reproduce the baseline.\n"
            "FINAL: Review the result independently.\n"
            r"BRANCH: Inspect input :: Verify C:\models\checkpoint \[prerequisite C:\models\checkpoint is readable\] \[needs code\] \[minutes 12\]"
            "\n"
            r"BRANCH: Compare runtimes :: Save logs under C:\bench\logs \[check 1\] \[needs research, code\] \[after 1, T-existing\]"
        )
        result = plain.parse("strategy", proposal)
        self.assertNotIn("_issues", result)
        self.assertEqual(result["branches"], [
            {"title": "Inspect input", "objective": r"Verify C:\models\checkpoint",
             "prerequisite": r"C:\models\checkpoint is readable", "required_capabilities": ["code"],
             "check_id": "c1", "expected_minutes": 12},
            {"title": "Compare runtimes", "objective": r"Save logs under C:\bench\logs",
             "check_id": "c1", "required_capabilities": ["research", "code"], "dependencies": ["1", "T-existing"]},
        ])
        invalid = plain.parse("strategy", proposal.replace(r"\[check 1\]", r"\[check 9\]"))
        self.assertIn("names an unknown check '9'", invalid["_issues"][0])

    def test_strategy_branch_minutes_require_one_positive_whole_number(self) -> None:
        proposal = "BOTTLENECK: missing input\nCHECK: verify input\nBRANCH: Inspect :: read source"
        for value in ("", "0", "-3", "10–20", "12.5", "ten", "10081"):
            with self.subTest(value=value):
                result = plain.parse("strategy", f"{proposal} [minutes {value}]")
                self.assertIn("expected_minutes must be a whole number from 1 to 10080", result["_issues"][0])
        result = plain.parse("strategy", f"{proposal} [minutes 15]")
        self.assertEqual(result["branches"][0]["expected_minutes"], 15)

    def test_reassessment_keeps_known_check_ids_by_title(self) -> None:
        out = plain.parse("strategy", "BOTTLENECK: b\nCHECK: footprint halves\nCHECK: new check",
                          {"_known_checks": {"footprint halves": "C7"}})
        self.assertEqual([c["check_id"] for c in out["acceptance_checks"]], ["C7", "c1", "final"])
        keep = plain.parse("strategy", "KEEP: evidence still supports it")
        self.assertTrue(keep["keep_current"])
        self.assertNotIn("_issues", keep)

    def test_other_kinds(self) -> None:
        audit = plain.parse("audit", "Here.\nEVIDENCE: artifact:x1, result:r2", {"_project": "ORG1"})
        self.assertEqual(audit["response_type"], "evidence_ref")
        self.assertEqual(audit["evidence_refs"], [
            {"project": "ORG1", "domain": "artifacts", "id": "x1"},
            {"project": "ORG1", "domain": "research", "id": "r2"},
        ])
        blocker = plain.parse("audit", "No run record is available.\nBLOCKER: The run was never archived, so I cannot verify its result.",
                             {"_project": "ORG1"})
        self.assertEqual(blocker["response_type"], "honest_blocker")
        self.assertNotIn("evidence_refs", blocker)
        self.assertIn("never archived", blocker["summary"])
        self.assertNotIn("_issues", blocker)
        unscoped = plain.parse("audit", "Found it.\nEVIDENCE: result:r2")
        self.assertNotIn("evidence_refs", unscoped)
        self.assertIn("trusted project scope", unscoped["_issues"][0])
        missing = plain.parse("audit", "I could not locate the supporting record.")
        self.assertIn("BLOCKER:", missing["_issues"][0])
        self.assertIn("do not request another retry", missing["_issues"][0])
        self.assertEqual(plain.parse("help", "No idea.\nFAILED")["outcome"], "failed")
        inc = plain.parse("incident_recovery", "Agent q2 is stuck.\nFIX: retire the duplicate\nVERIFY: queue drains\n"
                                               "RETIRE: T-1 :: duplicate\nOPEN: rerun :: rerun with fresh seed [needs gpu]")
        self.assertEqual([a["op"] for a in inc["actions"]], ["retire_task", "open_task"])
        self.assertEqual(inc["actions"][1]["required_capabilities"], ["gpu"])
        self.assertIn("end with one decision", plain.parse("incident_recovery_review", "Hm.")["_issues"][0])
        syn = plain.parse("synthesis", "HYPOTHESIS: x causes y\nPREDICT: z rises 2x")
        self.assertEqual((syn["hypothesis"], syn["discriminating_prediction"]), ("x causes y", "z rises 2x"))

    def test_json_replies_stay_structured(self) -> None:
        self.assertTrue(plain.is_structured("task", {"status": "complete"}))
        self.assertFalse(plain.is_structured("task", {"accuracy": 0.9}))

    def test_contracts_are_short(self) -> None:
        for kind, text in plain.CONTRACTS.items():
            with self.subTest(kind=kind):
                self.assertLessEqual(len(plain.contract(kind)), 420)
                self.assertNotIn("JSON", plain.contract(kind))


def _plain_worker(text: str):
    return lambda d: text


class PlainEngineTests(EngineHarness):
    def test_long_strategy_is_applied_after_restart_without_phantom_quota_report(self) -> None:
        self.add_agent("Q07")
        self.submit("control.set_objective", {"objective": "Measure assembly work"})
        self.submit("control.resume", {})
        self.engine().step()
        record, = self.dispatches("strategy")
        effect_id = record["parameters"]["quota"]["effect_id"]
        self.assertNotIn(effect_id, self.snap()["scheduling"]["reservations"])
        raw = ("Ölçümleri kavramsal olarak ve bağımsız bir referansla karşılaştır. " * 120 + "\n"
               "BOTTLENECK: repeated computation\nCHECK: exact output\n"
               "BRANCH: validate :: compare to the reference [check 1]\n"
               f"QUAD-END:{record['marker']}")
        engine = self.engine()
        with patch.object(engine, "_quota_report", wraps=engine._quota_report) as report:
            result = engine.ingest_agent_reply(delivery_id=record["dispatch_id"], agent_id="Q07", generation=1,
                                               raw_text=raw, strict_wire=True)
        self.assertTrue(result["applied"], result)
        report.assert_not_called()
        updated, = self.dispatches("strategy")
        original = raw.encode("utf-8")
        digest = hashlib.sha256(original).hexdigest()
        self.assertEqual(updated["reply_artifact_sha256"], digest)
        ref = {"id": f"sha256:{digest}", "sha256": digest, "size": len(original), "project": engine.project}
        self.assertEqual(self.composed.ports["artifact_store"].get_compact(
            ref, project=engine.project, max_bytes=len(original)), original)
        delivery = self.snap()["signals"]["deliveries"][record["dispatch_id"]]
        self.assertEqual(delivery["state"], "completed")
        self.assertLessEqual(len(delivery["summary"]), signals.MAX_SUMMARY_CHARS)
        self.assertIn("full text: artifact sha256:", delivery["summary"])
        self.assertEqual(len(self.snap()["research"]["strategies"]), 1)

    def test_local_reply_archive_is_addressable_after_restart_with_its_exact_project(self) -> None:
        self.add_agent("Q07")
        self.submit("control.set_objective", {"objective": "Measure assembly work"})
        self.submit("control.resume", {})
        engine = self.engine()
        engine.step()
        record, = self.dispatches("strategy")
        raw = ("Ölçümleri özgün kanıt ile karşılaştır. 🙂\r\n" * 120
               + "\nBOTTLENECK: repeated computation\nCHECK: exact output\n"
                 "BRANCH: validate :: compare to the reference [check 1]\n"
               + f"QUAD-END:{record['marker']}\n")
        expected = raw.encode("utf-8")
        digest = hashlib.sha256(expected).hexdigest()
        store = self.composed.ports["artifact_store"]
        with patch.object(store, "put_compact", side_effect=OSError("catalog unavailable")), \
             patch.object(store, "put", side_effect=OSError("object storage unavailable")):
            result = engine.ingest_agent_reply(delivery_id=record["dispatch_id"], agent_id="Q07", generation=1,
                                               raw_text=raw, strict_wire=True)
        self.assertTrue(result["applied"], result)

        reopened = compose_profile(self.rt.db_path, enable_live_actions=True, artifact_root=self.root / "artifacts",
                                   clock=self.clock)
        restarted = QuadOrganizationEngine(reopened.runtime, "org1", owner_principal=self.owner,
                                             ports=reopened.ports, clock=self.clock)
        snapshot = reopened.runtime.snapshot("org1")
        persisted = snapshot["dispatch"]["dispatches"][record["dispatch_id"]]
        uri = f"archive://replies/org1/{digest}"
        self.assertEqual(persisted["reply_artifact_sha256"], digest)
        self.assertEqual(persisted["reply_artifact_uri"], uri)
        self.assertEqual(restarted.read_reply_archive(uri, max_bytes=len(expected)), expected)
        with self.assertRaisesRegex(ValueError, "exceeds max_bytes"):
            restarted.read_reply_archive(uri, max_bytes=len(expected) - 1)

        same_profile_other_project = QuadOrganizationEngine(
            reopened.runtime, "ORG1", owner_principal={**self.owner, "project": "ORG1"},
            ports=reopened.ports, clock=self.clock,
        )
        with self.assertRaises(PermissionError):
            same_profile_other_project.read_reply_archive(uri, max_bytes=len(expected))
        with self.assertRaises(FileNotFoundError):
            same_profile_other_project.read_reply_archive(f"archive://replies/ORG1/{digest}", max_bytes=len(expected))

        fallback = next(path for path in (restarted.io_dir / "replies").glob("*.txt")
                        if path.read_bytes() == expected)
        fallback.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "failed SHA-256 verification"):
            restarted.read_reply_archive(uri, max_bytes=len(expected))

    def test_overflow_pointer_uses_local_archive_when_both_artifact_writers_fail(self) -> None:
        engine = self.engine()
        text = "Retain the complete evidence.\n" * 200
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        store = self.composed.ports["artifact_store"]
        with patch.object(store, "put_compact", side_effect=OSError("catalog unavailable")), \
             patch.object(store, "put", side_effect=OSError("object storage unavailable")):
            preview = engine._fit(text, 250, "original report")
        uri = f"archive://replies/org1/{digest}"
        self.assertIn(f"full text: {uri}", preview)
        self.assertLessEqual(len(preview), 250)
        self.assertEqual(engine.read_reply_archive(uri, max_bytes=len(text.encode("utf-8"))), text.encode("utf-8"))

    def test_raw_artifact_still_resolves_when_the_compact_catalog_cannot_write(self) -> None:
        engine = self.engine()
        raw = "Exact evidence.\r\n Ölçüm.\n"
        expected = raw.encode("utf-8")
        store = self.composed.ports["artifact_store"]
        with patch.object(store, "put_compact", side_effect=OSError("catalog unavailable")):
            digest = engine._preserve_reply(raw, required=True)
        self.assertEqual(digest, hashlib.sha256(expected).hexdigest())
        self.assertEqual(engine._reply_archive_uri(digest), f"sha256:{digest}")
        self.assertEqual(engine.read_reply_archive(f"sha256:{digest}", max_bytes=len(expected)), expected)
        with self.assertRaises(PermissionError):
            store.read_project_bytes(digest, project="other", max_bytes=len(expected))
        with self.assertRaises(PermissionError):
            store.read_project_bytes(digest, project="ORG1", max_bytes=len(expected))
        store.put_compact("ORG1", expected, expected_sha256=digest)
        self.assertEqual(store.read_project_bytes(digest, project="ORG1", max_bytes=len(expected)), expected)

    def test_carrier_repair_reuses_only_the_same_chat_history(self) -> None:
        principal = self.add_agent("Q07")
        eng = self.engine()
        record = {"dispatch_id": "strategy-1", "dispatch_kind": "strategy", "context": {},
                  "route": "carrier_queue", "generation": 1, "endpoint_ref": "chat:Q07", "marker": "original-1"}
        previous = "Independent evidence must stay linked. " * 100
        with patch.object(eng, "_dispatch_to_agent") as dispatch:
            eng._after_rejection(record, principal, "unknown check", previous)
            instruction = dispatch.call_args.kwargs["instruction"]
            self.assertIn("QUAD-END:original-1", instruction)
            self.assertNotIn("Independent evidence", instruction)
            self.assertIn("[check N] takes one number", instruction)
            eng._after_rejection({**record, "endpoint_ref": "chat:older"}, principal, "unknown check", previous)
            fallback = dispatch.call_args.kwargs["instruction"]
            self.assertIn("Independent evidence", fallback)
            self.assertNotIn("QUAD-END:original-1", fallback)

    def test_plain_task_reply_records_result_with_resolving_evidence_only(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "measure decode latency"})
        prompts: list[str] = []

        def worker(d: dict[str, Any]) -> str:
            prompts.append(d["wire_text"])
            return ("Decode latency is 40 ms/token (bench:lat-1). The earlier note in artifact:does-not-exist "
                    "was wrong.\nDONE")
        eng = self.engine({"Q07": worker})
        self.clock.advance(5)
        eng.step()
        results = self.snap()["research"]["results"]
        self.assertEqual(len(results), 1)
        res = next(iter(results.values()))
        self.assertEqual(res["status"], "complete")
        self.assertEqual(res["evidence"], ["bench:lat-1"])  # the unresolvable internal ref is never evidence
        self.assertIn("40 ms/token", res["summary"])
        # The model saw a plain contract and no protocol header or schema.
        self.assertNotIn("QUAD-ENVELOPE", prompts[0])
        self.assertNotIn("Return JSON", prompts[0])
        self.assertRegex(prompts[0], r"End your reply with this line: QUAD-END:\S+$")

    def test_ambiguous_reply_gets_one_short_repair_quoting_it(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        prompts: list[str] = []
        answers = iter(["Latency is 40 ms/token.", "Latency is 40 ms/token.\nDONE"])

        def worker(d: dict[str, Any]) -> str:
            prompts.append(d["wire_text"])
            return next(answers)
        eng = self.engine({"Q07": worker})
        for _ in range(2):
            self.clock.advance(5)
            eng.step()
        tasks = self.dispatches("task")
        self.assertEqual(len(tasks), 2)
        original = next(r for r in tasks if not r["context"].get("repair_of"))
        fixed = next(r for r in tasks if r["context"].get("repair_of"))
        self.assertEqual((original["status"], fixed["status"]), ("rejected", "replied"))
        self.assertEqual(fixed["context"]["repair_of"], original["dispatch_id"])
        repair = prompts[1]
        self.assertIn("FIX YOUR REPLY", repair)
        self.assertIn("end with one status line", repair)
        self.assertIn("Latency is 40 ms/token.", repair)  # its own words, quoted
        self.assertLess(len(repair), len(prompts[0]))  # no re-briefing
        self.assertEqual(next(iter(self.snap()["research"]["results"].values()))["status"], "complete")

    def test_inferred_fields_are_recorded_on_the_dispatch(self) -> None:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": _plain_worker("Need the source first.\nFIND: decode latency baseline")})
        self.clock.advance(5)
        eng.step()
        first = self.dispatches("task")[0]
        self.assertIn("inferred: status=partial", str(first.get("note") or first.get("summary_note") or first))
        self.assertEqual(self.snap()["research"]["results"], {})  # a context request records no result


_CHECK_RE = re.compile(r"`(c\d+)`")


class PlainOrganizationRunTests(EngineHarness):
    def test_whole_organization_runs_in_plain_language(self) -> None:
        """Strategy, independent strategy review, branch work, result reviews, final acceptance and
        closure, with every agent writing only plain words and verb lines."""
        for aid in ("Q07", "Q19"):
            self.add_agent(aid)
        for aid in ("Critic-1", "Critic-2"):
            self.add_agent(aid, role="independent_critic", caps=["review"])
        self.submit("control.set_objective", {"objective": "Cut decode latency"})
        self.submit("control.resume", {})
        prompts: list[str] = []

        def worker(d: dict[str, Any]) -> str:
            prompts.append(d["wire_text"])
            if d["dispatch_kind"] == "strategy":
                return ("Decode is memory bound, so shrink and measure the KV cache.\n"
                        "BOTTLENECK: KV cache traffic during decode\nBASELINE: 40 ms/token\n"
                        "CHECK 40: KV footprint measured and halved\nCHECK 40: latency effect measured\n"
                        "FINAL 20: independent final review\n"
                        "BRANCH: quantize :: measure 2-bit KV footprint [check 1]\n"
                        "BRANCH: latency :: measure latency vs footprint [check 2]")
            return "Measured it: footprint halves at 2-bit (bench:kv-2x).\nDONE"

        def critic(d: dict[str, Any]) -> str:
            prompts.append(d["wire_text"])
            text = d["wire_text"]
            ack = "SCOPE: verify the work meets the objective\nVERIFY: re-read the cited runs\nRISK: runs may be noisy"
            if "INDEPENDENT STRATEGY REVIEW" in text:
                return f"Checks are independently verifiable.\n{ack}\nACCEPT 1"
            unmet = _CHECK_RE.findall(text.split("unmet acceptance checks:")[-1]) if "unmet acceptance checks:" in text else []
            want = "c1" if "quantize" in text or "2-bit KV footprint" in text else "c2"
            check = f"\nCHECK: {want}" if want in unmet else ""
            return f"Measurements support the claim.{check}\n{ack}\nACCEPT"

        eng = self.engine({"Q07": worker, "Q19": worker, "Critic-1": critic, "Critic-2": critic},
                          auto_approve_initial_strategy=True)
        for _ in range(12):
            self.clock.advance(5)
            out = eng.step()
            self.assertNotIn("errors", out, out)
        snap = self.snap()
        rstate = snap["research"]
        active = rstate["active_strategy_id"]
        self.assertEqual(rstate["strategies"][active]["bottleneck"], "KV cache traffic during decode")
        self.assertEqual(research.compute_progress(rstate)["percent"], 100)
        self.assertIsNotNone(rstate["project_closure"])
        # No model was ever asked for a schema.
        self.assertFalse([p for p in prompts if "Return JSON" in p or "QUAD-ENVELOPE" in p])
        # A met objective generates no more strategy rounds or work until the owner revises it.
        before = len(self.dispatches())
        for _ in range(4):
            self.clock.advance(5)
            out = eng.step()
            self.assertNotIn("errors", out, out)
        self.assertEqual(len(self.dispatches()), before)
        self.assertIn("objective", eng.status()["blocked"])
        # The owner's next objective reopens the work loop.
        self.submit("control.set_objective", {"objective": "Cut decode latency further"})
        self.clock.advance(5)
        eng.step()
        self.assertGreater(len(self.dispatches("strategy")), 0)
        self.assertNotIn("objective", eng.status()["blocked"])


if __name__ == "__main__":
    unittest.main()
