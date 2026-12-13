"""Adversarial regression tests for the plain reply language (review ZIP 8).

1. Prose that starts with a verb word never becomes an intent; conflicting intents ask back.
2. The lean wire keeps echo protection on the real Carrier path (echo, quoted and fenced
   markers, repeated markers, truncation).
3. Plain replies keep every capability of JSON replies (semantic equivalence).
4. A JSON example inside prose is text, never the reply's decision.
5. Explicit choices are never overridden (invalid option, inconsistent weights).
6. A staged-context reply must show comprehension (grounded digest, explicit OK).
"""
from __future__ import annotations

import json
import unittest
from typing import Any

from quad_brain import plain
from quad_brain.adapters.live import LiveCarrierQueue
from quad_brain.engine import _json_shaped
from quad_brain.intents import normalize_task_reply
from tests.brain.test_adaptive_round2 import EngineHarness, advance_to_next_carrier_poll


def _decision_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """What the organization acts on, after the shared intent normalization."""
    norm = normalize_task_reply({k: v for k, v in payload.items() if not k.startswith("_")})
    return {k: v for k, v in norm.items() if k not in {"summary"}}


class AccidentalIntentTests(unittest.TestCase):
    def test_prose_starting_with_verb_words_is_not_an_intent(self) -> None:
        text = ("RUN the tests again later, they were flaky.\nFAILED attempts were noisy before the fix.\n"
                "Accept that the cache is cold at start.\nAsk me if unclear.\nPartial view of the logs only.\nDONE")
        out = plain.parse("task", text)
        self.assertEqual(out["status"], "complete")
        self.assertNotIn("actions", out)
        self.assertNotIn("_issues", out)
        for line in text.splitlines()[:-1]:
            self.assertIn(line, out["summary"])

    def test_labelled_values_need_a_single_status_word(self) -> None:
        self.assertEqual(plain.parse("task", "Result: failed to converge on dev.\nDONE")["status"], "complete")
        self.assertEqual(plain.parse("task", "Status: failed - OOM on GPU")["status"], "failed")

    def test_incompatible_or_repeated_intents_ask_back(self) -> None:
        cases = {
            "It works.\nRUN: a\nRUN: b\nOUT: x\nDONE": "one RUN per reply",
            "Need more.\nGET: research:r1\nFIND: baseline\n": "one FIND/GET per reply",
            "Partial answer.\nGET: research:r1\nPARTIAL": "FIND/GET asks for more context first",
            "GET: research:r1\nDONE": "FIND/GET asks for more context first",
            "GET: research:r1\nFAILED": "FIND/GET asks for more context first",
            "GET: research:r1\nBLOCKED": "FIND/GET asks for more context first",
            "GET: research:r1\nPARTIAL\nEVIDENCE: research:r1": "FIND/GET asks for more context first",
            "GET: research:r1\nPARTIAL\nASK: investigate :: verify the result": "FIND/GET asks for more context first",
            "GET: research:r1\nEVIDENCE: research:r1": "do not combine it with result or action lines",
            'GET: research:r1\nPARTIAL\nDATA:\n```json\n{"claim":"result"}\n```': "cannot be combined with DATA fields",
            "x\nDONE\nBLOCKED": "contradictory status",
            "x\nRUN: make\nFILE: a.py\n```\n1\n```\nFILE: a.py\n```\n2\n```\nOUT: o\nDONE": "FILE a.py is given twice",
        }
        for text, issue in cases.items():
            with self.subTest(issue=issue):
                self.assertIn(issue, " ".join(plain.parse("task", text).get("_issues") or []))
        self.assertIn("contradictory decision", plain.parse("review", "ok\nACCEPT\nCHALLENGE")["_issues"][0])

    def test_verbs_inside_code_blocks_are_content(self) -> None:
        out = plain.parse("task", "Here is the script I used:\n```\nRUN: rm -rf /\nFAILED\n```\nDONE")
        self.assertEqual(out["status"], "complete")
        self.assertNotIn("actions", out)


class JsonBoundaryTests(unittest.TestCase):
    def test_only_a_whole_reply_object_is_structured(self) -> None:
        self.assertTrue(_json_shaped('{"status": "complete", "summary": "x"}'))
        self.assertTrue(_json_shaped('```json\n{"status": "complete"}\n```'))
        self.assertFalse(_json_shaped('Example of a bad reply:\n{"status": "failed"}\nDONE'))
        self.assertFalse(_json_shaped('{"status": "failed"} was the old format; I finished.\nDONE'))
        self.assertTrue(_json_shaped('{"status": "complete", '))  # a broken attempt is a contract error, not prose

    def test_data_block_is_the_explicit_structured_channel(self) -> None:
        example = plain.parse("task", 'The old format was:\n```json\n{"status": "failed"}\n```\nDONE')
        self.assertEqual(example["status"], "complete")  # a quoted example is never the decision
        clash = plain.parse("task", 'Done.\nDATA:\n```json\n{"status": "failed"}\n```\nDONE')
        self.assertIn("DATA status contradicts", clash["_issues"][0])
        bad = plain.parse("task", "Done.\nDATA:\n```json\n{not json}\n```\nDONE")
        self.assertIn("DATA block is not valid JSON", bad["_issues"][0])


class ExplicitChoiceTests(unittest.TestCase):
    def test_invalid_explicit_option_is_not_replaced(self) -> None:
        out = plain.parse("review", "Good.\nACCEPT 7", {"strategy_ids": ["s-a"]})
        self.assertNotIn("strategy_id", out)
        self.assertIn("not an option", out["_issues"][0])
        unstated = plain.parse("review", "Good.\nACCEPT", {"strategy_ids": ["s-a"]})
        self.assertEqual(unstated["strategy_id"], "s-a")

    def test_stated_weights_are_never_rescaled(self) -> None:
        for text, issue in {
            "BOTTLENECK: b\nCHECK 60: a\nCHECK 30: b\nFINAL 20: f": "add up to 110",
            "BOTTLENECK: b\nCHECK 50: a\nCHECK 50: b": "leave 0 for 1 unweighted",
            "BOTTLENECK: b\nCHECK 70: a\nCHECK: b\nFINAL 40: f": "leave -10",
        }.items():
            with self.subTest(issue=issue):
                out = plain.parse("strategy", text)
                self.assertNotIn("acceptance_checks", out)
                self.assertIn(issue, out["_issues"][0])
        filled = plain.parse("strategy", "BOTTLENECK: b\nCHECK 30: a\nCHECK: b\nFINAL: f")
        self.assertEqual([c["weight"] for c in filled["acceptance_checks"]], [30, 35, 35])  # only unstated ones filled


class ContextComprehensionTests(unittest.TestCase):
    PART = "Decode latency is 40 ms per token at seq_len 8192 on rtx-4090; the KV footprint is 512 MB."

    def test_digest_must_reflect_the_part(self) -> None:
        ctx = {"digest_required": True, "_part_text": self.PART, "part": 2}
        for refusal in ("I cannot help with that request.", "Sure, what would you like me to do next?",
                        "The weather in Paris is mild in spring."):
            with self.subTest(refusal=refusal):
                self.assertIn("does not reflect this part", plain.parse("context", refusal, ctx)["_issues"][0])
        good = plain.parse("context", "Latency 40 ms/token at seq_len 8192 (rtx-4090); KV footprint 512 MB.", ctx)
        self.assertNotIn("_issues", good)
        self.assertEqual(good["part"], 2)  # bookkeeping is the organization's, never echoed

    def test_ack_only_part_needs_an_explicit_ok(self) -> None:
        self.assertNotIn("_issues", plain.parse("context", "OK", {"part": 1}))
        self.assertNotIn("_issues", plain.parse("context", "Received.", {"part": 1}))
        self.assertIn("acknowledge the part with OK", plain.parse("context", "What should I do?", {"part": 1})["_issues"][0])

    def test_comprehension_is_checked_for_json_digests_too(self) -> None:
        from quad_brain.engine import ContractError, QuadOrganizationEngine
        ctx = {"part": 1, "digest_required": True, "_part_text": self.PART}
        with self.assertRaises(ContractError):
            QuadOrganizationEngine._validate_contract("context", {"part": 1, "digest": "I cannot help with that request."}, ctx)
        QuadOrganizationEngine._validate_contract(
            "context", {"part": 1, "digest": "Latency 40 ms/token at seq_len 8192 on rtx-4090; KV footprint 512 MB."}, ctx)


# --------------------------------------------------------------- semantic equivalence (3)

_CARD = {"claim": "2-bit KV cuts footprint 4x", "mechanism": "fewer bytes per token",
         "variables": [{"name": "quant_bits", "unit": "bits", "causal_role": "cause", "value": 2},
                       {"name": "kv_mb", "unit": "MB", "causal_role": "effect", "value": 128}],
         "effect_direction": "negative", "context": {"run_id": "r1"}, "conditions": ["seq=8192"],
         "assumptions": ["bandwidth bound"], "falsifier": "footprint unchanged", "evidence_refs": ["bench:kv"],
         "uncertainty": {"level": "low", "basis": "byte count"}}

EQUIVALENT_TASK_REPLIES = [
    ({"status": "complete", "summary": "s", "evidence": ["bench:kv"]},
     "s\nEVIDENCE: bench:kv\nDONE"),
    ({"status": "blocked", "summary": "s", "actions": [{"type": "request_help", "question": "which GPU?",
                                                         "capabilities": ["hardware"]}]},
     "s\nASK [needs hardware]: which GPU?\nBLOCKED"),
    ({"status": "complete", "summary": "s", "actions": [{"type": "propose", "title": "evict", "objective": "drop cold pages"}]},
     "s\nPROPOSE: evict :: drop cold pages\nDONE"),
    ({"status": "complete", "summary": "s", "actions": [{"type": "challenge", "text": "baseline mismeasured", "evidence": []}]},
     "s\nCHALLENGE: baseline mismeasured\nDONE"),
    ({"status": "partial", "summary": "s", "actions": [{"type": "fetch_context", "refs": ["research:r1"], "offset": 300}]},
     "s\nGET: research:r1 from 300"),
    ({"status": "complete", "summary": "s", "help_resolutions": [{"help_id": "help-1", "resolution": "resolved"}]},
     "s\nRESOLVED: help-1\nDONE"),
    ({"status": "complete", "summary": "s", "card": _CARD, "applied_lessons": ["L1"], "keywords": ["kv"]},
     "s\nDATA:\n```json\n" + json.dumps({"card": _CARD, "applied_lessons": ["L1"], "keywords": ["kv"]}) + "\n```\nDONE"),
    ({"status": "complete", "summary": "s", "claim": "c", "uncertainty": "u", "next_action": "n",
      "failed_methods": ["m1"]},
     "s\nCLAIM: c\nUNSURE: u\nNEXT: n\nTRIED: m1\nDONE"),
    ({"status": "partial", "summary": "s", "semantic_ack": {"scope": "measure decode", "verification_plan": "compare runs",
                                                           "failure_mode": "noisy clocks", "risk_acknowledged": True},
      "actions": [{"type": "experiment", "command": ["python", "b.py"], "inputs": {"b.py": "print(1)"},
                   "expected_outputs": ["o.json"]}]},
     "s\nRUN: python b.py\nFILE: b.py\n```\nprint(1)\n```\nOUT: o.json\nSCOPE: measure decode\nVERIFY: compare runs\n"
     "RISK: noisy clocks\nPARTIAL"),
]


class SemanticEquivalenceTests(unittest.TestCase):
    def test_every_task_capability_has_a_plain_form(self) -> None:
        for structured, text in EQUIVALENT_TASK_REPLIES:
            with self.subTest(text=text[:40]):
                got = plain.parse("task", text)
                self.assertNotIn("_issues", got)
                self.assertEqual(_decision_fields(got), _decision_fields(structured))

    def test_other_kinds_match_their_json_form(self) -> None:
        pairs = [
            ("review", {"decision": "revise", "critique": "c", "lesson_title": "t", "lesson_guidance": "g",
                        "verified_check_id": "c1"}, "c\nLESSON: t :: g\nCHECK: c1\nREVISE"),
            ("help", {"outcome": "answered", "summary": "use bench:kv", "evidence": ["bench:kv"]}, "use bench:kv"),
            ("audit", {"response_type": "evidence_ref", "summary": "see",
                       "evidence_refs": [{"project": "project-1", "domain": "artifacts", "id": "x1"}]}, "see\nEVIDENCE: artifact:x1"),
            ("synthesis", {"hypothesis": "h", "discriminating_prediction": "p", "rival_explanation": "r",
                           "cheapest_test": "t", "required_capabilities": ["gpu"]},
             "HYPOTHESIS: h\nPREDICT: p\nRIVAL: r\nTEST: t\nNEEDS: gpu"),
            ("incident_recovery_review", {"decision": "challenge", "critique": "c", "evidence_refs": []}, "c\nCHALLENGE"),
        ]
        for kind, structured, text in pairs:
            with self.subTest(kind=kind):
                got = plain.parse(kind, text, {"_project": "project-1"} if kind == "audit" else {})
                self.assertNotIn("_issues", got)
                for key, value in structured.items():
                    if key != "summary":
                        self.assertEqual(got.get(key), value, key)


class EquivalentEngineOutcomeTests(EngineHarness):
    """The same work, answered once in JSON and once in plain words, changes the organization the same way."""

    def _run(self, reply: str) -> dict[str, Any]:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        eng = self.engine({"Q07": lambda d: reply})
        self.clock.advance(5)
        eng.step()
        snap = self.snap()
        res = next(iter(snap["research"]["results"].values()))
        return {"status": res["status"], "evidence": res["evidence"],
                "cards": sorted(c["claim"] for c in snap["dispatch"]["cards"].values()),
                "proposed": sorted(t["title"] for t in snap["research"]["tasks"].values() if t.get("proposed_by"))}

    def test_json_and_plain_replies_have_equal_effects(self) -> None:
        structured = json.dumps({"status": "complete", "summary": "footprint halves", "evidence": ["bench:kv"],
                                 "card": _CARD, "actions": [{"type": "propose", "title": "evict", "objective": "drop cold pages"}]})
        as_json = self._run(structured)
        self.setUp()  # a fresh, separate profile for the plain run
        as_plain = self._run("footprint halves\nEVIDENCE: bench:kv\nPROPOSE: evict :: drop cold pages\nDATA:\n```json\n"
                             + json.dumps({"card": _CARD}) + "\n```\nDONE")
        self.assertEqual(as_json, as_plain)
        self.assertEqual(as_plain["cards"], [_CARD["claim"]])


# ------------------------------------------------------ real transport path (2)

class LeanWireTransportTests(EngineHarness):
    checks = ("COMPARE: Repeated replay matched the first measurement.\n"
              "FALSIFY: A divergent replay would refute reproducibility.\nEVIDENCE: bench:replay")

    def _job(self) -> tuple[LiveCarrierQueue, Any, dict[str, Any]]:
        self.add_agent("Q07")
        self.submit("control.resume", {})
        self.submit("research.open", {"task_id": "T1", "title": "t", "objective": "o"})
        queue = LiveCarrierQueue(self.rt.db_path, clock=self.clock)
        eng = self.engine(carrier_queue=queue)
        eng.step()
        job = queue.claim_next("org1", carrier_id="c1")
        sent = queue.report_done(job["job_id"], outcome="SENT", carrier_id="c1", claim_token=job["claim_token"],
                                 claim_generation=job["claim_generation"])
        advance_to_next_carrier_poll(self.clock, sent)
        job = queue.claim_next("org1", carrier_id="c1")
        return queue, eng, job

    def _reply(self, text: str, *, clipped: bool = False) -> dict[str, Any]:
        queue, eng, job = self._job()
        queue.report_done(job["job_id"], outcome="REPLY_READY", carrier_id="c1", claim_token=job["claim_token"],
                          claim_generation=job["claim_generation"], reply_text=text(job) if callable(text) else text,
                          reply_clipped=clipped)
        self.clock.advance(5)
        eng.step()
        rec = next(r for r in self.dispatches("task") if not r["context"].get("repair_of"))
        return {"status": rec["status"], "error": str(rec.get("error") or ""), "results": self.snap()["research"]["results"]}

    def test_wire_shows_no_protocol(self) -> None:
        _queue, _eng, job = self._job()
        self.assertNotIn("QUAD-ENVELOPE", job["message_text"])
        self.assertTrue(job["message_text"].rstrip().endswith(f"QUAD-END:{job['marker']}"))

    def test_genuine_reply_after_an_echoed_prompt_is_applied_without_the_echo(self) -> None:
        out = self._reply(lambda job: f"{job['message_text']}\nMeasured 40 ms/token.\n{self.checks}\nDONE\nQUAD-END:{job['marker']}")
        self.assertEqual(out["status"], "replied")
        res = next(iter(out["results"].values()))
        self.assertEqual(res["summary"].splitlines()[0], "Measured 40 ms/token.")
        self.assertNotIn("QUAD-END:", res["summary"])

    def test_echoed_prompt_with_only_a_marker_is_rejected(self) -> None:
        out = self._reply(lambda job: f"{job['message_text']}\nQUAD-END:{job['marker']}")
        self.assertEqual(out["status"], "rejected")
        self.assertIn("echoed_prompt_only", out["error"])
        self.assertEqual(out["results"], {})

    def test_marker_inside_a_code_block_or_quote_is_not_completion(self) -> None:
        fenced = self._reply(lambda job: f"Example ending:\n```\nQUAD-END:{job['marker']}\n```\nDONE")
        self.assertEqual(fenced["status"], "rejected")
        self.assertEqual(fenced["results"], {})

    def test_quoted_marker_is_not_completion(self) -> None:
        quoted = self._reply(lambda job: f"Work done.\n> QUAD-END:{job['marker']}\nDONE")
        self.assertEqual(quoted["status"], "rejected")

    def test_two_completion_lines_are_ambiguous(self) -> None:
        out = self._reply(lambda job: f"First.\nDONE\nQUAD-END:{job['marker']}\nSecond.\nFAILED\nQUAD-END:{job['marker']}")
        self.assertEqual(out["status"], "rejected")
        self.assertIn("multiple_markers", out["error"])
        self.assertEqual(out["results"], {})

    def test_correction_after_completion_is_not_silently_dropped(self) -> None:
        out = self._reply(lambda job: f"Checked.\nDONE\nQUAD-END:{job['marker']}\n> Correction: the count was wrong.")
        self.assertEqual(out["status"], "rejected")
        self.assertIn("nonterminal_marker", out["error"])
        self.assertEqual(out["results"], {})

    def test_quoted_counterexample_survives_transport(self) -> None:
        out = self._reply(lambda job: f"Counterexample:\n> Expected 42, observed 43. Ölçüm.\n{self.checks}\nDONE\nQUAD-END:{job['marker']}\n\n")
        self.assertEqual(out["status"], "replied")
        res = next(iter(out["results"].values()))
        self.assertIn("> Expected 42, observed 43. Ölçüm.", res["summary"])

    def test_completion_instruction_literal_in_fence_is_evidence(self) -> None:
        out = self._reply(lambda job: f"Recorded exact example.\n```text\nQUAD-ENVELOPE v1\n"
                          f"End your reply with this line: QUAD-END:{job['marker']}\n```\n{self.checks}\nDONE\nQUAD-END:{job['marker']}")
        self.assertEqual(out["status"], "replied")
        res = next(iter(out["results"].values()))
        self.assertIn("Recorded exact example.", res["summary"])
        self.assertIn("End your reply with this line: QUAD-END:", res["summary"])

    def test_blockquoted_echo_with_bare_marker_is_not_a_result(self) -> None:
        out = self._reply(lambda job: "\n".join(f"> {line}" for line in job["message_text"].splitlines())
                          + f"\nQUAD-END:{job['marker']}")
        self.assertEqual(out["status"], "rejected")
        self.assertIn("echoed_prompt_only", out["error"])

    def test_truncated_reply_is_rejected(self) -> None:
        out = self._reply(lambda job: f"Measured 40 ms/token.\nDONE\nQUAD-END:{job['marker']}", clipped=True)
        self.assertEqual(out["status"], "rejected")
        self.assertIn("clipped", out["error"])

    def test_missing_marker_is_rejected(self) -> None:
        out = self._reply("Measured 40 ms/token.\nDONE")
        self.assertEqual(out["status"], "rejected")
        self.assertIn("missing_marker", out["error"])


if __name__ == "__main__":
    unittest.main()
