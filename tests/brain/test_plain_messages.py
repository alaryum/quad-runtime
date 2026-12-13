"""WS-2 tests: plain reply grammar (SAY, URGENT, REPLY, addressed ASK, ASSUME, TRANSFER) and Regression E guards."""
from __future__ import annotations

import unittest

from quad_brain import plain


class PlainMessagesAndRegressionETests(unittest.TestCase):
    def test_regression_e_contract_length_budgets(self) -> None:
        self.assertLessEqual(len(plain.contract("task")), 400)
        self.assertLessEqual(len(plain.contract("review")), 130)
        self.assertLessEqual(len(plain.contract("help")), 110)
        self.assertLessEqual(len(plain.contract("message")), 160)
        for kind, text in plain.CONTRACTS.items():
            if kind == "incident_recovery":
                continue
            self.assertNotIn("{", text, f"unexpected placeholder in contract {kind}")
            self.assertNotIn("}", text, f"unexpected placeholder in contract {kind}")

    def test_regression_e_note_prose_preserved_verbatim(self) -> None:
        reply = (
            "Measured gradient norm across 4 runs.\n"
            "Note: the loss fell sharply after epoch 3.\n"
            "Memo: check batch norm variance next.\n"
            "DONE"
        )
        parsed = plain.parse("task", reply)
        assert parsed is not None
        self.assertNotIn("_issues", parsed)
        self.assertIn("Note: the loss fell sharply after epoch 3.", parsed["summary"])
        self.assertIn("Memo: check batch norm variance next.", parsed["summary"])

    def test_peer_handoff_keeps_long_result_and_its_terminal_evidence(self) -> None:
        result = "Ölçüm ve belirsizlik. " * 235 + "Son kanıt: run:case-20"
        parsed = plain.parse("task", f"SAY: Q07 :: {result}\nDONE")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["messages"][0]["body"], result)

    def test_say_urgent_reply_parsing_and_limits(self) -> None:
        reply = (
            "Found convergence speed-up on drive:projects/p1/reports/r1.md.\n"
            "SAY: Q07 :: found X\n"
            "SAY: owner :: need permission\n"
            "SAY: cap:review :: please inspect\n"
            "SAY: Q09 :: fourth message over limit\n"
            "URGENT: Q07 :: stop old baseline\n"
            "URGENT: Q08 :: second urgent over limit\n"
            "DONE"
        )
        parsed = plain.parse("task", reply)
        assert parsed is not None
        self.assertNotIn("_issues", parsed)
        self.assertEqual(parsed["status"], "complete")
        msgs = parsed["messages"]
        self.assertEqual(len(msgs), 4)  # 3 SAY + 1 URGENT
        self.assertEqual([m["kind"] for m in msgs], ["say", "say", "say", "urgent"])
        self.assertEqual(msgs[0]["to"], "Q07")
        self.assertEqual(msgs[0]["body"], "found X")
        self.assertEqual(msgs[1]["to"], "owner")
        self.assertEqual(msgs[2]["to"], "cap:review")
        self.assertEqual(msgs[3]["to"], "Q07")
        # Over-limit messages recorded in _notes, never silent, result still applied
        notes = parsed["_notes"]["delivery"]
        self.assertEqual(len(notes), 2)
        self.assertIn("not sent: limit", notes[0])
        self.assertIn("drive:projects/p1/reports/r1.md", parsed["_cited_refs"])

    def test_malformed_say_triggers_issue(self) -> None:
        parsed = plain.parse("task", "Worked on X.\nSAY: hello without separator\nDONE")
        assert parsed is not None
        self.assertTrue(parsed.get("_issues"))
        self.assertIn("SAY requires", parsed["_issues"][0])

    def test_say_inside_code_fence_is_not_a_message(self) -> None:
        reply = "Example:\n```\nSAY: Q07 :: inside fence\n```\nDONE"
        parsed = plain.parse("task", reply)
        assert parsed is not None
        self.assertNotIn("messages", parsed)
        self.assertNotIn("_issues", parsed)

    def test_addressed_ask_vs_legacy_ask(self) -> None:
        p1 = plain.parse("task", "Stuck on integral.\nASK: Q07 :: how did you bound term 2?\nBLOCKED")
        assert p1 is not None
        self.assertEqual(p1["actions"][0]["type"], "request_help")
        self.assertEqual(p1["actions"][0]["target_agent"], "Q07")
        self.assertEqual(p1["actions"][0]["question"], "how did you bound term 2?")

        p2 = plain.parse("task", "Need GPU.\nASK: how fast is kernel? [needs gpu]\nBLOCKED")
        assert p2 is not None
        self.assertNotIn("target_agent", p2["actions"][0])
        self.assertEqual(p2["actions"][0]["capabilities"], ["gpu"])

    def test_assume_transfer_team_hint_and_appeal(self) -> None:
        reply = (
            "Analysis complete.\n"
            "ASSUME: data is i.i.d.\n"
            "ASSUME: learning rate < 1e-2\n"
            "TRANSFER: transfers/to_local/run1 :: workspace\n"
            "PROPOSE: Scale sweep :: test 5x [team research 5, local_exec 2, review 1]\n"
            "CHALLENGE: [appeal strat-2] baseline is biased\n"
            "DONE"
        )
        parsed = plain.parse("task", reply)
        assert parsed is not None
        self.assertNotIn("_issues", parsed)
        self.assertEqual(parsed["assumptions"], ["data is i.i.d.", "learning rate < 1e-2"])
        self.assertEqual(parsed["transfers"], [{"source": "transfers/to_local/run1", "dest_key": "workspace"}])
        prop = next(a for a in parsed["actions"] if a["type"] == "propose")
        self.assertEqual(prop["team_hint"], {"research": 5, "local_exec": 2, "review": 1})
        ch = next(a for a in parsed["actions"] if a["type"] == "challenge")
        self.assertEqual(ch["appeal_of"], "strat-2")

    def test_message_handshake_exec_appeal_improvement_parsers(self) -> None:
        m = plain.parse("message", "Got it.\nREPLY: m-12 :: confirmed\n")
        assert m is not None and not m.get("_issues")
        self.assertEqual(m["messages"][0]["kind"], "reply")
        self.assertEqual(m["messages"][0]["re"], "m-12")

        h = plain.parse("handshake", "ok abc123", {"nonce": "abc123"})
        assert h is not None and h["ok"] is True

        ex = plain.parse("experiment_exec", "EXIT: 0\naccuracy=0.94\nDONE")
        assert ex is not None and ex["exit_code"] == 0 and ex["status"] == "complete"

        ar = plain.parse("appeal_ruling", "Valid evidence.\nREOPEN")
        assert ar is not None and ar["decision"] == "reopen"

        imp = plain.parse(
            "improvement_proposal",
            "SURFACE: SOURCE_CODE\nTARGET: quad_brain/router.py\nCHANGE: add batching\nEXPECT: latency down\nWHY: high overhead",
        )
        assert imp is not None and not imp.get("_issues")
        self.assertEqual(imp["surface"], "SOURCE_CODE")


if __name__ == "__main__":
    unittest.main()
