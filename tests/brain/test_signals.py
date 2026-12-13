from __future__ import annotations

import unittest

from quad_brain import signals


BASE = "2026-12-08T10:00:00+00:00"
REF = {"id": "artifact-1", "sha256": "a" * 64, "size": 12, "project": "p1"}


def command(kind, *, command_id="c1", actor="sender", generation=1, project="p1", at=BASE, body=None):
    return {
        "v": 1, "id": command_id, "project": project, "actor": actor, "generation": generation,
        "kind": kind, "at": at, "body": body or {},
    }


def apply_events(state, events, *, project="p1", first_seq=1):
    seq = first_seq
    for item in events:
        state = signals.reduce(state, {
            "v": 1, "seq": seq, "project": project, "command_id": f"event-{seq}",
            "actor": "runtime", "generation": 1, "at": BASE,
            "kind": item["kind"], "body": item["body"],
        })
        seq += 1
    return state


class SignalsTests(unittest.TestCase):
    def test_resolution_is_bound_to_current_recipient_and_original_sender(self):
        state = apply_events({}, signals.decide({}, command(
            "signals.publish", body={"message_id": "m1", "kind": "ask", "recipients": ["worker"], "body": "Check the bound."},
        )))
        view = {"signals": state, "sessions": {"agents": {"worker": {"generation": 4}}}}
        result = {"message_id": "m2", "kind": "reply", "in_reply_to": "m1:worker", "resolution": "resolved",
                  "recipients": ["sender"], "body": "The checked bound is 7."}
        with self.assertRaises(PermissionError):
            signals.decide(view, command("signals.publish", actor="intruder", body=result))
        with self.assertRaises(PermissionError):
            signals.decide(view, command("signals.publish", actor="worker", generation=3, body=result))
        with self.assertRaises(PermissionError):
            signals.decide(view, command("signals.publish", actor="worker", generation=4,
                                         body={**result, "recipients": ["intruder"]}))
        events = signals.decide(view, command("signals.publish", actor="worker", generation=4, body=result))
        stored = apply_events(state, events, first_seq=3)
        self.assertEqual(stored["deliveries"]["m1:worker"]["state"], "completed")
        self.assertEqual(stored["deliveries"]["m1:worker"]["resolution_message_id"], "m2")
        self.assertEqual(stored["messages"]["m2"]["in_reply_to"], "m1:worker")

    def test_content_is_stored_once_and_deliveries_are_separate_and_paginated(self):
        state = {}
        state = apply_events(state, signals.decide({}, command(
            "signals.publish", command_id="background-publish", body={
                "message_id": "m-background", "sender": "forged",
                "kind": "background", "recipients": ["A", "B"], "content": {"text": "later"},
            },
        )))
        state = apply_events(state, signals.decide({"signals": state}, command(
            "signals.publish", command_id="progress-publish", body={
                "message_id": "m-progress", "kind": "progress", "recipients": ["A"],
                "content": {"text": "important progress"},
            },
        )), first_seq=4)

        self.assertEqual(state["messages"]["m-background"]["sender"], "sender")
        self.assertEqual(state["messages"]["m-background"]["project"], "p1")
        self.assertNotIn("content", state["deliveries"]["m-background:A"])
        self.assertEqual(
            [row["message"]["message_id"] for row in signals.backlog(state, recipient="A")],
            ["m-progress", "m-background"],
        )
        first = signals.page(state, after=0, limit=1)
        second = signals.page(state, after=first["next_cursor"], limit=1)
        self.assertEqual(first["items"][0]["message_id"], "m-background")
        self.assertEqual(second["items"][0]["message_id"], "m-progress")
        self.assertTrue(first["has_more"])
        deliveries = signals.page_deliveries(state, after=0, limit=10, recipient="B")
        self.assertEqual([item["recipient"] for item in deliveries["items"]], ["B"])

    def test_receipt_processing_renewal_completion_and_recipient_scope(self):
        state = apply_events({}, signals.decide({}, command(
            "signals.publish", body={"message_id": "m1", "recipients": ["worker"], "body": "do work"},
        )))
        delivery_id = "m1:worker"
        view = {"signals": state, "sessions": {"agents": {"worker": {"generation": 4}}}}
        with self.assertRaises(PermissionError):
            signals.decide(view, command("signals.receipt", actor="other", body={"delivery_id": delivery_id}))
        with self.assertRaises(PermissionError):
            signals.decide(view, command("signals.receipt", actor="worker", generation=3,
                                         body={"delivery_id": delivery_id}))

        receipt = signals.decide(view, command("signals.receipt", actor="worker", generation=4,
                                               body={"delivery_id": delivery_id}))
        state = apply_events(state, receipt, first_seq=3)
        process = signals.decide({"signals": state}, command(
            "signals.receipt", command_id="process", actor="worker", generation=4,
            body={"delivery_id": delivery_id, "state": "processing", "lease_token": "lease-1", "lease_seconds": 120},
        ))
        state = apply_events(state, process, first_seq=4)
        renewed = signals.decide({"signals": state}, command(
            "signals.renew", command_id="renew", actor="worker", generation=4,
            at="2026-12-08T10:01:00+00:00",
            body={"delivery_id": delivery_id, "lease_token": "lease-1", "lease_seconds": 180},
        ))
        state = apply_events(state, renewed, first_seq=5)
        with self.assertRaises(PermissionError):
            signals.decide({"signals": state}, command(
                "signals.complete", actor="worker", generation=4,
                body={"delivery_id": delivery_id, "lease_token": "wrong"},
            ))
        completed = signals.decide({"signals": state}, command(
            "signals.complete", command_id="complete", actor="worker", generation=4,
            at="2026-12-08T10:02:00+00:00",
            body={"delivery_id": delivery_id, "lease_token": "lease-1", "summary": "finished"},
        ))
        state = apply_events(state, completed, first_seq=6)
        self.assertEqual(state["deliveries"][delivery_id]["state"], "completed")
        self.assertNotIn("lease_token", state["deliveries"][delivery_id])

    def test_retry_requires_failure_and_project_scoped_nonreceipt_evidence(self):
        state = apply_events({}, signals.decide({}, command(
            "signals.publish", body={"message_id": "m2", "recipients": ["worker"], "body": "try"},
        )))
        delivery_id = "m2:worker"
        receipt = signals.decide({"signals": state}, command("signals.receipt", actor="worker",
                                                              body={"delivery_id": delivery_id}))
        state = apply_events(state, receipt, first_seq=3)
        failure = signals.decide({"signals": state}, command(
            "signals.fail", actor="worker", command_id="fail",
            body={"delivery_id": delivery_id, "reason": "transient local failure"},
        ))
        state = apply_events(state, failure, first_seq=4)
        with self.assertRaises(PermissionError):
            signals.decide({"signals": state}, command("signals.retry", actor="worker",
                                                       body={"delivery_id": delivery_id, "evidence": {
                                                           "source": "recipient", "outcome": "not_received",
                                                           "reference": {**REF, "project": "other"},
                                                       }}))
        retry = signals.decide({"signals": state}, command("signals.retry", actor="worker", command_id="retry",
                                                            body={"delivery_id": delivery_id, "evidence": {
                                                                "source": "recipient", "outcome": "not_received",
                                                                "reference": REF,
                                                            }}))
        state = apply_events(state, retry, first_seq=5)
        self.assertEqual(state["deliveries"][delivery_id]["state"], "pending")
        self.assertEqual(state["deliveries"][delivery_id]["attempt"], 2)

    def test_rejects_cross_project_refs_and_oversized_inline_content(self):
        with self.assertRaises(PermissionError):
            signals.decide({}, command("signals.publish", body={
                "recipients": ["worker"], "content": {"refs": [{**REF, "project": "other"}]},
            }))
        with self.assertRaises(ValueError):
            signals.decide({}, command("signals.publish", body={
                "recipients": ["worker"], "body": "x" * (signals.MAX_INLINE_BYTES + 1),
            }))


if __name__ == "__main__":
    unittest.main()
