from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quad_brain.adapters.live import LiveCarrierQueue, _load_provider_sessions, _save_provider_sessions
from quad_brain import harmony
from quad_brain.runtime import Runtime
from quad_brain.ui.composition import compose_profile


class MechanicsQueue(LiveCarrierQueue):
    """Test-only override for exercising lease transitions without a Runtime fixture."""

    def _send_preflight_tx(self, db: object, row: object) -> tuple[bool, str]:
        del db, row
        return True, ""


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2026, 12, 8, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += timedelta(seconds=seconds)


class Notes:
    @staticmethod
    def initial_state() -> dict[str, object]:
        return {"items": []}

    @staticmethod
    def decide(view: dict[str, object], command: dict[str, object]) -> list[dict[str, object]]:
        del view
        return [{"kind": "remembered", "body": {"text": command["body"]["text"]}}]

    @staticmethod
    def reduce(state: dict[str, object], event: dict[str, object]) -> dict[str, object]:
        return {"items": [*state.get("items", []), event["body"]["text"]]}


class DeliveryFencingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.clock = MutableClock()
        self.queue = MechanicsQueue(Path(self.temp.name) / "profile.sqlite3", clock=self.clock)
        self.job = self.queue.enqueue_send(
            project="p", effect_id="fx-1", delivery_id="d-1", recipient="Q01", generation=2,
            endpoint_ref="quadron-thread-1", marker="QUAD-END-1", message_text="wire text", trace_id="t-1",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def claim(self, carrier: str, ttl: float = 30.0) -> dict[str, object]:
        claimed = self.queue.claim_next("p", carrier_id=carrier, claim_ttl_seconds=ttl, include_uncertain=True)
        assert claimed is not None
        return claimed

    def report(self, claim: dict[str, object], outcome: str, **kwargs: object) -> dict[str, object]:
        return self.queue.report_done(
            str(claim["job_id"]), outcome=outcome, carrier_id=str(claim["claimed_by"]),
            claim_token=str(claim["claim_token"]), claim_generation=int(claim["claim_generation"]), **kwargs,
        )

    def test_job_enqueue_is_idempotent_but_rejects_conflicting_cargo(self) -> None:
        same = self.queue.enqueue_send(
            project="p", effect_id="fx-1", delivery_id="d-1", recipient="Q01", generation=2,
            endpoint_ref="quadron-thread-1", marker="QUAD-END-1", message_text="wire text", trace_id="t-1",
        )
        self.assertEqual(same["job_id"], self.job["job_id"])
        with self.assertRaises(ValueError):
            self.queue.enqueue_send(
                project="p", effect_id="fx-1", delivery_id="d-1", recipient="Q01", generation=2,
                endpoint_ref="quadron-thread-1", marker="QUAD-END-1", message_text="changed text", trace_id="t-1",
            )

    def test_old_claim_is_fenced_and_duplicate_completion_is_idempotent(self) -> None:
        old = self.claim("carrier-a", ttl=5)
        self.clock.advance(6)
        current = self.claim("carrier-b", ttl=30)
        self.assertGreater(current["claim_generation"], old["claim_generation"])
        self.assertEqual(current["action"], "reconcile_uncertain")
        with self.assertRaises(PermissionError):
            self.report(old, "SENT")
        accepted = self.report(current, "INTAKE_CONFIRMED")
        duplicate = self.report(current, "INTAKE_CONFIRMED")
        self.assertEqual(accepted["state"], "awaiting_reply")
        self.assertEqual(duplicate["state"], "awaiting_reply")
        with self.assertRaises(PermissionError):
            self.report(current, "SEND_UNCERTAIN")

    def test_transition_matrix_and_reply_clipping_are_enforced(self) -> None:
        send = self.claim("carrier-a")
        with self.assertRaises(ValueError):
            self.report(send, "REPLY_READY", reply_text="reply")
        self.report(send, "SENT")
        self.clock.advance(25)
        poll = self.claim("carrier-b")
        self.assertEqual(poll["action"], "read_reply")
        result = self.report(poll, "REPLY_READY", reply_text="partial", reply_clipped=True)
        self.assertEqual(result["reply_clipped"], 1)
        harvested = self.queue.harvest_replies("p", consume=False)
        self.assertEqual(harvested[0]["transport"], "chatgpt_quadron")
        self.assertEqual(harvested[0]["endpoint_ref"], "quadron-thread-1")
        self.assertEqual(harvested[0]["completed_by"], "carrier-b")

    def test_uncertain_outcome_survives_engine_ack_and_requires_reconciliation(self) -> None:
        send = self.claim("carrier-a")
        self.report(send, "SEND_UNCERTAIN")
        outcomes = self.queue.harvest_outcomes("p", mark=False)
        self.assertEqual(len(outcomes), 1)
        self.queue.mark_outcome_recorded(str(send["job_id"]), "uncertain")
        self.assertEqual(self.queue.harvest_outcomes("p", mark=False), [])
        self.clock.advance(31)
        reconcile = self.claim("carrier-b")
        self.assertEqual(reconcile["action"], "reconcile_uncertain")
        self.report(reconcile, "INTAKE_NOT_FOUND")
        self.clock.advance(61)
        reconcile2 = self.claim("carrier-b")
        self.report(reconcile2, "INTAKE_NOT_FOUND")
        self.assertEqual(self.queue.harvest_outcomes("p", mark=False), [])
        item = self.queue.get_job_by_effect("p", "fx-1")
        self.assertEqual(item["state"], "uncertain")
        self.assertEqual(item["outcome"], "INTAKE_NOT_FOUND_REVIEW_REQUIRED")

    def test_claim_identity_is_mandatory_and_restart_session_store_is_durable(self) -> None:
        claim = self.claim("carrier-a")
        with self.assertRaises(TypeError):
            self.queue.report_done(str(claim["job_id"]), outcome="SENT")
        store = Path(self.temp.name) / "sessions.json"
        sessions = {("Claude-1", 3): "provider-session-id"}
        _save_provider_sessions(store, sessions)
        self.assertEqual(_load_provider_sessions(store), sessions)

    def test_reconciliation_reports_gaps_without_replaying(self) -> None:
        report = self.queue.reconcile_dispatches("p", {
            "d-1": {"route": "carrier_queue", "effect_id": "fx-1", "dispatch_id": "d-1"},
            "d-2": {"route": "carrier_queue", "effect_id": "fx-missing", "dispatch_id": "d-2"},
        })
        self.assertEqual(report["missing_jobs"][0]["effect_id"], "fx-missing")
        self.assertEqual(report["orphan_jobs"], [])
        self.assertTrue(report["missing_jobs"][0]["requires_authoritative_cargo"])

    def test_runtime_outbox_hook_shares_commit_and_rollback(self) -> None:
        path = Path(self.temp.name) / "profile.sqlite3"
        runtime = Runtime(path, {"notes": Notes}, clock=self.clock)
        owner = {"id": "owner", "generation": 1, "role": "owner", "project": "p"}
        runtime.submit({"v": 1, "id": "resume", "project": "p", "actor": "owner", "generation": 1,
                        "kind": "control.resume", "at": self.clock().isoformat(), "body": {}}, principal=owner)
        runtime.submit({"v": 1, "id": "reserve", "project": "p", "actor": "owner", "generation": 1,
                        "kind": "runtime.effect.reserve", "at": self.clock().isoformat(),
                        "body": {"effect_id": "fx-atomic", "epoch": 1, "claimant": "owner", "generation": 1,
                                 "lease_until": (self.clock() + timedelta(minutes=5)).isoformat()}}, principal=owner)
        command = {"v": 1, "id": "atomic-1", "project": "p", "actor": "owner", "generation": 1,
                   "kind": "notes.remember", "at": self.clock().isoformat(), "body": {"text": "durable"}}
        claim = {"v": 1, "id": "claim-atomic", "project": "p", "actor": "owner", "generation": 1,
                 "kind": "runtime.effect.claim", "at": self.clock().isoformat(),
                 "body": {"effect_id": "fx-atomic", "epoch": 1}}
        kwargs = {"project": "p", "effect_id": "fx-atomic", "delivery_id": "d-atomic", "recipient": "Q02",
                  "generation": 1, "endpoint_ref": "thread-2", "marker": "QUAD-END-A", "message_text": "cargo"}

        def rollback(db: object, results: object) -> None:
            self.queue.enqueue_send_tx(db, **kwargs)  # type: ignore[arg-type]
            raise RuntimeError("simulated crash before commit")

        with self.assertRaises(RuntimeError):
            runtime.submit_batch([command, claim], principal=owner, transaction_hook=rollback)
        self.assertIsNone(self.queue.get_job_by_effect("p", "fx-atomic"))
        self.assertEqual(runtime.snapshot("p")["notes"]["items"], [])
        self.assertEqual(runtime.snapshot("p")["runtime"]["effects"]["fx-atomic"]["state"], "reserved")

        runtime.submit_batch(
            [command, claim], principal=owner,
            transaction_hook=lambda db, results: self.queue.enqueue_send_tx(db, **kwargs),
        )
        self.assertIsNotNone(self.queue.get_job_by_effect("p", "fx-atomic"))
        self.assertEqual(runtime.snapshot("p")["notes"]["items"], ["durable"])
        self.assertEqual(runtime.snapshot("p")["runtime"]["effects"]["fx-atomic"]["state"], "handoff_authorized")

    def _authorized_runtime_job(self, suffix: str) -> tuple[Runtime, LiveCarrierQueue, str]:
        path = Path(self.temp.name) / f"runtime-{suffix}.sqlite3"
        composed = compose_profile(path, enable_live_actions=True,
                                   drive_root=Path(self.temp.name) / f"drive-{suffix}",
                                   artifact_root=Path(self.temp.name) / f"artifacts-{suffix}", clock=self.clock)
        runtime = composed.runtime
        queue = LiveCarrierQueue(path, clock=self.clock)
        owner = {"id": "local-owner", "generation": 1, "role": "owner", "project": "p"}
        def submit(cid: str, kind: str, body: dict[str, object]) -> list[dict[str, object]]:
            command = {"v": 1, "id": cid, "project": "p", "actor": owner["id"], "generation": 1,
                       "kind": kind, "at": self.clock().isoformat(), "body": body}
            return runtime.submit(command, principal=owner)

        submit("grant", "control.grant", {"id": "Q01", "role": "quadron", "generation": 1})
        submit("register", "sessions.register", {
            "agent_id": "Q01", "generation": 1, "transport": "chat", "persistent": False,
            "endpoint_ref": "thread-1", "roles": ["quadron"], "capabilities": ["research"],
            "pool": "default", "challenge_id": "ch-Q01", "challenge": "OK-Q01",
        })
        submit("prove", "sessions.prove", {
            "agent_id": "Q01", "generation": 1, "challenge_id": "ch-Q01", "response": "OK-Q01",
            "identity": "Q01", "understood": "ready", "memory": "clean",
        })
        submit("resume", "control.resume", {})
        manifest = harmony.build_context_manifest(runtime.snapshot("p"), agent_id="Q01", dispatch_kind="task")
        did, effect_id, marker = f"d-{suffix}", f"fx-{suffix}", f"QUAD-END-{suffix}"
        submit("open", "dispatch.open", {
            "dispatch_id": did, "dispatch_kind": "task", "agent_id": "Q01", "generation": 1,
            "endpoint_ref": "thread-1", "role": "quadron", "route": "carrier_queue", "family": "research",
            "marker": marker, "effect_id": effect_id, "prompt_chars": 1, "context": {},
            "context_manifest": manifest, "deadline_s": 60,
        })
        at = self.clock().isoformat()
        lease = (self.clock() + timedelta(minutes=5)).isoformat()
        commands = [
            {"v": 1, "id": "reserve-" + suffix, "project": "p", "actor": owner["id"], "generation": 1,
             "kind": "runtime.effect.reserve", "at": at,
             "body": {"effect_id": effect_id, "epoch": 1, "claimant": owner["id"], "generation": 1, "lease_until": lease}},
            {"v": 1, "id": "claim-" + suffix, "project": "p", "actor": owner["id"], "generation": 1,
             "kind": "runtime.effect.claim", "at": at, "body": {"effect_id": effect_id, "epoch": 1}},
        ]
        runtime.submit_batch(commands, principal=owner, transaction_hook=lambda db, results: queue.enqueue_send_tx(
            db, project="p", effect_id=effect_id, delivery_id=did, recipient="Q01", generation=1,
            endpoint_ref="thread-1", marker=marker, message_text="wire", trace_id="trace-1"))
        return runtime, queue, did

    def test_send_preflight_observes_cross_process_stop_before_claim(self) -> None:
        runtime, queue, delivery_id = self._authorized_runtime_job("stop")
        stopper = Runtime(runtime.db_path, runtime.domains, clock=self.clock)
        owner = {"id": "local-owner", "generation": 1, "role": "owner", "project": "p"}
        stopper.submit({"v": 1, "id": "stop-from-other-runtime", "project": "p", "actor": owner["id"],
                        "generation": 1, "kind": "control.stop", "at": self.clock().isoformat(), "body": {}},
                       principal=owner)
        self.assertIsNone(queue.claim_next("p", carrier_id="Carrier-B"))
        self.assertEqual(queue.get_job_by_effect("p", "fx-stop")["state"], "queued")

    def test_send_preflight_rejects_stale_context_and_bare_queue_jobs(self) -> None:
        runtime, queue, _ = self._authorized_runtime_job("stale")
        owner = {"id": "local-owner", "generation": 1, "role": "owner", "project": "p"}
        runtime.submit({"v": 1, "id": "objective-change", "project": "p", "actor": owner["id"], "generation": 1,
                        "kind": "control.set_objective", "at": self.clock().isoformat(),
                        "body": {"objective": "revised objective"}}, principal=owner)
        self.assertIsNone(queue.claim_next("p", carrier_id="Carrier-B"))
        self.assertEqual(queue.get_job_by_effect("p", "fx-stale")["state"], "rejected_not_sent")

        bare = LiveCarrierQueue(Path(self.temp.name) / "bare.sqlite3", clock=self.clock)
        bare.enqueue_send(project="p", effect_id="fx-bare", delivery_id="d-bare", recipient="Q01",
                          generation=1, endpoint_ref="thread-1", marker="M", message_text="untrusted")
        self.assertIsNone(bare.claim_next("p", carrier_id="Carrier-B"))


if __name__ == "__main__":
    unittest.main()
