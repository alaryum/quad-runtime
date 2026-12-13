from __future__ import annotations

import threading
import unittest
import uuid
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quad_brain.runtime import Runtime
from quad_brain import scheduling


NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
AT = "2026-12-08T12:00:00+00:00"
LEASE = "2026-12-08T12:10:00+00:00"


class Notes:
    @staticmethod
    def initial_state() -> dict[str, Any]:
        return {"observations": []}

    @staticmethod
    def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
        del view
        return [{"kind": "observed", "body": {"text": command["body"]["text"]}}]

    @staticmethod
    def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
        return {"observations": [*state.get("observations", []), event["body"]["text"]]}


class FlakyProjection:
    fail = True

    @staticmethod
    def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
        del view
        return [{"kind": "recorded", "body": {"value": command["body"]["value"]}}]

    def reduce(self, state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
        del state, event
        if self.fail:
            raise RuntimeError("injected reducer failure")
        return {"saved": True}


class RuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db_path = Path(__file__).resolve().parents[2] / f".quad-brain-runtime-{uuid.uuid4().hex}.sqlite3"
        self.addCleanup(self._remove_db_files)
        self.runtime = Runtime(self.db_path, {"notes": Notes}, clock=lambda: NOW)
        self.owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": "alpha"}
        self.worker = {"id": "worker-1", "generation": 2, "role": "researcher", "project": "alpha"}

    def _remove_db_files(self) -> None:
        for path in (self.db_path, Path(f"{self.db_path}-wal"), Path(f"{self.db_path}-shm")):
            path.unlink(missing_ok=True)

    @staticmethod
    def command(principal: dict[str, Any], command_id: str, kind: str, body: dict[str, Any], *, project: str | None = None) -> dict[str, Any]:
        return {
            "v": 1,
            "id": command_id,
            "project": project or principal["project"],
            "actor": principal["id"],
            "generation": principal["generation"],
            "kind": kind,
            "at": AT,
            "body": body,
        }

    def submit(self, principal: dict[str, Any], command_id: str, kind: str, body: dict[str, Any]) -> list[dict[str, Any]]:
        return self.runtime.submit(self.command(principal, command_id, kind, body), principal=principal)

    def start_project(self) -> None:
        self.submit(self.owner, "grant-worker", "control.grant", {
            "id": "worker-1", "role": "researcher", "generation": 2,
        })
        self.submit(self.owner, "resume", "control.resume", {})

    def reserve_effect(self, *, effect_id: str = "fx-1") -> dict[str, Any]:
        return self.submit(self.owner, f"reserve-{effect_id}", "runtime.effect.reserve", {
            "effect_id": effect_id, "epoch": 1, "claimant": "worker-1",
            "generation": 2, "lease_until": LEASE,
        })[0]

    def test_projection_survives_sqlite_restart(self) -> None:
        self.submit(self.owner, "objective", "control.set_objective", {"objective": "Prove the retry invariant"})
        self.start_project()
        before = self.runtime.snapshot("alpha")

        reopened = Runtime(self.db_path, {"notes": Notes}, clock=lambda: NOW)
        self.assertEqual(reopened.snapshot("alpha"), before)
        self.assertEqual(reopened.rebuild("alpha"), before)
        self.assertEqual(before["control"], {
            "mode": "running",
            "epoch": 1,
            # When the project ran (deadlines count running time only).
            "mode_history": [{"mode": "running", "at": before["control"]["mode_history"][0]["at"]}],
            "objective": "Prove the retry invariant",
            "objective_revision": 1,
            # When the objective was set (the progress watchdog's baseline).
            "objective_set_at": before["control"]["objective_set_at"],
            "grants": {"worker-1": {"role": "researcher", "generation": 2}},
        })
        self.assertEqual([event["kind"] for event in reopened.events("alpha")], [
            "control.objective_set", "control.granted", "control.mode_changed",
        ])

    def test_identical_command_retry_replays_saved_events_and_digest_mismatch_fails(self) -> None:
        command = self.command(self.owner, "same-id", "control.set_objective", {"objective": "A stable objective"})
        first = self.runtime.submit(command, principal=self.owner)
        retried = self.runtime.submit(dict(command, principal={"id": "spoofed"}), principal=self.owner)
        self.assertEqual(retried, first)
        self.assertEqual(len(self.runtime.events("alpha")), 1)

        changed = self.command(self.owner, "same-id", "control.set_objective", {"objective": "Changed"})
        with self.assertRaisesRegex(ValueError, "different digest"):
            self.runtime.submit(changed, principal=self.owner)
        self.assertEqual(len(self.runtime.events("alpha")), 1)

    def test_owner_two_window_sample_is_atomic_shared_telemetry_and_enforces_minimum(self) -> None:
        runtime = Runtime(self.db_path, {"scheduling": scheduling}, clock=lambda: NOW)
        owner = {**self.owner, "project": "alpha"}
        for command_id, window, remaining in (("weekly", "weekly", 0), ("five-hour", "5h", 80)):
            command = self.command(owner, command_id, "scheduling.sample", {"pools": {"codex": {
                "remaining_units": remaining, "window": window, "ttl_seconds": 7200,
                "observed_at": AT,
            }}})
            runtime.submit(command, principal=owner)
        shared = runtime.shared_pool_snapshot("codex")["codex"]
        self.assertEqual(shared["telemetry_state"], "fresh")
        self.assertEqual(shared["remaining_units"], 0)
        self.assertEqual(shared["windows"]["5h"]["remaining_units"], 80)
        self.assertEqual(shared["windows"]["weekly"]["remaining_units"], 0)
        blocked = runtime.reserve_shared_pool("codex", project="beta", hold_id="beta-hold", units=1,
                                              lease_until="2026-12-08T12:10:00+00:00")
        self.assertFalse(blocked["reserved"])
        self.assertEqual(blocked["reason"], "shared_pool_headroom_exhausted")

    def test_stale_shared_window_observation_is_ignored(self) -> None:
        self.runtime.record_shared_pool_sample("codex", remaining_units=80, observed_at=AT,
                                               ttl_seconds=7200, window="5h")
        result = self.runtime.record_shared_pool_sample("codex", remaining_units=0,
                                                        observed_at="2026-12-08T11:00:00+00:00",
                                                        ttl_seconds=7200, window="5h")
        self.assertEqual(result["ignored"], "older_observation")
        self.assertEqual(self.runtime.shared_pool_snapshot("codex")["codex"]["remaining_units"], 80)

    def test_legacy_quota_reports_use_their_original_sequence(self) -> None:
        runtime = Runtime(self.db_path, {"scheduling": scheduling}, clock=lambda: NOW)
        runtime.record_shared_pool_sample("codex", remaining_units=5, observed_at=AT, ttl_seconds=300)
        state = {"pools": {"codex": {"seq": 10}}, "reservations": {
            "older": {"pool": "codex", "state": "completed", "units": 1, "seq": 4},
            "newer": {"pool": "codex", "state": "handed_off", "units": 1, "seq": 4, "last_report_seq": 11},
        }}
        with runtime._transaction() as db:
            db.execute("INSERT INTO projects(id,created_at) VALUES(?,?)", ("alpha", AT))
            db.execute("INSERT INTO projections(project,domain,state_json,updated_seq) VALUES(?,?,?,?)",
                       ("alpha", "scheduling", json.dumps(state), 11))
        held = runtime.snapshot_with_quota("beta")["scheduling"]["profile_reservations"]
        self.assertEqual(held["alpha:older"]["pool_sample_version"], 0)
        self.assertEqual(held["alpha:newer"]["pool_sample_version"], 1)

    def test_profile_reservations_block_other_project_and_keep_terminal_lifecycle(self) -> None:
        from datetime import timedelta
        from quad_brain import sessions

        current = [NOW]
        runtime = Runtime(self.db_path, {"scheduling": scheduling, "sessions": sessions}, clock=lambda: current[0])
        owner_a = {"id": "owner-a", "generation": 1, "role": "owner", "project": "alpha"}
        owner_b = {"id": "owner-b", "generation": 1, "role": "owner", "project": "beta"}

        def seed(project: str, agent_id: str) -> None:
            scheduler_state = scheduling._empty_state()
            scheduler_state["project"] = project
            session_state = {"project": project, "agents": {agent_id: {
                "id": agent_id, "agent_id": agent_id, "generation": 1, "state": "ready",
                "verified": True, "readiness": "verified", "readiness_level": "ready",
                "reachability": "reachable", "activity": "idle", "endpoint_ref": f"local:{agent_id}",
                "capabilities": ["research"], "pool": "codex", "max_concurrent": 1,
            }}}
            with runtime._transaction() as db:
                db.execute("INSERT OR IGNORE INTO projects(id,created_at) VALUES(?,?)", (project, AT))
                for domain, state in (("scheduling", scheduler_state), ("sessions", session_state)):
                    db.execute("INSERT OR REPLACE INTO projections(project,domain,state_json,updated_seq) VALUES(?,?,?,0)",
                               (project, domain, json.dumps(state)))

        def submit(owner: dict[str, Any], command_id: str, kind: str, body: dict[str, Any], at: str = AT):
            return runtime.submit({**self.command(owner, command_id, kind, body), "at": at}, principal=owner)

        seed("alpha", "A")
        seed("beta", "B")
        runtime.record_shared_pool_sample("codex", remaining_units=80, observed_at=AT, ttl_seconds=300,
                                          window="5h", reset_at="2026-12-08T17:00:00+00:00")
        runtime.record_shared_pool_sample("codex", remaining_units=1, observed_at=AT, ttl_seconds=300,
                                          window="weekly", reset_at="2026-12-15T12:00:00+00:00")
        first = submit(owner_a, "reserve-a", "scheduling.reserve", {"effect_id": "a-fx", "pool": "codex", "units": 1, "agent_id": "A"})
        self.assertEqual(first[0]["kind"], "scheduling.reserved")
        self.assertEqual(first[0]["body"]["pool_sample_version"], 2)
        blocked = submit(owner_b, "reserve-b", "scheduling.reserve", {"effect_id": "b-fx", "pool": "codex", "units": 1, "agent_id": "B"})
        self.assertEqual(blocked[0]["body"]["reason"], "shared_pool_headroom_reserved")

        claim = {"effect_id": "a-fx", "epoch": 0, "claimant_generation": 1, "agent_id": "A", "agent_generation": 1}
        submit(owner_a, "claim-a", "scheduling.report", {"effect_id": "a-fx", "outcome": "handoff_claimed", "claim": claim})
        evidence = {"source": "provider", "outcome": "sent", "reference": {
            "id": "sent-a", "project": "alpha", "sha256": "a" * 64, "size": 1,
        }}
        submit(owner_a, "sent-a", "scheduling.report", {"effect_id": "a-fx", "outcome": "handed_off", "evidence": evidence})
        blocked_terminal = submit(owner_b, "reserve-b2", "scheduling.reserve", {
            "effect_id": "b-fx2", "pool": "codex", "units": 1, "agent_id": "B",
        })
        self.assertEqual(blocked_terminal[0]["body"]["reason"], "shared_pool_headroom_reserved")

        current[0] = NOW + timedelta(seconds=30)
        refreshed_at = current[0].isoformat()
        runtime.record_shared_pool_sample("codex", remaining_units=79, observed_at=refreshed_at,
                                          ttl_seconds=300, window="5h")
        blocked_batch = runtime.submit_batch(
            [{**self.command(owner_b, "reserve-b-batch", "scheduling.reserve", {
                "effect_id": "b-fx-batch", "pool": "codex", "units": 1, "agent_id": "B",
            }), "at": refreshed_at}], principal=owner_b,
        )
        self.assertEqual(blocked_batch[0][0]["body"]["reason"], "shared_pool_headroom_reserved")
        runtime.record_shared_pool_sample("codex", remaining_units=1, observed_at=refreshed_at,
                                          ttl_seconds=300, window="weekly")
        after_refresh = submit(owner_b, "reserve-b3", "scheduling.reserve", {
            "effect_id": "b-fx3", "pool": "codex", "units": 1, "agent_id": "B",
        }, refreshed_at)
        self.assertEqual(after_refresh[0]["kind"], "scheduling.reserved")

    def test_weekly_only_switch_replaces_prior_profile_windows(self) -> None:
        runtime = Runtime(self.db_path, {"scheduling": scheduling}, clock=lambda: NOW)
        owner = {"id": "owner", "generation": 1, "role": "owner", "project": "alpha"}
        runtime.record_shared_pool_sample("codex", remaining_units=0, observed_at=AT, window="5h")
        sample = self.command(owner, "weekly-only", "scheduling.sample", {"pools": {
            "codex": {"remaining_units": 75, "window": "weekly", "replace_windows": True},
        }})
        runtime.submit_batch([sample], principal=owner)
        view = runtime.shared_pool_snapshot("codex")["codex"]
        self.assertEqual(set(view["windows"]), {"weekly"})
        self.assertEqual(view["remaining_units"], 75)
        delayed = runtime.record_shared_pool_sample("codex", remaining_units=0, observed_at=AT, window="5h")
        self.assertEqual(delayed["ignored"], "discarded_window_observation")

        agent = {"id": "Q1", "generation": 1, "role": "quadron", "project": "alpha"}
        runtime.submit(self.command(owner, "grant-q", "control.grant", {
            "id": "Q1", "generation": 1, "role": "quadron",
        }), principal=owner)
        with self.assertRaises(PermissionError):
            runtime.submit(self.command(agent, "quota-q", "scheduling.sample", sample["body"]), principal=agent)

    def test_weekly_pace_requires_two_readings_in_same_reset_window(self) -> None:
        now = [NOW]
        runtime = Runtime(self.db_path, {"scheduling": scheduling}, clock=lambda: now[0])
        reset = (NOW + timedelta(days=7)).isoformat()
        runtime.record_shared_pool_sample("codex", remaining_units=90, window="weekly", reset_at=reset)
        self.assertNotIn("pace", runtime.shared_pool_snapshot("codex")["codex"]["windows"]["weekly"])
        now[0] += timedelta(hours=2)
        runtime.record_shared_pool_sample("codex", remaining_units=86, window="weekly", reset_at=reset)
        view = runtime.snapshot_with_quota("alpha")
        pace = view["scheduling"]["pools"]["codex"]["windows"]["weekly"]["pace"]
        self.assertEqual(pace["observed_units_per_hour"], 2)
        self.assertGreater(pace["pressure_ratio"], 1)
        self.assertEqual(runtime.shared_pool_snapshot("codex")["codex"]["windows"]["weekly"]["pace"], pace)
        now[0] += timedelta(seconds=1)
        runtime.record_shared_pool_sample("codex", remaining_units=100, window="weekly",
                                          reset_at=(NOW + timedelta(days=8)).isoformat())
        self.assertNotIn("pace", runtime.snapshot_with_quota("alpha")["scheduling"]["pools"]["codex"]["windows"]["weekly"])

    def test_profile_quota_fresh_stale_and_reset_states_gate_reservations(self) -> None:
        runtime = Runtime(self.db_path, {"scheduling": scheduling}, clock=lambda: NOW)
        owner = {"id": "owner", "generation": 1, "role": "owner", "project": "alpha"}

        def reserve(command_id: str) -> dict[str, Any]:
            return runtime.submit(self.command(owner, command_id, "scheduling.reserve", {
                "effect_id": command_id, "pool": "codex", "units": 1,
            }), principal=owner)[0]

        runtime.record_shared_pool_sample("codex", remaining_units=80, observed_at=AT, ttl_seconds=300,
                                          window="5h", reset_at="2026-12-08T12:01:00+00:00")
        runtime.record_shared_pool_sample("codex", remaining_units=0, observed_at=AT, ttl_seconds=300,
                                          window="weekly", reset_at="2026-12-15T12:00:00+00:00")
        fresh_zero = reserve("fresh-zero")
        self.assertEqual(fresh_zero["kind"], "scheduling.reservation_deferred")
        self.assertEqual(fresh_zero["body"]["telemetry_state"], "fresh")

        runtime.record_shared_pool_sample("codex", remaining_units=80, observed_at=AT, ttl_seconds=30,
                                          window="5h", reset_at="2026-12-08T12:01:00+00:00")
        # A known exhausted window still binds until its documented reset.
        current = [NOW]
        stale_runtime = Runtime(self.db_path, {"scheduling": scheduling}, clock=lambda: current[0])
        current[0] = NOW + timedelta(minutes=6)
        stale_command = self.command(owner, "stale", "scheduling.reserve", {
            "effect_id": "stale", "pool": "codex", "units": 1,
        })
        stale_command["at"] = "2026-12-08T12:06:00+00:00"
        stale = stale_runtime.submit(stale_command, principal=owner)[0]
        self.assertEqual(stale["body"]["telemetry_state"], "exhausted")
        self.assertEqual(scheduling.pool_headroom(stale_runtime.snapshot_with_quota("alpha"), "codex", current[0]), 0)

        current[0] = NOW
        reset_runtime = Runtime(self.db_path, {"scheduling": scheduling}, clock=lambda: current[0])
        reset_runtime.record_shared_pool_sample("reset-pool", remaining_units=50, observed_at=AT,
                                                ttl_seconds=300, window="5h",
                                                reset_at="2026-12-08T11:59:00+00:00")
        reset = reset_runtime.submit(self.command(owner, "reset", "scheduling.reserve", {
            "effect_id": "reset", "pool": "reset-pool", "units": 1,
        }), principal=owner)[0]
        self.assertEqual(reset["body"]["telemetry_state"], "stale")

    def test_domain_failure_rolls_back_event_projection_and_command_key(self) -> None:
        domain = FlakyProjection()
        runtime = Runtime(self.db_path, {"flaky": domain}, clock=lambda: NOW)
        command = self.command(self.owner, "retry-after-rollback", "flaky.write", {"value": 7})
        with self.assertRaisesRegex(RuntimeError, "injected reducer"):
            runtime.submit(command, principal=self.owner)
        self.assertEqual(runtime.events("alpha"), [])
        self.assertEqual(runtime.snapshot("alpha")["flaky"], {})

        domain.fail = False
        events = runtime.submit(command, principal=self.owner)
        self.assertEqual([event["kind"] for event in events], ["flaky.recorded"])
        self.assertEqual(runtime.snapshot("alpha")["flaky"], {"saved": True})

    def test_project_scope_generation_and_owner_authority(self) -> None:
        self.start_project()
        with self.assertRaisesRegex(ValueError, "non-owner role"):
            self.submit(self.owner, "cannot-grant-owner", "control.grant", {
                "id": "escalated", "role": " owner ", "generation": 1,
            })
        with self.assertRaisesRegex(PermissionError, "not authorized for this project"):
            self.runtime.submit(
                self.command(self.owner, "cross-project", "control.set_objective", {"objective": "wrong"}, project="beta"),
                principal=self.owner,
            )
        stale_worker = {**self.worker, "generation": 1}
        with self.assertRaisesRegex(PermissionError, "actor and generation"):
            self.runtime.submit(self.command(stale_worker, "stale-fields", "notes.observe", {"text": "x"}), principal=self.worker)
        with self.assertRaisesRegex(PermissionError, "grant"):
            stale = {**self.worker, "generation": 3}
            self.runtime.submit(self.command(stale, "stale-grant", "notes.observe", {"text": "x"}), principal=stale)
        with self.assertRaisesRegex(PermissionError, "owner authority"):
            self.submit(self.worker, "worker-control", "control.stop", {})

        beta_owner = {"id": "owner-2", "generation": 1, "role": "owner", "project": "beta"}
        self.runtime.submit(
            self.command(beta_owner, "objective", "control.set_objective", {"objective": "Beta only"}),
            principal=beta_owner,
        )
        self.assertEqual(self.runtime.snapshot("beta")["control"]["objective"], "Beta only")
        self.assertEqual(self.runtime.snapshot("alpha")["control"]["objective"], "")
        alpha_events = self.runtime.events("alpha")
        beta_events = self.runtime.events("beta")
        self.assertTrue(all(event["project"] == "alpha" for event in alpha_events))
        self.assertEqual([event["project"] for event in beta_events], ["beta"])

    def test_stop_blocks_new_effects_but_allows_observation_application(self) -> None:
        self.start_project()
        self.reserve_effect()
        permit = self.runtime.claim_effect("alpha", "fx-1", epoch=1, principal=self.worker)
        self.assertEqual(permit["state"], "handoff_authorized")
        with self.assertRaisesRegex(PermissionError, "already consumed"):
            self.runtime.claim_effect("alpha", "fx-1", epoch=1, principal=self.worker)

        self.submit(self.owner, "stop", "control.stop", {})
        with self.assertRaisesRegex(PermissionError, "not running"):
            self.submit(self.owner, "reserve-after-stop", "runtime.effect.reserve", {
                "effect_id": "fx-2", "epoch": 1, "claimant": "worker-1",
                "generation": 2, "lease_until": LEASE,
            })
        # This records a previously crossed handoff boundary. It does not authorize another effect.
        self.submit(self.worker, "provider-observation", "runtime.effect.observe", {
            "effect_id": "fx-1", "outcome": "handed_off",
            "evidence": {"source": "test-double", "reference": "receipt-1"},
        })
        self.submit(self.worker, "science-observation", "notes.observe", {"text": "counterexample survived STOP"})
        snapshot = self.runtime.snapshot("alpha")
        self.assertEqual(snapshot["control"]["mode"], "stopped")
        self.assertEqual(snapshot["runtime"]["effects"]["fx-1"]["state"], "handed_off")
        self.assertEqual(snapshot["notes"]["observations"], ["counterexample survived STOP"])

    def test_project_effect_scope_and_claimant_generation(self) -> None:
        self.start_project()
        self.reserve_effect()
        other_project_owner = {"id": "owner-2", "generation": 1, "role": "owner", "project": "beta"}
        with self.assertRaisesRegex(PermissionError, "not authorized for this project"):
            self.runtime.claim_effect("alpha", "fx-1", epoch=1, principal=other_project_owner)
        with self.assertRaisesRegex(PermissionError, "project grant"):
            self.runtime.claim_effect("alpha", "fx-1", epoch=1, principal={**self.worker, "generation": 3})
        self.assertEqual(self.runtime.snapshot("alpha")["runtime"]["effects"]["fx-1"]["state"], "reserved")

    def test_stop_and_claim_race_respects_sqlite_commit_order(self) -> None:
        self.start_project()
        self.reserve_effect()
        claim_runtime = Runtime(self.db_path, {"notes": Notes}, clock=lambda: NOW)
        gate = threading.Barrier(3)
        result: dict[str, Any] = {}

        def claim() -> None:
            gate.wait()
            try:
                result["claim"] = claim_runtime.claim_effect("alpha", "fx-1", epoch=1, principal=self.worker)
            except Exception as exc:  # capture the competing transaction result for assertions
                result["claim_error"] = exc

        def stop() -> None:
            gate.wait()
            try:
                result["stop"] = self.submit(self.owner, "racing-stop", "control.stop", {})
            except Exception as exc:
                result["stop_error"] = exc

        threads = [threading.Thread(target=claim), threading.Thread(target=stop)]
        for thread in threads:
            thread.start()
        gate.wait()
        for thread in threads:
            thread.join(timeout=5)
        self.assertTrue(all(not thread.is_alive() for thread in threads), "race workers did not finish")
        self.assertNotIn("stop_error", result)

        events = self.runtime.events("alpha")
        by_kind = {event["kind"]: event["seq"] for event in events}
        self.assertIn("control.mode_changed", by_kind)
        if "claim" in result:
            self.assertEqual(result["claim"]["state"], "handoff_authorized")
            self.assertLess(by_kind["runtime.effect_handoff_authorized"], by_kind["control.mode_changed"])
            self.assertEqual(self.runtime.snapshot("alpha")["runtime"]["effects"]["fx-1"]["state"], "handoff_authorized")
        else:
            self.assertIsInstance(result.get("claim_error"), PermissionError)
            self.assertEqual(self.runtime.snapshot("alpha")["runtime"]["effects"]["fx-1"]["state"], "reserved")
            self.assertNotIn("runtime.effect_handoff_authorized", by_kind)


if __name__ == "__main__":
    unittest.main()
