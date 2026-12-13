from __future__ import annotations

import unittest

from quad_brain import scheduling, signals


T0 = "2026-12-08T10:00:00+00:00"
REF = {"id": "receipt-1", "sha256": "b" * 64, "size": 44, "project": "p1"}


def command(kind, *, command_id="c1", actor="scheduler", generation=1, project="p1", at=T0, body=None):
    return {
        "v": 1, "id": command_id, "project": project, "actor": actor, "generation": generation,
        "kind": kind, "at": at, "body": body or {},
    }


def apply_events(module, state, events, *, project="p1", first_seq=1):
    seq = first_seq
    for item in events:
        state = module.reduce(state, {
            "v": 1, "seq": seq, "project": project, "command_id": f"event-{seq}",
            "actor": "runtime", "generation": 1, "at": T0,
            "kind": item["kind"], "body": item["body"],
        })
        seq += 1
    return state


def agent(agent_id, *, verified=True, state="ready", generation=1, pool="GPT", **extra):
    return {
        "id": agent_id, "generation": generation, "state": state, "verified": verified,
        "capabilities": ["research"], "pool": pool, "endpoint_ref": f"local:{agent_id}",
        **extra,
    }


def published_signals():
    state = {}
    first = signals.decide({}, command("signals.publish", command_id="bg", actor="sender", body={
        "message_id": "m-bg", "kind": "background", "recipients": ["A"], "body": "background task",
    }))
    state = apply_events(signals, state, first)
    second = signals.decide({"signals": state}, command("signals.publish", command_id="progress", actor="sender", body={
        "message_id": "m-progress", "kind": "progress", "recipients": ["B"], "body": "high priority update",
    }))
    return apply_events(signals, state, second, first_seq=3)


def pool_sample(state, *, remaining=2, at=T0):
    event = scheduling.decide({"scheduling": state}, command(
        "scheduling.sample", body={"pools": {"GPT": {"remaining_units": remaining}}, "known_pools": ["GPT"]}, at=at,
    ))
    return apply_events(scheduling, state, event)


class SchedulingTests(unittest.TestCase):
    def test_absent_and_stale_pool_telemetry_are_explicit_and_block_reservation(self):
        view = {"scheduling": {}, "sessions": {"agents": {"A": agent("A")}}}
        absent = scheduling.decide(view, command("scheduling.reserve", body={"pool": "GPT", "agent_id": "A"}))
        self.assertEqual(absent[0]["body"]["telemetry_state"], "absent")
        self.assertEqual(absent[0]["body"]["reason"], "pool_telemetry_absent")
        state = pool_sample({})
        stale_at = "2026-12-08T10:10:00+00:00"
        stale_view = {"scheduling": state, "sessions": {"agents": {"A": agent("A")}}}
        stale = scheduling.decide(stale_view, command(
            "scheduling.reserve", at=stale_at, body={"pool": "GPT", "agent_id": "A"},
        ))
        self.assertEqual(stale[0]["body"]["telemetry_state"], "stale")
        self.assertEqual(stale[0]["body"]["reason"], "pool_telemetry_stale")

    def test_older_manual_window_observation_cannot_replace_newer_quota(self):
        first = scheduling.decide({"scheduling": {}}, command("scheduling.sample", command_id="new", body={
            "pools": {"GPT": {"remaining_units": 80, "window": "5h", "observed_at": T0}},
        }))
        state = apply_events(scheduling, {}, first)
        older = scheduling.decide({"scheduling": state}, command(
            "scheduling.sample", command_id="old", at="2026-12-08T10:10:00+00:00", body={
                "pools": {"GPT": {"remaining_units": 10, "window": "5h", "observed_at": "2026-12-08T09:00:00+00:00"}},
            },
        ))
        self.assertEqual(older, [])
        self.assertEqual(state["pools"]["GPT"]["windows"]["5h"]["remaining_units"], 80)

    def test_reservations_share_pool_headroom_and_choose_progress_before_background(self):
        signal_state = published_signals()
        state = pool_sample({}, remaining=2)
        view = {
            "scheduling": state, "signals": signal_state,
            "sessions": {"agents": {"A": agent("A"), "B": agent("B")}},
            "control": {"epoch": 3},
        }
        first = scheduling.decide(view, command("scheduling.reserve", command_id="reserve-progress", body={
            "pool": "GPT", "units": 1, "epoch": 3,
        }))
        self.assertEqual(first[0]["body"]["delivery_id"], "m-progress:B")
        state = apply_events(scheduling, state, first, first_seq=2)
        second_view = {**view, "scheduling": state}
        second = scheduling.decide(second_view, command("scheduling.reserve", command_id="reserve-bg", body={
            "pool": "GPT", "units": 1.1, "delivery_id": "m-bg:A", "epoch": 3,
        }))
        self.assertEqual(second[0]["kind"], "scheduling.reservation_deferred")
        self.assertEqual(second[0]["body"]["reason"], "shared_pool_headroom_reserved")

    def test_ageing_eventually_serves_background_work_after_progress_burst(self):
        signals_state = {}
        background = signals.decide({}, command("signals.publish", command_id="old-bg", actor="sender", body={
            "message_id": "old-bg", "kind": "background", "recipients": ["A"], "body": "old task",
        }))
        signals_state = apply_events(signals, signals_state, background)
        progress = signals.decide({"signals": signals_state}, command(
            "signals.publish", command_id="new-progress", actor="sender", at="2026-12-08T11:25:00+00:00",
            body={"message_id": "new-progress", "kind": "progress", "recipients": ["B"], "body": "new update"},
        ))
        signals_state = apply_events(signals, signals_state, progress, first_seq=3)
        sample_at = "2026-12-08T11:25:00+00:00"
        scheduling_state = pool_sample({}, remaining=2, at=sample_at)
        view = {
            "signals": signals_state, "scheduling": scheduling_state,
            "sessions": {"agents": {"A": agent("A"), "B": agent("B")}},
        }
        reserve = scheduling.decide(view, command(
            "scheduling.reserve", command_id="aged-reserve", at=sample_at,
            body={"pool": "GPT", "units": 1},
        ))
        self.assertEqual(reserve[0]["body"]["delivery_id"], "old-bg:A")
        self.assertEqual(reserve[0]["body"]["effective_priority"], 95)

    def test_expired_reservation_can_be_replaced_and_renewal_is_fenced(self):
        signal_state = published_signals()
        state = pool_sample({}, remaining=3)
        view = {"scheduling": state, "signals": signal_state,
                "sessions": {"agents": {"A": agent("A")}}, "control": {"epoch": 0}}
        reserved = scheduling.decide(view, command("scheduling.reserve", command_id="r1", body={
            "pool": "GPT", "units": 1, "agent_id": "A", "lease_seconds": 30,
        }))
        state = apply_events(scheduling, state, reserved, first_seq=2)
        effect_id = reserved[0]["body"]["effect_id"]
        token = reserved[0]["body"]["lease_token"]
        renewed = scheduling.decide({"scheduling": state}, command("scheduling.renew", command_id="renew", body={
            "effect_id": effect_id, "lease_token": token, "lease_seconds": 60,
        }, at="2026-12-08T10:00:10+00:00"))
        state = apply_events(scheduling, state, renewed, first_seq=3)
        with self.assertRaises(PermissionError):
            scheduling.decide({"scheduling": state}, command("scheduling.renew", command_id="bad", generation=2,
                                                              body={"effect_id": effect_id, "lease_token": token}))
        replacement = scheduling.decide({"scheduling": state, "signals": signal_state,
                                         "sessions": view["sessions"]},
                                        command("scheduling.reserve", command_id="r2", at="2026-12-08T10:02:00+00:00",
                                                body={"pool": "GPT", "units": 1, "agent_id": "A"}))
        self.assertEqual(replacement[0]["kind"], "scheduling.reserved")

    def test_ambiguous_handoff_requires_evidence_before_replay(self):
        state = pool_sample({}, remaining=4)
        view = {"scheduling": state, "sessions": {"agents": {"A": agent("A")}}, "control": {"epoch": 1}}
        reserved = scheduling.decide(view, command("scheduling.reserve", command_id="effect-1", body={
            "pool": "GPT", "units": 1, "agent_id": "A", "epoch": 1,
        }))
        state = apply_events(scheduling, state, reserved, first_seq=2)
        effect_id = reserved[0]["body"]["effect_id"]
        claim = {
            "effect_id": effect_id, "epoch": 1, "claimant_generation": 1,
            "agent_id": "A", "agent_generation": 1,
        }
        claimed = scheduling.decide({"scheduling": state}, command("scheduling.report", command_id="claim", body={
            "effect_id": effect_id, "outcome": "handoff_claimed", "claim": claim,
        }))
        state = apply_events(scheduling, state, claimed, first_seq=3)
        ambiguous = scheduling.decide({"scheduling": state}, command("scheduling.report", command_id="uncertain", body={
            "effect_id": effect_id, "outcome": "ambiguous", "detail": "provider call timed out",
        }))
        state = apply_events(scheduling, state, ambiguous, first_seq=4)
        with self.assertRaises(ValueError):
            scheduling.decide({"scheduling": state}, command("scheduling.report", command_id="unsafe-retry", body={
                "effect_id": effect_id, "outcome": "not_received",
            }))
        not_received = scheduling.decide({"scheduling": state}, command("scheduling.report", command_id="proof", body={
            "effect_id": effect_id, "outcome": "not_received",
            "evidence": {"source": "recipient", "outcome": "not_received", "reference": REF},
        }))
        state = apply_events(scheduling, state, not_received, first_seq=5)
        self.assertEqual(state["reservations"][effect_id]["state"], "retryable")

    def test_confirmed_handoff_stays_charged_against_last_pool_sample(self):
        state = pool_sample({}, remaining=2)
        sessions = {"agents": {"A": agent("A"), "B": agent("B")}}
        reserved = scheduling.decide({"scheduling": state, "sessions": sessions},
                                     command("scheduling.reserve", command_id="effect-charge", body={
                                         "pool": "GPT", "units": 1, "agent_id": "A",
                                     }))
        state = apply_events(scheduling, state, reserved, first_seq=2)
        effect_id = reserved[0]["body"]["effect_id"]
        claim = {
            "effect_id": effect_id, "epoch": 0, "claimant_generation": 1,
            "agent_id": "A", "agent_generation": 1,
        }
        claimed = scheduling.decide({"scheduling": state}, command("scheduling.report", command_id="claim", body={
            "effect_id": effect_id, "outcome": "handoff_claimed", "claim": claim,
        }))
        state = apply_events(scheduling, state, claimed, first_seq=3)
        handed_off = scheduling.decide({"scheduling": state}, command("scheduling.report", command_id="sent", body={
            "effect_id": effect_id, "outcome": "handed_off",
            "evidence": {"source": "provider", "outcome": "sent", "reference": REF},
        }))
        state = apply_events(scheduling, state, handed_off, first_seq=4)
        next_reservation = scheduling.decide({
            "scheduling": state, "sessions": sessions,
        }, command("scheduling.reserve", command_id="effect-next", body={
            "pool": "GPT", "units": 1.1, "agent_id": "B",
        }))
        self.assertEqual(next_reservation[0]["kind"], "scheduling.reservation_deferred")
        self.assertEqual(next_reservation[0]["body"]["reason"], "shared_pool_headroom_reserved")

    def test_wake_selects_one_verified_healthy_recipient_and_obeys_cooldown(self):
        state = published_signals()
        view = {
            "signals": state,
            "sessions": {"agents": {
                "A": agent("A", verified=False),
                "B": agent("B", verified=True, last_seen_at=T0),
            }},
            "scheduling": {},
        }
        wake = scheduling.decide(view, command("scheduling.wake", command_id="wake-1"))
        self.assertEqual(len(wake), 1)
        self.assertEqual(wake[0]["kind"], "scheduling.wake_selected")
        self.assertEqual(wake[0]["body"]["target"], "B")
        self.assertEqual(wake[0]["body"]["pool_telemetry_state"], "absent")
        state = apply_events(scheduling, {}, wake)
        deferred = scheduling.decide({**view, "scheduling": state},
                                     command("scheduling.wake", command_id="wake-2",
                                             at="2026-12-08T10:00:01+00:00"))
        self.assertEqual(deferred[0]["kind"], "scheduling.wake_deferred")


if __name__ == "__main__":
    unittest.main()
