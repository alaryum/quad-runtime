"""Tests for quad_brain.procedures, quad_brain.carrier, and quad_brain.rotation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
from typing import Any

import pytest

from quad_brain import artifacts, knowledge, procedures, research, rotation, sessions, signals
from quad_brain.adapters.fakes import FakeChatPort, FakeLocalSessionPort
from quad_brain.carrier import CarrierBridge, EndpointBusyError, make_effect_id, render_carrier_action
from quad_brain.runtime import Runtime


PROJECT = "proj-alpha"
BASE_TIME = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


class ManualClock:
    def __init__(self, start: datetime = BASE_TIME) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> None:
        self.current = self.current + timedelta(seconds=seconds)


def _cmd(
    principal: dict[str, Any],
    cmd_id: str,
    kind: str,
    body: dict[str, Any],
    *,
    clock: ManualClock,
) -> dict[str, Any]:
    return {
        "v": 1,
        "id": cmd_id,
        "project": principal["project"],
        "actor": principal["id"],
        "generation": principal["generation"],
        "kind": kind,
        "at": clock().isoformat(timespec="microseconds"),
        "body": body,
    }


def _build_runtime(tmp_path: Path, clock: ManualClock) -> tuple[Runtime, dict[str, Any]]:
    db_path = tmp_path / "quad_brain.sqlite3"
    rt = Runtime(
        db_path,
        {
            "sessions": sessions,
            "signals": signals,
            "research": research,
            "knowledge": knowledge,
            "artifacts": artifacts,
        },
        clock=clock,
    )
    owner = {"id": "owner-1", "generation": 1, "role": "owner", "project": PROJECT}
    rt.submit(_cmd(owner, "obj-1", "control.set_objective", {"objective": "Verify carrier and rotation"}, clock=clock), principal=owner)
    rt.submit(_cmd(owner, "resume-1", "control.resume", {}, clock=clock), principal=owner)
    return rt, owner


def _register_and_prove(
    rt: Runtime,
    owner: dict[str, Any],
    clock: ManualClock,
    *,
    agent_id: str,
    endpoint_ref: str,
    role: str = "researcher",
    capabilities: list[str] | None = None,
    transport: str = "chat",
) -> dict[str, Any]:
    rt.submit(
        _cmd(
            owner,
            f"reg-{agent_id}",
            "sessions.register",
            {
                "agent_id": agent_id,
                "generation": 1,
                "transport": transport,
                "persistent": transport == "local",
                "endpoint_ref": endpoint_ref,
                "roles": [role],
                "capabilities": capabilities or ["derive"],
                "challenge_id": f"ch-{agent_id}-1",
                "challenge": f"TOKEN-{agent_id}-1",
            },
            clock=clock,
        ),
        principal=owner,
    )
    rt.submit(
        _cmd(
            owner,
            f"prove-{agent_id}",
            "sessions.prove",
            {
                "agent_id": agent_id,
                "generation": 1,
                "challenge_id": f"ch-{agent_id}-1",
                "response": f"TOKEN-{agent_id}-1",
                "identity": agent_id,
                "understood": f"{agent_id} ready for {PROJECT}",
                "memory": "clean onboarding",
            },
            clock=clock,
        ),
        principal=owner,
    )
    rt.submit(
        _cmd(
            owner,
            f"grant-{agent_id}",
            "control.grant",
            {"id": agent_id, "role": role, "generation": 1},
            clock=clock,
        ),
        principal=owner,
    )
    return {"id": agent_id, "generation": 1, "role": role, "project": PROJECT}


# ---------------------------------------------------------------------------
# 1. Local Procedures (procedures.py) & K9 Watcher Evidence Tests
# ---------------------------------------------------------------------------


def test_procedures_catalog_declares_all_required_specs() -> None:
    expected = {"send", "observe", "watch", "transfer", "recover", "run_experiment"}
    assert set(procedures.PROCEDURES.keys()) == expected
    for name, spec in procedures.PROCEDURES.items():
        assert spec.name == name
        assert spec.version
        assert spec.required_inputs
        assert spec.required_permissions
        assert spec.lease_seconds > 0
        assert spec.outputs
        assert isinstance(spec.retry_rules, dict) and spec.retry_rules["max_attempts"] >= 1
        assert spec.stop_conditions


def test_validate_procedure_call_dry_run_permissions_and_inputs() -> None:
    carrier = {"id": "carrier-1", "generation": 1, "role": "carrier", "project": PROJECT}
    researcher = {"id": "Q07", "generation": 1, "role": "researcher", "project": PROJECT}

    dry = procedures.validate_procedure_call(
        "send",
        {
            "delivery_id": "msg-1:Q07",
            "recipient": "Q07",
            "recipient_generation": 1,
            "endpoint_ref": "thread-q07",
            "payload_text": "hello Q07",
        },
        principal=carrier,
        dry_run=True,
    )
    assert dry["valid"] is True
    assert dry["authorized"] is True
    assert dry["dry_run"] is True
    assert dry["executed"] is False
    assert dry["plan"]["would_execute"] is True
    assert dry["lease_seconds"] == procedures.PROCEDURES["send"].lease_seconds

    denied = procedures.validate_procedure_call(
        "send",
        {
            "delivery_id": "msg-1:Q07",
            "recipient": "Q07",
            "recipient_generation": 1,
            "endpoint_ref": "thread-q07",
            "payload_text": "hello Q07",
        },
        principal=researcher,
    )
    assert denied["valid"] is False
    assert denied["authorized"] is False

    bad_transfer = procedures.validate_procedure_call(
        "transfer",
        {
            "project": PROJECT,
            "artifact_id": "art-1",
            "source_path": "../escape.bin",
            "target_path": "staged/file.bin",
            "expected_sha256": "not-a-sha",
        },
        principal=carrier,
    )
    assert bad_transfer["valid"] is False
    assert any("expected_sha256" in err for err in bad_transfer["errors"])
    assert any("path traversal" in err for err in bad_transfer["errors"])

    unknown = procedures.validate_procedure_call("nonexistent", {}, principal=carrier)
    assert unknown["valid"] is False


def test_verify_execution_evidence_rejects_false_watch_self_claims_k9() -> None:
    # Agent claims "watcher started" without live pid / observed_event_seq.
    bare_claim = procedures.verify_execution_evidence(
        "watch",
        {"status": "watcher started", "claim": "I launched the listener"},
    )
    assert bare_claim["verified"] is False
    assert bare_claim["reason"] == "unverified_self_claim"

    # Ready file alone is insufficient (K9).
    ready_file_only = procedures.verify_execution_evidence(
        "watch",
        {"pid": 4321, "alive": True, "observed_event_seq": 9, "ready_file_only": True},
    )
    assert ready_file_only["verified"] is False
    assert ready_file_only["reason"] == "unverified_self_claim"

    # Dead process or missing observed_event_seq must also fail.
    dead_proc = procedures.verify_execution_evidence(
        "watch",
        {"pid": 4321, "alive": False, "observed_event_seq": 9},
    )
    assert dead_proc["verified"] is False
    assert dead_proc["reason"] == "unverified_self_claim"

    no_event = procedures.verify_execution_evidence(
        "watch",
        {"pid": 4321, "alive": True},
    )
    assert no_event["verified"] is False
    assert no_event["reason"] == "unverified_self_claim"

    # Valid typed process + runtime event observation succeeds.
    valid_watch = procedures.verify_execution_evidence(
        "watch",
        {"pid": 4321, "alive": True, "observed_event_seq": 14},
    )
    assert valid_watch["verified"] is True
    assert valid_watch["pid"] == 4321
    assert valid_watch["observed_event_seq"] == 14


def test_verify_execution_evidence_send_transfer_observe_recover_experiment() -> None:
    good_sha = hashlib.sha256(b"payload").hexdigest()
    bad_sha = hashlib.sha256(b"other").hexdigest()

    # Send typed receipt never completes a task.
    send_ok = procedures.verify_execution_evidence(
        "send",
        {
            "tool": "send_message_to_thread",
            "effect_id": "fx-1",
            "payload_sha256": good_sha,
            "outcome": "SENT",
        },
    )
    assert send_ok["verified"] is True
    assert send_ok["completes_task"] is False

    send_uncertain = procedures.verify_execution_evidence(
        "send",
        {
            "tool": "send_message_to_thread",
            "effect_id": "fx-2",
            "payload_sha256": good_sha,
            "outcome": "SEND_UNCERTAIN",
        },
    )
    assert send_uncertain["verified"] is False
    assert send_uncertain["reason"] == "uncertain_outcome"
    assert send_uncertain["requires_reconciliation"] is True

    # Transfer checks SHA-256 strictly.
    tx_ok = procedures.verify_execution_evidence(
        "transfer",
        {
            "artifact_id": "art-1",
            "expected_sha256": good_sha,
            "actual_sha256": good_sha,
            "size_bytes": 7,
        },
    )
    assert tx_ok["verified"] is True

    tx_bad = procedures.verify_execution_evidence(
        "transfer",
        {
            "artifact_id": "art-1",
            "expected_sha256": good_sha,
            "actual_sha256": bad_sha,
            "size_bytes": 7,
        },
    )
    assert tx_bad["verified"] is False
    assert tx_bad["reason"] == "sha256_mismatch"

    # Experiment rejects self-claim and nonzero exit, verifies exit_code=0 + hashes.
    exp_claim = procedures.verify_execution_evidence("run_experiment", {"claim": "ran successfully"})
    assert exp_claim["verified"] is False
    assert exp_claim["reason"] == "unverified_self_claim"

    exp_fail = procedures.verify_execution_evidence(
        "run_experiment",
        {
            "command": ["python", "run.py"],
            "exit_code": 2,
            "environment": {"python": "3.12"},
            "output_hashes": {"out.json": good_sha},
        },
    )
    assert exp_fail["verified"] is False
    assert exp_fail["reason"] == "nonzero_exit_code"

    exp_ok = procedures.verify_execution_evidence(
        "run_experiment",
        {
            "command": ["python", "run.py"],
            "exit_code": 0,
            "environment": {"python": "3.12"},
            "output_hashes": {"out.json": good_sha},
        },
    )
    assert exp_ok["verified"] is True

    # Observe & recover typed evidence vs self-claim / still unreachable.
    assert procedures.verify_execution_evidence("observe", {"claim": "read thread"})["reason"] == "unverified_self_claim"
    obs_ok = procedures.verify_execution_evidence(
        "observe",
        {"tool": "read_thread", "endpoint_ref": "thread-q07", "raw_sha256": good_sha},
    )
    assert obs_ok["verified"] is True

    assert procedures.verify_execution_evidence("recover", {"claim": "recovered"})["reason"] == "unverified_self_claim"
    rec_down = procedures.verify_execution_evidence(
        "recover",
        {"agent_id": "Q07", "generation": 1, "claim_id": "cl-1", "probe_tool": "read_thread", "reachability": "disconnected"},
    )
    assert rec_down["verified"] is False
    assert rec_down["reason"] == "endpoint_still_unreachable"

    rec_ok = procedures.verify_execution_evidence(
        "recover",
        {"agent_id": "Q07", "generation": 1, "claim_id": "cl-1", "probe_tool": "read_thread", "reachability": "reachable"},
    )
    assert rec_ok["verified"] is True


# ---------------------------------------------------------------------------
# 2. Carrier Bridge: STOP Race, Uncertainty, Failover, Reply Validation (T2/K3/K20)
# ---------------------------------------------------------------------------


def test_carrier_send_writes_verbatim_cargo_and_enforces_one_turn_per_endpoint(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07")
    _register_and_prove(rt, owner, clock, agent_id="Q19", endpoint_ref="thread-q19")
    carrier_principal = _register_and_prove(
        rt, owner, clock, agent_id="carrier-1", endpoint_ref="carrier-1-ep", role="carrier"
    )

    bridge = CarrierBridge(rt, PROJECT, carrier_principal, io_dir=tmp_path / "io1", clock=clock)
    payload = "Verbatim payload line 1\nLine 2 with MARKER-Q07-1"
    action = bridge.reserve_and_plan_send(
        delivery_id="msg-1:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text=payload,
    )

    msg_file = Path(action["message_file"])
    assert msg_file.is_file()
    assert msg_file.read_text(encoding="utf-8") == payload
    assert action["message_sha256"] == hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert "QUAD-CARRIER-ACTION send" in action["rendered"]
    assert 'send_message_to_thread(threadId="thread-q07"' in action["rendered"]
    assert payload in render_carrier_action(action)

    # Same physical endpoint is blocked while turn is active.
    with pytest.raises(EndpointBusyError):
        bridge.reserve_and_plan_send(
            delivery_id="msg-2:Q07",
            recipient="Q07",
            recipient_generation=1,
            endpoint_ref="thread-q07",
            payload_text="second turn on busy endpoint",
        )

    # Distinct physical endpoint (Q19) is NOT blocked.
    action_q19 = bridge.reserve_and_plan_send(
        delivery_id="msg-1:Q19",
        recipient="Q19",
        recipient_generation=1,
        endpoint_ref="thread-q19",
        payload_text="parallel turn on Q19",
    )
    assert action_q19["endpoint_ref"] == "thread-q19"


def test_stop_race_blocks_new_handoffs_atomically_k3(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07")
    carrier1 = _register_and_prove(rt, owner, clock, agent_id="carrier-1", endpoint_ref="c1", role="carrier")
    bridge = CarrierBridge(rt, PROJECT, carrier1, io_dir=tmp_path / "io_stop", clock=clock)

    # Reserve succeeds while running, then STOP arrives before claim_effect!
    reservation = bridge.reserve_send(
        delivery_id="msg-race:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="must not cross STOP",
    )
    rt.submit(_cmd(owner, "stop-now", "control.stop", {}, clock=clock), principal=owner)

    with pytest.raises(PermissionError, match="STOP"):
        bridge.claim_and_plan_send(reservation)

    # Message file must NOT have been materialized after blocked claim.
    assert not (tmp_path / "io_stop" / f"{reservation['effect_id']}.message.txt").exists()

    # Subsequent reserve_and_plan_send is also blocked while stopped.
    with pytest.raises(PermissionError, match="not running"):
        bridge.reserve_and_plan_send(
            delivery_id="msg-after-stop:Q07",
            recipient="Q07",
            recipient_generation=1,
            endpoint_ref="thread-q07",
            payload_text="blocked",
        )


def test_send_uncertain_blocks_blind_replay_and_thread_busy_allows_retry_k3(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07")
    carrier1 = _register_and_prove(rt, owner, clock, agent_id="carrier-1", endpoint_ref="c1", role="carrier")
    chat = FakeChatPort()
    bridge = CarrierBridge(rt, PROJECT, carrier1, io_dir=tmp_path / "io_retry", chat_port=chat, clock=clock)

    # 1) THREAD_BUSY -> confirmed not_handed_off -> retry permitted with attempt 2.
    chat.set_status("Q07", 1, "busy")
    action1 = bridge.reserve_and_plan_send(
        delivery_id="del-retry:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="check claim 1",
    )
    assert action1["effect_id"] == make_effect_id("del-retry:Q07", 1)
    assert bridge.can_retry_effect(action1["effect_id"]) == (False, "uncertain_requires_reconciliation")

    dispatched1 = bridge.dispatch_via_port(action1)
    assert dispatched1["outcome"] == "THREAD_BUSY"
    assert dispatched1["recorded"]["runtime_state"] == "not_handed_off"
    assert bridge.can_retry_effect(action1["effect_id"]) == (True, "confirmed_not_handed_off")

    # 2) Controlled retry creates attempt 2, then encounters SEND_UNCERTAIN.
    chat.set_status("Q07", 1, "ready")
    action2 = bridge.reserve_and_plan_send(
        delivery_id="del-retry:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="check claim 1",
    )
    assert action2["attempt"] == 2
    assert action2["effect_id"] == make_effect_id("del-retry:Q07", 2)

    uncertain = bridge.record_send_outcome(
        effect_id=action2["effect_id"],
        outcome="SEND_UNCERTAIN",
        evidence={"source": "host_tool", "error": "timeout waiting for tool response"},
    )
    assert uncertain["runtime_state"] == "uncertain"
    assert uncertain["can_retry"] is False
    assert bridge.can_retry_effect(action2["effect_id"]) == (False, "uncertain_requires_reconciliation")

    # Blind replay MUST be blocked!
    with pytest.raises((PermissionError, EndpointBusyError)):
        bridge.reserve_and_plan_send(
            delivery_id="del-retry:Q07",
            recipient="Q07",
            recipient_generation=1,
            endpoint_ref="thread-q07",
            payload_text="blind replay",
        )


def test_multi_carrier_failover_and_reply_validation_t2_k20(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07")
    _register_and_prove(rt, owner, clock, agent_id="Q19", endpoint_ref="thread-q19")
    carrier1_p = _register_and_prove(rt, owner, clock, agent_id="carrier-1", endpoint_ref="c1", role="carrier")
    carrier2_p = _register_and_prove(rt, owner, clock, agent_id="carrier-2", endpoint_ref="c2", role="carrier")

    chat = FakeChatPort()
    carrier1 = CarrierBridge(rt, PROJECT, carrier1_p, io_dir=tmp_path / "io_c1", chat_port=chat, clock=clock)
    # Carrier 2 has its own separate io_dir, sharing only the SQLite Runtime!
    carrier2 = CarrierBridge(rt, PROJECT, carrier2_p, io_dir=tmp_path / "io_c2", chat_port=chat, clock=clock)

    prompt_text = "Q07: analyze crossover vs Q19. End with MARKER-Q07-2."
    action = carrier1.reserve_and_plan_send(
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text=prompt_text,
    )
    dispatch = carrier1.dispatch_via_port(action)
    assert dispatch["outcome"] == "SENT"
    assert dispatch["recorded"]["runtime_state"] == "handed_off"
    assert dispatch["recorded"]["completes_task"] is False
    assert carrier1.can_retry_effect(action["effect_id"]) == (False, "uncertain_requires_reconciliation")

    # Carrier 1 stops after handoff. Carrier 2 CANNOT blindly start another turn on thread-q07 yet.
    with pytest.raises(EndpointBusyError):
        carrier2.reserve_and_plan_send(
            delivery_id="del-q07-step2",
            recipient="Q07",
            recipient_generation=1,
            endpoint_ref="thread-q07",
            payload_text="premature second turn",
        )

    # Carrier 2 validates candidate replies strictly before accepting:
    # (a) Echoed user prompt rejected.
    echo = carrier2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "user",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-q07-step1",
            "text": prompt_text,
        },
        expected_marker="MARKER-Q07-2",
    )
    assert echo["outcome"] == "still_waiting"
    assert echo["verified"] is False

    # (b) Echoed text disguised as assistant rejected.
    echo_asst = carrier2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-q07-step1",
            "text": prompt_text,
        },
        expected_marker="MARKER-Q07-2",
    )
    assert echo_asst["outcome"] == "still_waiting"
    assert echo_asst["reason"] == "echoed_prompt"

    # (c) Clipped reply rejected.
    clipped = carrier2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-q07-step1",
            "clipped": True,
            "text": "Partial derivation...",
        },
        expected_marker="MARKER-Q07-2",
    )
    assert clipped["outcome"] == "clipped"
    assert clipped["verified"] is False

    # (d) Stale/old marker rejected (K20).
    stale = carrier2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-q07-step1",
            "text": "Old response from earlier turn MARKER-Q07-1",
        },
        expected_marker="MARKER-Q07-2",
    )
    assert stale["outcome"] == "stale_marker"
    assert stale["verified"] is False

    # (e) Wrong generation rejected.
    wrong_gen = carrier2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 2,
            "delivery_id": "del-q07-step1",
            "text": "Reply from wrong generation MARKER-Q07-2",
        },
        expected_marker="MARKER-Q07-2",
    )
    assert wrong_gen["outcome"] == "wrong_generation"
    assert wrong_gen["verified"] is False

    # (f) Valid reply observed by Carrier 2 reconciles Carrier 1's handoff without resending!
    valid_text = "Verified finding: cache reuse dominates above N=64. MARKER-Q07-2"
    verified = carrier2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-q07-step1",
            "text": valid_text,
        },
        expected_marker="MARKER-Q07-2",
    )
    assert verified["outcome"] == "verified_reply"
    assert verified["verified"] is True
    assert verified["reconciled"] is True
    assert verified["failover"] is True
    assert verified["observed_by"] == "carrier-2"
    assert verified["original_claimant"] == "carrier-1"
    assert verified["duplicate"] is False
    assert Path(verified["reply_file"]).read_text(encoding="utf-8") == valid_text
    assert len(chat.sent) == 1  # ZERO duplicate sends!

    # (g) Duplicate identical observation is deduplicated cleanly.
    dup = carrier2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-q07-step1",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-q07-step1",
            "text": valid_text,
        },
        expected_marker="MARKER-Q07-2",
    )
    assert dup["outcome"] == "verified_reply"
    assert dup["duplicate"] is True
    assert dup["conflict"] is False

    # (h) Now that thread-q07 is reconciled, Carrier 2 can dispatch the next turn on thread-q07!
    next_action = carrier2.reserve_and_plan_send(
        delivery_id="del-q07-step2",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="Follow-up after Q19 review. MARKER-Q07-3",
    )
    assert next_action["claimant"] == "carrier-2"
    assert next_action["delivery_id"] == "del-q07-step2"


def test_carrier_local_port_dispatch_and_unauthorized_observer_rejected(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    _register_and_prove(
        rt, owner, clock, agent_id="Claude-1", endpoint_ref="claude-session", transport="local"
    )
    carrier1 = _register_and_prove(rt, owner, clock, agent_id="carrier-1", endpoint_ref="c1", role="carrier")
    local = FakeLocalSessionPort()
    local.set_status("claude-session", "ready")

    bridge = CarrierBridge(rt, PROJECT, carrier1, io_dir=tmp_path / "io_local", local_port=local, clock=clock)
    action = bridge.reserve_and_plan_send(
        delivery_id="del-local:Claude-1",
        recipient="Claude-1",
        recipient_generation=1,
        endpoint_ref="claude-session",
        payload_text="Run benchmark script",
    )
    res = bridge.dispatch_via_port(action)
    assert res["outcome"] == "SENT"
    assert res["recorded"]["runtime_state"] == "handed_off"
    assert len(local.deliveries) == 1

    # Ungranted rogue carrier cannot observe/reconcile.
    rogue = {"id": "rogue-carrier", "generation": 1, "role": "carrier", "project": PROJECT}
    with pytest.raises(PermissionError, match="grant"):
        bridge.observe_reply(
            effect_id=action["effect_id"],
            delivery_id="del-local:Claude-1",
            recipient="Claude-1",
            recipient_generation=1,
            endpoint_ref="claude-session",
            raw_reply={
                "role": "assistant",
                "project": PROJECT,
                "generation": 1,
                "delivery_id": "del-local:Claude-1",
                "text": "Done MARKER-L1",
            },
            expected_marker="MARKER-L1",
            observer_principal=rogue,
        )


# ---------------------------------------------------------------------------
# 3. Quadron 48-Hour Manual Rotation (rotation.py) — K6
# ---------------------------------------------------------------------------


def test_quadron_48h_rotation_drain_rebind_fence_and_archive_stale_reply_k6(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    q07_gen1 = _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07-g1", capabilities=["derive", "verify"])
    q19_gen1 = _register_and_prove(rt, owner, clock, agent_id="Q19", endpoint_ref="thread-q19-g1", capabilities=["derive"])

    # Open two tasks for Q07 (give Q07 capacity or open one active task + one help request + pending signal)
    # Note: research default capacity per agent is 1, so let's assign task-1 to Q07, open a help request from Q07,
    # and queue a pending signal to Q07, plus save a newer checkpoint by Q19 (E6 scoping check!).
    rt.submit(
        _cmd(
            owner,
            "open-t1",
            "research.open",
            {
                "task_id": "task-crossover",
                "title": "Prove cache crossover bound",
                "objective": "Derive exact duplication threshold where cache reuse beats grouping overhead",
                "required_capabilities": ["derive"],
            },
            clock=clock,
        ),
        principal=owner,
    )
    rt.submit(
        _cmd(
            owner,
            "assign-t1",
            "research.assign",
            {"task_id": "task-crossover", "agent_id": "Q07", "assignment_id": "assign-q07-1"},
            clock=clock,
        ),
        principal=owner,
    )
    rt.submit(
        _cmd(
            q07_gen1,
            "help-1",
            "research.request_help",
            {
                "help_id": "help-q07-1",
                "task_id": "task-crossover",
                "capabilities": ["derive"],
                "question": "Need small-batch grouping constant from Q19",
            },
            clock=clock,
        ),
        principal=q07_gen1,
    )
    rt.submit(
        _cmd(
            owner,
            "sig-1",
            "signals.publish",
            {
                "message_id": "msg-q07-pending",
                "recipients": ["Q07"],
                "subject": "Latest Q19 batch timing",
                "content": {"text": "Q19 measured 4.2ms overhead at N=32"},
            },
            clock=clock,
        ),
        principal=owner,
    )
    # Q07 saves its own checkpoint, then Q19 saves a NEWER checkpoint (must not leak into Q07's rotation!).
    rt.submit(
        _cmd(
            q07_gen1,
            "cp-q07",
            "knowledge.checkpoint",
            {
                "checkpoint_id": "cp-Q07-initial",
                "title": "Q07 initial derivation",
                "summary": "Derived upper bound for unique keys",
                "next_action": "Test crossover with Q19 small-batch timings",
            },
            clock=clock,
        ),
        principal=q07_gen1,
    )
    clock.advance(5)
    rt.submit(
        _cmd(
            q19_gen1,
            "cp-q19",
            "knowledge.checkpoint",
            {
                "checkpoint_id": "cp-Q19-newer",
                "title": "Q19 unrelated checkpoint",
                "summary": "Q19 private notes on sorting overhead",
                "next_action": "Unrelated Q19 step",
            },
            clock=clock,
        ),
        principal=q19_gen1,
    )

    # Step 1: Prepare 48-hour rotation for Q07.
    clock.advance(10)
    prep = rotation.prepare_rotation(
        rt,
        PROJECT,
        "Q07",
        owner_principal=owner,
        new_endpoint_ref="thread-q07-g2",
        challenge_id="rot-48h-1",
        challenge="OK-Q07-GEN2-991",
        working_notes="Unique-key representation simplifies the amortized bound.",
        expertise=["amortized analysis", "cache crossover modeling"],
        failed_methods=["naive sorting-only bound failed at high duplication"],
        open_requests=["Confirm Q19 small-batch constant at N=32"],
    )

    assert prep["previous_generation"] == 1
    assert prep["next_generation"] == 2
    assert prep["prior_scoped_checkpoint_id"] == "cp-Q07-initial"  # NOT cp-Q19-newer!
    assert len(prep["active_tasks"]) == 1
    assert prep["active_tasks"][0]["id"] == "task-crossover"
    assert len(prep["open_help_requests"]) == 1
    assert len(prep["pending_signals"]) == 1

    # Verify manual_resume_prompt contains every required piece of handoff context.
    prompt = prep["manual_resume_prompt"]
    assert "Q07" in prompt
    assert "OK-Q07-GEN2-991" in prompt
    assert "assign-q07-1" in prompt
    assert "task-crossover" in prompt
    assert "Unique-key representation simplifies the amortized bound." in prompt
    assert "amortized analysis" in prompt
    assert "naive sorting-only bound failed at high duplication" in prompt
    assert "Confirm Q19 small-batch constant at N=32" in prompt
    assert "EXACT NEXT STEP" in prompt
    assert "Q19 private notes" not in prompt

    # Verify Turkish owner instruction summary is present and single-action.
    assert "Sahip Talimatı" in prep["owner_instruction_tr"]
    assert "thread-q07-g2" in prep["owner_instruction_tr"]
    assert prep["owner_action"]["action_count"] == 1

    # Outgoing generation 1 is now draining (not Ready) so new assignments cannot be issued to it.
    rt.submit(
        _cmd(
            owner,
            "open-t2",
            "research.open",
            {
                "task_id": "task-blocked-during-drain",
                "title": "New work",
                "objective": "Should not assign to draining Q07 gen 1",
                "required_capabilities": ["derive"],
            },
            clock=clock,
        ),
        principal=owner,
    )
    with pytest.raises(ValueError, match="not Ready"):
        rt.submit(
            _cmd(
                owner,
                "assign-t2-blocked",
                "research.assign",
                {"task_id": "task-blocked-during-drain", "agent_id": "Q07", "assignment_id": "assign-blocked"},
                clock=clock,
            ),
            principal=owner,
        )

    # Step 2: Wrong challenge response MUST fail without promoting gen 2.
    with pytest.raises(ValueError, match="challenge response"):
        rotation.complete_rotation(
            rt,
            PROJECT,
            "Q07",
            owner_principal=owner,
            challenge_id="rot-48h-1",
            challenge_response="WRONG-TOKEN",
            understood="Continuing task-crossover",
            memory_account="Restored from checkpoint",
        )

    # Step 3: Complete rotation with valid challenge response for gen 2.
    clock.advance(5)
    completed = rotation.complete_rotation(
        rt,
        PROJECT,
        "Q07",
        owner_principal=owner,
        challenge_id="rot-48h-1",
        challenge_response="OK-Q07-GEN2-991",
        understood="Continuing task-crossover using unique-key bound and Q19 constant.",
        memory_account="Restored scoped checkpoint; pre-checkpoint scratch omitted.",
        tools_verified=["read_drive", "write_notes"],
    )
    assert completed["new_generation"] == 2
    assert completed["fenced_generation"] == 1
    assert completed["readiness"] == "verified"
    assert completed["endpoint_ref"] == "thread-q07-g2"
    assert [t["task_id"] for t in completed["rebound_tasks"]] == ["task-crossover"]

    # Old generation 1 is now FENCED in both control.grants and sessions!
    with pytest.raises(PermissionError, match="grant"):
        rt.submit(
            _cmd(
                q07_gen1,
                "stale-write-attempt",
                "research.result",
                {
                    "assignment_id": "assign-q07-1",
                    "result_id": "res-stale-1",
                    "status": "complete",
                    "summary": "Late completion from gen 1",
                },
                clock=clock,
            ),
            principal=q07_gen1,
        )

    # Step 4: Archive late reply from gen 1 WITHOUT modifying or closing the active task!
    before_task = rt.snapshot(PROJECT)["research"]["tasks"]["task-crossover"]
    before_assignment = rt.snapshot(PROJECT)["research"]["assignments"]["assign-q07-1"]
    assert before_task["status"] == "active"
    assert before_assignment["status"] == "active"

    archived = rotation.archive_stale_reply(
        rt,
        PROJECT,
        agent_id="Q07",
        stale_generation=1,
        task_id="task-crossover",
        assignment_id="assign-q07-1",
        content_text="Late gen-1 note: checked N=32 edge case, crossover near N=48.",
        owner_principal=owner,
    )
    assert archived["archived"] is True
    assert archived["adopted"] is False
    assert archived["requires_explicit_adoption"] is True
    assert archived["task_modified"] is False
    assert archived["stale_generation"] == 1
    assert archived["active_generation"] == 2

    # Verify task and assignment were NOT modified or closed!
    snap = rt.snapshot(PROJECT)
    assert snap["research"]["tasks"]["task-crossover"] == before_task
    assert snap["research"]["assignments"]["assign-q07-1"] == before_assignment
    # Verify provenance-tagged historical record exists in both artifacts and knowledge.
    assert archived["artifact_id"] in snap["artifacts"]["items"]
    assert archived["claim_id"] in snap["knowledge"]["claims"]
    claim_rev = snap["knowledge"]["claims"][archived["claim_id"]]["revisions"]["1"]
    assert claim_rev["status"] == "uncertain"
    assert "ADOPTED=FALSE" in claim_rev["text"]

    # Non-stale generation is rejected by archive_stale_reply.
    with pytest.raises(ValueError, match="not stale"):
        rotation.archive_stale_reply(
            rt,
            PROJECT,
            agent_id="Q07",
            stale_generation=2,
            task_id="task-crossover",
            assignment_id="assign-q07-1",
            content_text="Active gen reply",
            owner_principal=owner,
        )

    # Restart durability: reopen SQLite DB and verify all state survives identically.
    reopened = Runtime(
        tmp_path / "quad_brain.sqlite3",
        {
            "sessions": sessions,
            "signals": signals,
            "research": research,
            "knowledge": knowledge,
            "artifacts": artifacts,
        },
        clock=clock,
    )
    reopened_snap = reopened.snapshot(PROJECT)
    assert reopened_snap["sessions"]["agents"]["Q07"]["generation"] == 2
    assert reopened_snap["sessions"]["agents"]["Q07"]["stale_fallback"]["generation"] == 1
    assert reopened_snap["control"]["grants"]["Q07"]["generation"] == 2
    assert reopened_snap["research"]["tasks"]["task-crossover"]["status"] == "active"
    assert archived["claim_id"] in reopened_snap["knowledge"]["claims"]


def test_carrier_failover_reconciles_uncertain_effect_and_preserves_conflicts(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07")
    c1_p = _register_and_prove(rt, owner, clock, agent_id="carrier-1", endpoint_ref="c1", role="carrier")
    c2_p = _register_and_prove(rt, owner, clock, agent_id="carrier-2", endpoint_ref="c2", role="carrier")

    c1 = CarrierBridge(rt, PROJECT, c1_p, io_dir=tmp_path / "io1", clock=clock)
    c2 = CarrierBridge(rt, PROJECT, c2_p, io_dir=tmp_path / "io2", clock=clock)

    action = c1.reserve_and_plan_send(
        delivery_id="del-uncertain:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="Send with timeout. MARKER-U1",
    )
    c1.record_send_outcome(
        effect_id=action["effect_id"],
        outcome="SEND_UNCERTAIN",
        evidence={"source": "host_tool", "error": "network timeout"},
    )
    assert c2.can_retry_effect(action["effect_id"]) == (False, "uncertain_requires_reconciliation")

    # Carrier 2 renders read_thread observation action and reconciles the uncertain effect.
    obs_plan = c2.plan_observe_reply(
        effect_id=action["effect_id"],
        endpoint_ref="thread-q07",
        expected_marker="MARKER-U1",
        recipient="Q07",
        recipient_generation=1,
    )
    assert 'read_thread(threadId="thread-q07"' in obs_plan["rendered"]

    rec = c2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-uncertain:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-uncertain:Q07",
            "text": "Received despite timeout. MARKER-U1",
        },
        expected_marker="MARKER-U1",
    )
    assert rec["outcome"] == "verified_reply"
    assert rec["failover"] is True
    assert rec["original_effect_state"] == "uncertain"

    # A second reply with different bytes for the same effect is preserved as a conflict.
    conflict = c2.observe_reply(
        effect_id=action["effect_id"],
        delivery_id="del-uncertain:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        raw_reply={
            "role": "assistant",
            "project": PROJECT,
            "generation": 1,
            "delivery_id": "del-uncertain:Q07",
            "text": "Altered reply payload! MARKER-U1",
        },
        expected_marker="MARKER-U1",
    )
    assert conflict["conflict"] is True
    assert Path(conflict["conflict_file"]).is_file()


def test_carrier_rate_limit_and_no_rollout_allow_controlled_retry(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07")
    c1_p = _register_and_prove(rt, owner, clock, agent_id="carrier-1", endpoint_ref="c1", role="carrier")
    bridge = CarrierBridge(rt, PROJECT, c1_p, io_dir=tmp_path / "io_rl", clock=clock)

    a1 = bridge.reserve_and_plan_send(
        delivery_id="del-rl:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="attempt 1",
    )
    bridge.record_send_outcome(effect_id=a1["effect_id"], outcome="RATE_LIMIT_ERROR", evidence={"code": 429})
    assert bridge.can_retry_effect(a1["effect_id"]) == (True, "confirmed_not_handed_off")

    a2 = bridge.reserve_and_plan_send(
        delivery_id="del-rl:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="attempt 2",
    )
    assert a2["attempt"] == 2
    bridge.record_send_outcome(effect_id=a2["effect_id"], outcome="NO_ROLLOUT_FOUND", evidence={"detail": "rollout missing"})
    assert bridge.can_retry_effect(a2["effect_id"]) == (True, "confirmed_not_handed_off")

    a3 = bridge.reserve_and_plan_send(
        delivery_id="del-rl:Q07",
        recipient="Q07",
        recipient_generation=1,
        endpoint_ref="thread-q07",
        payload_text="attempt 3",
    )
    assert a3["attempt"] == 3


def test_rotation_requires_owner_authority(tmp_path: Path) -> None:
    clock = ManualClock()
    rt, owner = _build_runtime(tmp_path, clock)
    q07 = _register_and_prove(rt, owner, clock, agent_id="Q07", endpoint_ref="thread-q07")

    with pytest.raises(PermissionError, match="owner"):
        rotation.prepare_rotation(
            rt,
            PROJECT,
            "Q07",
            owner_principal=q07,
            new_endpoint_ref="thread-q07-g2",
            challenge_id="c1",
            challenge="TOK-1",
        )
    with pytest.raises(PermissionError, match="owner"):
        rotation.archive_stale_reply(
            rt,
            PROJECT,
            agent_id="Q07",
            stale_generation=1,
            task_id="t1",
            assignment_id="a1",
            content_text="late",
            owner_principal=q07,
        )
