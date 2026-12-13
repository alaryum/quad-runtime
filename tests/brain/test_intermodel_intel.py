"""Comprehensive unit tests for quad_brain.protocol, quad_brain.cards, and quad_brain.briefing."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any

import pytest

from quad_brain import knowledge, research, runtime, sessions
from quad_brain.briefing import SUPPORTED_ROLES, compile_briefing, measure_critical_evidence_recall
from quad_brain.cards import (
    CONNECTION_BENCHMARK_CASES,
    discover_links,
    evaluate_connection_benchmark,
    normalize_card,
)
from quad_brain.protocol import (
    MAX_BATCH_CHARS,
    MAX_ITEM_CHARS,
    batch_ack_with_result,
    build_envelope,
    coalesce_envelopes,
    parse_reply,
)


# ---------------------------------------------------------------------------
# 1. quad_brain.protocol tests
# ---------------------------------------------------------------------------


def test_build_envelope_deterministic_headers_and_sha256() -> None:
    payload = "Line 1: analyze residual variance.\nLine 2: report falsifier & bounds."
    expected_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    env1 = build_envelope(
        project="proj-alpha",
        objective_revision=3,
        sender="owner",
        recipient="Q07",
        endpoint_generation=2,
        delivery_id="del-001",
        attempt_id="att-001",
        payload_text=payload,
        ack_delivery_ids=["del-000", "del-000"],
    )
    env2 = build_envelope(
        project="proj-alpha",
        objective_revision=3,
        sender="owner",
        recipient="Q07",
        endpoint_generation=2,
        delivery_id="del-001",
        attempt_id="att-001",
        payload_text=payload,
        ack_delivery_ids=["del-000"],
    )

    assert env1 == env2
    assert env1["content_sha256"] == expected_sha
    assert env1["ack_delivery_ids"] == ["del-000"]
    wire = env1["wire_text"]
    assert wire.startswith("QUAD-ENVELOPE v1\n")
    assert "project: proj-alpha" in wire
    assert "objective_revision: 3" in wire
    assert "sender: owner" in wire
    assert "recipient: Q07" in wire
    assert "generation: 2" in wire
    assert "delivery_id: del-001" in wire
    assert "attempt_id: att-001" in wire
    assert f"content_sha256: {expected_sha}" in wire
    assert "ack_deliveries: del-000" in wire
    assert f"---PAYLOAD-BEGIN---\n{payload}\n---PAYLOAD-END---" in wire
    assert f"QUAD-END:{env1['marker']}" in wire


def test_build_envelope_enforces_max_item_chars() -> None:
    exact = build_envelope(
        project="p1",
        objective_revision=1,
        sender="Q07",
        recipient="Q19",
        endpoint_generation=1,
        delivery_id="d-exact",
        attempt_id="a-1",
        payload_text="x" * MAX_ITEM_CHARS,
    )
    assert exact["payload_chars"] == MAX_ITEM_CHARS

    with pytest.raises(ValueError, match="ArtifactStore"):
        build_envelope(
            project="p1",
            objective_revision=1,
            sender="Q07",
            recipient="Q19",
            endpoint_generation=1,
            delivery_id="d-over",
            attempt_id="a-1",
            payload_text="x" * (MAX_ITEM_CHARS + 1),
        )


def test_build_envelope_rejects_header_injection() -> None:
    with pytest.raises(ValueError, match="newlines"):
        build_envelope(
            project="p1\nrecipient: evil",
            objective_revision=1,
            sender="Q07",
            recipient="Q19",
            endpoint_generation=1,
            delivery_id="d-1",
            attempt_id="a-1",
            payload_text="hello",
        )


def test_coalesce_envelopes_batches_compatible_and_isolates_incompatible() -> None:
    e_a1 = build_envelope(
        project="p1", objective_revision=1, sender="owner", recipient="Q07",
        endpoint_generation=1, delivery_id="d1", attempt_id="a1", payload_text="item one",
    )
    e_b1 = build_envelope(
        project="p1", objective_revision=1, sender="owner", recipient="Q19",
        endpoint_generation=1, delivery_id="d2", attempt_id="a2", payload_text="other recipient",
    )
    e_a2 = build_envelope(
        project="p1", objective_revision=2, sender="supervisor", recipient="Q07",
        endpoint_generation=1, delivery_id="d3", attempt_id="a3", payload_text="item two",
    )
    e_a_gen2 = build_envelope(
        project="p1", objective_revision=2, sender="owner", recipient="Q07",
        endpoint_generation=2, delivery_id="d4", attempt_id="a4", payload_text="new gen",
    )
    e_proj2 = build_envelope(
        project="p2", objective_revision=1, sender="owner", recipient="Q07",
        endpoint_generation=1, delivery_id="d5", attempt_id="a5", payload_text="other project",
    )

    batches = coalesce_envelopes([e_a1, e_b1, e_a2, e_a_gen2, e_proj2])
    assert len(batches) == 4

    # First batch coalesces e_a1 and e_a2 for (p1, Q07, gen=1)
    b0 = batches[0]
    assert (b0["project"], b0["recipient"], b0["endpoint_generation"]) == ("p1", "Q07", 1)
    assert b0["delivery_ids"] == ["d1", "d3"]
    assert b0["attempt_ids"] == ["a1", "a3"]
    assert b0["content_sha256s"] == [e_a1["content_sha256"], e_a2["content_sha256"]]
    assert e_a1["content_sha256"] in b0["wire_text"]
    assert e_a2["content_sha256"] in b0["wire_text"]
    assert b0["wire_chars"] <= MAX_BATCH_CHARS

    # Incompatible recipients, generations, and projects stay separate
    keys = [(b["project"], b["recipient"], b["endpoint_generation"]) for b in batches]
    assert keys == [("p1", "Q07", 1), ("p1", "Q19", 1), ("p1", "Q07", 2), ("p2", "Q07", 1)]


def test_coalesce_envelopes_respects_max_batch_chars_split() -> None:
    envs = [
        build_envelope(
            project="p1", objective_revision=1, sender="owner", recipient="Q07",
            endpoint_generation=1, delivery_id=f"d{i}", attempt_id=f"a{i}",
            payload_text="P" * 4500,
        )
        for i in range(5)
    ]
    batches = coalesce_envelopes(envs, max_batch_chars=MAX_BATCH_CHARS)
    assert len(batches) >= 2
    assert sum(b["item_count"] for b in batches) == 5
    for batch in batches:
        assert len(batch["wire_text"]) <= MAX_BATCH_CHARS
        assert len(batch["delivery_ids"]) == len(batch["attempt_ids"]) == len(batch["content_sha256s"])


def test_batch_ack_with_result_and_parse_reply_roundtrip() -> None:
    card_stub = {"card_id": "c-1", "claim": "Aliasing confirmed at 160 Hz"}
    help_req = {"needed_capability": "gpu_bench", "question": "Run cold-cache control"}
    evidence = [{"type": "artifact", "id": "sha256:" + "a" * 64, "sha256": "a" * 64}]

    rendered = batch_ack_with_result(
        delivery_id="del-42",
        result_summary="Verified 70 Hz tone after 160 Hz resample.\nNo 30 Hz peak remained.",
        status="done",
        evidence_refs=evidence,
        ack_delivery_ids=["del-41"],
        marker="M-42-ok",
        next_action="Hand off to independent_critic for verification.",
        help_request=help_req,
        card=card_stub,
        project="proj-x",
        generation=3,
    )

    parsed = parse_reply(
        rendered,
        expected_project="proj-x",
        expected_generation=3,
        expected_delivery_id="del-42",
        expected_marker="M-42-ok",
    )

    assert parsed["valid"] is True
    assert parsed["reason"] is None
    assert parsed["has_quad_out"] is True
    assert parsed["status"] == "done"
    assert "Verified 70 Hz tone" in parsed["summary"]
    assert "\nNo 30 Hz peak remained." in parsed["summary"]
    assert parsed["ack_deliveries"] == ["del-42", "del-41"]
    assert parsed["evidence_refs"] == evidence
    assert parsed["next_action"] == "Hand off to independent_critic for verification."
    assert parsed["help_request"] == help_req
    assert parsed["card"] == card_stub


def test_parse_reply_rejects_echoed_prompt_clipped_wrong_role_and_stale_marker() -> None:
    env = build_envelope(
        project="proj-x",
        objective_revision=1,
        sender="owner",
        recipient="Q07",
        endpoint_generation=2,
        delivery_id="del-9",
        attempt_id="att-1",
        payload_text="Please run test A.",
        marker="M-9-fresh",
    )

    # 1. Echoed envelope prompt must be rejected even though marker appears in wire_text!
    echoed = parse_reply(
        env["wire_text"],
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
    )
    assert echoed["valid"] is False
    assert "echoed" in (echoed["reason"] or "")

    # 2. Quoted marker line only
    quoted = parse_reply(
        "> QUAD-END:M-9-fresh\nWorking on it...",
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
    )
    assert quoted["valid"] is False
    assert "echoed" in (quoted["reason"] or "")

    # 3. Wrong source_role
    wrong_role = parse_reply(
        "Done.\nQUAD-END:M-9-fresh",
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
        source_role="user",
    )
    assert wrong_role["valid"] is False
    assert "role_mismatch" in (wrong_role["reason"] or "")

    # 4. Clipped reply
    clipped = parse_reply(
        "Partial output...\nQUAD-END:M-9-fresh",
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
        clipped=True,
    )
    assert clipped["valid"] is False
    assert "clipped" in (clipped["reason"] or "")

    # 5. Stale marker
    stale = parse_reply(
        "Old answer.\nQUAD-END:M-8-old",
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
    )
    assert stale["valid"] is False
    assert "stale_or_mismatched_marker" in (stale["reason"] or "")

    # 6. Missing marker
    missing = parse_reply(
        "Answer without completion marker.",
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
    )
    assert missing["valid"] is False
    assert "missing_marker" in (missing["reason"] or "")

    # 7. Mismatched generation inside QUAD-OUT
    wrong_gen_out = batch_ack_with_result(
        delivery_id="del-9",
        result_summary="Stale gen response",
        status="done",
        marker="M-9-fresh",
        project="proj-x",
        generation=1,
    )
    wrong_gen = parse_reply(
        wrong_gen_out,
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
    )
    assert wrong_gen["valid"] is False
    assert "generation_mismatch" in (wrong_gen["reason"] or "")

    # 8. Echoed prompt followed by a genuine reply + standalone marker IS accepted
    quoted_plus_real = f"{env['wire_text']}\n\nActual verified answer.\nQUAD-END:M-9-fresh"
    ok = parse_reply(
        quoted_plus_real,
        expected_project="proj-x",
        expected_generation=2,
        expected_delivery_id="del-9",
        expected_marker="M-9-fresh",
    )
    assert ok["valid"] is True
    assert ok["body_text"] == "Actual verified answer."


# ---------------------------------------------------------------------------
# 2. quad_brain.cards tests
# ---------------------------------------------------------------------------


def test_normalize_card_validation_and_immutability() -> None:
    raw = {
        "card_id": "card-1",
        "project": "p1",
        "author": "Q07",
        "claim": "Repeated inputs cut runtime by 40%.",
        "mechanism": "Hash cache skips recomputation.",
        "variables": [{"name": "latency", "unit": "ms", "causal_role": "effect", "value": 12.5}],
        "effect_direction": "positive",
        "context": {"device_id": "node-1", "cache_enabled": True},
        "conditions": ["warm cache"],
        "assumptions": ["deterministic keys"],
        "falsifier": "Cold input gives same speedup.",
        "evidence_refs": ["ev-1"],
        "uncertainty": "low",
    }
    normalized = normalize_card(raw)
    assert normalized["uncertainty"] == {"level": "low", "basis": "low"}
    normalized["conditions"].append("mutated")
    assert raw["conditions"] == ["warm cache"]

    # Reject invalid causal_role
    bad_role = {**raw, "variables": [{"name": "x", "unit": "s", "causal_role": "bogus", "value": 1}]}
    with pytest.raises(ValueError, match="causal_role"):
        normalize_card(bad_role)

    # Reject invalid effect_direction
    with pytest.raises(ValueError, match="effect_direction"):
        normalize_card({**raw, "effect_direction": "sideways"})

    # Reject missing required field
    incomplete = dict(raw)
    del incomplete["falsifier"]
    with pytest.raises(ValueError, match="missing required fields"):
        normalize_card(incomplete)


def test_connection_benchmark_structural_beats_lexical_with_zero_hard_negatives() -> None:
    assert len(CONNECTION_BENCHMARK_CASES) == 6
    report = evaluate_connection_benchmark(top_k=3)

    assert report["total_cases"] == 6
    assert report["recall"] == 1.0
    assert report["hard_negative_false_matches"] == 0
    assert report["misses_by_family"] == {}
    assert report["structural"]["top1_accuracy"] == 1.0

    # Lexical baseline falls for hard negatives that share surface words.
    assert report["lexical"]["hard_negative_false_matches"] >= 4
    assert report["comparison"]["structural_outperforms_lexical"] is True
    assert report["comparison"]["hard_negative_delta"] >= 4

    for family_name, family_stats in report["by_family"].items():
        assert family_stats["found_positive"] is True, f"missed positive in {family_name}"
        assert family_stats["top1_positive"] is True, f"not top-1 in {family_name}"
        assert family_stats["hard_negative_matched"] is False, f"hard negative leaked in {family_name}"


@pytest.mark.parametrize("case", CONNECTION_BENCHMARK_CASES, ids=lambda c: c["family"])
def test_each_benchmark_family_link_has_full_scientific_fields_and_blocks_hard_negative(
    case: dict[str, Any],
) -> None:
    pool = [case["card_a"], case["positive_b"], case["hard_negative_b"], *case["distractors"]]
    links = discover_links(pool, top_k=3, mode="structural")
    assert links, f"no link discovered for {case['family']}"

    top = links[0]
    assert set(top["pair"]) == {case["card_a"]["card_id"], case["positive_b"]["card_id"]}
    assert top["family"] == case["family"]
    for key in (
        "pair",
        "score",
        "family",
        "shared_variables",
        "causal_alignment",
        "hypothesis",
        "source_contributions",
        "rival_explanation",
        "discriminating_prediction",
        "cheapest_test",
    ):
        assert top[key], f"missing or empty {key} in {case['family']}"

    # Hard negative alone with card_a must be rejected!
    neg_links = discover_links([case["card_a"], case["hard_negative_b"]], top_k=3, mode="structural")
    assert neg_links == [], f"hard negative was not rejected for {case['family']}"


def test_discover_links_specific_predictions_and_general_unseen_domain() -> None:
    # Verify quantitative predictions for aliasing (160 Hz) and thermal decay (0.14 at 10 s).
    alias_case = CONNECTION_BENCHMARK_CASES[0]
    alias_link = discover_links([alias_case["card_a"], alias_case["positive_b"]], mode="structural")[0]
    assert "160 Hz" in alias_link["discriminating_prediction"]

    therm_case = CONNECTION_BENCHMARK_CASES[2]
    therm_link = discover_links([therm_case["card_a"], therm_case["positive_b"]], mode="structural")[0]
    assert "0.14" in therm_link["discriminating_prediction"]
    assert "10 s" in therm_link["discriminating_prediction"]

    # Unseen 7th domain (battery voltage sag + internal impedance) via general_structural.
    c1 = normalize_card({
        "card_id": "batt-1",
        "project": "open-domain",
        "author": "Q07",
        "claim": "Cell terminal voltage drops steeply under 20 A pulse load.",
        "mechanism": "Ohmic IR drop across cell electrodes.",
        "variables": [{"name": "terminal_voltage_drop", "unit": "V", "causal_role": "effect", "value": 0.4}],
        "effect_direction": "negative",
        "context": {"device_id": "pack-7", "run_id": "cycle-500"},
        "conditions": ["20 A discharge pulse"],
        "assumptions": ["isothermal cell"],
        "falsifier": "Voltage drop remains <0.05 V at 20 A.",
        "evidence_refs": ["ev-b1"],
        "uncertainty": "low",
    })
    c2 = normalize_card({
        "card_id": "batt-2",
        "project": "open-domain",
        "author": "Q19",
        "claim": "EIS shows internal ohmic voltage-drop resistance doubled after 500 cycles.",
        "mechanism": "SEI layer growth raises series impedance causing terminal voltage drop.",
        "variables": [{"name": "terminal_voltage_impedance", "unit": "Ohm", "causal_role": "cause", "value": 0.02}],
        "effect_direction": "positive",
        "context": {"device_id": "pack-7", "run_id": "cycle-500"},
        "conditions": ["1 kHz EIS"],
        "assumptions": ["linear impedance"],
        "falsifier": "Aged and fresh cells show identical impedance.",
        "evidence_refs": ["ev-b2"],
        "uncertainty": "low",
    })
    open_links = discover_links([c1, c2], mode="structural")
    assert len(open_links) == 1
    assert open_links[0]["family"] == "general_structural"

    # Cross-project cards are never linked.
    c2_other_proj = {**c2, "project": "other-project"}
    assert discover_links([c1, c2_other_proj], mode="structural") == []


# ---------------------------------------------------------------------------
# 3. quad_brain.briefing tests
# ---------------------------------------------------------------------------


def _sample_snapshot() -> dict[str, Any]:
    return {
        "control": {
            "mode": "running",
            "epoch": 4,
            "objective": "Accelerate sparse attention kernels without accuracy loss.",
            "objective_revision": 2,
            "grants": {},
        },
        "research": {
            "strategy": {
                "summary": "Separate memory-bandwidth bottleneck from kernel launch overhead.",
                "acceptance_criteria": [
                    {"id": "c1", "name": "baseline_profile", "weight": 30, "verified": True},
                    {"id": "c2", "name": "fused_kernel_speedup", "weight": 50, "verified": False},
                    {"id": "c3", "name": "independent_review", "weight": 20, "verified": False},
                ],
            },
            "opportunities": {
                "opp-1": {"id": "opp-1", "title": "Sparse kernel reframing", "status": "open"},
            },
            "tasks": {
                "task-dep": {
                    "id": "task-dep",
                    "title": "Baseline profiler",
                    "objective": "Measure baseline bandwidth utilization.",
                    "status": "completed",
                    "dependencies": [],
                    "latest_result_id": "res-dep",
                },
                "task-a": {
                    "id": "task-a",
                    "opportunity_id": "opp-1",
                    "branch_id": "branch-tiling",
                    "approach": "Block-sparse shared-memory tiling",
                    "title": "Analyze block-sparse shared-memory tiling",
                    "objective": "Test block-sparse shared-memory tiling against bank conflicts.",
                    "proof_obligations": ["Measure shared-memory bank conflicts", "Keep accuracy within 1e-4"],
                    "next_checkpoint": "Submit roofline measurement before kernel fusion",
                    "dependencies": ["task-dep"],
                    "claim_ids": ["claim-tiling"],
                    "status": "active",
                },
                "task-b": {
                    "id": "task-b",
                    "opportunity_id": "opp-1",
                    "branch_id": "branch-quant",
                    "approach": "SECRET_PEER_FP4_QUANTIZATION_SCHEME",
                    "title": "Peer blind branch FP4 quantization",
                    "objective": "Explore SECRET_PEER_FP4_QUANTIZATION_SCHEME independently.",
                    "dependencies": [],
                    "status": "active",
                },
            },
            "assignments": {
                "asgn-a": {
                    "assignment_id": "asgn-a",
                    "task_id": "task-a",
                    "agent_id": "Q07",
                    "generation": 2,
                    "status": "active",
                    "plan": "Profile 64x64 tiles with padding.",
                },
                "asgn-b": {
                    "assignment_id": "asgn-b",
                    "task_id": "task-b",
                    "agent_id": "Q19",
                    "generation": 1,
                    "status": "active",
                    "plan": "SECRET_PEER_PLAN_DYNAMIC_SCALES",
                },
            },
            "results": {
                "res-dep": {
                    "result_id": "res-dep",
                    "task_id": "task-dep",
                    "status": "complete",
                    "summary": "Baseline kernel is 84% memory-bandwidth bound.",
                },
                "res-peer": {
                    "result_id": "res-peer",
                    "task_id": "task-b",
                    "assignment_id": "asgn-b",
                    "author_id": "Q19",
                    "status": "complete",
                    "summary": "SECRET_PEER_RESULT_FP4_GAIN",
                },
                "res-failed": {
                    "result_id": "res-failed-tiling",
                    "task_id": "task-a",
                    "author_id": "Q07",
                    "status": "failed",
                    "summary": "Unpadded 32x32 shared-memory tiling hit 16-way bank conflicts.",
                },
            },
        },
        "knowledge": {
            "project": "proj-attn",
            "claims": {
                "claim-tiling": {
                    "current_revision": 2,
                    "revisions": {
                        "1": {"claim_id": "claim-tiling", "revision": 1, "project": "proj-attn", "status": "proposed", "text": "Old draft.", "seq": 1},
                        "2": {
                            "claim_id": "claim-tiling",
                            "revision": 2,
                            "project": "proj-attn",
                            "status": "uncertain",
                            "text": "Padded 64x64 block-sparse shared-memory tiling removes bank conflicts.",
                            "seq": 5,
                        },
                    },
                },
                "claim-peer": {
                    "current_revision": 1,
                    "revisions": {
                        "1": {
                            "claim_id": "claim-peer",
                            "revision": 1,
                            "project": "proj-attn",
                            "actor": "Q19",
                            "branch_id": "branch-quant",
                            "opportunity_id": "opp-1",
                            "status": "proposed",
                            "text": "SECRET_PEER_CLAIM_FP4_ASYMMETRIC",
                            "seq": 6,
                        },
                    },
                },
            },
            "evidence": {
                "ev-neg-bank": {
                    "evidence_id": "ev-neg-bank",
                    "project": "proj-attn",
                    "claim": {"type": "claim", "project": "proj-attn", "claim_id": "claim-tiling", "revision": 2},
                    "evidence_kind": "negative_result",
                    "result": "negative",
                    "method": "Naive 32x32 shared-memory tiling without padding",
                    "conditions": "A100 fp16 head_dim=128",
                    "statement": "Naive tiling caused 2.1x slowdown due to shared-memory bank conflicts.",
                    "seq": 7,
                },
                "ev-peer": {
                    "evidence_id": "ev-peer",
                    "project": "proj-attn",
                    "actor": "Q19",
                    "task_id": "task-b",
                    "evidence_kind": "experiment",
                    "result": "positive",
                    "statement": "SECRET_PEER_EVIDENCE_FP4",
                    "seq": 8,
                },
            },
            "contradictions": {
                "con-tiling": {
                    "contradiction_id": "con-tiling",
                    "project": "proj-attn",
                    "claim": {"type": "claim", "project": "proj-attn", "claim_id": "claim-tiling", "revision": 2},
                    "evidence": {"type": "evidence", "project": "proj-attn", "id": "ev-neg-bank", "revision": 1},
                    "explanation": "Unpadded tiling regressed latency; padding hypothesis requires isolated test.",
                    "seq": 9,
                },
            },
            "checkpoints": {
                "cp-q07": {
                    "checkpoint_id": "cp-q07",
                    "project": "proj-attn",
                    "actor": "Q07",
                    "task_id": "task-a",
                    "title": "Q07 tiling checkpoint",
                    "summary": "Verified roofline script; ready to benchmark padded stride.",
                    "next_action": "Run padded 64x64 stride microbenchmark on local GPU.",
                    "dependencies": [],
                    "seq": 10,
                },
                "cp-q19": {
                    "checkpoint_id": "cp-q19",
                    "project": "proj-attn",
                    "actor": "Q19",
                    "task_id": "task-b",
                    "title": "SECRET_PEER_CHECKPOINT",
                    "summary": "SECRET_PEER_CP_SUMMARY",
                    "next_action": "SECRET_PEER_NEXT",
                    "dependencies": [],
                    "seq": 11,
                },
            },
        },
    }


@pytest.mark.parametrize(
    "role",
    ["quadron", "claude", "neon", "local_luna", "independent_critic", "supervisor", "carrier"],
)
def test_compile_briefing_all_roles_and_core_fields(role: str) -> None:
    snap = _sample_snapshot()
    brief = compile_briefing(
        snap,
        project="proj-attn",
        agent_id="Q07",
        role=role,
        task_id="task-a",
        max_chars=6000,
        changed_rules=["Use serial GPU access for microbenchmarks."],
    )

    assert brief["role"] == role
    assert brief["objective_revision"] == 2
    assert brief["control_mode"] == "running"
    assert brief["control_epoch"] == 4
    assert brief["verified_progress"]["percent"] == 30.0
    assert brief["char_count"] == len(brief["text"]) <= 6000
    text = brief["text"]
    assert "objective_revision=2" in text
    assert "30.0%" in text
    assert "Use serial GPU access for microbenchmarks." in text
    assert "task-a" in text
    assert "con-tiling" in text
    assert "ev-neg-bank" in text
    assert "claim-tiling" in text
    assert "cp-q07" in text


def test_compile_briefing_strict_blind_peer_isolation() -> None:
    snap = _sample_snapshot()
    blind = compile_briefing(
        snap,
        project="proj-attn",
        agent_id="Q07",
        role="quadron",
        task_id="task-a",
        max_chars=6000,
        blind_peer_isolation=True,
    )

    assert blind["blind_isolated"] is True
    assert blind["redacted_peer_items"] >= 6  # task-b, asgn-b, res-peer, claim-peer, ev-peer, cp-q19
    assert "SECRET_PEER" not in blind["text"]
    assert "claim-peer" not in blind["included_ids"]
    assert "ev-peer" not in blind["included_ids"]
    assert "cp-q19" not in blind["included_ids"]
    # Peer items must not leak through omitted_pointers either!
    omitted_ids = {ptr["id"] for ptr in blind["omitted_pointers"]}
    assert not (omitted_ids & {"claim-peer", "ev-peer", "cp-q19", "res-peer"})

    # Own task's critical evidence still survives intact!
    assert "claim-tiling" in blind["included_ids"]
    assert "ev-neg-bank" in blind["included_ids"]
    assert "con-tiling" in blind["included_ids"]

    # After reveal (blind_peer_isolation=False), peer items are no longer redacted.
    revealed = compile_briefing(
        snap,
        project="proj-attn",
        agent_id="Q07",
        role="quadron",
        task_id="task-a",
        max_chars=6000,
        blind_peer_isolation=False,
    )
    assert revealed["blind_isolated"] is False
    assert revealed["redacted_peer_items"] == 0
    assert "claim-peer" in {item["id"] for item in revealed["context_catalog"]}


def test_k14_archive_growth_critical_evidence_recall_and_budget() -> None:
    snap = _sample_snapshot()

    # Add 260 noisy archive records (claims + evidence) simulating a large project history!
    claims = snap["knowledge"]["claims"]
    evidence = snap["knowledge"]["evidence"]
    for i in range(180):
        cid = f"noise-claim-{i:03d}"
        claims[cid] = {
            "current_revision": 1,
            "revisions": {
                "1": {
                    "claim_id": cid,
                    "revision": 1,
                    "project": "proj-attn",
                    "status": "supported",
                    "text": (
                        f"Routine telemetry log #{i}: cluster scheduler heartbeat, disk IO throughput, "
                        f"network packet pacing, and logging batch rotation remained nominal."
                    ),
                    "seq": 100 + i,
                }
            },
        }
    for i in range(80):
        eid = f"noise-ev-{i:03d}"
        evidence[eid] = {
            "evidence_id": eid,
            "project": "proj-attn",
            "evidence_kind": "observation",
            "result": "positive",
            "statement": f"Routine cluster telemetry observation #{i} confirmed stable power draw and fan speed.",
            "method": "telemetry poll",
            "conditions": "idle rack",
            "seq": 300 + i,
        }

    critical = ["claim-tiling", "ev-neg-bank", "con-tiling", "res-failed-tiling", "cp-q07"]
    metrics = measure_critical_evidence_recall(
        snap,
        project="proj-attn",
        agent_id="Q07",
        role="quadron",
        task_id="task-a",
        critical_ids=critical,
        max_chars=4000,
        blind_peer_isolation=True,
    )

    assert metrics["within_budget"] is True
    assert metrics["char_count"] <= 4000
    assert metrics["recall"] == 1.0
    assert metrics["missed_ids"] == []
    assert metrics["omitted_total"] >= 200
    # Verify omitted pointers carry valid 64-char SHA-256 hashes.
    first_ptr = metrics["briefing"]["omitted_pointers"][0]
    assert len(first_ptr["sha256"]) == 64
    assert first_ptr["short_sha256"] == first_ptr["sha256"][:12]


def test_compile_briefing_enforces_tight_budget_and_real_runtime_snapshot(tmp_path: Path) -> None:
    # Integration check against actual quad_brain.runtime.Runtime.snapshot()
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    rt = runtime.Runtime(
        tmp_path / "quad.sqlite",
        domains={"sessions": sessions, "research": research, "knowledge": knowledge},
        clock=lambda: now,
    )
    owner = {"id": "owner-1", "role": "owner", "generation": 1, "project": "p-live"}
    q07 = {"id": "Q07", "role": "quadron", "generation": 1, "project": "p-live"}

    def cmd(cid: str, principal: dict[str, Any], kind: str, body: dict[str, Any]) -> None:
        rt.submit(
            {
                "v": 1,
                "id": cid,
                "project": "p-live",
                "actor": principal["id"],
                "generation": principal["generation"],
                "kind": kind,
                "at": now.isoformat(),
                "body": body,
            },
            principal=principal,
        )

    cmd("c1", owner, "control.set_objective", {"objective": "Prove tight spectral bound for kernel K."})
    cmd("c2", owner, "control.grant", {"id": "Q07", "role": "quadron", "generation": 1})
    cmd("c3", owner, "control.resume", {})
    cmd("c4", owner, "research.open", {
        "task_id": "t-spec",
        "title": "Spectral bound lemma",
        "objective": "Establish upper bound on singular values of operator K.",
        "required_capabilities": [],
    })
    cmd("c5", q07, "knowledge.claim", {
        "claim_id": "cl-spec",
        "revision": 1,
        "text": "Operator K has spectral norm bounded by 1.5 under normalized weights.",
        "uncertainty": {"level": "moderate", "basis": "draft derivation"},
    })
    cmd("c6", q07, "knowledge.checkpoint", {
        "checkpoint_id": "cp-spec",
        "title": "Draft lemma checkpoint",
        "summary": "Verified Cauchy-Schwarz step for operator K.",
        "next_action": "Check edge case where weights vanish.",
        "dependencies": [{"type": "claim", "project": "p-live", "claim_id": "cl-spec", "revision": 1}],
        "assumptions": ["weights are non-negative"],
    })

    snap = rt.snapshot("p-live")
    brief = compile_briefing(
        snap,
        project="p-live",
        agent_id="Q07",
        role="quadron",
        task_id="t-spec",
        max_chars=900,
    )
    assert brief["char_count"] <= 900
    assert brief["objective_revision"] == 1
    assert "cl-spec" in brief["included_ids"]
    assert "cp-spec" in brief["included_ids"]

    # Very tight budget still never exceeds max_chars.
    tiny = compile_briefing(
        snap,
        project="p-live",
        agent_id="Q07",
        role="quadron",
        task_id="t-spec",
        max_chars=250,
    )
    # Required content is never cut: when the core alone exceeds the budget the briefing
    # says so and keeps it whole (the engine then stages delivery).
    assert tiny["over_budget"] is True
    assert "Establish upper bound on singular values of operator K." in tiny["text"]
    assert tiny["char_count"] == len(tiny["text"])


def test_protocol_additional_edge_cases() -> None:
    assert coalesce_envelopes([]) == []

    big = build_envelope(
        project="p1", objective_revision=1, sender="Q07", recipient="Q19",
        endpoint_generation=1, delivery_id="d-big", attempt_id="a-1",
        payload_text="Z" * 1000,
    )
    with pytest.raises(ValueError, match="max_batch_chars"):
        coalesce_envelopes([big], max_batch_chars=200)

    # JSON-body QUAD-OUT works cleanly.
    json_reply = (
        "QUAD-OUT v1\n"
        '{"delivery_id": "del-7", "status": "partial", "summary": "Step 1 done", '
        '"ack_deliveries": ["del-7", "del-6"], "evidence_refs": [{"id": "ev-1"}]}\n'
        "---QUAD-OUT-END---\n"
        "QUAD-END:M-json"
    )
    parsed = parse_reply(
        json_reply,
        expected_project="p1",
        expected_generation=1,
        expected_delivery_id="del-7",
        expected_marker="M-json",
    )
    assert parsed["valid"] is True
    assert parsed["status"] == "partial"
    assert parsed["summary"] == "Step 1 done"
    assert parsed["ack_deliveries"] == ["del-7", "del-6"]
    assert parsed["evidence_refs"] == [{"id": "ev-1"}]

    # Invalid status, mismatched delivery_id, and malformed JSON inside QUAD-OUT are rejected.
    bad_status = "QUAD-OUT v1\nstatus: invented\nsummary: x\n---QUAD-OUT-END---\nQUAD-END:M-1"
    r1 = parse_reply(bad_status, expected_project="p1", expected_generation=1, expected_delivery_id="d1", expected_marker="M-1")
    assert r1["valid"] is False and "invalid_status" in (r1["reason"] or "")

    bad_deliv = "QUAD-OUT v1\ndelivery_id: other\nstatus: done\n---QUAD-OUT-END---\nQUAD-END:M-1"
    r2 = parse_reply(bad_deliv, expected_project="p1", expected_generation=1, expected_delivery_id="d1", expected_marker="M-1")
    assert r2["valid"] is False and "delivery_id_mismatch" in (r2["reason"] or "")

    bad_json = "QUAD-OUT v1\nstatus: done\nevidence_refs: [not-json\n---QUAD-OUT-END---\nQUAD-END:M-1"
    r3 = parse_reply(bad_json, expected_project="p1", expected_generation=1, expected_delivery_id="d1", expected_marker="M-1")
    assert r3["valid"] is False and "malformed_quad_out" in (r3["reason"] or "")


def test_briefing_validation_and_determinism() -> None:
    snap = _sample_snapshot()
    b1 = compile_briefing(snap, project="proj-attn", agent_id="Q07", role="claude", task_id="task-a", max_chars=2500)
    b2 = compile_briefing(snap, project="proj-attn", agent_id="Q07", role="claude", task_id="task-a", max_chars=2500)
    assert b1 == b2
    assert "quadron" in SUPPORTED_ROLES

    with pytest.raises(ValueError, match="unsupported role"):
        compile_briefing(snap, project="proj-attn", agent_id="Q07", role="unknown_role")

    with pytest.raises(ValueError, match="mode"):
        discover_links([], mode="invalid")
