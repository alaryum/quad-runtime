"""Tests for the compact task intent boundary used by the Brain engine."""
from __future__ import annotations

import pytest

from quad_brain.intents import TASK_CONTRACT, normalize_task_reply


def test_task_contract_keeps_main_result_and_exposes_only_bounded_intents() -> None:
    assert '"status"' in TASK_CONTRACT and '"summary"' in TASK_CONTRACT and '"evidence"' in TASK_CONTRACT
    assert "`actions`" in TASK_CONTRACT and "<=4" in TASK_CONTRACT
    assert len(TASK_CONTRACT.encode("utf-8")) <= 650
    assert "team_formula" not in TASK_CONTRACT
    assert "refs XOR query" in TASK_CONTRACT


def test_realistic_task_reply_maps_help_proposal_challenge_and_experiment() -> None:
    payload = {
        "status": "partial",
        "summary": "The profiling run shows allocation churn dominates; validation remains.",
        "evidence": [{"domain": "artifacts", "id": "profile-run-17"}],
        "claim": "Repeated temporary tensor allocation is the main measured cost.",
        "actions": [
            {"type": "request_help", "question": "Can someone check the kernel boundary conditions?", "capabilities": ["cuda", "numerical-analysis"]},
            {"type": "propose", "title": "Validate fused kernel", "objective": "Compare outputs against the reference across edge shapes.", "required_capabilities": ["cuda"], "rationale": "The optimization changes accumulation order."},
            {"type": "challenge", "text": "The current plan assumes launch overhead dominates, but the profile points to allocation churn.", "evidence": ["profile-run-17"]},
            {"type": "experiment", "inputs": {"artifact": "profile-run-17", "shapes": [1, 17, 129]}, "command": ["python", "bench.py", "--profile", "profile-run-17"], "expected_outputs": ["latency.json", "correctness.json"]},
        ],
    }

    result = normalize_task_reply(payload)

    assert result["status"] == "partial"
    assert result["summary"] == payload["summary"]
    assert result["evidence"] == payload["evidence"]
    assert result["claim"] == payload["claim"]
    assert "actions" not in result
    assert result["help_request"] == {"question": "Can someone check the kernel boundary conditions?", "capabilities": ["cuda", "numerical-analysis"]}
    assert result["proposals"] == [{"title": "Validate fused kernel", "objective": "Compare outputs against the reference across edge shapes.", "required_capabilities": ["cuda"], "rationale": "The optimization changes accumulation order."}]
    assert result["strategy_concern"] == {"text": "The current plan assumes launch overhead dominates, but the profile points to allocation churn.", "evidence": ["profile-run-17"]}
    assert result["experiment_job"]["command"] == ["python", "bench.py", "--profile", "profile-run-17"]


def test_multiple_proposals_map_to_existing_proposals_list() -> None:
    normalized = normalize_task_reply({
        "status": "complete", "summary": "Two follow-ups are warranted.", "evidence": [],
        "actions": [
            {"type": "propose", "title": "Audit cache", "objective": "Measure cache invalidation."},
            {"type": "propose", "title": "Add regression", "objective": "Cover the observed stale entry."},
        ],
    })
    assert [item["title"] for item in normalized["proposals"]] == ["Audit cache", "Add regression"]


def test_legacy_fields_and_old_formula_payload_are_preserved() -> None:
    payload = {
        "status": "complete", "summary": "done", "evidence": ["run:42"],
        "help_request": {"question": "old form", "capabilities": ["math"]},
        "team_formula": {"expression": "p", "rationale": "historical compatibility"},
    }
    assert normalize_task_reply(payload) == payload


@pytest.mark.parametrize("payload", [None, [], "reply"])
def test_non_mapping_payload_is_rejected(payload: object) -> None:
    with pytest.raises(ValueError, match="mapping"):
        normalize_task_reply(payload)  # type: ignore[arg-type]


def test_mixed_legacy_and_intent_fields_are_rejected_as_ambiguous() -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        normalize_task_reply({
            "status": "partial", "summary": "blocked", "evidence": [],
            "help_request": {"question": "legacy", "capabilities": []},
            "actions": [{"type": "request_help", "question": "new", "capabilities": ["math"]}],
        })


@pytest.mark.parametrize("actions", [
    "not a list",
    [None],
    [{"type": "request_help", "question": "q", "capabilities": [], "recipient": "agent-7"}],
    [{"type": "request_help", "question": "q", "capabilities": []}] * 2,
    [{"type": "propose", "title": "x", "objective": "y"}] * 5,
])
def test_malformed_unsupported_duplicate_or_unbounded_actions_are_rejected(actions: object) -> None:
    with pytest.raises(ValueError):
        normalize_task_reply({"status": "complete", "summary": "done", "evidence": [], "actions": actions})  # type: ignore[dict-item]


def test_invalid_action_does_not_silently_coerce_bad_bounds() -> None:
    with pytest.raises(ValueError, match="question"):
        normalize_task_reply({
            "status": "partial", "summary": "waiting", "evidence": [],
            "actions": [{"type": "request_help", "question": "q" * 2001, "capabilities": []}],
        })


def test_fetch_context_preserves_exact_request_and_stably_deduplicates_refs() -> None:
    payload = {
        "status": "partial", "summary": "Need the cited run and recent task notes.", "evidence": ["run:17"],
        "actions": [{
            "type": "fetch_context",
            "refs": ["artifact:run-17", "claim:C-9", "artifact:run-17", " artifact:run-17 "],
            "cursor": 0, "limit": 12,
        }],
    }

    normalized = normalize_task_reply(payload)

    assert normalized["fetch_context"] == {
        "refs": ["artifact:run-17", "claim:C-9", " artifact:run-17 "],
        "cursor": 0, "limit": 12,
    }
    assert normalized["status"] == payload["status"]
    assert normalized["summary"] == payload["summary"]
    assert normalized["evidence"] == payload["evidence"]
    assert "actions" not in normalized


def test_fetch_context_accepts_each_optional_field_independently() -> None:
    for action, expected in [
        ({"type": "fetch_context", "refs": ["research:R-2"]}, {"refs": ["research:R-2"]}),
        ({"type": "fetch_context", "query": "exact phrase"}, {"query": "exact phrase"}),
        ({"type": "fetch_context", "refs": ["research:R-2"], "cursor": 9}, {"refs": ["research:R-2"], "cursor": 9}),
        ({"type": "fetch_context", "query": "exact phrase", "limit": 1}, {"query": "exact phrase", "limit": 1}),
    ]:
        normalized = normalize_task_reply({
            "status": "complete", "summary": "done", "evidence": [], "actions": [action],
        })
        assert normalized["fetch_context"] == expected


@pytest.mark.parametrize("action", [
    {"type": "fetch_context", "refs": "artifact:A"},
    {"type": "fetch_context", "refs": [""]},
    {"type": "fetch_context", "refs": ["r" * 301]},
    {"type": "fetch_context", "refs": [f"ref:{n}" for n in range(33)]},
    {"type": "fetch_context", "cursor": True},
    {"type": "fetch_context", "cursor": -1},
    {"type": "fetch_context", "cursor": 1_000_000_001},
    {"type": "fetch_context", "limit": False},
    {"type": "fetch_context", "limit": 0},
    {"type": "fetch_context", "limit": 51},
    {"type": "fetch_context", "query": "   "},
    {"type": "fetch_context", "query": "q" * 301},
    {"type": "fetch_context", "refs": [], "offset": 4},
])
def test_fetch_context_rejects_invalid_or_unbounded_fields(action: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        normalize_task_reply({"status": "complete", "summary": "done", "evidence": [], "actions": [action]})


@pytest.mark.parametrize("action", [
    {"type": "fetch_context"},
    {"type": "fetch_context", "refs": ["artifact:A"], "query": "latest"},
])
def test_fetch_context_requires_exactly_one_selector(action: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        normalize_task_reply({"status": "complete", "summary": "done", "evidence": [], "actions": [action]})


def test_fetch_context_rejects_duplicate_or_mixed_requests() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        normalize_task_reply({
            "status": "complete", "summary": "done", "evidence": [],
            "actions": [
                {"type": "fetch_context", "refs": ["a"]},
                {"type": "fetch_context", "refs": ["b"], "limit": 2},
            ],
        })
    with pytest.raises(ValueError, match="ambiguous"):
        normalize_task_reply({
            "status": "complete", "summary": "done", "evidence": [],
            "fetch_context": {"refs": ["legacy-ref"]},
            "actions": [{"type": "fetch_context", "refs": ["intent-ref"]}],
        })
