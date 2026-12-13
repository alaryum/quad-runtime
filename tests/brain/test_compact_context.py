from __future__ import annotations

from quad_brain.briefing import compile_briefing, retrieve_context_page
from quad_brain.harmony import build_context_deltas, validate_evidence_entries


def _snapshot() -> dict:
    claims = {}
    for i in range(24):
        claims[f"c{i}"] = {
            "current_revision": 2,
            "revisions": {"2": {
                "claim_id": f"c{i}", "revision": 2, "project": "p",
                "status": "supported", "text": f"Shared measurement confirms throughput class {i}.",
                "seq": i,
            }},
        }
    return {
        "control": {"objective": "Improve throughput", "objective_revision": 3},
        "research": {
            "tasks": {"own": {"id": "own", "title": "Throughput", "objective": "Review throughput evidence",
                              "status": "active", "branch_id": "a", "opportunity_id": "op"},
                      "peer": {"id": "peer", "title": "secret", "objective": "SECRET_PEER", "branch_id": "b",
                               "opportunity_id": "op"}},
            "assignments": {"ap": {"assignment_id": "ap", "task_id": "peer", "agent_id": "Q08"}},
            "results": {},
        },
        "knowledge": {"claims": claims, "evidence": {}, "contradictions": {}, "checkpoints": {}},
    }


def test_compact_working_set_and_lossless_revision_pinned_pages() -> None:
    snap = _snapshot()
    snap["knowledge"]["claims"]["duplicate"] = {
        "current_revision": 2, "revisions": {"2": {
            "claim_id": "duplicate", "revision": 2, "project": "p", "status": "supported",
            "text": "Shared measurement confirms throughput class 23.", "seq": -1,
        }},
    }
    full_archive_bytes = len(str(snap["knowledge"]).encode("utf-8"))
    brief = compile_briefing(snap, project="p", agent_id="Q07", role="claude", task_id="own", max_chars=900)

    assert brief["char_count"] == len(brief["text"])
    assert brief["utf8_bytes"] == len(brief["text"].encode("utf-8"))
    assert brief["provider_token_count"] is None  # chars/bytes are exact; provider tokens are not guessed
    assert brief["utf8_bytes"] < full_archive_bytes
    assert brief["omitted_pointers"]
    assert any(item["id"] == "duplicate" for item in brief["context_catalog"])
    assert "c0" not in brief["text"] or "c0@r2" in brief["text"]
    first = brief["context_catalog"][0]
    page = retrieve_context_page(brief, limit=1, allowed_refs=[first["ref"]])
    assert page["total"] == 1
    assert page["items"][0]["record"] == snap["knowledge"]["claims"][first["id"]]["revisions"]["2"]
    assert page["items"][0]["ref"].endswith("@r2#sha256:" + page["items"][0]["sha256"])
    assert retrieve_context_page(brief, cursor=0, limit=1, allowed_refs=[])["items"] == []


def test_blind_filter_applies_before_prompt_and_retrieval_catalog() -> None:
    snap = _snapshot()
    snap["knowledge"]["claims"]["peer-claim"] = {
        "current_revision": 1, "revisions": {"1": {
            "claim_id": "peer-claim", "revision": 1, "project": "p", "status": "supported",
            "text": "SECRET_PEER evidence", "task_id": "peer", "actor": "Q08",
        }},
    }
    brief = compile_briefing(snap, project="p", agent_id="Q07", role="quadron", task_id="own",
                             max_chars=700, blind_peer_isolation=True)
    serialized = repr(brief["context_catalog"])
    assert "SECRET_PEER" not in brief["text"]
    assert "peer-claim" not in serialized
    assert all(item["id"] != "peer-claim" for item in retrieve_context_page(brief, limit=100)["items"])


def test_blind_peer_provenance_is_transitive_in_catalog_and_common_ground() -> None:
    snap = _snapshot()
    know = snap["knowledge"]
    peer = {"type": "claim", "project": "p", "claim_id": "peer-claim", "revision": 1}
    shared = {"type": "claim", "project": "p", "claim_id": "c0", "revision": 2}
    know["claims"]["peer-claim"] = {
        "current_revision": 2, "revisions": {
            "1": {**peer, "seq": 201, "assignment_id": "ap", "text": "Private starting claim."},
            "2": {**peer, "seq": 202, "revision": 2, "text": "Unscoped later revision of the peer claim."},
        },
    }
    know["evidence"]["derived-evidence"] = {
        "evidence_id": "derived-evidence", "claim": shared, "evidence_kind": "counterexample",
        "statement": "Private peer measurement copied by the owner.", "source_links": [
            {"target": {"type": "event", "project": "p", "seq": 201}},
        ],
    }
    evidence = {"type": "evidence", "project": "p", "id": "derived-evidence", "revision": 1}
    know["contradictions"]["derived-contradiction"] = {
        "contradiction_id": "derived-contradiction", "claim": shared, "evidence": evidence,
        "explanation": "Private peer comparison relayed by the owner.",
    }
    know["checkpoints"]["derived-checkpoint"] = {
        "checkpoint_id": "derived-checkpoint", "task_id": "own", "summary": "Private data in a resume checkpoint.",
        "dependencies": [evidence],
    }
    safe = {"type": "claim", "project": "p", "claim_id": "c1", "revision": 2}
    know["retractions"] = {
        "peer-retraction": {"target": peer, "reason": "Private peer retraction"},
        "shared-retraction": {"target": safe, "reason": "Shared calibration error"},
    }
    snap["dispatch"] = {"dispatches": {"D": {
        "agent_id": "Q07", "context_manifest": {"included_claims": {"peer-claim": 1, "c0": 2, "c1": 2}},
    }}}

    args = dict(project="p", agent_id="Q07", task_id="own", blind_peer_isolation=True)
    brief = compile_briefing(snap, role="quadron", max_chars=4000, **args)
    visible = {entry["id"] for entry in brief["context_catalog"]}
    assert {"c0", "c1"} <= visible
    assert not {"peer-claim", "derived-evidence", "derived-contradiction", "derived-checkpoint"} & visible
    assert "Private" not in brief["text"]
    rules = "\n".join(build_context_deltas(snap, **args)["rules"])
    assert "Shared calibration error" in rules
    assert "Private" not in rules


def test_legacy_quarantined_late_result_and_derivative_are_hidden_from_blind_lookup() -> None:
    snap = _snapshot()
    snap["research"]["tasks"].pop("peer")
    know = snap["knowledge"]
    archived = {"type": "claim", "claim_id": "late-legacy", "revision": 1, "project": "p"}
    know["claims"]["late-legacy"] = {"current_revision": 1, "revisions": {
        "1": {**archived, "actor": "owner", "text": "Archived private throughput"},
    }}
    know["claims"]["stale-reply-legacy"] = {"current_revision": 1, "revisions": {
        "1": {**archived, "claim_id": "stale-reply-legacy", "text": "Archived private reply"},
    }}
    know["evidence"]["late-derivative"] = {
        "evidence_id": "late-derivative", "source_links": [{"target": archived}],
        "statement": "Archived private throughput quoted as an observation",
    }
    args = dict(project="p", agent_id="Q07", task_id="own", role="quadron")
    blind = compile_briefing(snap, **args, blind_peer_isolation=True)
    assert retrieve_context_page(blind, query="archived private")["items"] == []
    visible = compile_briefing(snap, **args)
    assert {"late-legacy", "stale-reply-legacy", "late-derivative"} <= {item["id"] for item in visible["context_catalog"]}
    for claim_id in ("late-legacy", "stale-reply-legacy"):
        assert not validate_evidence_entries(snap, [f"claim:{claim_id}"])[0]


def test_oversize_required_context_is_reported_without_truncation() -> None:
    snap = _snapshot()
    snap["control"]["objective"] = "Required " + ("detail " * 200)
    brief = compile_briefing(snap, project="p", agent_id="Q07", role="claude", max_chars=100)
    assert brief["required_payload_oversize"] is True
    assert brief["over_budget"] is True
    assert brief["objective"] in brief["text"]


def test_high_risk_negative_beats_repetitive_matches_and_has_fetch_cue_when_tight() -> None:
    snap = _snapshot()
    snap["research"]["tasks"]["own"].update({
        "title": "Throughput optimization", "objective": "Improve measured throughput safely",
    })
    for i in range(30):
        cid = f"routine-{i:02d}"
        snap["knowledge"]["claims"][cid] = {
            "current_revision": 1, "revisions": {"1": {
                "claim_id": cid, "revision": 1, "project": "p", "status": "supported",
                "text": f"Routine throughput benchmark confirms steady-state rate {i} MB/s.",
                "task_id": "own", "seq": i,
            }},
        }
    snap["knowledge"]["evidence"]["cold-risk"] = {
        "evidence_id": "cold-risk", "project": "p", "evidence_kind": "counterexample",
        "result": "negative", "statement": "Cold-start recovery can lose queued writes and cause data loss.",
        "method": "restart replay", "conditions": "cold-start after interrupted flush",
        "uncertainty": {"level": "high"}, "task_id": "own", "seq": 99,
    }
    snap["knowledge"]["claims"]["foreign"] = {
        "current_revision": 1, "revisions": {"1": {
            "claim_id": "foreign", "revision": 1, "project": "other-project", "status": "supported",
            "text": "Irrelevant high-risk throughput data loss.", "risk_level": "critical",
        }},
    }
    snap["knowledge"]["claims"]["peer-risk"] = {
        "current_revision": 1, "revisions": {"1": {
            "claim_id": "peer-risk", "revision": 1, "project": "p", "status": "uncertain",
            "text": "SECRET_PEER cold-start can lose data.", "task_id": "peer", "risk_level": "critical",
        }},
    }

    normal = compile_briefing(snap, project="p", agent_id="Q07", role="claude", task_id="own",
                              max_chars=700, blind_peer_isolation=True)
    assert normal["char_count"] <= 700
    assert "cold-risk" in normal["included_ids"]
    assert "data loss" in normal["text"]
    assert "routine-" not in normal["text"]
    assert "foreign" not in repr(normal["context_catalog"])
    assert "SECRET_PEER" not in repr(normal["context_catalog"])

    tight = compile_briefing(snap, project="p", agent_id="Q07", role="claude", task_id="own",
                             max_chars=575, blind_peer_isolation=True)
    assert tight["char_count"] <= 575
    ptr = next(item for item in tight["context_catalog"] if item["id"] == "cold-risk")
    assert f"GET: {ptr['ref']}" in tight["text"]
    assert "Critical context (p=p,t=own)" in tight["text"]
    fetched = retrieve_context_page(tight, limit=1, allowed_refs=[ptr["ref"]])
    assert fetched["items"][0]["record"] == snap["knowledge"]["evidence"]["cold-risk"]
    assert fetched["items"][0]["record"]["conditions"] == "cold-start after interrupted flush"


def test_shown_truncated_excerpt_has_exact_source_and_query_finds_hidden_negative() -> None:
    snap = _snapshot()
    exact_tail = "EXACT-TAIL-PRESERVED: rollback checksum 91f2 proves the final segment was lost."
    long_text = "Visible investigation summary. " + ("routine telemetry detail; " * 30) + exact_tail
    snap["knowledge"]["claims"]["long-visible"] = {
        "current_revision": 7, "revisions": {"7": {
            "claim_id": "long-visible", "revision": 7, "project": "p", "status": "supported",
            "text": long_text, "task_id": "own", "seq": 100,
        }},
    }
    hidden_negative = {
        "evidence_id": "hidden-cold-loss", "project": "p", "evidence_kind": "counterexample",
        "result": "negative", "statement": "Cold-start WAL replay loses acknowledged writes after power interruption.",
        "method": "power-cycle replay", "conditions": "cold-start; WAL tail checksum mismatch",
        "uncertainty": {"level": "high"}, "task_id": "own", "seq": 101,
    }
    snap["knowledge"]["evidence"]["hidden-cold-loss"] = hidden_negative
    brief = compile_briefing(snap, project="p", agent_id="Q07", role="claude", task_id="own", max_chars=900)

    assert "long-visible" in brief["included_ids"]
    assert exact_tail not in brief["text"]  # excerpt is intentionally compact
    long_ref = next(item for item in brief["context_catalog"] if item["id"] == "long-visible")
    fetched_excerpt = retrieve_context_page(brief, allowed_refs=[long_ref["ref"]], limit=1)
    assert fetched_excerpt["items"][0]["record"] == snap["knowledge"]["claims"]["long-visible"]["revisions"]["7"]
    assert exact_tail in fetched_excerpt["items"][0]["record"]["text"]

    matches = retrieve_context_page(brief, query="cold-start WAL acknowledged writes power interruption", limit=2)
    assert matches["items"]
    assert matches["items"][0]["id"] == "hidden-cold-loss"
    assert matches["items"][0]["record"] == hidden_negative


def test_catalog_contains_all_and_only_project_authorized_current_records() -> None:
    snap = _snapshot()
    snap["knowledge"]["claims"]["other-project"] = {
        "current_revision": 1, "revisions": {"1": {
            "claim_id": "other-project", "revision": 1, "project": "elsewhere",
            "status": "supported", "text": "must never be searchable",
        }},
    }
    snap["research"]["results"] = {
        "foreign-failure": {"result_id": "foreign-failure", "project": "elsewhere", "status": "failed",
                            "summary": "another project's secret failure"},
    }
    brief = compile_briefing(snap, project="p", agent_id="Q07", role="claude", max_chars=700)
    page = retrieve_context_page(brief, query="throughput", limit=100)
    assert page["total"] > len(brief["omitted_pointers"])
    assert all(item["record"].get("project", "p") == "p" for item in page["items"])
    assert all(item["id"] != "other-project" for item in brief["context_catalog"])
    assert all(item["id"] != "foreign-failure" for item in brief["context_catalog"])
