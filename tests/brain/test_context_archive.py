from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from quad_brain.artifacts import ArtifactStore
from quad_brain.briefing import compile_briefing
from quad_brain.context_archive import archive_context_catalog, fetch_context_page


def _fixture():
    claims = {}
    for i in range(12):
        record = {"claim_id": f"C{i}", "revision": 1, "project": "P", "status": "supported",
                  "text": f"Measured throughput improves under configuration batch {i}.", "seq": i}
        claims[f"C{i}"] = {"current_revision": 1, "revisions": {"1": record}}
    snapshot = {"control": {"objective": "Improve measured throughput", "objective_revision": 1},
                "research": {"tasks": {}, "assignments": {}, "results": {}},
                "knowledge": {"claims": claims, "evidence": {}, "contradictions": {}, "checkpoints": {}}}
    briefing = compile_briefing(snapshot, project="P", agent_id="A", role="claude", max_chars=500)
    return snapshot, briefing


def test_archive_deduplicates_sources_and_fetch_is_bounded_and_authorized():
    snapshot, briefing = _fixture()
    assert briefing["context_catalog"]
    with tempfile.TemporaryDirectory() as tmp:
        store = ArtifactStore(Path(tmp))
        first = archive_context_catalog(store, briefing, project="P", dispatch_id="D1", agent_id="A",
                                        generation=2, blind_isolated=True)
        second = archive_context_catalog(store, briefing, project="P", dispatch_id="D2", agent_id="A",
                                         generation=2, blind_isolated=True)
        first_cat = json.loads(store.get_compact(first["archive_ref"], project="P", max_bytes=16_777_216))
        second_cat = json.loads(store.get_compact(second["archive_ref"], project="P", max_bytes=16_777_216))
        assert first_cat["entries"][0]["artifact_ref"]["sha256"] == second_cat["entries"][0]["artifact_ref"]["sha256"]

        entry = first_cat["entries"][0]
        page = fetch_context_page(store, first["archive_ref"], project="P", dispatch_id="D1", agent_id="A",
                                  generation=2, catalog_sha256=first["catalog_sha256"], blind_isolated=True,
                                  requested_refs=[entry["ref"]], snapshot=snapshot, limit=1, max_bytes=4096)
        assert page["items"][0]["record"]["claim_id"] == entry["id"]
        with pytest.raises(PermissionError):
            fetch_context_page(store, first["archive_ref"], project="P", dispatch_id="D1", agent_id="A",
                               generation=3, catalog_sha256=first["catalog_sha256"], blind_isolated=True,
                               requested_refs=[entry["ref"]], snapshot=snapshot)
        with pytest.raises(ValueError):
            fetch_context_page(store, first["archive_ref"], project="P", dispatch_id="D1", agent_id="A",
                               generation=2, catalog_sha256=first["catalog_sha256"], blind_isolated=True,
                               requested_refs=[entry["ref"]], snapshot=snapshot, max_bytes=4)


def test_archive_query_discovers_omissions_and_changed_source_is_rejected():
    snapshot, briefing = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        store = ArtifactStore(Path(tmp))
        archived = archive_context_catalog(store, briefing, project="P", dispatch_id="D", agent_id="A",
                                           generation=1, blind_isolated=False)
        page = fetch_context_page(store, archived["archive_ref"], project="P", dispatch_id="D", agent_id="A",
                                  generation=1, catalog_sha256=archived["catalog_sha256"], blind_isolated=False,
                                  query="throughput configuration", snapshot=snapshot, limit=2)
        assert len(page["items"]) == 2
        changed = {**snapshot, "knowledge": {**snapshot["knowledge"], "claims": dict(snapshot["knowledge"]["claims"])}}
        changed["knowledge"]["claims"][page["items"][0]["id"]] = {
            "current_revision": 1,
            "revisions": {"1": {**page["items"][0]["record"], "text": "superseded content"}},
        }
        with pytest.raises(PermissionError):
            fetch_context_page(store, archived["archive_ref"], project="P", dispatch_id="D", agent_id="A",
                               generation=1, catalog_sha256=archived["catalog_sha256"], blind_isolated=False,
                               requested_refs=[page["items"][0]["ref"]], snapshot=changed)


def test_blind_archive_rechecks_provenance_after_a_peer_is_assigned(tmp_path):
    snapshot, _ = _fixture()
    research = snapshot["research"]
    research["tasks"] = {
        "own": {"id": "own", "opportunity_id": "OP", "branch_id": "one"},
        "peer": {"id": "peer", "opportunity_id": "OP", "branch_id": "two"},
    }
    peer_claim = snapshot["knowledge"]["claims"]["C0"]["revisions"]["1"]
    peer_claim.update({"actor": "B", "text": "sole peer calibration marker"})
    brief = compile_briefing(snapshot, project="P", agent_id="A", role="claude", task_id="own",
                             max_chars=500, blind_peer_isolation=True)
    store = ArtifactStore(tmp_path)
    archived = archive_context_catalog(store, brief, project="P", dispatch_id="D", agent_id="A",
                                       generation=1, blind_isolated=True)
    opts = dict(project="P", dispatch_id="D", agent_id="A", generation=1, blind_isolated=True,
                catalog_sha256=archived["catalog_sha256"], snapshot=snapshot)
    ref = next(entry["ref"] for entry in brief["context_catalog"] if entry["id"] == "C0")
    page = fetch_context_page(store, archived["archive_ref"], requested_refs=[ref], **opts)
    assert page["items"][0]["record"] == peer_claim

    research["assignments"]["peer-assignment"] = {"task_id": "peer", "agent_id": "B"}
    with pytest.raises(PermissionError):
        fetch_context_page(store, archived["archive_ref"], requested_refs=[ref], **opts)
    page = fetch_context_page(store, archived["archive_ref"], query="sole peer calibration marker", **opts)
    assert page["requested_total"] == 0
