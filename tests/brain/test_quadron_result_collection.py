from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from quad_brain.drive import FolderDrive
from quad_brain.quadron_result_collection import RESULT_COLLECTION, publish_result_collection
from tests.brain.test_adaptive_round2 import EngineHarness


def _receipt(delivery: str, *, project: str = "org1") -> dict:
    reply = f"Measured result {delivery}.\nPARTIAL\nQUAD-END:marker-{delivery}"
    return {"project": project, "delivery_id": delivery, "recipient": "Q01", "generation": 1,
            "assignment_id": f"a-{delivery}", "relative_path": f"agents/Q01/RESULT-{delivery}.txt",
            "file_sha256": hashlib.sha256(delivery.encode()).hexdigest(), "reply_text": reply,
            "collected_at": "2026-12-09T12:00:00Z"}


def _records(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def test_result_collection_orders_unique_deliveries_and_preserves_edited_reports(tmp_path):
    mounted = FolderDrive(tmp_path / "mounted")
    pdir = tmp_path / "profile"
    receipts = [_receipt("D2"), _receipt("D1"), _receipt("D1")]
    first = publish_result_collection(pdir, "org1", lambda _: receipts, drive=mounted)
    assert first["location"] == "mounted_drive"
    assert first["count"] == 2
    assert [record["delivery_id"] for record in _records(first["path"])] == ["D1", "D2"]
    assert _records(first["path"]) == _records(first["local_recovery_path"])
    repeated = publish_result_collection(pdir, "org1", lambda _: list(reversed(receipts)), drive=mounted)
    assert repeated["sha256"] == first["sha256"]
    assert repeated["changed"] is False

    path = Path(first["path"])
    path.write_text("Previous manually edited report", encoding="utf-8")
    receipts.append({**_receipt("D3"), "dispatch_status": "late"})
    later = publish_result_collection(pdir, "org1", lambda _: receipts, drive=mounted)
    assert [record["delivery_id"] for record in _records(path)] == ["D1", "D2", "D3"]
    assert mounted.root_path(later["conflict_path"]).read_text(encoding="utf-8") == "Previous manually edited report"
    assert _records(path)[0]["reply_text"] == _receipt("D1")["reply_text"]
    assert _records(path)[-1]["dispatch_status"] == "late"


def test_mount_failure_keeps_a_complete_local_copy_and_unverified_rows_do_not_replace_it(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    mounted = FolderDrive(tmp_path / "mounted")
    original_write = mounted.write_managed
    receipts = [_receipt("D1")]
    first = publish_result_collection(profile, "org1", lambda _: receipts, drive=mounted)

    def unavailable(*_args, **_kwargs):
        raise OSError("mount unavailable")

    monkeypatch.setattr(mounted, "write_managed", unavailable)
    receipts.append(_receipt("D2"))
    fallback = publish_result_collection(profile, "org1", lambda _: receipts, drive=mounted)
    assert fallback["location"] == "local" and fallback["drive_status"] == "unavailable"
    assert len(_records(fallback["path"])) == 2 and len(_records(first["path"])) == 1
    with pytest.raises(ValueError, match="another project"):
        publish_result_collection(profile, "org1", lambda _: [*receipts, _receipt("D3", project="other")], drive=mounted)
    with pytest.raises(ValueError, match="conflict"):
        publish_result_collection(profile, "org1", lambda _: [*receipts, {**receipts[0], "file_sha256": "f" * 64}], drive=mounted)
    assert len(_records(fallback["path"])) == 2
    monkeypatch.setattr(mounted, "write_managed", original_write)
    recovered = publish_result_collection(profile, "org1", lambda _: receipts, drive=mounted)
    assert recovered["location"] == "mounted_drive" and recovered["sha256"] == fallback["sha256"]


def test_concurrent_publications_read_after_acquiring_the_local_writer_lock(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    mounted = FolderDrive(tmp_path / "mounted")
    original_write = mounted.write_managed
    mount_entered, allow_mount, second_started, second_read = (Event() for _ in range(4))

    def blocked_first(*args, **kwargs):
        if not mount_entered.is_set():
            mount_entered.set()
            assert allow_mount.wait(3)
        return original_write(*args, **kwargs)

    def second_receipts(_):
        second_read.set()
        return [_receipt("D1"), _receipt("D2")]

    def second_publish():
        second_started.set()
        return publish_result_collection(profile, "org1", second_receipts, drive=mounted)

    monkeypatch.setattr(mounted, "write_managed", blocked_first)
    with ThreadPoolExecutor(max_workers=2) as workers:
        older = workers.submit(publish_result_collection, profile, "org1", lambda _: [_receipt("D1")], drive=mounted)
        assert mount_entered.wait(3)
        newer = workers.submit(second_publish)
        assert second_started.wait(3)
        try:
            assert not second_read.wait(0.06)
        finally:
            allow_mount.set()
        assert older.result(timeout=3)["count"] == 1
        assert newer.result(timeout=3)["count"] == 2
    assert len(_records(mounted.project_path("org1", RESULT_COLLECTION))) == 2


class CollectionLifecycleTests(EngineHarness):
    def test_drive_worker_publishes_local_collection_without_a_mounted_drive(self):
        engine = self.engine()
        engine.ports["quadron_drive_results"] = True
        engine.carrier_queue.drive_reply_receipts = lambda project: [_receipt("D1", project=project)]
        actions = []
        engine._step_drive(actions)
        self.assertIn("quadron_result_collection:local:1", actions)
        view = engine.status()["quadron_result_collection"]
        self.assertEqual(view["location"], "local")
        self.assertEqual(view["drive_status"], "not_configured")
        self.assertEqual(_records(view["path"])[0]["delivery_id"], "D1")
