from __future__ import annotations

import hashlib
import os
import sqlite3
import shutil
import threading
import time
import unittest
import uuid
from pathlib import Path

from quad_brain.artifacts import ArtifactStore


class CompactArtifactStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workspace = Path(__file__).resolve().parents[2]
        self.root = self.workspace / f"compact-archive-{uuid.uuid4().hex}"
        self.root.mkdir()

    def tearDown(self) -> None:
        if self.root.resolve().is_relative_to(self.workspace.resolve()):
            shutil.rmtree(self.root)

    def test_unicode_round_trip_and_exact_identity_after_restart(self):
        data = ("Ω雪 café — модель output\n" * 4000).encode("utf-8")
        store = ArtifactStore(self.root / "store")
        ref = store.put_compact("project-a", data, expected_sha256=hashlib.sha256(data).hexdigest())

        restarted = ArtifactStore(self.root / "store")
        self.assertEqual(restarted.get_compact(ref, project="project-a", max_bytes=len(data)), data)
        self.assertEqual(ref["size"], len(data))
        self.assertEqual(ref["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(ref["id"], f"sha256:{ref['sha256']}")

    def test_compresses_repetitive_data_but_keeps_expansion_bounded(self):
        data = b"repeated-model-output\n" * 20000
        store = ArtifactStore(self.root / "store")
        ref = store.put_compact("p", data)
        connection = sqlite3.connect(store.compact_catalog)
        try:
            encoded = connection.execute(
                "SELECT i.payload FROM compact_items i JOIN compact_projects p "
                "ON p.project_id=i.project_id WHERE p.project='p' AND i.sha256=?",
                (bytes.fromhex(ref["sha256"]),),
            ).fetchone()[0]
        finally:
            connection.close()

        self.assertLess(len(encoded), len(data))
        self.assertEqual(encoded[:5], b"QAC1Z")
        with self.assertRaises(ValueError, msg="max_bytes"):
            store.get_compact(ref, project="p", max_bytes=len(data) - 1)

    def test_compact_and_legacy_raw_objects_coexist_without_rewrite(self):
        data = b"legacy payload" * 100
        store = ArtifactStore(self.root / "store")
        raw_ref = store.put("p", data)
        raw_path = store.objects / raw_ref["sha256"][:2] / raw_ref["sha256"]
        before = raw_path.read_bytes()

        compact_ref = store.put_compact("p", data)
        connection = sqlite3.connect(store.compact_catalog)
        try:
            compact_size = connection.execute(
                "SELECT length(i.payload) FROM compact_items i JOIN compact_projects p "
                "ON p.project_id=i.project_id WHERE p.project='p' AND i.sha256=?",
                (bytes.fromhex(raw_ref["sha256"]),),
            ).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(raw_ref, compact_ref)
        self.assertEqual(raw_path.read_bytes(), before)
        self.assertLess(compact_size, len(data))
        self.assertEqual(store.get(raw_ref, project="p"), data)
        self.assertEqual(store.get_compact(compact_ref, project="p", max_bytes=len(data)), data)

    def test_compact_objects_are_project_scoped(self):
        data = b"private output" * 100
        store = ArtifactStore(self.root / "store")
        ref = store.put_compact("project-a", data)
        forged = {**ref, "project": "project-b"}
        with self.assertRaises((ValueError, PermissionError)):
            store.get_compact(forged, project="project-b", max_bytes=len(data))
        with self.assertRaises((ValueError, PermissionError)):
            store.get_compact(ref, project="project-b", max_bytes=len(data))

    def test_tampering_fails_digest_verification(self):
        data = b"tamper evidence" * 100
        store = ArtifactStore(self.root / "store")
        ref = store.put_compact("p", data)
        connection = sqlite3.connect(store.compact_catalog)
        try:
            payload = bytearray(connection.execute(
                "SELECT i.payload FROM compact_items i JOIN compact_projects p "
                "ON p.project_id=i.project_id WHERE p.project='p' AND i.sha256=?",
                (bytes.fromhex(ref["sha256"]),),
            ).fetchone()[0])
            payload[-1] ^= 0x01
            connection.execute(
                "UPDATE compact_items SET payload=? WHERE project_id=("
                "SELECT project_id FROM compact_projects WHERE project='p') AND sha256=?",
                (bytes(payload), bytes.fromhex(ref["sha256"])),
            )
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(ValueError):
            store.get_compact(ref, project="p", max_bytes=len(data))

    def test_concurrent_same_content_publish_and_deduplicate(self):
        store = ArtifactStore(self.root / "store")
        data = b"concurrent evidence" * 10000
        barrier = threading.Barrier(8)
        results: list[dict[str, object]] = []
        failures: list[BaseException] = []

        def publish() -> None:
            try:
                barrier.wait()
                results.append(store.put_compact("p", data))
            except BaseException as exc:  # surfaced in the test thread
                failures.append(exc)

        threads = [threading.Thread(target=publish) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(failures, [])
        self.assertEqual(results, [results[0]] * 8)
        self.assertEqual(store.get_compact(results[0], project="p", max_bytes=len(data)), data)
        leftovers = list(store.root.glob(".artifact-*.partial"))
        self.assertEqual(leftovers, [])

    def test_pre_catalog_compact_files_remain_readable(self):
        data = "prior compact archive — сохранено".encode("utf-8") * 100
        store = ArtifactStore(self.root / "store")
        ref = store.put("p", b"other object")
        sha = hashlib.sha256(data).hexdigest()
        legacy_ref = {"id": f"sha256:{sha}", "sha256": sha, "size": len(data), "project": "p"}
        compressed = __import__("zlib").compress(data)
        envelope = b"QAC1Z" + compressed if len(compressed) < len(data) else b"QAC1R" + data
        target = store._compact_object_path(sha)
        target.write_bytes(envelope)
        store._write_project_marker("p", sha, len(data))
        self.assertEqual(store.get_compact(legacy_ref, project="p", max_bytes=len(data)), data)
        self.assertEqual(store.get(ref, project="p"), b"other object")

    def test_thousand_reply_batch_space_and_write_time_evidence(self):
        target_total = 893_140
        replies: list[bytes] = []
        for index in range(1000):
            target_size = target_total // 1000 + (1 if index < target_total % 1000 else 0)
            prefix = (
                f"Reply {index:04d}: The measured result supports the working hypothesis; "
                "the run records stable output, observed variance, and a reproducible next step.\n"
            ).encode("utf-8")
            replies.append(prefix[:target_size] + b"x" * max(0, target_size - len(prefix)))
        self.assertEqual(sum(map(len, replies)), target_total)

        catalog_free_before = free_bytes(self.root)
        store = ArtifactStore(self.root / "catalog")
        started = time.perf_counter()
        refs = store.put_compact_batch("fixture-project", replies)
        batch_seconds = time.perf_counter() - started
        catalog_free_after = free_bytes(self.root)
        self.assertEqual(len(refs), 1000)
        self.assertEqual(store.get_compact(refs[713], project="fixture-project", max_bytes=len(replies[713])), replies[713])

        # Recreate the former compact-file layout: one content file and one project
        # marker per distinct reply. Compare allocated storage on both platforms.
        baseline = self.root / "per-file"
        per_file_free_before = free_bytes(self.root)
        blob_dir = baseline / "compact_objects"
        grant_dir = baseline / "project_refs" / "fixture-project"
        blob_dir.mkdir(parents=True)
        grant_dir.mkdir(parents=True)
        old_seconds_start = time.perf_counter()
        for raw in replies:
            sha = hashlib.sha256(raw).hexdigest()
            compressed = __import__("zlib").compress(raw)
            envelope = b"QAC1Z" + compressed if len(compressed) < len(raw) else b"QAC1R" + raw
            (blob_dir / sha).write_bytes(envelope)
            (grant_dir / sha).write_text(f"fixture-project:{sha}:{len(raw)}\n", encoding="utf-8")
        per_file_seconds = time.perf_counter() - old_seconds_start

        def allocated(path: Path) -> int:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                class FileStandardInfo(ctypes.Structure):
                    _fields_ = [
                        ("AllocationSize", ctypes.c_longlong),
                        ("EndOfFile", ctypes.c_longlong),
                        ("NumberOfLinks", wintypes.DWORD),
                        ("DeletePending", wintypes.BOOLEAN),
                        ("Directory", wintypes.BOOLEAN),
                    ]

                kernel32 = ctypes.windll.kernel32
                handle = kernel32.CreateFileW(
                    str(path), 0x80, 0x7, None, 3, 0x80, None,
                )
                if handle == wintypes.HANDLE(-1).value:
                    raise ctypes.WinError()
                try:
                    info = FileStandardInfo()
                    if not kernel32.GetFileInformationByHandleEx(
                        handle, 1, ctypes.byref(info), ctypes.sizeof(info),
                    ):
                        raise ctypes.WinError()
                    return info.AllocationSize
                finally:
                    kernel32.CloseHandle(handle)
            # POSIX reports allocated space in 512-byte units. st_size only
            # counts payload bytes and hides the cost of thousands of tiny files.
            return path.stat().st_blocks * 512

        catalog_files = [path for path in store.root.glob("compact_catalog.sqlite3*") if path.is_file()]
        catalog_allocated = sum(allocated(path) for path in catalog_files)
        per_file_allocated = sum(allocated(path) for path in baseline.rglob("*") if path.is_file())
        catalog_volume_bytes = (
            catalog_free_before - catalog_free_after
            if catalog_free_before is not None and catalog_free_after is not None
            else catalog_allocated
        )
        per_file_volume_bytes = (
            per_file_free_before - free_bytes(self.root) if per_file_free_before is not None else per_file_allocated
        )
        connection = sqlite3.connect(store.compact_catalog)
        try:
            database_bytes = store.compact_catalog.stat().st_size
            grant_rows = connection.execute("SELECT count(*) FROM compact_items").fetchone()[0]
        finally:
            connection.close()

        print(
            "1000-reply archive evidence: "
            f"original={target_total} bytes; catalog DB={database_bytes} bytes; "
            "index pages are included in catalog DB bytes; "
            f"sidecars={len(catalog_files) - 1}; "
            f"catalog allocated={catalog_allocated} bytes; per-file allocated={per_file_allocated} bytes; "
            f"volume-space delta catalog={catalog_volume_bytes} bytes, per-file={per_file_volume_bytes} bytes; "
            f"grants={grant_rows}; batch_write={batch_seconds:.4f}s; "
            f"per_file_write={per_file_seconds:.4f}s"
        )
        self.assertEqual(grant_rows, 1000)
        # Volume free-space deltas are printed as evidence only: any other process writing to the
        # disk moves them. The assertion uses per-file allocation, which is deterministic.
        # NTFS keeps tiny files resident in the MFT, so their *allocated* size reads near zero while
        # each still costs at least one 1 KiB file record; the packed catalog is a single file.
        per_file_count = sum(1 for path in baseline.rglob("*") if path.is_file())
        min_file_record = 1024 if os.name == "nt" else 0
        self.assertLessEqual(len(catalog_files), 2)
        self.assertLess(catalog_allocated, per_file_allocated + per_file_count * min_file_record)


def free_bytes(path: Path) -> int | None:
    """Return exact volume free bytes on Windows, or None if unavailable."""
    if os.name != "nt":
        return None
    import ctypes

    available = ctypes.c_ulonglong()
    total = ctypes.c_ulonglong()
    free = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.GetDiskFreeSpaceExW(
        str(path), ctypes.byref(available), ctypes.byref(total), ctypes.byref(free),
    ):
        raise ctypes.WinError()
    return free.value


if __name__ == "__main__":
    unittest.main()
