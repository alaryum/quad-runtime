"""Self-sustainability helpers for QUAD Collective Brain (WS-10).

Provides:
- ``TickInstrumentation``: bounded ring-buffer timing for tick, snapshot, and Drive cycles.
- ``cleanup_transient_io``: verified transient local file cleanup that refuses to delete
  any file whose content SHA-256 is not verified in ``ArtifactStore`` and never touches
  scientific reply archives or Drive files.
"""
from __future__ import annotations

import hashlib
import math
import threading
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


_PROTECTED_DIR_NAMES = frozenset({"replies", "reply_archive", "reply_archives", "archives", "scientific", "drive"})
_PROTECTED_NAME_TOKENS = ("reply", "archive", "scientific", "claim", "result", "checkpoint")


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


class TickInstrumentation:
    """Bounded rolling timing stats (last 100 samples) for engine ticks and subsystems."""

    def __init__(self, maxlen: int = 100) -> None:
        self._lock = threading.Lock()
        self._ticks: deque[float] = deque(maxlen=maxlen)
        self._snapshots: deque[float] = deque(maxlen=maxlen)
        self._drive_cycles: deque[float] = deque(maxlen=maxlen)

    def record_tick(self, ms: float) -> None:
        with self._lock:
            self._ticks.append(max(0.0, float(ms)))

    def record_snapshot(self, ms: float) -> None:
        with self._lock:
            self._snapshots.append(max(0.0, float(ms)))

    def record_drive_cycle(self, ms: float) -> None:
        with self._lock:
            self._drive_cycles.append(max(0.0, float(ms)))

    @staticmethod
    def _summarize(buf: deque[float]) -> dict[str, Any]:
        vals = list(buf)
        if not vals:
            return {"last": None, "p95": None, "n": 0}
        return {"last": round(vals[-1], 2), "p95": _p95(vals), "n": len(vals)}

    def summary(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                "tick_ms": self._summarize(self._ticks),
                "snapshot_ms": self._summarize(self._snapshots),
                "drive_cycle_ms": self._summarize(self._drive_cycles),
            }


def _verify_in_artifact_store(artifact_store: Any, project: str, sha: str, size: int) -> bool:
    """Return True iff the exact content SHA-256 is durably readable from ArtifactStore."""
    if artifact_store is None:
        return False
    ref = {"id": f"sha256:{sha}", "sha256": sha, "size": size, "project": project}
    for method_name in ("get_compact", "get"):
        fn = getattr(artifact_store, method_name, None)
        if not callable(fn):
            continue
        try:
            if method_name == "get_compact":
                data = fn(ref, project=project, max_bytes=max(size + 64, 1024))
            else:
                data = fn(ref, project=project)
            if isinstance(data, (bytes, bytearray)) and hashlib.sha256(data).hexdigest() == sha:
                return True
        except Exception:
            continue
    return False


def _is_protected_path(io_dir: Path, path: Path) -> bool:
    rel_parts = [p.lower() for p in path.relative_to(io_dir).parts]
    if any(part in _PROTECTED_DIR_NAMES for part in rel_parts[:-1]):
        return True
    name_low = path.name.lower()
    return any(tok in name_low for tok in _PROTECTED_NAME_TOKENS)


def cleanup_transient_io(
    io_dir: str | Path,
    artifact_store: Any,
    *,
    project: str,
    older_than_days: int = 7,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Delete transient files in ``io_dir`` older than ``older_than_days`` ONLY if verified in ArtifactStore.

    Scientific reply archives and unverified files are never deleted.
    """
    root = Path(io_dir)
    if not root.exists() or not root.is_dir():
        return {"deleted": [], "skipped_unverified": [], "skipped_protected": [], "skipped_recent": [], "errors": []}
    now_dt = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff_ts = (now_dt - timedelta(days=max(0, int(older_than_days)))).timestamp()

    deleted: list[str] = []
    skipped_unverified: list[str] = []
    skipped_protected: list[str] = []
    skipped_recent: list[str] = []
    errors: list[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        if _is_protected_path(root, path):
            skipped_protected.append(rel)
            continue
        try:
            st = path.stat()
        except OSError as exc:
            errors.append(f"{rel}: {exc}")
            continue
        if st.st_mtime >= cutoff_ts:
            skipped_recent.append(rel)
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            errors.append(f"{rel}: {exc}")
            continue
        sha = hashlib.sha256(raw).hexdigest()
        if not _verify_in_artifact_store(artifact_store, project, sha, len(raw)):
            skipped_unverified.append(rel)
            continue
        try:
            path.unlink()
            deleted.append(rel)
        except OSError as exc:
            errors.append(f"{rel}: {exc}")

    return {
        "deleted": deleted,
        "skipped_unverified": skipped_unverified,
        "skipped_protected": skipped_protected,
        "skipped_recent": skipped_recent,
        "errors": errors,
    }


__all__ = ["TickInstrumentation", "cleanup_transient_io"]
