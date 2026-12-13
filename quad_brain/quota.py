"""Separate 5-hour and weekly quota telemetry readers and scheduling.sample formatting (WS-6.5 / ADR-12).

Never fabricates telemetry. Tracks 5-hour and weekly limits separately per pool so
scheduling distinguishes short-term burst limits from weekly exhaustion.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

DEFAULT_COST_PRIORS: dict[str, float] = {
    "codex": 0.3,
    "claude": 4.0,
    "neon": 4.0,
    "neon:gemini": 4.0,
    "neon:claude_gpt": 4.0,
    "chatgpt": 0.0,
}

_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


@dataclass(frozen=True)
class QuotaReading:
    pool: str
    window: str  # "5h" | "weekly" | "credits"
    remaining_pct: float
    reset_at: str | None
    observed_at: str
    source: str  # "probe" | "owner" | "agent_browser"
    raw: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_agy_usage(stdout: str, *, observed_at: str | None = None) -> list[QuotaReading]:
    """Parse real `agy usage` tab-separated output into separate 5h and weekly QuotaReading records."""
    obs = observed_at or _now_iso()
    readings: list[QuotaReading] = []
    for raw_line in str(stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in raw_line.split("\t") if p.strip()]
        if len(parts) < 3:
            continue
        group_label, window_label, pct_str = parts[0], parts[1], parts[2]
        reset_at = parts[3] if len(parts) >= 4 else None
        m = _PCT_RE.search(pct_str)
        if not m:
            continue
        pct = max(0.0, min(100.0, float(m.group(1))))
        gl = group_label.lower()
        if "gemini" in gl:
            pool = "neon:gemini"
        elif "claude" in gl or "gpt" in gl:
            pool = "neon:claude_gpt"
        else:
            pool = "neon:" + re.sub(r"[^a-z0-9]+", "_", gl).strip("_")
        wl = window_label.lower()
        if "five hour" in wl or "5h" in wl or "5 hour" in wl:
            window = "5h"
        elif "week" in wl:
            window = "weekly"
        else:
            window = "credits"
        readings.append(QuotaReading(
            pool=pool, window=window, remaining_pct=pct, reset_at=reset_at,
            observed_at=obs, source="probe", raw=line,
        ))
    return readings


def summarize_pool_windows(readings: Sequence[QuotaReading]) -> dict[str, dict[str, Any]]:
    """Aggregate readings per pool while preserving separate 5h and weekly constraints."""
    by_pool: dict[str, dict[str, QuotaReading]] = {}
    for r in readings:
        by_pool.setdefault(r.pool, {})[r.window] = r
    out: dict[str, dict[str, Any]] = {}
    for pool, win_map in sorted(by_pool.items()):
        r5 = win_map.get("5h")
        rw = win_map.get("weekly")
        rc = win_map.get("credits")
        candidates: list[tuple[float, str]] = []
        if r5 is not None:
            candidates.append((r5.remaining_pct, "5h"))
        if rw is not None:
            candidates.append((rw.remaining_pct, "weekly"))
        if rc is not None:
            candidates.append((rc.remaining_pct, "credits"))
        if not candidates:
            continue
        eff_pct, binding = min(candidates, key=lambda x: x[0])
        latest = max(win_map.values(), key=lambda x: x.observed_at)
        out[pool] = {
            "pool": pool,
            "five_hour_remaining_pct": r5.remaining_pct if r5 else None,
            "five_hour_reset_at": r5.reset_at if r5 else None,
            "weekly_remaining_pct": rw.remaining_pct if rw else None,
            "weekly_reset_at": rw.reset_at if rw else None,
            "effective_remaining_pct": eff_pct,
            "binding_window": binding,
            "source": latest.source,
            "observed_at": latest.observed_at,
        }
    return out


def to_scheduling_sample(pool_summary: Mapping[str, Any], *, ttl_seconds: int | None = None) -> dict[str, Any]:
    """Convert a pool window summary into a `scheduling.sample` command body."""
    source = str(pool_summary.get("source") or "owner")
    ttl = int(ttl_seconds) if ttl_seconds is not None else (1800 if source == "probe" else 7200)
    return {
        "pool": str(pool_summary["pool"]),
        "remaining_units": float(pool_summary["effective_remaining_pct"]),
        "five_hour_remaining_pct": pool_summary.get("five_hour_remaining_pct"),
        "five_hour_reset_at": pool_summary.get("five_hour_reset_at"),
        "weekly_remaining_pct": pool_summary.get("weekly_remaining_pct"),
        "weekly_reset_at": pool_summary.get("weekly_reset_at"),
        "binding_window": pool_summary.get("binding_window"),
        "ttl_seconds": ttl,
        "source": source,
        "observed_at": str(pool_summary.get("observed_at") or _now_iso()),
    }


def cost_prior_for(pool: str) -> float:
    p = str(pool or "").strip().lower()
    if p in DEFAULT_COST_PRIORS:
        return DEFAULT_COST_PRIORS[p]
    if p.startswith("neon"):
        return DEFAULT_COST_PRIORS["neon"]
    return 1.0


def weekly_pace(current: Mapping[str, Any], previous: Mapping[str, Any], now: datetime) -> dict[str, float] | None:
    """Estimate the week's budget pressure from consecutive observations of the same window."""
    reset = current.get("reset_at")
    if not reset or reset != previous.get("reset_at"):
        return None
    reset_at = datetime.fromisoformat(str(reset))
    observed = datetime.fromisoformat(str(current["observed_at"]))
    sampled_before = datetime.fromisoformat(str(previous["observed_at"]))
    interval = (observed - sampled_before).total_seconds() / 3600
    remaining_hours = (reset_at - now).total_seconds() / 3600
    remaining_units = float(current["remaining_units"])
    used_units = float(previous["remaining_units"]) - remaining_units
    if interval <= 0 or not sampled_before < observed <= now < reset_at or remaining_units <= 0 or used_units < 0:
        return None
    recent_rate = used_units / interval
    available_rate = remaining_units / remaining_hours
    return {"observed_units_per_hour": recent_rate, "remaining_units_per_hour": available_rate,
            "pressure_ratio": recent_rate / available_rate}
