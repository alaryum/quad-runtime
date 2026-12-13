"""Offline intake and dashboard projection for observed Harmony evidence.

This module never upgrades evidence labels or manufactures measurements. The
caller supplies a report and a separate artifact directory; artifact bytes are
resolved from disk and the existing release evaluator verifies their hashes
and bindings. Missing measurement and usage coverage stays explicit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from . import evaluation, learning

RATE_DENOMINATORS = {
    "critical_delivery_rate": "total",
    "critical_comprehension_rate": "total",
    "critical_info_discovery_rate": "planted",
    "semantic_recovery_rate": "injected",
    "unintentional_redundant_work_rate": "total_turns",
}
USAGE_FIELDS = ("tokens", "wall_seconds", "provider_requests")


def file_evidence_resolver(artifact_dir: str | Path):
    """Return a resolver reading ``<artifact id>.json`` from an independent store."""
    root = Path(artifact_dir).resolve()

    def resolve(ref: dict[str, Any]) -> bytes | None:
        artifact_id = ref.get("id") if isinstance(ref, dict) else None
        if not isinstance(artifact_id, str) or not artifact_id or Path(artifact_id).name != artifact_id:
            return None
        path = (root / f"{artifact_id}.json").resolve()
        if path.parent != root:
            return None
        try:
            return path.read_bytes()
        except OSError:
            return None

    return resolve


def _coverage(report: dict[str, Any]) -> dict[str, Any]:
    metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    provenance = report.get("measurement_provenance")
    manifest_refs = provenance.get("artifact_refs") if isinstance(provenance, dict) else None
    # Evaluator output remains authoritative for trust; this surface only states
    # reported denominators and the manifest's declared per-metric ID counts.
    return {
        name: {
            "reported_denominator": (raw.get(denominator) if isinstance(raw, dict) else None),
            "required": evaluation.HARMONY_MIN_SAMPLES[name],
            "manifest_measurement_count": None,
            "manifest_reference_count": len(manifest_refs) if isinstance(manifest_refs, list) else 0,
        }
        for name, denominator in RATE_DENOMINATORS.items()
        for raw in [metrics.get(name)]
    }


def build_harmony_dashboard(report: dict[str, Any], artifact_dir: str | Path) -> dict[str, Any]:
    """Create dashboard-ready observed results, retaining all missing coverage."""
    resolver = file_evidence_resolver(artifact_dir)
    evaluated = evaluation.evaluate_harmony_benchmark(report, trusted_evidence_resolver=resolver)
    coverage = _coverage(report)
    zero = evaluated["gates"]["zero_invariant_evidence"]
    usage = report.get("usage_telemetry")
    usage_values = usage if isinstance(usage, dict) else {}
    usage_summary = {
        key: usage_values.get(key) for key in USAGE_FIELDS
    }
    def valid_usage(key: str, value: Any) -> bool:
        if key == "wall_seconds":
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and value >= 0
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    missing_usage = [key for key in USAGE_FIELDS if not valid_usage(key, usage_values.get(key))]
    missing_coverage = [
        name for name, value in coverage.items()
        if not isinstance(value["reported_denominator"], int) or isinstance(value["reported_denominator"], bool)
        or value["reported_denominator"] < value["required"]
    ]
    for name, metric in evaluated["metrics"].items():
        if name in coverage:
            coverage[name]["reported_denominator"] = metric.get("denominator")
    return {
        "schema": "quad.harmony.observed_dashboard.v1",
        "project": report.get("project"),
        "evidence_class": report.get("evidence_class", "unknown"),
        "release_eligible_evidence": evaluated["release_eligible_evidence"],
        "all_gates_passed": evaluated["all_gates_passed"],
        "failed_gates": evaluated["failed_gates"],
        "gates": evaluated["gates"],
        "metrics": evaluated["metrics"],
        "measurement_coverage": coverage,
        "missing_measurement_coverage": missing_coverage,
        "zero_invariant_missing": zero.get("missing_metrics", []),
        "usage_telemetry": {
            "values": usage_summary,
            "missing_fields": missing_usage,
            "complete": not missing_usage,
            "provenance_verified": evaluated["measurement_provenance_valid"],
        },
        "paired_vs_solo": evaluated["paired_vs_solo"],
        "measurement_provenance": evaluated["gates"]["measurement_provenance"],
    }



def verified_structure_outcome(runtime, project: str, reference: dict[str, Any], artifact_dir: str | Path) -> dict[str, Any]:
    """Resolve owner-supplied independent evidence before creating a learning command body."""
    resolver = file_evidence_resolver(artifact_dir)
    raw = resolver(reference)
    if not raw:
        raise ValueError("structure evidence artifact is missing")
    report = json.loads(raw)
    if not isinstance(report, dict) or report.get("evidence_class") != "observed":
        raise ValueError("structure routing requires observed evidence")
    if report.get("project") != project:
        raise PermissionError("structure evidence belongs to a different project")
    state = runtime.snapshot(project).get("learning") or {}
    selection = next((row["selection"] for row in state.get("structure_selections") or []
                      if (row.get("selection") or {}).get("experiment_id") == report.get("experiment_id")), None)
    if selection is None:
        raise ValueError("no durable pre-outcome selection matches this evidence")
    data = json.dumps(selection, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if report.get("selection_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError("structure evidence does not bind the saved selection")
    recorder, verifier = report.get("recorder"), report.get("independent_verifier")
    if not isinstance(recorder, str) or not recorder.strip() or not isinstance(verifier, str) or not verifier.strip():
        raise ValueError("structure evidence requires separate recorder and verifier identities")
    if recorder.strip().casefold() == verifier.strip().casefold():
        raise ValueError("structure verifier must be independent of the recorder")
    learning.record_structure_outcomes(
        state, project=project, selection=selection, outcomes=report.get("outcomes"),
        verification_ref=reference, trusted_evidence_resolver=lambda _ref: raw,
    )
    return {"experiment_id": selection["experiment_id"], "outcomes": report["outcomes"],
            "verification_ref": reference, "trusted_evidence_verified": True,
            "recorder": recorder.strip(), "independent_verifier": verifier.strip()}

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate observed QUAD Harmony evidence offline")
    parser.add_argument("report", type=Path, help="Observed benchmark report JSON")
    parser.add_argument("artifacts", type=Path, help="Independent artifact directory (<artifact id>.json)")
    parser.add_argument("--output", type=Path, help="Write dashboard JSON here; defaults to stdout")
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    dashboard = build_harmony_dashboard(report, args.artifacts)
    rendered = json.dumps(dashboard, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if dashboard["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
