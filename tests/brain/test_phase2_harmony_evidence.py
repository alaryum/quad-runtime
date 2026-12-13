from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from quad_brain.harmony_evidence import build_harmony_dashboard, file_evidence_resolver


class Phase2HarmonyEvidenceTests(unittest.TestCase):
    def test_resolver_reads_separate_artifact_store_and_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"project":"p"}'
            (root / "manifest.json").write_bytes(payload)
            resolve = file_evidence_resolver(root)
            self.assertEqual(resolve({"id": "manifest"}), payload)
            self.assertIsNone(resolve({"id": "../manifest"}))
            self.assertIsNone(resolve({"id": "absent"}))

    def test_dashboard_keeps_missing_coverage_usage_and_release_evidence_explicit(self):
        report = {
            "evidence_class": "observed",
            "project": "p",
            "metrics": {"critical_delivery_rate": {"delivered": 0, "total": 0}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            result = build_harmony_dashboard(report, tmp)
        self.assertEqual(result["schema"], "quad.harmony.observed_dashboard.v1")
        self.assertFalse(result["all_gates_passed"])
        self.assertFalse(result["release_eligible_evidence"])
        self.assertIn("critical_delivery_rate", result["missing_measurement_coverage"])
        self.assertEqual(result["usage_telemetry"]["missing_fields"], ["tokens", "wall_seconds", "provider_requests"])
        self.assertFalse(result["usage_telemetry"]["complete"])
        self.assertFalse(result["measurement_provenance"]["passed"])


if __name__ == "__main__":
    unittest.main()
