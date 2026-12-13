import unittest
from unittest.mock import patch

from quad_brain.demo import run


class OfflineRecoveryTests(unittest.TestCase):
    def test_real_runtime_recovers_and_replays_without_provider_access(self):
        with (
            patch(
                "socket.socket.connect",
                side_effect=AssertionError("unexpected network request"),
            ),
            patch(
                "subprocess.Popen",
                side_effect=AssertionError("unexpected external process"),
            ),
        ):
            report = run()
        self.assertEqual(report["original"], "expired")
        self.assertEqual(report["replacement"], "worker-b")
        self.assertEqual(report["executions"], 1)
        self.assertEqual(report["result"], 34)
        self.assertEqual(report["replay"], "identical")
        self.assertIn("research.result_recorded", report["events"])
        self.assertIn("artifacts.recorded", report["events"])
        self.assertTrue(any(kind.startswith("dispatch.") for kind in report["events"]))
