import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from quad_brain import scheduling
from quad_brain.runtime import Runtime


class PlanHistoryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "profile.sqlite3"
        self.runtime = Runtime(self.db, {"scheduling": scheduling})
        self.owner = {"id": "owner", "project": "test", "generation": 1, "role": "owner"}

    def command(self, key, kind="scheduling.plan", body=None):
        return {"id": key, "kind": kind, "project": "test", "v": 1, "actor": "owner", "generation": 1,
                "at": "2026-12-09T00:00:00+00:00", "body": body or {"tasks": []}}

    def test_append_retry_rollback_restart_and_rebuild_retain_full_history(self):
        first = self.command("first")
        self.runtime.submit(first, principal=self.owner)
        self.runtime.submit(first, principal=self.owner)
        second = self.command("second")

        def fail_after_write(db, _events):
            saved = json.loads(db.execute("SELECT state_json FROM projections WHERE domain='scheduling'").fetchone()[0])
            self.assertEqual(["first", "second"], [item["plan_id"] for item in saved["plan_decisions"]])
            raise RuntimeError("roll back test transaction")

        with self.assertRaisesRegex(RuntimeError, "roll back test"):
            self.runtime.submit_batch([second], principal=self.owner, transaction_hook=fail_after_write)
        self.assertEqual(["first"], [p["plan_id"] for p in self.runtime.snapshot("test")["scheduling"]["plan_decisions"]])
        self.runtime.submit(second, principal=self.owner)
        self.runtime.submit(self.command("reserve", "scheduling.reserve", {"pool": "absent"}), principal=self.owner)
        full = self.runtime.snapshot("test")
        self.assertEqual(["first", "second"], [p["plan_id"] for p in full["scheduling"]["plan_decisions"]])
        self.assertEqual(full["scheduling"], self.runtime.snapshot_domains("test", "scheduling")["scheduling"])
        self.assertEqual(self.runtime.snapshot_with_quota("test"), full)
        self.assertEqual(self.runtime.working_snapshot_with_quota("test")["scheduling"],
                         {**full["scheduling"], "plan_decisions": []})
        reopened = Runtime(self.db, {"scheduling": scheduling})
        self.assertEqual(reopened.snapshot("test"), full)
        self.assertEqual(reopened.rebuild("test"), full)

    def test_existing_unindexed_profile_and_old_writer_are_visible_after_upgrade(self):
        self.runtime.submit(self.command("original"), principal=self.owner)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DROP INDEX scheduling_working_projection")
            state = json.loads(db.execute("SELECT state_json FROM projections WHERE domain='scheduling'").fetchone()[0])
            state["plan_decisions"][0]["note"] = "retained evidence"
            db.execute("UPDATE projections SET state_json=? WHERE domain='scheduling'", (json.dumps(state),))
        reopened = Runtime(self.db, {"scheduling": scheduling})
        self.assertEqual([], reopened.working_snapshot_with_quota("test")["scheduling"]["plan_decisions"])
        with closing(sqlite3.connect(self.db)) as db, db:
            # An old writer can update the original schema without advancing seq.
            state["pool_starts"] = {"quota-a": 3}
            db.execute("UPDATE projections SET state_json=? WHERE domain='scheduling'", (json.dumps(state),))
        self.assertEqual({"quota-a": 3}, reopened.working_snapshot_with_quota("test")["scheduling"]["pool_starts"])
        reopened.submit(self.command("following"), principal=self.owner)
        self.assertEqual("retained evidence", reopened.snapshot("test")["scheduling"]["plan_decisions"][0]["note"])

    def test_extension_domain_can_consume_the_complete_history(self):
        class Reader:
            @staticmethod
            def decide(view, command):
                return [{"kind": "counted", "body": {"plans": len(view["scheduling"]["plan_decisions"])}}]

            @staticmethod
            def reduce(state, event):
                return event["body"]

        runtime = Runtime(self.db, {"scheduling": scheduling, "reader": Reader})
        runtime.submit(self.command("one"), principal=self.owner)
        [event] = runtime.submit(self.command("count", "reader.count"), principal=self.owner)
        self.assertEqual(1, event["body"]["plans"])
