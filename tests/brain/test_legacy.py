from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path

from quad_brain.legacy import (
    ManifestMismatchError,
    build_import_plan,
    command_for_plan,
    decide,
    reduce,
)


class LegacyPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture_dir = Path.cwd() / ".legacy-test-fixtures"
        self.fixture_dir.mkdir(exist_ok=True)
        self.path = self.fixture_dir / "legacy.sqlite3"
        self.addCleanup(self._cleanup_fixture)
        self._make_database()

    def _cleanup_fixture(self) -> None:
        for suffix in ("", "-wal", "-shm", "-journal"):
            Path(f"{self.path}{suffix}").unlink(missing_ok=True)
        self.fixture_dir.rmdir()

    def _make_database(self, *, schema_version: str = "4") -> None:
        if self.path.exists():
            self.path.unlink()
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(
                """
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE projects (id TEXT PRIMARY KEY, title TEXT NOT NULL);
                CREATE TABLE tasks (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, title TEXT, status TEXT NOT NULL);
                CREATE TABLE task_dependencies (task_id TEXT NOT NULL, depends_on_task_id TEXT NOT NULL);
                CREATE TABLE jobs (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, status TEXT NOT NULL);
                CREATE TABLE attempts (id TEXT PRIMARY KEY, job_id TEXT NOT NULL, state TEXT NOT NULL);
                CREATE TABLE quadron_sessions (session_id TEXT PRIMARY KEY, project_id TEXT, status TEXT NOT NULL);
                CREATE TABLE quadron_packets (packet_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, status TEXT NOT NULL);
                CREATE TABLE epistemic_ledger (
                    entry_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, kind TEXT NOT NULL,
                    title TEXT NOT NULL, body TEXT NOT NULL, card_json TEXT,
                    status TEXT NOT NULL, evidence_artifact_hash TEXT
                );
                CREATE TABLE artifacts (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, sha256 TEXT NOT NULL);
                CREATE TABLE fabric_signals (signal_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, status TEXT NOT NULL);
                CREATE TABLE mystery_table (id TEXT PRIMARY KEY, project_id TEXT NOT NULL);
                """
            )
            db.executemany(
                "INSERT INTO meta(key,value) VALUES(?,?)",
                [
                    ("schema_version", schema_version),
                    ("tfacf_schema", "1"),
                    ("nexus_schema", "2"),
                    ("profile_identity", "legacy-profile"),
                ],
            )
            db.executemany("INSERT INTO projects(id,title) VALUES(?,?)", [("old-p", "Old"), ("other-p", "Other")])
            db.executemany(
                "INSERT INTO tasks(id,project_id,title,status) VALUES(?,?,?,?)",
                [
                    ("open-task", "old-p", "open", "ready"),
                    ("closed-task", "old-p", "closed", "done"),
                    ("other-task", "other-p", "other", "ready"),
                ],
            )
            db.executemany(
                "INSERT INTO task_dependencies(task_id,depends_on_task_id) VALUES(?,?)",
                [("open-task", "closed-task"), ("open-task", "other-task")],
            )
            db.executemany(
                "INSERT INTO jobs(id,project_id,status) VALUES(?,?,?)",
                [("closed-job", "old-p", "collected"), ("uncertain-job", "old-p", "unknown"), ("other-job", "other-p", "sent")],
            )
            db.executemany(
                "INSERT INTO attempts(id,job_id,state) VALUES(?,?,?)",
                [("attempt-live", "uncertain-job", "sent"), ("attempt-other", "other-job", "sent")],
            )
            db.executemany(
                "INSERT INTO quadron_packets(packet_id,project_id,status) VALUES(?,?,?)",
                [("packet-done", "old-p", "HARVESTED"), ("packet-live", "old-p", "SENT_UNCONFIRMED")],
            )
            db.executemany(
                "INSERT INTO quadron_sessions(session_id,project_id,status) VALUES(?,?,?)",
                [("session-retired", "old-p", "RETIRED"), ("session-quarantine", "old-p", "QUARANTINED_NO_ROLLOUT")],
            )
            good_hash = "a" * 64
            db.executemany(
                "INSERT INTO epistemic_ledger(entry_id,project_id,kind,title,body,card_json,status,evidence_artifact_hash) "
                "VALUES(?,?,?,?,?,?,?,?)",
                [
                    ("claim-good", "old-p", "CLAIM", "claim", "body", '{"source":"test"}', "PROPOSED", good_hash),
                    ("claim-bad", "old-p", "CLAIM", "bad", "body", "{broken", "VERIFIED", None),
                    ("claim-other", "other-p", "CLAIM", "other", "body", "{}", "VERIFIED", None),
                ],
            )
            db.executemany(
                "INSERT INTO artifacts(id,project_id,sha256) VALUES(?,?,?)",
                [("artifact-bad", "old-p", "not-a-hash"), ("artifact-other", "other-p", good_hash)],
            )
            db.executemany(
                "INSERT INTO fabric_signals(signal_id,project_id,status) VALUES(?,?,?)",
                [("signal-open", "old-p", "open"), ("signal-done", "old-p", "complete"), ("signal-other", "other-p", "open")],
            )
            db.executemany("INSERT INTO mystery_table(id,project_id) VALUES(?,?)", [("mystery", "old-p"), ("other", "other-p")])
            db.commit()

    def _plan(self, **kwargs):
        arguments = {
            "source_project": "old-p",
            "target_project": "new-p",
            "generation": 7,
        }
        arguments.update(kwargs)
        return build_import_plan(self.path, **arguments)

    def test_plan_is_deterministic_scoped_and_read_only(self) -> None:
        original = self.path.read_bytes()
        plan = self._plan()
        again = self._plan(expected_manifest_sha256=plan["source_manifest"]["sha256"])

        self.assertEqual(plan["plan_id"], again["plan_id"])
        self.assertEqual(plan["source_manifest"], again["source_manifest"])
        self.assertEqual(plan["generation_fence"]["generation"], 7)
        self.assertEqual(plan["generation_fence"]["source_manifest_sha256"], plan["source_manifest"]["sha256"])
        self.assertEqual(plan["tables"]["epistemic_ledger"]["candidate"], 1)
        self.assertEqual(plan["tables"]["epistemic_ledger"]["quarantined"], 1)
        self.assertEqual(plan["tables"]["epistemic_ledger"]["out_of_scope_rows"], 1)
        self.assertEqual(plan["tables"]["task_dependencies"]["candidate"], 1)
        self.assertEqual(plan["tables"]["task_dependencies"]["out_of_scope_rows"], 1)
        self.assertEqual(plan["tables"]["attempts"]["selected_rows"], 1)
        self.assertEqual(plan["tables"]["attempts"]["out_of_scope_rows"], 1)
        self.assertEqual(plan["tables"]["jobs"]["archive"], 1)
        self.assertEqual(plan["tables"]["jobs"]["quarantined"], 1)
        self.assertEqual(plan["tables"]["quadron_packets"]["archive"], 1)
        self.assertEqual(plan["tables"]["quadron_packets"]["quarantined"], 1)
        self.assertEqual(plan["tables"]["quadron_sessions"]["archive"], 1)
        self.assertEqual(plan["tables"]["quadron_sessions"]["quarantined"], 1)
        self.assertEqual(plan["tables"]["fabric_signals"]["quarantined"], 1)
        self.assertEqual(plan["tables"]["fabric_signals"]["archive"], 1)
        self.assertEqual(plan["tables"]["mystery_table"]["unrecognized"], 1)
        self.assertEqual(plan["counts"]["dispatch_closed"], 4)
        self.assertGreaterEqual(plan["counts"]["dispatch_quarantined"], 4)
        self.assertFalse(plan["imported"])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(Path(f"{self.path}-wal").exists())
        self.assertFalse(Path(f"{self.path}-journal").exists())

    def test_manifest_mismatch_and_project_scope_are_rejected(self) -> None:
        with self.assertRaises(ManifestMismatchError):
            self._plan(expected_manifest_sha256="0" * 64)
        with self.assertRaises(ValueError):
            self._plan(source_project="absent")
        with self.assertRaises(ValueError):
            self._plan(generation=0)

    def test_unknown_dispatch_state_is_reported_and_quarantined(self) -> None:
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("INSERT INTO jobs(id,project_id,status) VALUES('job-odd','old-p','awaiting_magic')")
            db.commit()
        plan = self._plan()
        self.assertEqual(plan["tables"]["jobs"]["unrecognized"], 1)
        self.assertGreaterEqual(plan["counts"]["dispatch_quarantined"], 5)
        self.assertIn("unknown_dispatch_state", plan["issue_counts"])

    def test_unsupported_schema_is_not_mapped(self) -> None:
        self._make_database(schema_version="99")
        plan = self._plan()
        self.assertFalse(plan["source_schema"]["supported"])
        self.assertEqual(plan["tables"]["epistemic_ledger"]["candidate"], 0)
        self.assertGreater(plan["counts"]["unrecognized"], 0)
        self.assertGreater(plan["counts"]["dispatch_quarantined"], 0)

    def test_preview_command_is_project_and_generation_fenced(self) -> None:
        plan = self._plan()
        command = command_for_plan(plan, command_id="cmd-1", actor="owner-1", at="2026-12-08T00:00:00+00:00")
        self.assertEqual(command["project"], "new-p")
        self.assertEqual(command["generation"], 7)
        events = decide({"legacy": {"plans": {}}}, command)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["kind"], "legacy.plan_previewed")
        state = reduce({}, events[0])
        self.assertIn(plan["plan_id"], state["plans"])
        self.assertEqual(decide({"legacy": state}, command), [])
        self.assertEqual(reduce(state, {"kind": "other.event", "body": {}}), state)

        wrong_project = dict(command)
        wrong_project["project"] = "other-project"
        with self.assertRaises(ValueError):
            decide({}, wrong_project)

        command["generation"] = 8
        with self.assertRaises(ValueError):
            decide({}, command)


if __name__ == "__main__":
    unittest.main()
