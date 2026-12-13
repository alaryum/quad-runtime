from __future__ import annotations

import hashlib
import unittest

from quad_brain import supervision


PROJECT = "project-a"
NOW = "2026-12-08T12:00:00+00:00"


def _view() -> dict:
    return {"supervision": {}, "knowledge": {}, "research": {}, "evaluation": {}, "artifacts": {}}


def _record(view: dict, domain: str, record: dict) -> dict:
    record.setdefault("project", PROJECT)
    view.setdefault(domain, {})[record["id"]] = record
    return {"domain": domain, "id": record["id"], "project": PROJECT}


def _artifact(view: dict, identifier: str) -> dict:
    digest = hashlib.sha256(identifier.encode()).hexdigest()
    row = {"id": identifier, "project": PROJECT, "sha256": digest, "size": len(identifier.encode())}
    view["artifacts"][identifier] = row
    return {"id": identifier, "sha256": digest, "size": row["size"], "project": PROJECT}


def _command(kind: str, body: dict, *, actor: str = "supervisor", role: str = "member", at: str = NOW) -> dict:
    return {
        "v": 1, "id": f"cmd-{kind}", "project": PROJECT, "actor": actor,
        "generation": 1, "kind": f"supervision.{kind}", "at": at,
        "principal": {"id": actor, "generation": 1, "role": role, "project": PROJECT},
        "body": body,
    }


def _submit(view: dict, command: dict) -> list[dict]:
    state = view.setdefault("supervision", {})
    events = supervision.decide(view, command)
    for index, fact in enumerate(events, start=1):
        event = {"v": 1, "seq": index, "project": command["project"], "command_id": command["id"],
                 "actor": command["actor"], "generation": command["generation"], "at": command["at"], **fact}
        view["supervision"] = supervision.reduce(state, event)
        state = view["supervision"]
    return events


def _repeated_incident(view: dict) -> str:
    refs = []
    for index in range(3):
        refs.append(_record(view, "knowledge", {
            "id": f"read-{index}", "kind": "read" if index < 2 else "claim",
            "agent_id": "worker-1", "target_id": "claim-1",
        }))
    events = _submit(view, _command("flag", {
        "signal": "repeated_reads_without_artifacts", "subject_id": "worker-1", "evidence_refs": refs,
        "claimed_count": 900,
    }))
    return events[0]["body"]["incident"]["id"]


def _propose(view: dict, incident_id: str, *, actor: str = "worker-1") -> str:
    events = _submit(view, _command("propose", {
        "incident_id": incident_id,
        "surface": "POLICY_KNOB", "target_key": "ideation_max_share", "patch": {"value": 0.3},
        "rationale": "Test a bounded project proposal after repeated unproductive work.",
        "scope": {"project": PROJECT, "boundary": "project"},
    }, actor=actor))
    return events[0]["body"]["change"]["id"]


def _approve(view: dict, change_id: str, *, reviewer: str = "critic-1") -> None:
    evidence = _record(view, "research", {
        "id": f"review-evidence-{reviewer}", "kind": "review_note", "agent_id": reviewer,
    })
    _submit(view, _command("review", {
        "change_id": change_id, "decision": "approve", "evidence_refs": [evidence],
        "note": "Independent review completed against linked project evidence.",
    }, actor=reviewer))


def _measurement(view: dict, *, identifier: str, change_id: str, name: str,
                 window: str, value: float, direction: str = "max") -> dict:
    artifact_ref = _artifact(view, f"artifact-{identifier}")
    return _record(view, "evaluation", {
        "id": identifier, "kind": "measurement", "change_id": change_id,
        "metric_name": name, "window": window, "value": value,
        "direction": direction, "artifact_ref": artifact_ref, "source": "quad_runner",
    })


class SupervisionTests(unittest.TestCase):
    def test_repeated_reads_and_claims_need_three_linked_records_without_artifacts(self):
        view = _view()
        two_refs = [
            _record(view, "knowledge", {"id": f"short-{index}", "kind": "read", "agent_id": "worker-1"})
            for index in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "at least three"):
            supervision.decide(view, _command("flag", {
                "signal": "repeated_reads_without_artifacts", "subject_id": "worker-1", "evidence_refs": two_refs,
            }))

        third = _record(view, "knowledge", {"id": "short-2", "kind": "claim", "agent_id": "worker-1"})
        events = _submit(view, _command("flag", {
            "signal": "repeated_reads_without_artifacts", "subject_id": "worker-1",
            "evidence_refs": two_refs + [third], "claimed_count": 999,
        }))
        incident = events[0]["body"]["incident"]
        self.assertEqual(incident["explanation"]["calculation"]["matching_records"], 3)
        self.assertEqual(incident["explanation"]["calculation"]["artifact_references"], 0)
        self.assertNotIn("claimed_count", incident["explanation"]["calculation"])
        self.assertEqual(len(view["supervision"]["incidents"]), 1)

    def test_repeated_claim_without_artifact_evidence_is_not_invented_or_accepted(self):
        view = _view()
        command = _command("flag", {
            "signal": "repeated_reads_without_artifacts", "subject_id": "worker-1",
            "evidence_refs": [], "observations": [{"kind": "claim"}] * 100,
        })
        with self.assertRaisesRegex(ValueError, "requires evidence_refs"):
            supervision.decide(view, command)

        refs = []
        for index in range(3):
            refs.append(_record(view, "knowledge", {
                "id": f"with-artifact-{index}", "kind": "claim", "agent_id": "worker-1",
                "artifact_refs": [{"id": "not-a-verified-artifact"}],
            }))
        with self.assertRaisesRegex(ValueError, "cannot include records"):
            supervision.decide(view, _command("flag", {
                "signal": "repeated_reads_without_artifacts", "subject_id": "worker-1", "evidence_refs": refs,
            }))

    def test_stale_progress_uses_project_record_time_and_fixed_threshold(self):
        view = _view()
        assignment = _record(view, "research", {
            "id": "assignment-1", "assignment_id": "assignment-1", "kind": "assignment",
            "agent_id": "worker-1", "state": "running",
        })
        progress = _record(view, "research", {
            "id": "progress-1", "kind": "progress", "assignment_id": "assignment-1",
            "agent_id": "worker-1", "at": "2026-12-08T10:30:00+00:00",
        })
        events = _submit(view, _command("flag", {
            "signal": "stale_progress", "subject_id": "worker-1", "evidence_refs": [assignment, progress],
        }))
        calculation = events[0]["body"]["incident"]["explanation"]["calculation"]
        self.assertEqual(calculation["age_seconds"], 5400)
        self.assertEqual(calculation["threshold_seconds"], 3600)

        fresh = _record(view, "research", {
            "id": "progress-fresh", "kind": "progress", "assignment_id": "assignment-1",
            "agent_id": "worker-1", "at": "2026-12-08T11:30:00+00:00",
        })
        with self.assertRaisesRegex(ValueError, "below the 3600s"):
            supervision.decide(view, _command("flag", {
                "signal": "stale_progress", "subject_id": "worker-1", "evidence_refs": [assignment, fresh],
            }))

    def test_disputed_diagnosis_keeps_both_views_and_requires_independent_authors(self):
        view = _view()
        refs = [
            _record(view, "knowledge", {"id": "diagnosis-a", "kind": "diagnosis", "target_id": "claim-7",
                                          "diagnosis": "network timeout", "agent_id": "analyst-a"}),
            _record(view, "knowledge", {"id": "diagnosis-b", "kind": "diagnosis", "target_id": "claim-7",
                                          "diagnosis": "invalid input", "agent_id": "analyst-b"}),
        ]
        event = _submit(view, _command("flag", {
            "signal": "disputed_diagnosis", "subject_id": "claim-7", "evidence_refs": refs,
        }))[0]
        incident = event["body"]["incident"]
        self.assertEqual(incident["status"], "disputed")
        self.assertEqual(incident["explanation"]["calculation"]["distinct_agents"], 2)
        self.assertIn("without selecting", incident["explanation"]["reason"])

        refs[1]["id"] = "diagnosis-a"
        with self.assertRaisesRegex(ValueError, "distinct agents"):
            supervision.decide(view, _command("flag", {
                "signal": "disputed_diagnosis", "subject_id": "claim-7", "evidence_refs": refs,
            }))

    def test_challenge_accepts_independent_counterevidence_and_rejects_original_author(self):
        view = _view()
        refs = [
            _record(view, "knowledge", {"id": "diagnosis-a", "kind": "diagnosis", "target_id": "claim-7",
                                          "diagnosis": "network timeout", "agent_id": "analyst-a"}),
            _record(view, "knowledge", {"id": "diagnosis-b", "kind": "diagnosis", "target_id": "claim-7",
                                          "diagnosis": "invalid input", "agent_id": "analyst-b"}),
        ]
        _submit(view, _command("flag", {
            "signal": "disputed_diagnosis", "subject_id": "claim-7", "evidence_refs": refs,
        }))
        incident_id = next(iter(view["supervision"]["incidents"]))
        counter = _record(view, "knowledge", {
            "id": "counter-evidence", "kind": "diagnostic_test", "agent_id": "challenger",
        })
        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("challenge", {
                "incident_id": incident_id, "evidence_refs": [counter],
            }, actor="analyst-a"))
        events = _submit(view, _command("challenge", {
            "incident_id": incident_id, "evidence_refs": [counter], "note": "Both diagnoses omit the control run.",
        }, actor="challenger"))
        self.assertEqual(events[0]["body"]["challenge"]["challenged_by"], "challenger")
        self.assertEqual(view["supervision"]["incidents"][incident_id]["status"], "challenged")

    def test_proposal_scope_and_locked_targets_are_checked(self):
        view = _view()
        incident_id = _repeated_incident(view)
        base = {
            "incident_id": incident_id, "surface": "POLICY_KNOB", "target_key": "ideation_max_share",
            "patch": {"value": 0.3}, "rationale": "A narrow, reviewable proposal.",
            "scope": {"project": PROJECT, "boundary": "project"},
        }
        wrong_project = {**base, "scope": {"project": "project-b", "boundary": "project"}}
        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("propose", wrong_project, actor="worker-1"))
        locked = {**base, "target_key": "live_enabled", "patch": {"value": False}}
        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("propose", locked, actor="worker-1"))
        global_scope = {**base, "scope": {"project": PROJECT, "boundary": "global"}}
        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("propose", global_scope, actor="worker-1"))

    def test_independent_review_and_canary_regression_record_owner_rollback_decision(self):
        view = _view()
        incident_id = _repeated_incident(view)
        change_id = _propose(view, incident_id)
        own_review_ref = _record(view, "research", {"id": "author-review", "kind": "review_note", "agent_id": "worker-1"})
        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("review", {
                "change_id": change_id, "decision": "approve", "evidence_refs": [own_review_ref],
            }, actor="worker-1"))

        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("evaluate", {"change_id": change_id, "evidence_refs": []}))
        _approve(view, change_id)

        baseline = _measurement(view, identifier="baseline-1", change_id=change_id,
                                name="pass_rate", window="baseline", value=0.9)
        canary = _measurement(view, identifier="canary-1", change_id=change_id,
                              name="pass_rate", window="canary", value=0.7)
        events = _submit(view, _command("evaluate", {
            "change_id": change_id, "evidence_refs": [baseline, canary],
        }))
        outcome = events[0]["body"]["outcome"]
        self.assertEqual(outcome["result"], "regression")
        self.assertEqual(outcome["recommendation"], "rollback_review_required")
        self.assertFalse(outcome["automatic_rollback"])
        self.assertEqual(view["supervision"]["changes"][change_id]["status"], "rollback_recommended")

        rollback = {"change_id": change_id, "decision": "authorize", "evidence_refs": [baseline, canary],
                    "reason": "Canary pass rate regressed against its recorded baseline."}
        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("rollback", rollback, actor="lead-1", role="lead"))
        rollback_events = _submit(view, _command("rollback", rollback, actor="owner-1", role="owner"))
        self.assertEqual(rollback_events[0]["body"]["rollback"]["execution_status"], "not_executed_by_supervision")
        self.assertEqual(view["supervision"]["changes"][change_id]["status"], "rollback_authorized")

    def test_no_regression_is_not_automatic_promotion_and_measurements_need_artifacts(self):
        view = _view()
        change_id = _propose(view, _repeated_incident(view))
        _approve(view, change_id)
        baseline = _measurement(view, identifier="baseline-2", change_id=change_id,
                                name="pass_rate", window="baseline", value=0.7)
        canary = _measurement(view, identifier="canary-2", change_id=change_id,
                              name="pass_rate", window="canary", value=0.8)
        no_artifact = dict(view["evaluation"]["canary-2"])
        no_artifact["artifact_ref"] = {"domain": "artifacts", "id": "missing", "project": PROJECT,
                                        "sha256": "0" * 64, "size": 1}
        view["evaluation"]["canary-2"] = no_artifact
        with self.assertRaises(KeyError):
            supervision.decide(view, _command("evaluate", {
                "change_id": change_id, "evidence_refs": [baseline, canary],
            }))

        _measurement(view, identifier="canary-2", change_id=change_id,
                     name="pass_rate", window="canary", value=0.8)
        outcome = _submit(view, _command("evaluate", {
            "change_id": change_id, "evidence_refs": [baseline, canary],
        }))[0]["body"]["outcome"]
        self.assertEqual(outcome["result"], "no_regression")
        self.assertFalse(outcome["automatic_promotion"])
        self.assertEqual(view["supervision"]["changes"][change_id]["status"], "evaluated")

    def test_evidence_project_mismatch_and_unknown_events_are_isolated(self):
        view = _view()
        record = _record(view, "knowledge", {"id": "foreign", "kind": "read", "agent_id": "worker-1",
                                              "project": "project-b"})
        with self.assertRaises(PermissionError):
            supervision.decide(view, _command("flag", {
                "signal": "repeated_reads_without_artifacts", "subject_id": "worker-1",
                "evidence_refs": [record] * 3,
            }))
        initial = {"incidents": {"keep": {"project": PROJECT}}, "changes": {}}
        result = supervision.reduce(initial, {"project": PROJECT, "kind": "other.fact", "body": {}})
        self.assertEqual(result, initial)
        self.assertIsNot(result, initial)


if __name__ == "__main__":
    unittest.main()
