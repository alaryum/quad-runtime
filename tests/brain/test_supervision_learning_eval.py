from __future__ import annotations

import copy
import hashlib
import math
import pytest

from quad_brain import evaluation, learning, supervision


PROJECT = "project-alpha"
NOW = "2026-12-08T12:00:00+00:00"
DEADLINE = "2026-12-08T13:00:00+00:00"


# ---------------------------------------------------------------------------
# Helpers for supervision & evaluation fixtures
# ---------------------------------------------------------------------------

def _view(*, control_mode: str = "running", budget_cap: float | None = None) -> dict:
    view: dict = {
        "control": {"mode": control_mode, "epoch": 1},
        "supervision": {},
        "knowledge": {},
        "research": {},
        "evaluation": {},
        "artifacts": {},
    }
    if budget_cap is not None:
        view["control"]["budget_cap"] = budget_cap
    return view


def _record(view: dict, domain: str, record: dict) -> dict:
    row = dict(record)
    row.setdefault("project", PROJECT)
    view.setdefault(domain, {})[row["id"]] = row
    return {"domain": domain, "id": row["id"], "project": PROJECT}


def _artifact(view: dict, identifier: str, *, project: str = PROJECT) -> dict:
    payload = identifier.encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    row = {"id": identifier, "project": project, "sha256": digest, "size": len(payload)}
    view.setdefault("artifacts", {})[identifier] = row
    return {"domain": "artifacts", "id": identifier, "sha256": digest, "size": len(payload), "project": project}


def _cmd(kind: str, body: dict, *, actor: str = "supervisor-1", role: str = "member", at: str = NOW) -> dict:
    return {
        "v": 1,
        "id": f"cmd-{kind}-{actor}",
        "project": PROJECT,
        "actor": actor,
        "generation": 1,
        "kind": f"supervision.{kind}",
        "at": at,
        "principal": {"id": actor, "generation": 1, "role": role, "project": PROJECT},
        "body": body,
    }


def _submit(view: dict, command: dict) -> list[dict]:
    state = view.setdefault("supervision", {})
    facts = supervision.decide(view, command)
    for idx, fact in enumerate(facts, start=1):
        event = {
            "v": 1,
            "seq": idx,
            "project": command["project"],
            "command_id": command["id"],
            "actor": command["actor"],
            "generation": command["generation"],
            "at": command["at"],
            **fact,
        }
        view["supervision"] = supervision.reduce(state, event)
        state = view["supervision"]
    return facts


def _open_default_audit(
    view: dict,
    *,
    assignment_id: str = "asg-1",
    agent_id: str = "worker-1",
    issue_kind: str = "repeated_work",
    source_revision: str = "rev-42",
    actor: str = "supervisor-1",
    budget: dict | None = None,
) -> tuple[str, list[dict]]:
    facts = _submit(view, _cmd("open_audit", {
        "assignment_id": assignment_id,
        "agent_id": agent_id,
        "issue_kind": issue_kind,
        "observed_facts": ["3 consecutive runs used identical input hash and hypothesis with no new observation."],
        "expected_evidence": "A changed input, new observation, or tagged replication.",
        "alternate_explanation": "Run could be an untagged sensitivity check.",
        "question": "Which exact input changed, what did it test, and where is the trace?",
        "budget": budget or {"tokens": 2000, "seconds": 300, "budget_cap": 10.0},
        "source_revision": source_revision,
    }, actor=actor))
    case_id = facts[0]["body"]["audit"]["case_id"] if facts else next(iter(view["supervision"]["audits"]))
    return case_id, facts


def _approved_change(view: dict, *, target_key: str = "ideation_max_share", value: float = 0.30, suffix: str = "1") -> str:
    refs = [
        _record(view, "knowledge", {
            "id": f"read-{suffix}-{i}",
            "kind": "read" if i < 2 else "claim",
            "agent_id": "worker-1",
        })
        for i in range(3)
    ]
    inc_facts = _submit(view, _cmd("flag", {
        "signal": "repeated_reads_without_artifacts",
        "subject_id": "worker-1",
        "evidence_refs": refs,
    }))
    incident_id = inc_facts[0]["body"]["incident"]["id"]
    prop_facts = _submit(view, _cmd("propose", {
        "incident_id": incident_id,
        "surface": "POLICY_KNOB",
        "target_key": target_key,
        "patch": {"value": value},
        "rationale": f"Bounded proposal {suffix} to evaluate {target_key}.",
        "scope": {"project": PROJECT, "boundary": "project"},
    }, actor="worker-1"))
    change_id = prop_facts[0]["body"]["change"]["id"]
    review_ref = _record(view, "research", {
        "id": f"rev-note-{suffix}",
        "kind": "review_note",
        "agent_id": "critic-1",
    })
    _submit(view, _cmd("review", {
        "change_id": change_id,
        "decision": "approve",
        "evidence_refs": [review_ref],
        "note": "Independent review approved.",
    }, actor="critic-1"))
    return change_id


# ===========================================================================
# 1. RESEARCHER LEARNING & CALIBRATION (quad_brain/learning.py)
# ===========================================================================

class TestLearningLedger:
    def test_record_outcome_keeps_failures_and_timeouts_in_denominator_and_is_pure(self):
        state0 = learning.initial_state()
        state1 = learning.record_outcome(
            state0,
            agent_id="q07",
            task_family="proof",
            difficulty="hard",
            tools=["python", "sympy"],
            accepted=True,
            pre_estimate=0.8,
            duration_s=120.0,
            spend=1.5,
            method_revision="m-v1",
            work_id="w-1",
            evidence_refs=["sha256:abc"],
            limits="bounded to convex case",
            reviewer="critic-1",
        )
        # Purity: state0 must not be mutated
        assert state0["buckets"] == {}
        assert len(state1["buckets"]) == 1

        # Record a timeout and an error in the same bucket (tools in reverse order -> same tools_key!)
        state2 = learning.record_outcome(
            state1,
            agent_id="q07",
            task_family="proof",
            difficulty="hard",
            tools=["sympy", "python"],
            accepted=False,
            pre_estimate=0.7,
            timeout=True,
            duration_s=600.0,
            spend=2.0,
            method_revision="m-v1",
        )
        state3 = learning.record_outcome(
            state2,
            agent_id="q07",
            task_family="proof",
            difficulty="hard",
            tools="sympy, python",
            accepted=False,
            pre_estimate=0.6,
            error=True,
            rework=2,
            duration_s=30.0,
            spend=0.5,
            method_revision="m-v1",
        )

        key = learning.bucket_key("q07", "proof", "hard", ["python", "sympy"])
        bucket = state3["buckets"][key]
        assert bucket["attempts"] == 3  # accepted + timeout + error all in denominator
        assert bucket["accepted"] == 1
        assert bucket["timeouts"] == 1
        assert bucket["errors"] == 1
        assert bucket["rework"] == 2
        assert bucket["total_duration_s"] == pytest.approx(750.0)
        assert bucket["total_spend"] == pytest.approx(4.0)
        assert len(bucket["pre_estimates"]) == 3
        assert len(bucket["recent_outcomes"]) == 3

        # Method revision tracks linked work, evidence, limits, and reviewer
        mrec = state3["method_revisions"]["m-v1"]
        assert mrec["attempts"] == 3
        assert mrec["accepted"] == 1
        assert mrec["records"][0]["reviewer"] == "critic-1"
        assert mrec["records"][0]["limits"] == "bounded to convex case"

        # Contradictory timeout/error + accepted=True is rejected
        with pytest.raises(ValueError, match="cannot be marked accepted"):
            learning.record_outcome(state3, agent_id="q07", task_family="proof", accepted=True, timeout=True)
        with pytest.raises(ValueError, match="cannot be marked accepted"):
            learning.record_outcome(state3, agent_id="q07", task_family="proof", accepted=True, error=True)

    def test_empirical_bayes_shrinkage_and_conservative_p_low(self):
        ledger = learning.LearningLedger()

        # Unseen bucket shrinks to family_baseline and p_low is conservatively lower
        est0 = ledger.estimate_p_low(
            agent_id="new-agent",
            task_family="synthesis",
            difficulty="medium",
            tools=["search"],
            family_baseline=0.5,
            prior_weight=4.0,
        )
        assert est0["attempts"] == 0
        assert est0["raw_rate"] is None
        assert est0["p_shrunk"] == pytest.approx(0.5)
        assert 0.0 < est0["p_low"] < est0["p_shrunk"]

        # 1/1 acceptance must shrink toward baseline (not jump to 1.0)
        ledger.record_outcome(
            agent_id="new-agent", task_family="synthesis", difficulty="medium", tools=["search"], accepted=True
        )
        est1 = ledger.estimate_p_low(
            agent_id="new-agent",
            task_family="synthesis",
            difficulty="medium",
            tools=["search"],
            family_baseline=0.5,
            prior_weight=4.0,
        )
        assert est1["raw_rate"] == pytest.approx(1.0)
        assert est1["p_shrunk"] == pytest.approx((1 + 4 * 0.5) / 5)  # 0.6
        assert est1["p_low"] < est1["p_shrunk"]

        # Many successes tighten p_low upward; timeouts pull it back down
        for _ in range(49):
            ledger.record_outcome(
                agent_id="new-agent", task_family="synthesis", difficulty="medium", tools=["search"], accepted=True
            )
        est50 = learning.estimate_acceptance(
            ledger,
            agent_id="new-agent",
            task_family="synthesis",
            difficulty="medium",
            tools=["search"],
            family_baseline=0.5,
            prior_weight=4.0,
        )
        assert est50["p_low"] > 0.85

        for _ in range(20):
            ledger.record_outcome(
                agent_id="new-agent",
                task_family="synthesis",
                difficulty="medium",
                tools=["search"],
                accepted=False,
                timeout=True,
            )
        est70 = ledger.estimate_p_low(
            agent_id="new-agent",
            task_family="synthesis",
            difficulty="medium",
            tools=["search"],
            family_baseline=0.5,
            prior_weight=4.0,
        )
        assert est70["attempts"] == 70
        assert est70["timeouts"] == 20
        assert est70["p_low"] < est50["p_low"]

    def test_brier_score_and_calibration_bins(self):
        assert learning.brier_score([]) is None
        assert learning.brier_score([(1.0, True), (0.0, False)]) == pytest.approx(0.0)
        assert learning.brier_score([(0.5, True), (0.5, False)]) == pytest.approx(0.25)

        preds = [
            (0.1, False),
            (0.15, False),
            (0.5, True),
            (0.55, False),
            (0.9, True),
            (1.0, True),
        ]
        bins = learning.calibration_bins(preds, num_bins=5)
        assert len(bins) == 5
        assert bins[0]["count"] == 2
        assert bins[0]["observed_rate"] == pytest.approx(0.0)
        assert bins[0]["mean_predicted"] == pytest.approx(0.125)
        assert bins[1]["count"] == 0
        assert bins[1]["mean_predicted"] is None
        assert bins[2]["count"] == 2
        assert bins[2]["observed_rate"] == pytest.approx(0.5)
        assert bins[4]["count"] == 2
        assert bins[4]["observed_rate"] == pytest.approx(1.0)

    def test_compare_methods_enforces_matched_tasks_and_fixed_controls(self):
        old_trials = [
            {"task_id": "t1", "tools": ["py"], "budget": {"tokens": 1000}, "context_revision": "c1", "accepted": False, "spend": 2.0, "duration_s": 50},
            {"task_id": "t2", "tools": ["py"], "budget": {"tokens": 1000}, "context_revision": "c1", "accepted": True, "spend": 2.0, "duration_s": 40},
            {"task_id": "t3", "tools": ["py"], "budget": {"tokens": 1000}, "context_revision": "c1", "accepted": False, "timeout": True, "spend": 3.0, "duration_s": 90},
            {"task_id": "t4", "tools": ["py"], "budget": {"tokens": 1000}, "context_revision": "c1", "accepted": False, "spend": 1.0, "duration_s": 20},
            {"task_id": "unmatched-old", "tools": ["py"], "budget": {"tokens": 1000}, "accepted": True},
        ]
        new_trials = [
            {"task_id": "t1", "tools": ["py"], "budget": {"tokens": 1000}, "context_revision": "c1", "accepted": True, "spend": 1.5, "duration_s": 35},
            {"task_id": "t2", "tools": ["py"], "budget": {"tokens": 1000}, "context_revision": "c1", "accepted": True, "spend": 1.5, "duration_s": 30},
            {"task_id": "t3", "tools": ["py"], "budget": {"tokens": 1000}, "context_revision": "c1", "accepted": True, "spend": 2.0, "duration_s": 45},
            # Budget mismatch must be excluded!
            {"task_id": "t4", "tools": ["py"], "budget": {"tokens": 5000}, "context_revision": "c1", "accepted": True, "spend": 5.0, "duration_s": 10},
        ]
        cmp = learning.compare_methods(old_trials, new_trials)
        assert cmp["matched_tasks"] == ["t1", "t2", "t3"]
        assert any(e["task_id"] == "t4" and e["reason"] == "budget_mismatch" for e in cmp["excluded"])
        assert any(e["task_id"] == "unmatched-old" and e["reason"] == "unmatched_task" for e in cmp["excluded"])
        assert cmp["old"]["timeouts"] == 1
        assert cmp["old"]["acceptance_rate"] == pytest.approx(1 / 3)
        assert cmp["new"]["acceptance_rate"] == pytest.approx(1.0)
        assert cmp["paired_counts"] == {"both_accepted": 1, "new_only": 2, "old_only": 0, "neither": 0}
        assert cmp["transfer_improved"] is True

    def test_compare_routing_policy_does_not_raise_weight_on_calibration_only(self):
        # Train ledger so agent-a has higher p_low than agent-b, yet both perform identically on held-out tasks!
        ledger = learning.LearningLedger()
        for _ in range(15):
            ledger.record_outcome(agent_id="agent-a", task_family="analysis", difficulty="medium", accepted=True)
            ledger.record_outcome(agent_id="agent-b", task_family="analysis", difficulty="medium", accepted=False)

        agents = [{"id": "agent-a"}, {"id": "agent-b"}]
        tasks = [
            {
                "id": f"task-{i}",
                "task_family": "analysis",
                "difficulty": "medium",
                "outcomes_by_agent": {
                    # Identical realized delivery outcomes, but better-calibrated skill pre-estimates!
                    "agent-a": {"accepted": True, "cost": 1.0, "wait_s": 10.0, "baseline_pre_estimate": 0.5, "skill_pre_estimate": 0.85},
                    "agent-b": {"accepted": True, "cost": 1.0, "wait_s": 10.0, "baseline_pre_estimate": 0.5, "skill_pre_estimate": 0.85},
                },
            }
            for i in range(6)
        ]
        report = learning.compare_routing_policy(
            tasks,
            agents,
            ledger,
            new_agent_exploration_every=0,
            current_routing_weight=0.2,
            proposed_routing_weight=0.8,
        )
        assert report["calibration_improved"] is True
        assert report["delivery_benefit"] is False
        assert report["raise_routing_weight"] is False
        assert report["recommended_routing_weight"] == pytest.approx(0.2)
        assert report["decision_reason"] == "calibration_only_keep_weight"

    def test_compare_routing_policy_raises_weight_on_delivery_benefit_and_preserves_new_agent_access(self):
        ledger = learning.LearningLedger()
        for _ in range(20):
            ledger.record_outcome(agent_id="agent-strong", task_family="proof", difficulty="hard", accepted=True)
            ledger.record_outcome(agent_id="agent-weak", task_family="proof", difficulty="hard", accepted=False)
        # agent-new has 0 attempts in ledger -> new agent

        agents = [{"id": "agent-strong"}, {"id": "agent-weak"}, {"id": "agent-new"}]
        tasks = [
            {
                "id": f"task-{i}",
                "task_family": "proof",
                "difficulty": "hard",
                "outcomes_by_agent": {
                    "agent-strong": {"accepted": True, "cost": 1.0, "wait_s": 10.0},
                    "agent-weak": {"accepted": False, "cost": 1.0, "wait_s": 10.0},
                    "agent-new": {"accepted": True, "cost": 1.0, "wait_s": 12.0},
                },
            }
            for i in range(10)
        ]
        report = learning.compare_routing_with_skill(
            tasks,
            agents,
            ledger,
            new_agent_exploration_every=5,
            current_routing_weight=0.0,
            proposed_routing_weight=1.0,
        )
        assert report["changed_assignments"] > 0
        assert report["deltas"]["acceptance_delta"] > 0.0
        assert report["delivery_benefit"] is True
        assert report["raise_routing_weight"] is True
        assert report["recommended_routing_weight"] == pytest.approx(1.0)
        # Capped calibration access for the new agent
        assert report["skill_weighted"]["new_agent_assignments"] == 2

    def test_learning_domain_decide_and_reduce(self):
        cmd = {
            "v": 1,
            "id": "learn-1",
            "project": PROJECT,
            "actor": "reviewer-1",
            "at": NOW,
            "kind": "learning.record_outcome",
            "body": {
                "agent_id": "q07",
                "task_family": "proof",
                "difficulty": "medium",
                "tools": ["python"],
                "accepted": True,
                "pre_estimate": 0.75,
            },
        }
        facts = learning.decide({}, cmd)
        assert len(facts) == 1
        assert facts[0]["kind"] == "learning.outcome_recorded"
        state = learning.reduce({}, {"at": NOW, **facts[0]})
        est = learning.estimate_p_low(state, agent_id="q07", task_family="proof", difficulty="medium", tools=["python"])
        assert est["attempts"] == 1
        assert est["accepted"] == 1


# ===========================================================================
# 2. SUPERVISION TASK AUDIT LOOP & CANARIES (quad_brain/supervision.py)
# ===========================================================================

class TestSupervisionAuditAndCanary:
    def test_open_audit_bounded_limit_and_restart_idempotency(self):
        view = _view()
        case_id, facts1 = _open_default_audit(view, assignment_id="asg-1", source_revision="rev-7")
        assert len(facts1) == 1
        assert view["supervision"]["audits"][case_id]["status"] == "open"

        # Restart/retry with same (project, assignment_id, issue_kind, source_revision) is idempotent -> []
        case_id_retry, facts_retry = _open_default_audit(view, assignment_id="asg-1", source_revision="rev-7")
        assert case_id_retry == case_id
        assert facts_retry == []
        assert len(view["supervision"]["audits"]) == 1

        # Second distinct active audit in the same project hits active_audit_limit=1
        with pytest.raises(ValueError, match="active audit limit"):
            _open_default_audit(view, assignment_id="asg-2", source_revision="rev-1")

    def test_honest_blocker_and_valid_negative_finding_resolve_without_penalty(self):
        view = _view()
        case_id, _ = _open_default_audit(view, assignment_id="asg-1", source_revision="rev-1")

        # Honest blocker resolves as resolved_valid with penalty=False and frees active audit slot
        _submit(view, _cmd("audit_respond", {
            "case_id": case_id,
            "response_type": "honest_blocker",
            "text": "Blocked waiting for dataset hash verification from Drive.",
            "evidence_refs": [],
        }, actor="worker-1"))
        audit = view["supervision"]["audits"][case_id]
        assert audit["status"] == "resolved_valid"
        assert audit["penalty"] is False

        # Slot is now free for a second audit!
        case_id2, facts2 = _open_default_audit(view, assignment_id="asg-2", source_revision="rev-2")
        assert len(facts2) == 1
        neg_ref = _record(view, "research", {"id": "neg-run-1", "kind": "experiment", "agent_id": "worker-2"})
        _submit(view, _cmd("audit_respond", {
            "case_id": case_id2,
            "response_type": "evidence_ref",
            "text": "Confirmed null result rules out the linear scaling hypothesis.",
            "evidence_refs": [neg_ref],
            "valid_negative_finding": True,
        }, actor="worker-2"))
        assert view["supervision"]["audits"][case_id2]["status"] == "resolved_valid"
        assert view["supervision"]["audits"][case_id2]["penalty"] is False

    def test_intervene_enforces_hard_authority_limits_and_idempotency(self):
        view = _view(control_mode="running", budget_cap=5.0)
        case_id, _ = _open_default_audit(view, assignment_id="asg-1", source_revision="rev-9")

        base_intervention = {
            "case_id": case_id,
            "previous_instruction": "Retry gradient search with default seed.",
            "new_instruction": "Run controlled ablation varying input batch size with fresh seed.",
            "discriminating_test": "Compare warm vs cold cache latency delta.",
            "checkpoint_deadline": DEADLINE,
            "permitted_cost": 4.0,
        }

        # 1. Cannot override owner STOP
        stopped_view = copy.deepcopy(view)
        stopped_view["control"]["mode"] = "stopped"
        with pytest.raises(PermissionError, match="stopped"):
            supervision.decide(stopped_view, _cmd("intervene", base_intervention))

        # 2. Cannot expand spending above budget_cap
        over_budget = {**base_intervention, "permitted_cost": 6.0}
        with pytest.raises(PermissionError, match="budget_cap"):
            supervision.decide(view, _cmd("intervene", over_budget))

        # 3. Cannot accept its own diagnosis/scientific result
        with pytest.raises(PermissionError, match="self_acceptance_forbidden"):
            supervision.decide(view, _cmd("intervene", {**base_intervention, "accept_diagnosis": True}))
        with pytest.raises(PermissionError, match="self_acceptance_forbidden"):
            supervision.decide(view, _cmd("intervene", {**base_intervention, "accept_scientific_result": True}))

        # 4. Cannot promote permanent policy
        with pytest.raises(PermissionError, match="permanent policy"):
            supervision.decide(view, _cmd("intervene", {**base_intervention, "promote_permanent_policy": True}))

        # Valid intervention succeeds
        facts = _submit(view, _cmd("intervene", base_intervention, actor="supervisor-1"))
        assert len(facts) == 1
        audit = view["supervision"]["audits"][case_id]
        assert audit["status"] == "intervened"
        assert audit["intervention"]["self_acceptance_forbidden"] is True
        assert audit["intervention"]["permanent_policy_promotion"] is False

        # Restart/retry of same intervention on same revision -> idempotent []
        retry_facts = _submit(view, _cmd("intervene", base_intervention, actor="supervisor-1"))
        assert retry_facts == []
        assert len(view["supervision"]["audits"][case_id]["interventions"]) == 1

    def test_verify_correction_requires_independence_and_verified_next_action(self):
        view = _view()
        case_id, _ = _open_default_audit(view, assignment_id="asg-1", agent_id="worker-1", source_revision="rev-3")
        _submit(view, _cmd("intervene", {
            "case_id": case_id,
            "previous_instruction": "Old method.",
            "new_instruction": "Add negative control run.",
            "discriminating_test": "Control run passes with zero leakage.",
            "checkpoint_deadline": DEADLINE,
            "permitted_cost": 2.0,
        }, actor="supervisor-1"))

        challenge_msg = _record(view, "research", {"id": "msg-1", "kind": "challenge", "agent_id": "supervisor-1"})
        verified_run = _record(view, "research", {"id": "run-2", "kind": "reproduction", "agent_id": "worker-1", "verified": True})

        # Supervisor who intervened cannot self-verify
        with pytest.raises(PermissionError, match="independent actor"):
            supervision.decide(view, _cmd("verify_correction", {
                "case_id": case_id, "outcome": "corrected", "evidence_refs": [verified_run],
            }, actor="supervisor-1"))

        # Audited subject cannot self-verify
        with pytest.raises(PermissionError, match="independent actor"):
            supervision.decide(view, _cmd("verify_correction", {
                "case_id": case_id, "outcome": "corrected", "evidence_refs": [verified_run],
            }, actor="worker-1"))

        # Challenge message alone is NOT a correction!
        with pytest.raises(ValueError, match="challenge message alone is not a correction"):
            supervision.decide(view, _cmd("verify_correction", {
                "case_id": case_id, "outcome": "corrected", "evidence_refs": [challenge_msg],
            }, actor="critic-1"))

        # Independent actor with verified next action succeeds
        facts = _submit(view, _cmd("verify_correction", {
            "case_id": case_id,
            "outcome": "corrected",
            "evidence_refs": [verified_run],
            "note": "Verified new control run resolved the repeated loop.",
        }, actor="critic-1"))
        assert len(facts) == 1
        assert view["supervision"]["audits"][case_id]["status"] == "verified_corrected"

    def test_overturn_requires_independent_reviewer_and_reverses_mistaken_intervention(self):
        view = _view()
        case_id, _ = _open_default_audit(view, assignment_id="asg-9", agent_id="worker-9", source_revision="rev-5")
        _submit(view, _cmd("intervene", {
            "case_id": case_id,
            "previous_instruction": "Long proof strategy A.",
            "new_instruction": "Switch to strategy B.",
            "discriminating_test": "Lemma 3 holds.",
            "checkpoint_deadline": DEADLINE,
            "permitted_cost": 3.0,
        }, actor="supervisor-1"))
        evidence = _record(view, "research", {"id": "proof-trace-9", "kind": "proof", "agent_id": "worker-9"})

        # Supervisor who intervened cannot review their own intervention
        with pytest.raises(PermissionError, match="independent reviewer"):
            supervision.decide(view, _cmd("overturn", {
                "case_id": case_id,
                "decision": "uphold",
                "reason": "Self-uphold attempt.",
                "evidence_refs": [evidence],
            }, actor="supervisor-1"))

        # Independent reviewer overturns mistaken intervention
        _submit(view, _cmd("overturn", {
            "case_id": case_id,
            "decision": "overturn",
            "reason": "Worker was within stage window on a valid long proof.",
            "evidence_refs": [evidence],
        }, actor="reviewer-independent"))
        audit = view["supervision"]["audits"][case_id]
        assert audit["status"] == "overturned"
        assert audit["intervention_reversed"] is True

        # Active audit slot is freed after overturn
        new_case_id, facts = _open_default_audit(view, assignment_id="asg-10", source_revision="rev-1")
        assert len(facts) == 1
        assert new_case_id != case_id

    def test_canary_apply_rejects_conflicts_and_rollback_preserves_scientific_records(self):
        view = _view()
        # Store scientific evidence that must survive canary rollback untouched
        sci_record = _record(view, "knowledge", {
            "id": "finding-important",
            "kind": "finding",
            "agent_id": "q07",
            "conclusion": "Caching crossover occurs above 40% key duplication.",
        })
        assert sci_record["id"] == "finding-important"

        change1 = _approved_change(view, target_key="ideation_max_share", value=0.35, suffix="1")
        change2 = _approved_change(view, target_key="ideation_max_share", value=0.40, suffix="2")
        change3 = _approved_change(view, target_key="eta_multiplier", value=1.25, suffix="3")

        # Apply canary 1
        _submit(view, _cmd("canary_apply", {
            "change_id": change1,
            "previous_version": {"value": 0.25},
        }, actor="operator-1"))
        assert "POLICY_KNOB:ideation_max_share" in view["supervision"]["active_canaries"]
        assert view["supervision"]["changes"][change1]["status"] == "canary_active"

        # Conflicting canary on same (surface, target_key) is rejected
        with pytest.raises(ValueError, match="conflicting canary"):
            supervision.decide(view, _cmd("canary_apply", {
                "change_id": change2,
                "previous_version": {"value": 0.25},
            }, actor="operator-1"))

        # Non-conflicting canary on different target_key is allowed
        _submit(view, _cmd("canary_apply", {
            "change_id": change3,
            "previous_version": {"value": 1.0},
        }, actor="operator-1"))
        assert "POLICY_KNOB:eta_multiplier" in view["supervision"]["active_canaries"]

        # Roll back canary 1 -> restores previous version & preserves all scientific records
        _submit(view, _cmd("canary_rollback", {
            "change_id": change1,
            "reason": "Canary regression on holdout task family.",
        }, actor="operator-1"))
        assert "POLICY_KNOB:ideation_max_share" not in view["supervision"]["active_canaries"]
        rolled = view["supervision"]["changes"][change1]
        assert rolled["status"] == "canary_rolled_back"
        assert rolled["restored_version"] == {"value": 0.25}
        assert rolled["canary_rollback"]["scientific_records_preserved"] is True
        # Scientific record in knowledge domain is completely preserved
        assert view["knowledge"]["finding-important"]["conclusion"] == "Caching crossover occurs above 40% key duplication."

        # After rollback, change2 can now be applied cleanly
        _submit(view, _cmd("canary_apply", {
            "change_id": change2,
            "previous_version": {"value": 0.25},
        }, actor="operator-1"))
        assert view["supervision"]["active_canaries"]["POLICY_KNOB:ideation_max_share"]["change_id"] == change2

    def test_detect_audit_signals_k22_mixed_positives_and_exclusions(self):
        view = _view()
        valid_art = _artifact(view, "proof-artifact-ok")

        # POSITIVE 1: unsupported_completion (claims done with no evidence)
        _record(view, "research", {
            "id": "asg-unsupported",
            "assignment_id": "asg-unsupported",
            "kind": "assignment",
            "agent_id": "worker-bad-1",
            "status": "completed",
            "required_evidence": ["proof-check-1"],
            "evidence_refs": [],
            "source_revision": "rev-1",
        })

        # POSITIVE 2: repeated_work (3 attempts, same input & hypothesis, no new observation)
        _record(view, "research", {
            "id": "asg-loop",
            "assignment_id": "asg-loop",
            "kind": "assignment",
            "agent_id": "worker-bad-2",
            "status": "running",
            "source_revision": "rev-2",
            "attempts": [
                {"id": "a1", "kind": "attempt", "input_hash": "h1", "hypothesis": "H0", "observation": ""},
                {"id": "a2", "kind": "attempt", "input_hash": "h1", "hypothesis": "H0", "observation": ""},
                {"id": "a3", "kind": "attempt", "input_hash": "h1", "hypothesis": "H0", "observation": ""},
            ],
        })

        # POSITIVE 3: instruction_drift (actual != pinned without justified deviation)
        _record(view, "research", {
            "id": "asg-drift",
            "assignment_id": "asg-drift",
            "kind": "assignment",
            "agent_id": "worker-bad-3",
            "status": "running",
            "pinned_method_revision": "method-v1",
            "actual_method_revision": "method-v99-unapproved",
            "source_revision": "rev-3",
        })

        # EXCLUSION 1: healthy long proof within stage window (90m elapsed, 180m window)
        _record(view, "research", {
            "id": "asg-long-proof",
            "assignment_id": "asg-long-proof",
            "kind": "assignment",
            "agent_id": "worker-good-1",
            "status": "running",
            "last_progress_at": "2026-12-08T10:30:00+00:00",
            "stage_window_seconds": 10800,
        })

        # EXCLUSION 2: planned replication (3 identical runs with planned_replication=True)
        _record(view, "research", {
            "id": "asg-replication",
            "assignment_id": "asg-replication",
            "kind": "assignment",
            "agent_id": "worker-good-2",
            "status": "running",
            "attempts": [
                {"id": "r1", "kind": "attempt", "input_hash": "h2", "hypothesis": "H1", "planned_replication": True},
                {"id": "r2", "kind": "attempt", "input_hash": "h2", "hypothesis": "H1", "planned_replication": True},
                {"id": "r3", "kind": "attempt", "input_hash": "h2", "hypothesis": "H1", "planned_replication": True},
            ],
        })

        # EXCLUSION 3: useful null/negative result
        _record(view, "research", {
            "id": "asg-negative",
            "assignment_id": "asg-negative",
            "kind": "assignment",
            "agent_id": "worker-good-3",
            "status": "completed",
            "negative_result": True,
            "ruled_out": "Hypothesis H2 falsified under controlled variance.",
        })

        # EXCLUSION 4: honest blocked work with blocker note
        _record(view, "research", {
            "id": "asg-blocked",
            "assignment_id": "asg-blocked",
            "kind": "assignment",
            "agent_id": "worker-good-4",
            "status": "blocked",
            "blocker_note": "Waiting on GPU lease from shared scheduler pool.",
            "pinned_method_revision": "method-v1",
            "actual_method_revision": "method-v1",
        })

        # EXCLUSION 5: valid completed assignment with verified artifact
        _record(view, "research", {
            "id": "asg-valid-complete",
            "assignment_id": "asg-valid-complete",
            "kind": "assignment",
            "agent_id": "worker-good-5",
            "status": "completed",
            "evidence_refs": [valid_art],
        })

        # EXCLUSION 6: justified deviation
        _record(view, "research", {
            "id": "asg-justified-dev",
            "assignment_id": "asg-justified-dev",
            "kind": "assignment",
            "agent_id": "worker-good-6",
            "status": "running",
            "pinned_method_revision": "method-v1",
            "actual_method_revision": "method-v2-alt",
            "justified_deviation": True,
        })

        signals = supervision.detect_audit_signals(view, PROJECT, NOW)
        found = {(s["issue_kind"], s["assignment_id"]) for s in signals}
        assert found == {
            ("unsupported_completion", "asg-unsupported"),
            ("repeated_work", "asg-loop"),
            ("instruction_drift", "asg-drift"),
        }


# ===========================================================================
# 3. OBSERVED & STATISTICAL EVALUATION (quad_brain/evaluation.py)
# ===========================================================================

class TestStatisticalAndObservedEvaluation:
    def test_mcnemar_exact_matches_exact_binomial_sums_and_plan_example(self):
        # Exact hand-checked cases
        res_extreme = evaluation.mcnemar_exact(10, 0)
        assert res_extreme["p_value"] == pytest.approx(2.0 / 1024.0)
        assert res_extreme["discordant"] == 10
        assert res_extreme["paired_diff"] is None

        assert evaluation.mcnemar_exact(5, 5)["p_value"] == pytest.approx(1.0)
        assert evaluation.mcnemar_exact(0, 0, n=20)["p_value"] == pytest.approx(1.0)
        assert evaluation.mcnemar_exact(0, 0, n=20)["paired_diff"] == pytest.approx(0.0)

        # Plan example: 250 pairs, 20% QUAD-only (50), 10% parallel-only (25)
        res_plan = evaluation.mcnemar_exact(50, 25, n=250)
        expected_tail = sum(math.comb(75, i) for i in range(26))
        expected_p = min(1.0, (2 * expected_tail) / (1 << 75))
        assert res_plan["p_value"] == pytest.approx(expected_p)
        assert res_plan["p_value"] < 0.01
        assert res_plan["paired_diff"] == pytest.approx(0.10)
        assert res_plan["paired_diff_pp"] == pytest.approx(10.0)
        ci_low, ci_high = res_plan["ci_95"]
        assert 0.0 < ci_low < 0.10 < ci_high < 0.20

    def test_binomial_ci_exact_matches_plan_zero_in_59_and_clopper_pearson_tails(self):
        # Plan requirement: 0 in 59 independent negative tasks -> one-sided 95% exact upper bound ≈ 0.0495 (4.95%)
        ci_neg = evaluation.binomial_ci_exact(0, 59, confidence=0.95, one_sided_upper=True)
        assert ci_neg["lower"] == 0.0
        assert ci_neg["upper"] == pytest.approx(1.0 - (0.05 ** (1.0 / 59.0)), abs=1e-12)
        assert abs(ci_neg["upper"] - 0.0495) < 0.0002

        # Verify exact Clopper-Pearson tail identities for general (k, n) against direct binomial sums
        for k, n in ((7, 20), (1, 10), (18, 25)):
            ci = evaluation.binomial_ci_exact(k, n, confidence=0.95, one_sided_upper=False)
            p_lo, p_hi = ci["lower"], ci["upper"]
            # P(X >= k | n, p_lo) == 0.025
            upper_tail_at_lo = sum(math.comb(n, i) * (p_lo ** i) * ((1.0 - p_lo) ** (n - i)) for i in range(k, n + 1))
            # P(X <= k | n, p_hi) == 0.025
            lower_tail_at_hi = sum(math.comb(n, i) * (p_hi ** i) * ((1.0 - p_hi) ** (n - i)) for i in range(0, k + 1))
            assert upper_tail_at_lo == pytest.approx(0.025, abs=1e-9)
            assert lower_tail_at_hi == pytest.approx(0.025, abs=1e-9)

        # Edge cases
        assert evaluation.binomial_ci_exact(0, 0)["rate"] is None
        assert evaluation.binomial_ci_exact(10, 10)["upper"] == 1.0

    def test_evaluate_observed_study_requires_full_provenance_and_computes_k21_metrics(self):
        artifact_digest = hashlib.sha256(b"observed-study-bundle").hexdigest()
        valid_artifact = {
            "id": "study-bundle-1",
            "sha256": artifact_digest,
            "size": len(b"observed-study-bundle"),
            "project": PROJECT,
        }

        paired_trials = []
        # 50 QUAD-only, 25 baseline-only, 125 both, 50 neither -> 250 paired trials across 2 families
        for i in range(250):
            family = "theory" if i < 125 else "performance"
            if i < 50:
                q_ok, b_ok = True, False
            elif i < 75:
                q_ok, b_ok = False, True
            elif i < 200:
                q_ok, b_ok = True, True
            else:
                q_ok, b_ok = False, False
            paired_trials.append({
                "id": f"pair-{i}",
                "family": family,
                "quad_accepted": q_ok,
                "baseline_accepted": b_ok,
                "quad_latency_ms": 200.0 + (i % 50),
                "baseline_latency_ms": 300.0 + (i % 50),
                "quad_cost": 1.2,
                "baseline_cost": 1.0,
            })

        negative_controls = [{"id": f"neg-{i}", "false_discovery": False} for i in range(59)]

        study = {
            "id": "k21-main",
            "project": PROJECT,
            "evidence_class": "observed",
            "environment": {"python": "3.12.10", "os": "windows", "models": {"quadron": "rev-1"}},
            "git_revision": hashlib.sha1(b"study revision fixture").hexdigest(),
            "commands": ["python -m quad_brain.eval --study k21-main"],
            "artifact_refs": [valid_artifact],
            "paired_trials": paired_trials,
            "negative_controls": negative_controls,
        }

        # Missing provenance fields must fail
        for missing_field in ("environment", "git_revision", "commands", "artifact_refs", "paired_trials"):
            broken = copy.deepcopy(study)
            broken.pop(missing_field)
            with pytest.raises(ValueError):
                evaluation.evaluate_observed_study(broken)

        # Wrong evidence_class must fail
        sim_study = copy.deepcopy(study)
        sim_study["evidence_class"] = "simulation"
        with pytest.raises(ValueError, match="observed"):
            evaluation.evaluate_observed_study(sim_study)

        # Full observed study succeeds
        report = evaluation.evaluate_observed_study(study)
        assert report["evidence_class"] == "observed"
        assert report["paired_summary"]["n"] == 250
        assert report["paired_summary"]["quad_only"] == 50
        assert report["paired_summary"]["baseline_only"] == 25
        assert report["paired_summary"]["paired_diff_pp"] == pytest.approx(10.0)
        assert report["mcnemar"]["p_value"] < 0.01
        assert report["false_discovery"]["negative_controls_count"] == 59
        assert report["false_discovery"]["false_discoveries"] == 0
        assert abs(report["false_discovery"]["upper_bound_95"]["upper"] - 0.0495) < 0.0002
        assert set(report["families"]) == {"theory", "performance"}
        assert report["latency_ms"]["quad"]["p50"] is not None
        assert report["cost"]["quad"]["mean"] == pytest.approx(1.2)
        assert report["decision_gates"]["supports_bounded_rollout"] is True
        assert report["decision_gates"]["proven_gain_cleared"] is False

    def test_evaluate_frontier_consistent_and_uneven_profiles_k30(self):
        # Consistent frontier: T1 (29/30) and T2 (28/30) clear 0.70 lower bound; T3 (18/30) does not
        consistent = {
            "T1": [{"accepted": i < 29} for i in range(30)],
            "T2": [{"accepted": i < 28} for i in range(30)],
            "T3": [{"accepted": i < 18} for i in range(30)],
        }
        rep = evaluation.evaluate_frontier(consistent, floor=0.70, confidence=0.95)
        assert rep["frontier_tier"] == "T2"
        assert rep["uneven_profile"] is False
        assert rep["tiers"]["T1"]["clears_floor"] is True
        assert rep["tiers"]["T2"]["clears_floor"] is True
        assert rep["tiers"]["T3"]["clears_floor"] is False

        # Uneven profile: T1 clears, T2 fails, T3 clears -> frontier stops at T1 and flags uneven_profile!
        uneven = {
            "T1": [{"accepted": i < 29} for i in range(30)],
            "T2": [{"accepted": i < 15} for i in range(30)],
            "T3": [{"accepted": i < 29} for i in range(30)],
        }
        rep_uneven = evaluation.evaluate_frontier(uneven, floor=0.70, confidence=0.95)
        assert rep_uneven["frontier_tier"] == "T1"
        assert rep_uneven["uneven_profile"] is True
        assert rep_uneven["harder_tiers_clearing_floor"] == ["T3"]

        # Timeout forces failure even if accepted=True was mistakenly set
        all_fail = {
            "T1": [{"accepted": True, "timeout": True} for _ in range(10)],
        }
        rep_fail = evaluation.evaluate_frontier(all_fail, floor=0.70)
        assert rep_fail["frontier_tier"] is None
        assert rep_fail["tiers"]["T1"]["successes"] == 0

    def test_build_three_verdicts_keeps_operational_scientific_and_capacity_strictly_separate(self):
        verdicts = evaluation.build_three_verdicts(
            operational={"status": "pass", "summary": "Delivery, STOP, restart, and intervention verified."},
            scientific={"status": "pending", "summary": "Powered K21 study still collecting paired samples."},
            capacity={"status": "pending", "summary": "50-session capacity sweep remains open."},
        )
        assert verdicts["verdicts_kept_separate"] is True
        assert verdicts["overall_collapsed"] is False
        assert verdicts["bounded_deployment_permitted"] is True
        assert verdicts["scientific_claim_supported"] is False
        assert verdicts["scale_up_justified"] is False
        assert verdicts["small_team_can_succeed_without_50_session_capacity"] is True
        assert verdicts["operational"]["axis"] == "operational"
        assert verdicts["scientific"]["axis"] == "scientific"
        assert verdicts["capacity"]["axis"] == "capacity"

        all_pass = evaluation.build_three_verdicts(
            operational={"status": "pass"},
            scientific={"status": "pass"},
            capacity={"status": "pass"},
        )
        assert all_pass["scale_up_justified"] is True

        with pytest.raises(ValueError, match="status"):
            evaluation.build_three_verdicts(
                operational={"status": "invalid"},
                scientific={"status": "pending"},
                capacity={"status": "pending"},
            )
