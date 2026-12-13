"""Pure deterministic Researcher Learning & Calibration ledger.

Tracks independently verified outcomes per (agent_id, task_family, difficulty, tools_key)
and method revision using only the Python standard library. Failures and timeouts always
remain in the denominator. Calibration improvements alone never raise routing weight
until a delivery benefit is demonstrated on matched tasks with fixed methods, budget,
and candidate pool.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Iterable, Sequence


DEFAULT_FAMILY_BASELINE = 0.5
DEFAULT_PRIOR_WEIGHT = 4.0
DEFAULT_Z = 1.96


def initial_state() -> dict[str, Any]:
    """Return an empty JSON-serializable learning ledger state."""
    return {
        "buckets": {},
        "method_revisions": {},
        "pre_estimates": [],
        "outcomes": [],
        "structure_experiments": [],
        "structure_selections": [],
    }


def canonical_tools_key(tools: Iterable[str] | str | None) -> str:
    """Normalize a tool set into a canonical deterministic string key."""
    if tools is None:
        return "none"
    if isinstance(tools, str):
        cleaned = [part.strip() for part in tools.split(",") if part.strip()]
    else:
        cleaned = [str(part).strip() for part in tools if str(part).strip()]
    unique = sorted(set(cleaned))
    return ",".join(unique) if unique else "none"


def bucket_key(
    agent_id: str,
    task_family: str,
    difficulty: str,
    tools: Iterable[str] | str | None = None,
) -> str:
    """Return the canonical key for (agent_id, task_family, difficulty, tools_key)."""
    a = _nonempty_str(agent_id, "agent_id")
    f = _nonempty_str(task_family, "task_family")
    d = _nonempty_str(difficulty, "difficulty")
    t = canonical_tools_key(tools)
    return f"{a}|{f}|{d}|{t}"


class LearningLedger:
    """Deterministic researcher learning and calibration ledger."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        if state is None:
            self._state = initial_state()
        else:
            self._state = _normalize_state(state)

    @property
    def state(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearningLedger:
        return cls(data)

    def record_outcome(
        self,
        *,
        agent_id: str,
        task_family: str,
        difficulty: str = "medium",
        tools: Iterable[str] | str | None = None,
        accepted: bool,
        pre_estimate: float | None = None,
        error: bool = False,
        rework: int | bool = 0,
        timeout: bool = False,
        duration_s: float = 0.0,
        spend: float = 0.0,
        method_revision: str | None = None,
        work_id: str | None = None,
        evidence_refs: list[Any] | None = None,
        limits: str | list[str] | None = None,
        reviewer: str | None = None,
        case_tag: str | None = None,
        at: str | None = None,
    ) -> LearningLedger:
        """Record one outcome into this ledger and return self."""
        self._state = _record_outcome_state(
            self._state,
            agent_id=agent_id,
            task_family=task_family,
            difficulty=difficulty,
            tools=tools,
            accepted=accepted,
            pre_estimate=pre_estimate,
            error=error,
            rework=rework,
            timeout=timeout,
            duration_s=duration_s,
            spend=spend,
            method_revision=method_revision,
            work_id=work_id,
            evidence_refs=evidence_refs,
            limits=limits,
            reviewer=reviewer,
            case_tag=case_tag,
            at=at,
        )
        return self

    def get_bucket(
        self,
        agent_id: str,
        task_family: str,
        difficulty: str = "medium",
        tools: Iterable[str] | str | None = None,
    ) -> dict[str, Any] | None:
        key = bucket_key(agent_id, task_family, difficulty, tools)
        bucket = self._state["buckets"].get(key)
        return copy.deepcopy(bucket) if bucket is not None else None

    def estimate_p_low(
        self,
        *,
        agent_id: str,
        task_family: str,
        difficulty: str = "medium",
        tools: Iterable[str] | str | None = None,
        family_baseline: float = DEFAULT_FAMILY_BASELINE,
        prior_weight: float = DEFAULT_PRIOR_WEIGHT,
        z: float = DEFAULT_Z,
    ) -> dict[str, Any]:
        return estimate_p_low(
            self._state,
            agent_id=agent_id,
            task_family=task_family,
            difficulty=difficulty,
            tools=tools,
            family_baseline=family_baseline,
            prior_weight=prior_weight,
            z=z,
        )

    def brier_score(self, *, agent_id: str | None = None) -> float | None:
        return brier_score(self.predictions(agent_id=agent_id))

    def calibration_bins(
        self,
        *,
        num_bins: int = 5,
        agent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return calibration_bins(self.predictions(agent_id=agent_id), num_bins=num_bins)

    def predictions(self, *, agent_id: str | None = None) -> list[tuple[float, bool]]:
        if agent_id is None:
            return [(float(p), bool(y)) for p, y in self._state.get("pre_estimates", [])]
        preds: list[tuple[float, bool]] = []
        for bucket in self._state.get("buckets", {}).values():
            if bucket.get("agent_id") == agent_id:
                preds.extend((float(p), bool(y)) for p, y in bucket.get("pre_estimates", []))
        return preds


def record_outcome(
    ledger: LearningLedger | dict[str, Any],
    *,
    agent_id: str,
    task_family: str,
    difficulty: str = "medium",
    tools: Iterable[str] | str | None = None,
    accepted: bool,
    pre_estimate: float | None = None,
    error: bool = False,
    rework: int | bool = 0,
    timeout: bool = False,
    duration_s: float = 0.0,
    spend: float = 0.0,
    method_revision: str | None = None,
    work_id: str | None = None,
    evidence_refs: list[Any] | None = None,
    limits: str | list[str] | None = None,
    reviewer: str | None = None,
    case_tag: str | None = None,
    at: str | None = None,
) -> LearningLedger | dict[str, Any]:
    """Pure function: return a new ledger/state with the outcome recorded."""
    base_state = _extract_state(ledger)
    updated = _record_outcome_state(
        base_state,
        agent_id=agent_id,
        task_family=task_family,
        difficulty=difficulty,
        tools=tools,
        accepted=accepted,
        pre_estimate=pre_estimate,
        error=error,
        rework=rework,
        timeout=timeout,
        duration_s=duration_s,
        spend=spend,
        method_revision=method_revision,
        work_id=work_id,
        evidence_refs=evidence_refs,
        limits=limits,
        reviewer=reviewer,
        case_tag=case_tag,
        at=at,
    )
    if isinstance(ledger, LearningLedger):
        return LearningLedger(updated)
    return updated


def estimate_p_low(
    ledger: LearningLedger | dict[str, Any],
    *,
    agent_id: str,
    task_family: str,
    difficulty: str = "medium",
    tools: Iterable[str] | str | None = None,
    family_baseline: float = DEFAULT_FAMILY_BASELINE,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    z: float = DEFAULT_Z,
) -> dict[str, Any]:
    """Estimate conservative acceptance probability p_low via Empirical-Bayes shrinkage.

    Shrinks sparse bucket observations toward ``family_baseline`` with pseudocount
    ``prior_weight`` and computes a Wilson-like lower bound on the shrunk posterior.
    Failures and timeouts remain in the denominator.
    """
    state = _extract_state(ledger)
    agent = _nonempty_str(agent_id, "agent_id")
    family = _nonempty_str(task_family, "task_family")
    diff = _nonempty_str(difficulty, "difficulty")
    tools_key = canonical_tools_key(tools)
    _validate_probability(family_baseline, "family_baseline")
    _validate_positive(prior_weight, "prior_weight")
    _validate_nonnegative(z, "z")

    key = bucket_key(agent, family, diff, tools_key)
    bucket = state.get("buckets", {}).get(key)
    attempts = int(bucket.get("attempts", 0)) if isinstance(bucket, dict) else 0
    accepted = int(bucket.get("accepted", 0)) if isinstance(bucket, dict) else 0
    errors = int(bucket.get("errors", 0)) if isinstance(bucket, dict) else 0
    timeouts = int(bucket.get("timeouts", 0)) if isinstance(bucket, dict) else 0
    rework = int(bucket.get("rework", 0)) if isinstance(bucket, dict) else 0
    total_duration_s = float(bucket.get("total_duration_s", 0.0)) if isinstance(bucket, dict) else 0.0
    total_spend = float(bucket.get("total_spend", 0.0)) if isinstance(bucket, dict) else 0.0

    p_shrunk, n_eff, p_low = _shrunk_lower_bound(accepted, attempts, family_baseline, prior_weight, z)

    return {
        "agent_id": agent,
        "task_family": family,
        "difficulty": diff,
        "tools_key": tools_key,
        "attempts": attempts,
        "accepted": accepted,
        "errors": errors,
        "timeouts": timeouts,
        "rework": rework,
        "raw_rate": (accepted / attempts) if attempts > 0 else None,
        "family_baseline": float(family_baseline),
        "prior_weight": float(prior_weight),
        "effective_n": float(n_eff),
        "p_shrunk": p_shrunk,
        "p_low": p_low,
        "mean_duration_s": (total_duration_s / attempts) if attempts > 0 else None,
        "mean_spend": (total_spend / attempts) if attempts > 0 else None,
    }


def _shrunk_lower_bound(accepted: int, attempts: int, family_baseline: float, prior_weight: float, z: float) -> tuple[float, float, float]:
    # Empirical-Bayes Beta-Binomial shrinkage toward family_baseline
    alpha_post = accepted + prior_weight * family_baseline
    n_eff = attempts + prior_weight
    p_shrunk = alpha_post / n_eff
    # Conservative Wilson-like lower bound on shrunk posterior
    z2 = z * z
    denom = 1.0 + z2 / n_eff
    center = p_shrunk + z2 / (2.0 * n_eff)
    variance_term = (p_shrunk * (1.0 - p_shrunk) + z2 / (4.0 * n_eff)) / n_eff
    margin = z * math.sqrt(max(0.0, variance_term))
    return p_shrunk, n_eff, max(0.0, min(p_shrunk, (center - margin) / denom))


def p_low_from_counts(
    *,
    accepted: int,
    attempts: int,
    family_baseline: float = DEFAULT_FAMILY_BASELINE,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    z: float = DEFAULT_Z,
) -> float:
    """Conservative acceptance lower bound from raw counts (same model as estimate_p_low)."""
    if attempts < 0 or accepted < 0 or accepted > attempts:
        raise ValueError("counts must satisfy 0 <= accepted <= attempts")
    _validate_probability(family_baseline, "family_baseline")
    return _shrunk_lower_bound(int(accepted), int(attempts), float(family_baseline), float(prior_weight), float(z))[2]


def estimate_acceptance(
    ledger: LearningLedger | dict[str, Any],
    *,
    agent_id: str,
    task_family: str,
    difficulty: str = "medium",
    tools: Iterable[str] | str | None = None,
    family_baseline: float = DEFAULT_FAMILY_BASELINE,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    z: float = DEFAULT_Z,
) -> dict[str, Any]:
    """Alias for estimate_p_low returning both shrunk mean and conservative lower bound."""
    return estimate_p_low(
        ledger,
        agent_id=agent_id,
        task_family=task_family,
        difficulty=difficulty,
        tools=tools,
        family_baseline=family_baseline,
        prior_weight=prior_weight,
        z=z,
    )


def brier_score(predictions: Sequence[tuple[float, bool]]) -> float | None:
    """Compute mean squared probability error (Brier score) for (p_pred, accepted) pairs."""
    if not predictions:
        return None
    total = 0.0
    for item in predictions:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("each prediction must be a (p_pred, accepted_bool) pair")
        p_pred, accepted = item
        _validate_probability(p_pred, "p_pred")
        if not isinstance(accepted, bool):
            raise ValueError("accepted outcome must be a boolean")
        outcome = 1.0 if accepted else 0.0
        diff = float(p_pred) - outcome
        total += diff * diff
    return total / len(predictions)


def calibration_bins(
    predictions: Sequence[tuple[float, bool]],
    num_bins: int = 5,
) -> list[dict[str, Any]]:
    """Group (p_pred, accepted_bool) pairs into equal-width probability bins."""
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("num_bins must be a positive integer")
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(num_bins)]
    for item in predictions:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("each prediction must be a (p_pred, accepted_bool) pair")
        p_pred, accepted = item
        _validate_probability(p_pred, "p_pred")
        if not isinstance(accepted, bool):
            raise ValueError("accepted outcome must be a boolean")
        p = float(p_pred)
        idx = min(num_bins - 1, int(p * num_bins))
        buckets[idx].append((p, accepted))

    result: list[dict[str, Any]] = []
    for idx, entries in enumerate(buckets):
        lower = idx / num_bins
        upper = (idx + 1) / num_bins
        count = len(entries)
        if count > 0:
            mean_pred = sum(p for p, _ in entries) / count
            obs_rate = sum(1.0 for _, y in entries if y) / count
            gap = abs(mean_pred - obs_rate)
        else:
            mean_pred = None
            obs_rate = None
            gap = None
        result.append({
            "bin_index": idx,
            "lower": lower,
            "upper": upper,
            "count": count,
            "mean_predicted": mean_pred,
            "observed_rate": obs_rate,
            "calibration_gap": gap,
        })
    return result


def compare_methods(
    old_trials: Sequence[dict[str, Any]],
    new_trials: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare old vs new method revisions on held-out matched tasks.

    Requires matched task IDs with equal context, tools, and budget when supplied.
    Failures and timeouts stay in the denominator.
    """
    old_by_task: dict[str, dict[str, Any]] = {}
    new_by_task: dict[str, dict[str, Any]] = {}
    excluded: list[dict[str, Any]] = []

    for label, source, target in (("old", old_trials, old_by_task), ("new", new_trials, new_by_task)):
        for index, row in enumerate(source):
            if not isinstance(row, dict):
                excluded.append({"arm": label, "index": index, "reason": "invalid_trial"})
                continue
            task_id = str(row.get("task_id", row.get("id", ""))).strip()
            if not task_id:
                excluded.append({"arm": label, "index": index, "reason": "missing_task_id"})
                continue
            if task_id in target:
                excluded.append({"arm": label, "task_id": task_id, "reason": "duplicate_task_id"})
                continue
            target[task_id] = row

    all_ids = sorted(set(old_by_task) | set(new_by_task))
    matched_ids: list[str] = []
    for task_id in all_ids:
        if task_id not in old_by_task or task_id not in new_by_task:
            excluded.append({"task_id": task_id, "reason": "unmatched_task"})
            continue
        old_row = old_by_task[task_id]
        new_row = new_by_task[task_id]
        if canonical_tools_key(old_row.get("tools")) != canonical_tools_key(new_row.get("tools")):
            excluded.append({"task_id": task_id, "reason": "tools_mismatch"})
            continue
        if old_row.get("budget") != new_row.get("budget"):
            excluded.append({"task_id": task_id, "reason": "budget_mismatch"})
            continue
        if old_row.get("context_revision") != new_row.get("context_revision"):
            excluded.append({"task_id": task_id, "reason": "context_mismatch"})
            continue
        matched_ids.append(task_id)

    old_rows = [old_by_task[tid] for tid in matched_ids]
    new_rows = [new_by_task[tid] for tid in matched_ids]
    old_summary = _summarize_method_arm(old_rows)
    new_summary = _summarize_method_arm(new_rows)

    both_accepted = 0
    new_only = 0
    old_only = 0
    neither = 0
    for old_row, new_row in zip(old_rows, new_rows):
        o_acc = _trial_accepted(old_row)
        n_acc = _trial_accepted(new_row)
        if o_acc and n_acc:
            both_accepted += 1
        elif n_acc and not o_acc:
            new_only += 1
        elif o_acc and not n_acc:
            old_only += 1
        else:
            neither += 1

    old_rate = old_summary["acceptance_rate"]
    new_rate = new_summary["acceptance_rate"]
    acc_delta = (new_rate - old_rate) if (old_rate is not None and new_rate is not None) else None
    spend_delta = (
        new_summary["mean_spend"] - old_summary["mean_spend"]
        if (old_summary["mean_spend"] is not None and new_summary["mean_spend"] is not None)
        else None
    )
    duration_delta = (
        new_summary["mean_duration_s"] - old_summary["mean_duration_s"]
        if (old_summary["mean_duration_s"] is not None and new_summary["mean_duration_s"] is not None)
        else None
    )

    return {
        "matched_tasks": matched_ids,
        "matched_count": len(matched_ids),
        "excluded": excluded,
        "old": old_summary,
        "new": new_summary,
        "paired_counts": {
            "both_accepted": both_accepted,
            "new_only": new_only,
            "old_only": old_only,
            "neither": neither,
        },
        "acceptance_delta": acc_delta,
        "spend_delta": spend_delta,
        "duration_delta": duration_delta,
        "transfer_improved": bool(acc_delta is not None and acc_delta > 0.0),
    }


def compare_routing_policy(
    tasks: Sequence[dict[str, Any]],
    agents: Sequence[dict[str, Any]],
    ledger: LearningLedger | dict[str, Any],
    *,
    family_baseline: float = DEFAULT_FAMILY_BASELINE,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    new_agent_exploration_every: int = 5,
    current_routing_weight: float = 0.0,
    proposed_routing_weight: float = 1.0,
    min_delivery_gain: float = 0.0,
) -> dict[str, Any]:
    """Compare baseline vs skill-weighted routing with fixed methods, budget, and pool.

    Plan rule (K16 / Researcher learning): when only calibration improves without
    a measurable delivery benefit (acceptance, cost, or wait), do NOT raise routing weight.
    """
    state = _extract_state(ledger)
    _validate_probability(family_baseline, "family_baseline")
    _validate_positive(prior_weight, "prior_weight")
    if isinstance(new_agent_exploration_every, bool) or not isinstance(new_agent_exploration_every, int) or new_agent_exploration_every < 0:
        raise ValueError("new_agent_exploration_every must be a non-negative integer")

    agent_list = [dict(agent) for agent in agents if isinstance(agent, dict) and str(agent.get("id", "")).strip()]
    if not agent_list:
        raise ValueError("agents must contain at least one valid agent")
    agent_list.sort(key=lambda row: str(row["id"]))

    baseline_assignments: list[dict[str, Any]] = []
    skill_assignments: list[dict[str, Any]] = []
    baseline_preds: list[tuple[float, bool]] = []
    skill_preds: list[tuple[float, bool]] = []

    baseline_rr = 0
    skill_step = 0

    for task_index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise ValueError("each task must be a dict")
        task_id = str(task.get("id", task.get("task_id", f"task-{task_index}"))).strip()
        family = _nonempty_str(task.get("task_family", task.get("family", "general")), "task.task_family")
        difficulty = _nonempty_str(task.get("difficulty", "medium"), "task.difficulty")
        required_tools = set(_tool_list(task.get("tools")))
        value = float(task.get("value", 100.0))
        outcomes_by_agent = task.get("outcomes_by_agent", {})
        if not isinstance(outcomes_by_agent, dict):
            raise ValueError("task.outcomes_by_agent must be a dict")

        eligible = [
            agent for agent in agent_list
            if required_tools.issubset(set(_tool_list(agent.get("tools"))))
            and str(agent["id"]) in outcomes_by_agent
        ]
        if not eligible:
            continue

        # Baseline routing (no skill signal): deterministic round-robin across eligible pool
        base_agent = eligible[baseline_rr % len(eligible)]
        baseline_rr += 1
        base_id = str(base_agent["id"])
        base_outcome = outcomes_by_agent[base_id]
        base_accepted = _trial_accepted(base_outcome)
        base_cost = float(base_outcome.get("cost", base_outcome.get("spend", 0.0)))
        base_wait = float(base_outcome.get("wait_s", base_outcome.get("duration_s", 0.0)))
        base_est = estimate_p_low(
            state,
            agent_id=base_id,
            task_family=family,
            difficulty=difficulty,
            tools=task.get("tools"),
            family_baseline=family_baseline,
            prior_weight=prior_weight,
        )
        base_pred = float(base_outcome.get("baseline_pre_estimate", family_baseline))
        baseline_preds.append((base_pred, base_accepted))
        baseline_assignments.append({
            "task_id": task_id,
            "agent_id": base_id,
            "p_low": family_baseline,
            "accepted": base_accepted,
            "cost": base_cost,
            "wait_s": base_wait,
            "is_new_agent": base_est["attempts"] == 0,
        })

        # Skill-weighted routing (fixed methods, budget, candidate pool)
        skill_step += 1
        scored: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
        new_agents: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for agent in eligible:
            aid = str(agent["id"])
            est = estimate_p_low(
                state,
                agent_id=aid,
                task_family=family,
                difficulty=difficulty,
                tools=task.get("tools"),
                family_baseline=family_baseline,
                prior_weight=prior_weight,
            )
            expected_cost = float(agent.get("expected_cost", 0.0))
            expected_wait = float(agent.get("expected_wait_s", 0.0))
            utility = value * est["p_low"] - expected_cost - expected_wait
            scored.append((utility, aid, agent, est))
            if est["attempts"] == 0:
                new_agents.append((aid, agent, est))

        if new_agent_exploration_every > 0 and new_agents and (skill_step % new_agent_exploration_every == 0):
            # Reserve small capped low-risk calibration access for new agents
            chosen_id, _, chosen_est = new_agents[(skill_step // new_agent_exploration_every - 1) % len(new_agents)]
        else:
            scored.sort(key=lambda item: (-item[0], item[1]))
            _, chosen_id, _, chosen_est = scored[0]

        skill_outcome = outcomes_by_agent[chosen_id]
        skill_accepted = _trial_accepted(skill_outcome)
        skill_cost = float(skill_outcome.get("cost", skill_outcome.get("spend", 0.0)))
        skill_wait = float(skill_outcome.get("wait_s", skill_outcome.get("duration_s", 0.0)))
        skill_pred = float(skill_outcome.get("skill_pre_estimate", chosen_est["p_shrunk"]))
        skill_preds.append((skill_pred, skill_accepted))
        skill_assignments.append({
            "task_id": task_id,
            "agent_id": chosen_id,
            "p_low": chosen_est["p_low"],
            "p_shrunk": chosen_est["p_shrunk"],
            "accepted": skill_accepted,
            "cost": skill_cost,
            "wait_s": skill_wait,
            "is_new_agent": chosen_est["attempts"] == 0,
        })

    baseline_summary = _summarize_routing_arm(baseline_assignments, baseline_preds)
    skill_summary = _summarize_routing_arm(skill_assignments, skill_preds)

    changed_assignments = sum(
        1 for b_row, s_row in zip(baseline_assignments, skill_assignments)
        if b_row["agent_id"] != s_row["agent_id"]
    )

    b_acc = baseline_summary["acceptance_rate"]
    s_acc = skill_summary["acceptance_rate"]
    acceptance_delta = (s_acc - b_acc) if (b_acc is not None and s_acc is not None) else None

    b_cost = baseline_summary["mean_cost"]
    s_cost = skill_summary["mean_cost"]
    cost_delta = (s_cost - b_cost) if (b_cost is not None and s_cost is not None) else None

    b_wait = baseline_summary["mean_wait_s"]
    s_wait = skill_summary["mean_wait_s"]
    wait_delta = (s_wait - b_wait) if (b_wait is not None and s_wait is not None) else None

    b_brier = baseline_summary["brier_score"]
    s_brier = skill_summary["brier_score"]
    brier_delta = (s_brier - b_brier) if (b_brier is not None and s_brier is not None) else None
    calibration_improved = bool(brier_delta is not None and brier_delta < 0.0)

    # Delivery benefit requires real outcome improvement (higher acceptance, or same acceptance with lower cost/wait)
    delivery_benefit = False
    if acceptance_delta is not None and changed_assignments > 0:
        if acceptance_delta > min_delivery_gain:
            delivery_benefit = True
        elif acceptance_delta >= 0.0 and (
            (cost_delta is not None and cost_delta < 0.0)
            or (wait_delta is not None and wait_delta < 0.0)
        ):
            delivery_benefit = True

    raise_routing_weight = delivery_benefit
    recommended_weight = proposed_routing_weight if raise_routing_weight else current_routing_weight
    if raise_routing_weight:
        decision_reason = "delivery_benefit_demonstrated"
    elif calibration_improved:
        decision_reason = "calibration_only_keep_weight"
    else:
        decision_reason = "no_delivery_benefit_keep_weight"

    return {
        "fixed_controls": {
            "methods_fixed": True,
            "budget_fixed": True,
            "candidate_pool_size": len(agent_list),
        },
        "total_tasks": len(baseline_assignments),
        "changed_assignments": changed_assignments,
        "baseline": baseline_summary,
        "skill_weighted": skill_summary,
        "deltas": {
            "acceptance_delta": acceptance_delta,
            "cost_delta": cost_delta,
            "wait_delta": wait_delta,
            "brier_delta": brier_delta,
        },
        "calibration_improved": calibration_improved,
        "delivery_benefit": delivery_benefit,
        "raise_routing_weight": raise_routing_weight,
        "recommended_routing_weight": recommended_weight,
        "decision_reason": decision_reason,
    }


compare_routing_with_skill = compare_routing_policy


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate normal outcomes and owner-verified structure experiment facts."""
    if not isinstance(command, dict):
        raise ValueError("command must be an object")
    kind = str(command.get("kind", ""))
    if kind in {"learning.structure_selection", "learning.record_structure_outcomes"}:
        project = _nonempty_str(command.get("project"), "command.project")
        body = command.get("body")
        if not isinstance(body, dict):
            raise ValueError("command.body must be an object")
        current = _normalize_state(view.get("learning", initial_state()) if isinstance(view, dict) else initial_state())
        principal = command.get("principal") or {}
        if principal.get("role", str(command.get("actor") or "").casefold()) != "owner":
            raise PermissionError("structure experiments require owner authorization")
        if kind == "learning.structure_selection":
            selection = body.get("selection")
            if not isinstance(selection, dict) or not isinstance(selection.get("experiment_id"), str) or not selection["experiment_id"].strip():
                raise ValueError("body.selection with experiment_id is required")
            if selection.get("selected_before_outcome") is not True or selection.get("mode") not in {"shadow", "canary"}:
                raise ValueError("selection must record pre-outcome shadow/canary selection")
            if any((row.get("selection") or {}).get("experiment_id") == selection["experiment_id"] for row in current["structure_selections"] if isinstance(row, dict)):
                raise ValueError("experiment selection already exists")
            payload = {"project": project, "selection": copy.deepcopy(selection), "selected_by": command.get("actor"), "at": command.get("at")}
            return [{"kind": "learning.structure_selection_recorded", "body": payload}]

        experiment_id = _nonempty_str(body.get("experiment_id"), "body.experiment_id")
        selection = next((row for row in current["structure_selections"] if isinstance(row, dict)
                          and row.get("project") == project and (row.get("selection") or {}).get("experiment_id") == experiment_id), None)
        if selection is None:
            raise ValueError("outcomes require a durable pre-outcome selection")
        outcomes = body.get("outcomes")
        if not isinstance(outcomes, list) or not outcomes:
            raise ValueError("body.outcomes must be non-empty paired observations")
        ref = body.get("verification_ref")
        verifier = body.get("independent_verifier")
        if body.get("trusted_evidence_verified") is not True:
            raise PermissionError("evidence must be independently resolved before the OWNER event")
        if not isinstance(verifier, str) or not verifier.strip() or verifier.casefold() == str(body.get("recorder", "")).casefold():
            raise ValueError("independent_verifier must differ from recorder")
        if not isinstance(ref, dict) or ref.get("project") != project or not isinstance(ref.get("id"), str) or not ref["id"].strip():
            raise ValueError("verification_ref must be a project-scoped artifact reference")
        digest, size = ref.get("sha256"), ref.get("size")
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError("verification_ref needs SHA-256 and byte size")
        _validate_structure_pairs(outcomes)
        payload = {"project": project, "experiment_id": experiment_id, "outcomes": copy.deepcopy(outcomes),
                   "verification_ref": copy.deepcopy(ref), "trusted_evidence_verified": True,
                   "independent_verifier": verifier, "recorder": body.get("recorder"), "owner": command.get("actor"), "at": command.get("at"),
                   "experiment_class": selection["selection"].get("experiment_class")}
        return [{"kind": "learning.structure_outcomes_verified", "body": payload}]
    if kind != "learning.record_outcome":
        raise ValueError(f"unsupported learning command: {kind!r}")
    project = _nonempty_str(command.get("project"), "command.project")
    body = command.get("body")
    if not isinstance(body, dict):
        raise ValueError("command.body must be an object")
    # Validate by dry-running against current state
    current = view.get("learning", initial_state()) if isinstance(view, dict) else initial_state()
    _record_outcome_state(
        _normalize_state(current),
        agent_id=body.get("agent_id", ""),
        task_family=body.get("task_family", ""),
        difficulty=body.get("difficulty", "medium"),
        tools=body.get("tools"),
        accepted=body.get("accepted"),
        pre_estimate=body.get("pre_estimate"),
        error=bool(body.get("error", False)),
        rework=body.get("rework", 0),
        timeout=bool(body.get("timeout", False)),
        duration_s=body.get("duration_s", 0.0),
        spend=body.get("spend", 0.0),
        method_revision=body.get("method_revision"),
        work_id=body.get("work_id"),
        evidence_refs=body.get("evidence_refs"),
        limits=body.get("limits"),
        reviewer=body.get("reviewer"),
        case_tag=body.get("case_tag"),
        at=command.get("at"),
    )
    payload = copy.deepcopy(body)
    payload["project"] = project
    if command.get("at") is not None:
        payload.setdefault("at", command["at"])
    return [{"kind": "learning.outcome_recorded", "body": payload}]


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Reduce learning facts, including durable selections and OWNER outcomes."""
    if not isinstance(event, dict):
        return state
    body = event.get("body")
    if not isinstance(body, dict):
        return state
    kind = event.get("kind")
    if kind in {"learning.structure_selection_recorded", "learning.structure_outcomes_verified"}:
        next_state = _normalize_state(state)
        if kind == "learning.structure_selection_recorded":
            selection = body.get("selection")
            if not isinstance(selection, dict):
                raise ValueError("selection fact is malformed")
            existing = next((row for row in next_state["structure_selections"] if isinstance(row, dict)
                             and row.get("selection", {}).get("experiment_id") == selection.get("experiment_id")), None)
            if existing is not None:
                if existing != body:
                    raise ValueError("experiment_id cannot be reused for a different selection")
                return next_state
            next_state["structure_selections"].append(copy.deepcopy(body))
            return next_state
        if body.get("trusted_evidence_verified") is not True or not body.get("owner"):
            raise PermissionError("untrusted structure outcome event")
        if not any(row.get("project") == body.get("project") and row.get("selection", {}).get("experiment_id") == body.get("experiment_id")
                   for row in next_state["structure_selections"] if isinstance(row, dict)):
            raise ValueError("outcome fact has no prior selection")
        if any(row.get("experiment_id") == body.get("experiment_id") for row in next_state["structure_experiments"] if isinstance(row, dict)):
            raise ValueError("experiment outcomes already recorded")
        pairs = _validate_structure_pairs(body.get("outcomes"))
        normalized = []
        for pair in pairs:
            solo, team = pair["solo"], pair["team"]
            pair["net_delta"] = float(team["accepted"]) - float(solo["accepted"]) - (team["resource_cost"] - solo["resource_cost"])
            normalized.append(pair)
        entry = {
            "experiment_id": body["experiment_id"], "project": body["project"], "verified": True,
            "experiment_class": body.get("experiment_class"),
            "paired_count": len(normalized), "independent_verifier": body["independent_verifier"],
            "verification_ref": copy.deepcopy(body["verification_ref"]), "pairs": normalized,
            "mean_net_delta": sum(row["net_delta"] for row in normalized) / len(normalized),
            "negative_collaboration_pairs": sum(1 for row in normalized if row["net_delta"] < 0),
        }
        next_state["structure_experiments"].append(entry)
        return next_state
    if kind != "learning.outcome_recorded":
        return state
    return _record_outcome_state(
        _normalize_state(state),
        agent_id=body["agent_id"],
        task_family=body["task_family"],
        difficulty=body.get("difficulty", "medium"),
        tools=body.get("tools"),
        accepted=body["accepted"],
        pre_estimate=body.get("pre_estimate"),
        error=bool(body.get("error", False)),
        rework=body.get("rework", 0),
        timeout=bool(body.get("timeout", False)),
        duration_s=body.get("duration_s", 0.0),
        spend=body.get("spend", 0.0),
        method_revision=body.get("method_revision"),
        work_id=body.get("work_id"),
        evidence_refs=body.get("evidence_refs"),
        limits=body.get("limits"),
        reviewer=body.get("reviewer"),
        case_tag=body.get("case_tag"),
        at=body.get("at", event.get("at")),
    )


def _validate_structure_pairs(outcomes: Any) -> list[dict[str, Any]]:
    if not isinstance(outcomes, list) or not outcomes:
        raise ValueError("paired outcomes must be a non-empty list")
    seen: set[str] = set()
    normalized = []
    for row in outcomes:
        if not isinstance(row, dict) or not isinstance(row.get("pair_id"), str) or not row["pair_id"].strip() or row["pair_id"] in seen:
            raise ValueError("paired outcomes require unique pair_id values")
        seen.add(row["pair_id"])
        pair = {"pair_id": row["pair_id"]}
        for arm in ("solo", "team"):
            values = row.get(arm)
            if not isinstance(values, dict) or type(values.get("accepted")) is not bool:
                raise ValueError("each pair needs boolean solo and team acceptance")
            cost = values.get("resource_cost")
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(float(cost)) or cost < 0:
                raise ValueError(f"{arm}.resource_cost must be a realized non-negative resource cost")
            pair[arm] = {"accepted": values["accepted"], "resource_cost": float(cost)}
        normalized.append(pair)
    return normalized


def _extract_state(ledger: LearningLedger | dict[str, Any]) -> dict[str, Any]:
    if isinstance(ledger, LearningLedger):
        return ledger.to_dict()
    if isinstance(ledger, dict):
        return _normalize_state(ledger)
    raise ValueError("ledger must be a LearningLedger or dict")


def _normalize_state(state: dict[str, Any]) -> dict[str, Any]:
    base = initial_state()
    if isinstance(state, dict):
        for key in base:
            if key in state:
                base[key] = copy.deepcopy(state[key])
    return base


def record_structure_outcomes(
    ledger: LearningLedger | dict[str, Any],
    *,
    project: str,
    selection: dict[str, Any],
    outcomes: list[dict[str, Any]],
    verification_ref: dict[str, Any],
    trusted_evidence_resolver: Any,
) -> LearningLedger | dict[str, Any]:
    """Record paired solo/team outcomes only when a separate trusted artifact verifies them.

    The artifact JSON must bind ``project``, ``experiment_id`` and the exact ``outcomes``.
    Each pair records accepted status and realized resource cost for solo and collaboration;
    negative collaboration deltas are retained as first-class learning evidence.
    """
    project = _nonempty_str(project, "project")
    if not isinstance(selection, dict) or not isinstance(selection.get("experiment_id"), str):
        raise ValueError("selection with experiment_id is required")
    experiment_id = selection["experiment_id"]
    if not experiment_id.strip() or not isinstance(outcomes, list) or not outcomes:
        raise ValueError("experiment_id and non-empty paired outcomes are required")
    if not isinstance(verification_ref, dict) or verification_ref.get("project") != project:
        raise ValueError("verification_ref must belong to project")
    ref_id, digest, size = verification_ref.get("id"), verification_ref.get("sha256"), verification_ref.get("size")
    if (not isinstance(ref_id, str) or not ref_id.strip() or not isinstance(digest, str)
        or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest)
        or not isinstance(size, int) or isinstance(size, bool) or size < 0
        or not callable(trusted_evidence_resolver)):
        raise ValueError("verification_ref or trusted resolver is invalid")
    try:
        content = trusted_evidence_resolver(dict(verification_ref))
        if not isinstance(content, (bytes, bytearray)):
            raise ValueError("verification artifact unresolved")
        content = bytes(content)
        if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("verification artifact digest mismatch")
        statement = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("verification artifact must be JSON") from exc
    if not isinstance(statement, dict) or statement.get("project") != project or statement.get("experiment_id") != experiment_id or statement.get("outcomes") != outcomes:
        raise ValueError("verification artifact does not bind the submitted paired outcomes")
    verifier = statement.get("independent_verifier")
    recorder = statement.get("recorder")
    if not isinstance(verifier, str) or not verifier.strip() or verifier == recorder:
        raise ValueError("verification artifact needs an independent verifier")
    seen: set[str] = set()
    normalized = []
    for row in outcomes:
        if not isinstance(row, dict) or not isinstance(row.get("pair_id"), str) or not row["pair_id"].strip() or row["pair_id"] in seen:
            raise ValueError("paired outcomes require unique pair_id values")
        seen.add(row["pair_id"])
        solo, team = row.get("solo"), row.get("team")
        if not isinstance(solo, dict) or not isinstance(team, dict) or type(solo.get("accepted")) is not bool or type(team.get("accepted")) is not bool:
            raise ValueError("each pair needs boolean solo and team acceptance outcomes")
        pair = {"pair_id": row["pair_id"]}
        for arm, values in (("solo", solo), ("team", team)):
            cost = values.get("resource_cost")
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(float(cost)) or cost < 0:
                raise ValueError(f"{arm}.resource_cost must be an observed non-negative cost")
            pair[arm] = {"accepted": values["accepted"], "resource_cost": float(cost)}
        pair["net_delta"] = float(team["accepted"]) - float(solo["accepted"]) - (pair["team"]["resource_cost"] - pair["solo"]["resource_cost"])
        normalized.append(pair)
    state = _extract_state(ledger)
    if any(item.get("experiment_id") == experiment_id for item in state["structure_experiments"] if isinstance(item, dict)):
        raise ValueError("experiment_id already has a recorded outcome")
    entry = {
        "experiment_id": experiment_id, "project": project,
        "selection_id": selection.get("proposed_id"), "paired_count": len(normalized),
        "experiment_class": selection.get("experiment_class"),
        "verified": True, "independent_verifier": verifier,
        "verification_ref": copy.deepcopy(verification_ref), "pairs": normalized,
        "mean_net_delta": sum(row["net_delta"] for row in normalized) / len(normalized),
        "negative_collaboration_pairs": sum(1 for row in normalized if row["net_delta"] < 0),
    }
    state["structure_experiments"].append(entry)
    return LearningLedger(state) if isinstance(ledger, LearningLedger) else state


def _record_outcome_state(
    state: dict[str, Any],
    *,
    agent_id: Any,
    task_family: Any,
    difficulty: Any = "medium",
    tools: Iterable[str] | str | None = None,
    accepted: Any,
    pre_estimate: float | None = None,
    error: bool = False,
    rework: int | bool = 0,
    timeout: bool = False,
    duration_s: float = 0.0,
    spend: float = 0.0,
    method_revision: str | None = None,
    work_id: str | None = None,
    evidence_refs: list[Any] | None = None,
    limits: str | list[str] | None = None,
    reviewer: str | None = None,
    case_tag: str | None = None,
    at: str | None = None,
) -> dict[str, Any]:
    agent = _nonempty_str(agent_id, "agent_id")
    family = _nonempty_str(task_family, "task_family")
    diff = _nonempty_str(difficulty, "difficulty")
    if not isinstance(accepted, bool):
        raise ValueError("accepted must be a boolean")
    if not isinstance(error, bool):
        raise ValueError("error must be a boolean")
    if not isinstance(timeout, bool):
        raise ValueError("timeout must be a boolean")
    if (error or timeout) and accepted:
        raise ValueError("an outcome with error or timeout cannot be marked accepted")
    if isinstance(rework, bool):
        rework_count = 1 if rework else 0
    elif isinstance(rework, int) and rework >= 0:
        rework_count = rework
    else:
        raise ValueError("rework must be a boolean or non-negative integer")
    _validate_nonnegative(duration_s, "duration_s")
    _validate_nonnegative(spend, "spend")
    if pre_estimate is not None:
        _validate_probability(pre_estimate, "pre_estimate")

    tools_key = canonical_tools_key(tools)
    key = bucket_key(agent, family, diff, tools_key)

    next_state = _normalize_state(state)
    bucket = next_state["buckets"].setdefault(
        key,
        {
            "agent_id": agent,
            "task_family": family,
            "difficulty": diff,
            "tools_key": tools_key,
            "attempts": 0,
            "accepted": 0,
            "errors": 0,
            "rework": 0,
            "timeouts": 0,
            "total_duration_s": 0.0,
            "total_spend": 0.0,
            "pre_estimates": [],
            "recent_outcomes": [],
            "case_mix": {},
            "last_updated_at": None,
        },
    )

    # Failures and timeouts ALWAYS stay in the denominator (attempts += 1).
    bucket["attempts"] += 1
    if accepted:
        bucket["accepted"] += 1
    if error:
        bucket["errors"] += 1
    if timeout:
        bucket["timeouts"] += 1
    bucket["rework"] += rework_count
    bucket["total_duration_s"] += float(duration_s)
    bucket["total_spend"] += float(spend)
    if at is not None:
        bucket["last_updated_at"] = str(at)
    if case_tag:
        tag = str(case_tag).strip()
        bucket["case_mix"][tag] = bucket["case_mix"].get(tag, 0) + 1

    if pre_estimate is not None:
        pair = (float(pre_estimate), accepted)
        bucket["pre_estimates"].append(pair)
        next_state["pre_estimates"].append(pair)

    outcome_entry = {
        "agent_id": agent,
        "task_family": family,
        "difficulty": diff,
        "tools_key": tools_key,
        "accepted": accepted,
        "error": error,
        "timeout": timeout,
        "rework": rework_count,
        "duration_s": float(duration_s),
        "spend": float(spend),
        "pre_estimate": float(pre_estimate) if pre_estimate is not None else None,
        "method_revision": str(method_revision).strip() if method_revision else None,
        "work_id": str(work_id).strip() if work_id else None,
        "evidence_refs": copy.deepcopy(evidence_refs) if evidence_refs else [],
        "limits": copy.deepcopy(limits) if limits is not None else None,
        "reviewer": str(reviewer).strip() if reviewer else None,
        "case_tag": str(case_tag).strip() if case_tag else None,
        "at": str(at) if at is not None else None,
    }
    bucket["recent_outcomes"].append(outcome_entry)
    next_state["outcomes"].append(outcome_entry)

    if method_revision and str(method_revision).strip():
        rev = str(method_revision).strip()
        method_rec = next_state["method_revisions"].setdefault(
            rev,
            {
                "method_revision": rev,
                "attempts": 0,
                "accepted": 0,
                "errors": 0,
                "timeouts": 0,
                "rework": 0,
                "total_duration_s": 0.0,
                "total_spend": 0.0,
                "records": [],
            },
        )
        method_rec["attempts"] += 1
        if accepted:
            method_rec["accepted"] += 1
        if error:
            method_rec["errors"] += 1
        if timeout:
            method_rec["timeouts"] += 1
        method_rec["rework"] += rework_count
        method_rec["total_duration_s"] += float(duration_s)
        method_rec["total_spend"] += float(spend)
        method_rec["records"].append({
            "work_id": outcome_entry["work_id"],
            "agent_id": agent,
            "task_family": family,
            "difficulty": diff,
            "accepted": accepted,
            "evidence_refs": outcome_entry["evidence_refs"],
            "limits": outcome_entry["limits"],
            "reviewer": outcome_entry["reviewer"],
            "at": outcome_entry["at"],
        })

    return next_state


def _trial_accepted(row: dict[str, Any]) -> bool:
    if row.get("error") is True or row.get("timeout") is True:
        return False
    return row.get("accepted") is True


def _summarize_method_arm(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    attempts = len(rows)
    if attempts == 0:
        return {
            "attempts": 0,
            "accepted": 0,
            "acceptance_rate": None,
            "errors": 0,
            "timeouts": 0,
            "rework": 0,
            "mean_duration_s": None,
            "mean_spend": None,
        }
    accepted = sum(1 for row in rows if _trial_accepted(row))
    errors = sum(1 for row in rows if row.get("error") is True)
    timeouts = sum(1 for row in rows if row.get("timeout") is True)
    rework = sum(int(row.get("rework", 0)) for row in rows)
    total_duration = sum(float(row.get("duration_s", 0.0)) for row in rows)
    total_spend = sum(float(row.get("spend", row.get("cost", 0.0))) for row in rows)
    return {
        "attempts": attempts,
        "accepted": accepted,
        "acceptance_rate": accepted / attempts,
        "errors": errors,
        "timeouts": timeouts,
        "rework": rework,
        "mean_duration_s": total_duration / attempts,
        "mean_spend": total_spend / attempts,
    }


def _summarize_routing_arm(
    assignments: Sequence[dict[str, Any]],
    preds: Sequence[tuple[float, bool]],
) -> dict[str, Any]:
    total = len(assignments)
    if total == 0:
        return {
            "assignments": [],
            "total_tasks": 0,
            "accepted_count": 0,
            "acceptance_rate": None,
            "total_cost": 0.0,
            "mean_cost": None,
            "total_wait_s": 0.0,
            "mean_wait_s": None,
            "new_agent_assignments": 0,
            "new_agent_share": None,
            "brier_score": None,
        }
    accepted_count = sum(1 for row in assignments if row["accepted"])
    total_cost = sum(float(row["cost"]) for row in assignments)
    total_wait = sum(float(row["wait_s"]) for row in assignments)
    new_agent_count = sum(1 for row in assignments if row["is_new_agent"])
    return {
        "assignments": list(assignments),
        "total_tasks": total,
        "accepted_count": accepted_count,
        "acceptance_rate": accepted_count / total,
        "total_cost": total_cost,
        "mean_cost": total_cost / total,
        "total_wait_s": total_wait,
        "mean_wait_s": total_wait / total,
        "new_agent_assignments": new_agent_count,
        "new_agent_share": new_agent_count / total,
        "brier_score": brier_score(preds),
    }


def _tool_list(tools: Any) -> list[str]:
    if tools is None:
        return []
    if isinstance(tools, str):
        return [part.strip() for part in tools.split(",") if part.strip()]
    if isinstance(tools, Iterable):
        return [str(part).strip() for part in tools if str(part).strip()]
    return []


def _nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _validate_probability(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    num = float(value)
    if not math.isfinite(num) or not 0.0 <= num <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")


def _validate_positive(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")


def _validate_nonnegative(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
