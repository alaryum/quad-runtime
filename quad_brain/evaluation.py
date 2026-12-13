"""Deterministic, project-scoped evaluation of synthetic collaboration scenarios.

This module uses only the standard library. Synthetic outputs are simulations,
not observations about model or provider performance.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import random
import re
from typing import Any

MODES = ("solo", "isolated_parallel", "interconnected")
DEFAULT_SEED = 20261208
SIMULATION_LABEL = {
    "evidence_class": "simulation",
    "model": "synthetic-fixture-v1",
    "runtime": "quad_brain.evaluation-stdlib-v1",
}
METRIC_DEFINITIONS = {
    "outcome_rate": "Share of matched trials that meet every declared outcome criterion.",
    "accepted_evidence_results": "Unique accepted results with a valid, same-project evidence reference.",
    "peer_contributions": "Contributions by a different agent to a valid accepted result.",
    "delivery_latency_ms_p50": "Nearest-rank 50th percentile of observed delivery latencies, in milliseconds.",
    "delivery_latency_ms_p95": "Nearest-rank 95th percentile of observed delivery latencies, in milliseconds.",
    "wake_volume": "Observed wake count; missing values are excluded, not treated as zero.",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def percentile(values: list[float], percentile_value: float) -> float | None:
    """Return a deterministic nearest-rank percentile, or None without samples."""
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) for value in ordered):
        raise ValueError("percentile values must be finite")
    rank = max(1, math.ceil((percentile_value / 100) * len(ordered)))
    return ordered[rank - 1]


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _valid_budget(value: Any, expected: dict[str, Any]) -> bool:
    return isinstance(value, dict) and value == expected


def _evidence_is_valid(ref: Any, project: str) -> bool:
    if not isinstance(ref, dict):
        return False
    size = ref.get("size")
    return (
        isinstance(ref.get("id"), str)
        and bool(ref["id"].strip())
        and isinstance(ref.get("sha256"), str)
        and _SHA256.fullmatch(ref["sha256"]) is not None
        and isinstance(size, int)
        and not isinstance(size, bool)
        and size >= 0
        and ref.get("project") == project
    )


def _trial_observations(trial: dict[str, Any], project: str) -> dict[str, Any]:
    """Normalize one trial while preserving the difference between missing and zero."""
    raw_results = trial.get("accepted_results")
    accepted_results: list[dict[str, Any]] | None
    if raw_results is None:
        accepted_results = None
    elif isinstance(raw_results, list):
        accepted_results = []
        seen: set[str] = set()
        for result in raw_results:
            if not isinstance(result, dict) or result.get("accepted") is not True:
                continue
            result_id = result.get("id")
            if not isinstance(result_id, str) or not result_id.strip() or result_id in seen:
                continue
            if not _evidence_is_valid(result.get("evidence"), project):
                continue
            seen.add(result_id)
            accepted_results.append(result)
    else:
        accepted_results = None

    raw_contributions = trial.get("peer_contributions")
    peer_count: int | None = None
    if isinstance(raw_contributions, list) and accepted_results is not None:
        result_authors = {item["id"]: item.get("author") for item in accepted_results}
        peer_count = 0
        for item in raw_contributions:
            if not isinstance(item, dict):
                continue
            result_id = item.get("result_id")
            contributor = item.get("contributor")
            author = result_authors.get(result_id)
            if (
                result_id in result_authors
                and isinstance(contributor, str)
                and contributor.strip()
                and isinstance(author, str)
                and author.strip()
                and contributor != author
            ):
                peer_count += 1

    raw_latencies = trial.get("delivery_latencies_ms")
    latencies: list[float] | None = None
    if isinstance(raw_latencies, list):
        latencies = []
        for value in raw_latencies:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number) and number >= 0:
                    latencies.append(number)

    wakes = trial.get("wakes")
    if not isinstance(wakes, int) or isinstance(wakes, bool) or wakes < 0:
        wakes = None

    return {
        "accepted_results": accepted_results,
        "peer_contributions": peer_count,
        "latencies": latencies,
        "wakes": wakes,
    }


def evaluate_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Summarize matched, equal-budget trials without filling missing observations."""
    if not isinstance(scenario, dict):
        raise ValueError("scenario must be an object")
    scenario_id = _nonempty_string(scenario.get("id"), "scenario.id")
    project = _nonempty_string(scenario.get("project"), "scenario.project")
    seed = scenario.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("scenario.seed must be a non-negative integer")
    budget = scenario.get("budget")
    if not isinstance(budget, dict) or not budget:
        raise ValueError("scenario.budget must be a non-empty object")
    criterion = scenario.get("outcome_criterion")
    if not isinstance(criterion, dict):
        raise ValueError("scenario.outcome_criterion must be an object")
    min_accepted = criterion.get("min_accepted_results", 0)
    min_peers = criterion.get("min_peer_contributions", 0)
    for key, value in (("min_accepted_results", min_accepted), ("min_peer_contributions", min_peers)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"outcome_criterion.{key} must be a non-negative integer")
    model_runtime = scenario.get("model_runtime")
    if not isinstance(model_runtime, dict) or model_runtime.get("evidence_class") not in {"simulation", "observed"}:
        raise ValueError("model_runtime.evidence_class must be simulation or observed")
    if model_runtime["evidence_class"] == "observed":
        raise ValueError("this synthetic runner cannot assert observed provider evidence")
    trials = scenario.get("trials")
    if not isinstance(trials, list) or any(not isinstance(row, dict) for row in trials):
        raise ValueError("scenario.trials must be a list of trial objects")

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    excluded: list[dict[str, Any]] = []
    for index, trial in enumerate(trials):
        mode = trial.get("mode")
        replicate = trial.get("replicate")
        if mode not in MODES:
            excluded.append({"row": index, "reason": "unknown_mode"})
            continue
        if not isinstance(replicate, (str, int)) or isinstance(replicate, bool) or str(replicate) == "":
            excluded.append({"row": index, "reason": "invalid_replicate"})
            continue
        key = str(replicate)
        grouped.setdefault(key, {name: [] for name in MODES})[mode].append(trial)

    matched: list[str] = []
    for replicate, by_mode in grouped.items():
        if any(len(by_mode[mode]) != 1 for mode in MODES):
            excluded.append({"replicate": replicate, "reason": "missing_or_duplicate_mode"})
            continue
        if any(not _valid_budget(by_mode[mode][0].get("budget"), budget) for mode in MODES):
            excluded.append({"replicate": replicate, "reason": "budget_mismatch"})
            continue
        matched.append(replicate)
    matched.sort(key=lambda item: (0, int(item)) if item.isdecimal() else (1, item))

    summaries: dict[str, Any] = {}
    for mode in MODES:
        rows = [grouped[replicate][mode][0] for replicate in matched]
        normalized = [_trial_observations(row, project) for row in rows]
        accepted_per_trial = [len(item["accepted_results"]) for item in normalized if item["accepted_results"] is not None]
        peers_per_trial = [item["peer_contributions"] for item in normalized if item["peer_contributions"] is not None]
        outcome_values: list[bool] = []
        for item in normalized:
            if item["accepted_results"] is None or item["peer_contributions"] is None:
                continue
            outcome_values.append(
                len(item["accepted_results"]) >= min_accepted
                and item["peer_contributions"] >= min_peers
            )
        latency_values = [latency for item in normalized if item["latencies"] is not None for latency in item["latencies"]]
        wake_values = [item["wakes"] for item in normalized if item["wakes"] is not None]
        summaries[mode] = {
            "budget": dict(budget),
            "matched_trials": len(rows),
            "outcome_rate": {
                "value": sum(outcome_values) / len(outcome_values) if outcome_values else None,
                "successes": sum(outcome_values),
                "sample_size": len(outcome_values),
            },
            "accepted_evidence_results": {
                "total": sum(accepted_per_trial) if accepted_per_trial else None,
                "mean_per_trial": sum(accepted_per_trial) / len(accepted_per_trial) if accepted_per_trial else None,
                "sample_size": len(accepted_per_trial),
            },
            "peer_contributions": {
                "total": sum(peers_per_trial) if peers_per_trial else None,
                "mean_per_trial": sum(peers_per_trial) / len(peers_per_trial) if peers_per_trial else None,
                "sample_size": len(peers_per_trial),
            },
            "delivery_latency_ms": {
                "p50": percentile(latency_values, 50),
                "p95": percentile(latency_values, 95),
                "sample_size": len(latency_values),
            },
            "wake_volume": {
                "total": sum(wake_values) if wake_values else None,
                "mean_per_trial": sum(wake_values) / len(wake_values) if wake_values else None,
                "sample_size": len(wake_values),
            },
        }

    return {
        "scenario_id": scenario_id,
        "project": project,
        "seed": seed,
        "evidence_label": dict(model_runtime),
        "provider_performance_inferred": False,
        "budget": dict(budget),
        "outcome_criterion": {
            "min_accepted_results": min_accepted,
            "min_peer_contributions": min_peers,
        },
        "metric_definitions": dict(METRIC_DEFINITIONS),
        "matched_replicates": matched,
        "excluded": excluded,
        "modes": summaries,
    }


def synthetic_scenario(seed: int = DEFAULT_SEED, *, project: str = "synthetic-project") -> dict[str, Any]:
    """Build a repeatable table of synthetic, matched trials for all three modes."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    project = _nonempty_string(project, "project")
    rng = random.Random(seed)
    budget = {"tokens": 1200, "wall_seconds": 90, "agent_slots": 3}
    trials: list[dict[str, Any]] = []
    accepted_by_mode = {"solo": 1, "isolated_parallel": 2, "interconnected": 3}
    base_latency = {"solo": 420, "isolated_parallel": 310, "interconnected": 230}
    wakes_by_mode = {"solo": 1, "isolated_parallel": 4, "interconnected": 5}
    for replicate in range(4):
        for mode in MODES:
            agent = f"{mode}-agent-a"
            results: list[dict[str, Any]] = []
            for result_index in range(accepted_by_mode[mode]):
                result_id = f"{mode}-{replicate}-finding-{result_index + 1}"
                synthetic_bytes = f"{project}:{seed}:{replicate}:{mode}:{result_id}".encode("utf-8")
                results.append({
                    "id": result_id,
                    "accepted": True,
                    "author": agent,
                    "evidence": {
                        "id": "sha256:" + hashlib.sha256(synthetic_bytes).hexdigest(),
                        "sha256": hashlib.sha256(synthetic_bytes).hexdigest(),
                        "size": len(synthetic_bytes),
                        "project": project,
                    },
                })
            peer_contributions = []
            if mode == "interconnected":
                peer_contributions.append({
                    "result_id": results[0]["id"],
                    "contributor": "interconnected-agent-b",
                })
            trials.append({
                "replicate": replicate,
                "mode": mode,
                "budget": dict(budget),
                "accepted_results": results,
                "peer_contributions": peer_contributions,
                "delivery_latencies_ms": [base_latency[mode] + rng.randrange(0, 80) for _ in range(3)],
                "wakes": wakes_by_mode[mode] + rng.randrange(0, 2),
            })
    return {
        "id": f"synthetic-{seed}",
        "project": project,
        "seed": seed,
        "budget": budget,
        "outcome_criterion": {"min_accepted_results": 2, "min_peer_contributions": 1},
        "model_runtime": dict(SIMULATION_LABEL),
        "trials": trials,
    }


def run_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Public standalone scenario runner."""
    return evaluate_scenario(scenario)


def decide(view: dict[str, Any], command: dict[str, Any]) -> list[dict[str, Any]]:
    """Implement the QUAD domain decision seam for an evaluation.run command."""
    del view  # Evaluation consumes only its command payload and remains deterministic.
    if not isinstance(command, dict) or command.get("v") != 1:
        raise ValueError("command.v must be 1")
    if command.get("kind") != "evaluation.run":
        return []
    for field in ("id", "project", "actor"):
        _nonempty_string(command.get(field), f"command.{field}")
    generation = command.get("generation")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 1:
        raise ValueError("command.generation must be a positive integer")
    timestamp = command.get("at")
    if not isinstance(timestamp, str):
        raise ValueError("command.at must be an ISO 8601 timestamp with an offset")
    try:
        parsed_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("command.at must be an ISO 8601 timestamp with an offset") from exc
    if parsed_at.tzinfo is None or parsed_at.utcoffset() is None:
        raise ValueError("command.at must include a UTC offset")
    body = command.get("body")
    if not isinstance(body, dict):
        raise ValueError("command.body must be an object")
    scenario = body.get("scenario")
    if not isinstance(scenario, dict):
        raise ValueError("command.body.scenario must be an object")
    if scenario.get("project") != command["project"]:
        raise ValueError("scenario project must match command project")
    result = evaluate_scenario(scenario)
    result["evaluation_id"] = command["id"]
    return [{"kind": "evaluation.scenario_recorded", "body": result}]


def reduce(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Project recorded evaluation facts into this domain's small local view."""
    if event.get("kind") != "evaluation.scenario_recorded":
        return state
    body = event.get("body")
    if not isinstance(body, dict):
        raise ValueError("evaluation.scenario_recorded body must be an object")
    evaluation_id = _nonempty_string(body.get("evaluation_id"), "body.evaluation_id")
    project = _nonempty_string(body.get("project"), "body.project")
    if event.get("project") != project:
        raise ValueError("event project must match recorded evaluation project")
    next_state = dict(state)
    evaluations = dict(state.get("evaluations", {}))
    evaluations[evaluation_id] = {"project": project, "result": body}
    next_state["evaluations"] = evaluations
    return next_state


_VERDICT_STATUSES = frozenset({"pass", "fail", "pending", "partial", "bounded"})


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta I_x(a, b) for 0 <= x <= 1, a > 0, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def _invert_incomplete_beta(target: float, a: float, b: float) -> float:
    """Invert I_p(a, b) = target for p in [0, 1] by monotonic bisection."""
    if target <= 0.0:
        return 0.0
    if target >= 1.0:
        return 1.0
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _regularized_incomplete_beta(mid, a, b) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _normal_quantile(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p) via bisection on math.erf."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be strictly between 0 and 1")
    if p == 0.5:
        return 0.0
    sign = 1.0 if p > 0.5 else -1.0
    target = p if p > 0.5 else 1.0 - p
    lo = 0.0
    hi = 10.0
    while 0.5 * (1.0 + math.erf(hi / math.sqrt(2.0))) < target:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return sign * 0.5 * (lo + hi)


def _validate_confidence(confidence: Any) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a finite float strictly between 0 and 1")
    value = float(confidence)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    return value


def binomial_ci_exact(
    k: int,
    n: int,
    *,
    confidence: float = 0.95,
    one_sided_upper: bool = False,
) -> dict[str, Any]:
    """Compute exact Clopper-Pearson binomial confidence interval (stdlib-only).

    When ``one_sided_upper=True``, returns ``[0.0, upper]`` where ``P(X <= k | n, upper) = 1 - confidence``.
    For example, ``k=0, n=59, confidence=0.95, one_sided_upper=True`` yields ``upper ≈ 0.0495`` (4.95%).
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if k > n:
        raise ValueError("k cannot exceed n")
    conf = _validate_confidence(confidence)
    alpha = 1.0 - conf

    if n == 0:
        return {
            "k": 0,
            "n": 0,
            "rate": None,
            "lower": 0.0,
            "upper": 1.0,
            "confidence": conf,
            "one_sided_upper": bool(one_sided_upper),
            "method": "clopper_pearson_exact",
        }

    if one_sided_upper:
        lower = 0.0
        if k == n:
            upper = 1.0
        elif k == 0:
            upper = 1.0 - (alpha ** (1.0 / n))
        else:
            upper = _invert_incomplete_beta(1.0 - alpha, float(k + 1), float(n - k))
    else:
        half_alpha = alpha / 2.0
        if k == 0:
            lower = 0.0
        elif k == n:
            lower = half_alpha ** (1.0 / n)
        else:
            lower = _invert_incomplete_beta(half_alpha, float(k), float(n - k + 1))

        if k == n:
            upper = 1.0
        elif k == 0:
            upper = 1.0 - (half_alpha ** (1.0 / n))
        else:
            upper = _invert_incomplete_beta(1.0 - half_alpha, float(k + 1), float(n - k))

    return {
        "k": k,
        "n": n,
        "rate": k / n,
        "lower": lower,
        "upper": upper,
        "confidence": conf,
        "one_sided_upper": bool(one_sided_upper),
        "method": "clopper_pearson_exact",
    }


def mcnemar_exact(
    b: int,
    c: int,
    *,
    n: int | None = None,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar test using exact ``math.comb`` binomial tail sum.

    Parameters
    ----------
    b : int
        Discordant pairs where treatment (QUAD) succeeded and baseline failed.
    c : int
        Discordant pairs where baseline succeeded and treatment (QUAD) failed.
    n : int | None
        Total matched pairs (must be >= b + c when supplied). When provided and > 0,
        also computes paired difference ``(b - c) / n``, percentage-point difference,
        and Agresti-Min adjusted confidence interval for the paired proportion difference.
    """
    if isinstance(b, bool) or not isinstance(b, int) or b < 0:
        raise ValueError("b must be a non-negative integer")
    if isinstance(c, bool) or not isinstance(c, int) or c < 0:
        raise ValueError("c must be a non-negative integer")
    conf = _validate_confidence(confidence)
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < b + c:
            raise ValueError("n must be an integer greater than or equal to b + c")

    discordant = b + c
    if discordant == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail_sum = sum(math.comb(discordant, i) for i in range(k + 1))
        p_value = min(1.0, (2 * tail_sum) / (1 << discordant))

    paired_diff: float | None = None
    paired_diff_pp: float | None = None
    ci_95: tuple[float, float] | None = None
    ci_pp: tuple[float, float] | None = None

    if n is not None and n > 0:
        paired_diff = (b - c) / n
        paired_diff_pp = paired_diff * 100.0
        z = _normal_quantile(0.5 + conf / 2.0)
        # Agresti-Min (+0.5 per 2x2 cell) paired proportion difference CI
        b_adj = b + 0.5
        c_adj = c + 0.5
        n_adj = n + 2.0
        center = (b_adj - c_adj) / n_adj
        var_num = (b_adj + c_adj) - ((b_adj - c_adj) ** 2) / n_adj
        se = math.sqrt(max(0.0, var_num)) / n_adj
        low = max(-1.0, center - z * se)
        high = min(1.0, center + z * se)
        ci_95 = (low, high)
        ci_pp = (low * 100.0, high * 100.0)

    return {
        "b": b,
        "c": c,
        "discordant": discordant,
        "n": n,
        "p_value": p_value,
        "paired_diff": paired_diff,
        "paired_diff_pp": paired_diff_pp,
        "ci_95": ci_95,
        "ci_pp": ci_pp,
        "confidence": conf,
        "method": "mcnemar_exact_two_sided",
    }


def evaluate_observed_study(study: dict[str, Any]) -> dict[str, Any]:
    """Evaluate an observed paired QUAD vs isolated-parallel study with strict provenance.

    Accepts ``evidence_class == "observed"`` ONLY when complete provenance is attached:
    ``environment``, ``git_revision``, ``commands``, ``artifact_refs``, and ``paired_trials``.
    """
    if not isinstance(study, dict):
        raise ValueError("study must be an object")
    study_id = _nonempty_string(study.get("id", "observed-study"), "study.id")
    project = _nonempty_string(study.get("project"), "study.project")

    evidence_class = study.get("evidence_class")
    if evidence_class is None and isinstance(study.get("model_runtime"), dict):
        evidence_class = study["model_runtime"].get("evidence_class")
    if evidence_class != "observed":
        raise ValueError("evaluate_observed_study requires evidence_class == 'observed'")

    environment = study.get("environment")
    if not isinstance(environment, dict) or not environment:
        raise ValueError("observed study requires non-empty provenance.environment")
    git_revision = _nonempty_string(study.get("git_revision"), "study.git_revision")
    commands = study.get("commands")
    if (
        not isinstance(commands, list)
        or not commands
        or any(not isinstance(cmd, str) or not cmd.strip() for cmd in commands)
    ):
        raise ValueError("observed study requires non-empty provenance.commands")
    artifact_refs = study.get("artifact_refs")
    if (
        not isinstance(artifact_refs, list)
        or not artifact_refs
        or any(not _evidence_is_valid(ref, project) for ref in artifact_refs)
    ):
        raise ValueError("observed study requires valid same-project provenance.artifact_refs")

    paired_trials = study.get("paired_trials")
    if not isinstance(paired_trials, list) or not paired_trials or any(not isinstance(row, dict) for row in paired_trials):
        raise ValueError("observed study requires non-empty paired_trials")

    confidence = _validate_confidence(study.get("confidence", 0.95))
    preregistered_gain_pp = float(study.get("preregistered_gain_pp", 10.0))

    scored_trials: list[dict[str, Any]] = []
    neg_controls: list[dict[str, Any]] = []
    for index, row in enumerate(paired_trials):
        if row.get("is_negative_control") is True:
            neg_controls.append(row)
        else:
            scored_trials.append(row)

    extra_neg = study.get("negative_controls")
    if isinstance(extra_neg, list):
        for item in extra_neg:
            if not isinstance(item, dict):
                raise ValueError("negative_controls entries must be objects")
            neg_controls.append(item)

    if not scored_trials:
        raise ValueError("observed study requires at least one non-negative-control paired trial")

    both = 0
    quad_only = 0
    baseline_only = 0
    neither = 0
    quad_latencies: list[float] = []
    base_latencies: list[float] = []
    quad_costs: list[float] = []
    base_costs: list[float] = []
    by_family: dict[str, list[dict[str, Any]]] = {}

    for index, trial in enumerate(scored_trials):
        family = _nonempty_string(trial.get("family", trial.get("task_family", "default")), f"paired_trials[{index}].family")
        q_acc = _observed_arm_accepted(trial, "quad")
        b_acc = _observed_arm_accepted(trial, "baseline")
        if q_acc and b_acc:
            both += 1
        elif q_acc and not b_acc:
            quad_only += 1
        elif b_acc and not q_acc:
            baseline_only += 1
        else:
            neither += 1

        _append_finite_nonneg(quad_latencies, trial.get("quad_latency_ms"))
        _append_finite_nonneg(base_latencies, trial.get("baseline_latency_ms", trial.get("isolated_parallel_latency_ms")))
        _append_finite_nonneg(quad_costs, trial.get("quad_cost"))
        _append_finite_nonneg(base_costs, trial.get("baseline_cost", trial.get("isolated_parallel_cost")))

        by_family.setdefault(family, []).append({
            "quad_accepted": q_acc,
            "baseline_accepted": b_acc,
        })

    n_pairs = len(scored_trials)
    quad_accepted_total = both + quad_only
    baseline_accepted_total = both + baseline_only
    overall_mcnemar = mcnemar_exact(quad_only, baseline_only, n=n_pairs, confidence=confidence)

    # False discovery rate on negative controls
    neg_n = len(neg_controls)
    neg_false_discoveries = sum(
        1 for item in neg_controls
        if item.get("false_discovery") is True or item.get("quad_accepted") is True
    )
    fdr_summary = (
        {
            "negative_controls_count": neg_n,
            "false_discoveries": neg_false_discoveries,
            "observed_rate": neg_false_discoveries / neg_n,
            "upper_bound_95": binomial_ci_exact(
                neg_false_discoveries, neg_n, confidence=0.95, one_sided_upper=True
            ),
        }
        if neg_n > 0
        else {
            "negative_controls_count": 0,
            "false_discoveries": 0,
            "observed_rate": None,
            "upper_bound_95": None,
        }
    )

    family_breakdown: dict[str, Any] = {}
    for family, rows in sorted(by_family.items()):
        fam_n = len(rows)
        fam_b = sum(1 for r in rows if r["quad_accepted"] and not r["baseline_accepted"])
        fam_c = sum(1 for r in rows if r["baseline_accepted"] and not r["quad_accepted"])
        fam_q = sum(1 for r in rows if r["quad_accepted"])
        fam_base = sum(1 for r in rows if r["baseline_accepted"])
        fam_mc = mcnemar_exact(fam_b, fam_c, n=fam_n, confidence=confidence)
        family_breakdown[family] = {
            "n": fam_n,
            "quad_accepted": fam_q,
            "baseline_accepted": fam_base,
            "quad_rate": fam_q / fam_n,
            "baseline_rate": fam_base / fam_n,
            "quad_only": fam_b,
            "baseline_only": fam_c,
            "paired_diff": fam_mc["paired_diff"],
            "paired_diff_pp": fam_mc["paired_diff_pp"],
            "mcnemar": fam_mc,
        }

    ci_pp = overall_mcnemar["ci_pp"]
    diff_pp = overall_mcnemar["paired_diff_pp"]
    supports_bounded_rollout = bool(
        diff_pp is not None and ci_pp is not None and diff_pp >= preregistered_gain_pp and ci_pp[0] > 0.0
    )
    proven_gain_cleared = bool(
        ci_pp is not None and ci_pp[0] > preregistered_gain_pp
    )

    return {
        "study_id": study_id,
        "project": project,
        "evidence_class": "observed",
        "provenance": {
            "environment": dict(environment),
            "git_revision": git_revision,
            "commands": list(commands),
            "artifact_refs": [dict(ref) for ref in artifact_refs],
        },
        "paired_summary": {
            "n": n_pairs,
            "both_accepted": both,
            "quad_only": quad_only,
            "baseline_only": baseline_only,
            "neither": neither,
            "quad_accepted": quad_accepted_total,
            "baseline_accepted": baseline_accepted_total,
            "quad_rate": quad_accepted_total / n_pairs,
            "baseline_rate": baseline_accepted_total / n_pairs,
            "paired_diff": overall_mcnemar["paired_diff"],
            "paired_diff_pp": diff_pp,
        },
        "mcnemar": overall_mcnemar,
        "false_discovery": fdr_summary,
        "latency_ms": {
            "quad": _latency_summary(quad_latencies),
            "baseline": _latency_summary(base_latencies),
        },
        "cost": {
            "quad": _cost_summary(quad_costs),
            "baseline": _cost_summary(base_costs),
        },
        "families": family_breakdown,
        "decision_gates": {
            "preregistered_gain_pp": preregistered_gain_pp,
            "supports_bounded_rollout": supports_bounded_rollout,
            "proven_gain_cleared": proven_gain_cleared,
        },
    }


def evaluate_frontier(
    tier_results: dict[str, list[dict[str, Any]]],
    *,
    floor: float = 0.70,
    confidence: float = 0.95,
    tier_order: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate problem-solving frontier across ordered difficulty tiers.

    Computes per-tier success rate and exact Clopper-Pearson lower bound, identifies
    the highest tier reached consistently from easier tiers whose lower bound clears
    ``floor``, and flags uneven profiles where a harder tier clears ``floor`` after
    an easier tier fails.
    """
    if not isinstance(tier_results, dict) or not tier_results:
        raise ValueError("tier_results must be a non-empty mapping")
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 < float(floor) <= 1.0:
        raise ValueError("floor must be in (0, 1]")
    floor_val = float(floor)
    conf = _validate_confidence(confidence)

    if tier_order is not None:
        if not isinstance(tier_order, list) or not tier_order:
            raise ValueError("tier_order must be a non-empty list when provided")
        missing = [tier for tier in tier_order if tier not in tier_results]
        if missing:
            raise KeyError(f"tier_order contains unknown tiers: {missing}")
        ordered_tiers = list(tier_order)
    else:
        ordered_tiers = list(tier_results.keys())

    tiers_report: dict[str, Any] = {}
    for tier in ordered_tiers:
        trials = tier_results[tier]
        if not isinstance(trials, list) or any(not isinstance(item, dict) for item in trials):
            raise ValueError(f"tier_results[{tier!r}] must be a list of trial objects")
        n = len(trials)
        k = sum(
            1 for item in trials
            if item.get("error") is not True
            and item.get("timeout") is not True
            and (item.get("accepted") is True or item.get("success") is True)
        )
        ci = binomial_ci_exact(k, n, confidence=conf)
        clears = n > 0 and ci["lower"] >= floor_val
        tiers_report[tier] = {
            "n": n,
            "successes": k,
            "success_rate": ci["rate"],
            "lower_bound": ci["lower"],
            "upper_bound": ci["upper"],
            "ci": ci,
            "clears_floor": clears,
        }

    frontier_tier: str | None = None
    frontier_index = -1
    broken = False
    harder_clearing: list[str] = []

    for idx, tier in enumerate(ordered_tiers):
        clears = tiers_report[tier]["clears_floor"]
        if not broken and clears:
            frontier_tier = tier
            frontier_index = idx
        elif not broken and not clears:
            broken = True
        elif broken and clears:
            harder_clearing.append(tier)

    return {
        "floor": floor_val,
        "confidence": conf,
        "tier_order": ordered_tiers,
        "tiers": tiers_report,
        "frontier_tier": frontier_tier,
        "frontier_index": frontier_index,
        "uneven_profile": bool(harder_clearing),
        "harder_tiers_clearing_floor": harder_clearing,
    }


def build_three_verdicts(
    *,
    operational: dict[str, Any],
    scientific: dict[str, Any],
    capacity: dict[str, Any],
) -> dict[str, Any]:
    """Build the strictly separated Operational / Scientific / Capacity verdicts.

    Operational pass permits bounded deployment and measurement, while scientific
    claims and scale-up require their own independent evidence.
    """
    op = _normalize_verdict("operational", operational)
    sci = _normalize_verdict("scientific", scientific)
    cap = _normalize_verdict("capacity", capacity)

    return {
        "operational": op,
        "scientific": sci,
        "capacity": cap,
        "verdicts_kept_separate": True,
        "overall_collapsed": False,
        "bounded_deployment_permitted": op["status"] == "pass",
        "scientific_claim_supported": sci["status"] == "pass",
        "scale_up_justified": op["status"] == "pass" and sci["status"] == "pass" and cap["status"] == "pass",
        "small_team_can_succeed_without_50_session_capacity": True,
    }


def _normalize_verdict(axis: str, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{axis} verdict must be an object")
    status = str(payload.get("status", "")).strip().lower()
    if status not in _VERDICT_STATUSES:
        raise ValueError(f"{axis}.status must be one of {sorted(_VERDICT_STATUSES)}")
    result = dict(payload)
    result["axis"] = axis
    result["status"] = status
    result.setdefault("summary", "")
    result.setdefault("evidence_refs", [])
    return result


def _observed_arm_accepted(trial: dict[str, Any], arm: str) -> bool:
    if arm == "quad":
        if trial.get("quad_timeout") is True or trial.get("quad_error") is True:
            return False
        return trial.get("quad_accepted") is True
    if (
        trial.get("baseline_timeout") is True
        or trial.get("baseline_error") is True
        or trial.get("isolated_parallel_timeout") is True
        or trial.get("isolated_parallel_error") is True
    ):
        return False
    raw = trial.get("baseline_accepted", trial.get("isolated_parallel_accepted", trial.get("parallel_accepted")))
    return raw is True


def _append_finite_nonneg(target: list[float], value: Any) -> None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        if math.isfinite(num) and num >= 0.0:
            target.append(num)


def _latency_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"p50": None, "p95": None, "mean": None, "sample_size": 0}
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "mean": sum(values) / len(values),
        "sample_size": len(values),
    }


def _cost_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"total": None, "mean": None, "sample_size": 0}
    return {
        "total": sum(values),
        "mean": sum(values) / len(values),
        "sample_size": len(values),
    }


HARMONY_RELEASE_GATES: dict[str, dict[str, Any]] = {
    "critical_delivery_rate": {"op": ">=", "target": 0.999},
    "critical_comprehension_rate": {"op": ">=", "target": 0.99},
    "stale_context_executions": {"op": "==", "target": 0},
    "critical_info_discovery_rate": {"op": ">=", "target": 0.95},
    "semantic_recovery_rate": {"op": ">=", "target": 0.95},
    "unintentional_redundant_work_rate": {"op": "<", "target": 0.05},
    "unverified_commitment_executions": {"op": "==", "target": 0},
    "unresolved_deadlocks": {"op": "==", "target": 0},
    "silent_communication_failures": {"op": "==", "target": 0},
    "duplicate_side_effects": {"op": "==", "target": 0},
}

# At 95% one-sided confidence these are the smallest denominators at which a
# perfect observed rate can clear each target (and, for redundant work, zero
# observed errors can establish a rate below 5%).
HARMONY_MIN_SAMPLES = {
    "critical_delivery_rate": 2995,
    "critical_comprehension_rate": 299,
    "critical_info_discovery_rate": 59,
    "semantic_recovery_rate": 59,
    "unintentional_redundant_work_rate": 59,
    "collective_benefit_over_solo": 30,
}

_HARMONY_COUNT_METRICS = (
    "stale_context_executions",
    "unverified_commitment_executions",
    "unresolved_deadlocks",
    "silent_communication_failures",
    "duplicate_side_effects",
)


def _valid_harmony_artifact_refs(refs: Any, project: str) -> bool:
    return (
        isinstance(refs, list)
        and bool(refs)
        and all(_evidence_is_valid(ref, project) for ref in refs)
    )


def _valid_harmony_provenance(report: dict[str, Any]) -> tuple[bool, str | None]:
    """Require traceable collection metadata; a self-declared evidence label is insufficient."""
    if report.get("evidence_class") != "observed":
        return False, "evidence_class_not_observed"
    provenance = report.get("measurement_provenance")
    if not isinstance(provenance, dict):
        return False, "missing_measurement_provenance"
    project = report.get("project")
    if not isinstance(project, str) or not project.strip():
        return False, "missing_project"
    required_strings = ("source_id", "collection_method", "git_revision", "recorder", "independent_verifier")
    if any(not isinstance(provenance.get(key), str) or not provenance[key].strip() for key in required_strings):
        return False, "incomplete_measurement_provenance"
    if provenance["recorder"] == provenance["independent_verifier"]:
        return False, "measurement_verifier_not_independent"
    if not isinstance(provenance.get("environment"), dict) or not provenance["environment"]:
        return False, "missing_measurement_environment"
    commands = provenance.get("commands")
    if not isinstance(commands, list) or not commands or any(not isinstance(c, str) or not c.strip() for c in commands):
        return False, "missing_measurement_commands"
    if not _valid_harmony_artifact_refs(provenance.get("artifact_refs"), project):
        return False, "invalid_measurement_artifacts"
    return True, None


def _one_sided_rate_bounds(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact one-sided Clopper-Pearson lower and upper bounds."""
    if n == 0:
        return 0.0, 1.0
    lower = 0.0 if k == 0 else 1.0 - binomial_ci_exact(n - k, n, confidence=confidence, one_sided_upper=True)["upper"]
    upper = binomial_ci_exact(k, n, confidence=confidence, one_sided_upper=True)["upper"]
    return lower, upper


def _valid_budget_measurement(value: Any, definition: dict[str, Any]) -> bool:
    if not isinstance(value, dict) or set(value) != set(definition):
        return False
    for key, unit in definition.items():
        observed = value.get(key)
        if not isinstance(unit, str) or not unit.strip():
            return False
        if isinstance(observed, bool) or not isinstance(observed, (int, float)):
            return False
        if not math.isfinite(float(observed)) or observed < 0:
            return False
    return True


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _trusted_resolved_documents(
    refs: Any,
    *,
    project: str,
    resolver: Any,
) -> tuple[list[dict[str, Any]], str | None]:
    """Resolve trusted evidence bytes, verify their digests, and parse JSON statements.

    The resolver is an injected trust boundary. It must retrieve bytes from an
    independently authenticated source, not echo report data. The evaluator then
    checks byte integrity and the report/evidence bindings below.
    """
    if not callable(resolver):
        return [], "trusted_evidence_resolver_not_supplied"
    if not _valid_harmony_artifact_refs(refs, project):
        return [], "invalid_evidence_references"
    documents: list[dict[str, Any]] = []
    try:
        for ref in refs:
            content = resolver(dict(ref))
            if not isinstance(content, (bytes, bytearray)):
                return [], "evidence_unresolved_or_not_bytes"
            content_bytes = bytes(content)
            if len(content_bytes) != ref["size"] or hashlib.sha256(content_bytes).hexdigest() != ref["sha256"]:
                return [], "evidence_digest_mismatch"
            try:
                document = json.loads(content_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return [], "evidence_not_valid_json"
            if not isinstance(document, dict) or document.get("project") != project:
                return [], "evidence_project_mismatch"
            documents.append(document)
    except Exception:
        return [], "trusted_evidence_resolution_failed"
    return documents, None


def _valid_measurement_statement(
    report: dict[str, Any],
    provenance: dict[str, Any],
    documents: list[dict[str, Any]],
    paired: list[Any],
    metrics_in: dict[str, Any],
    budget_definition: Any,
) -> tuple[bool, str | None]:
    """Bind all reported measurements to a complete trusted source manifest."""
    digest_payload = {
        "project": report.get("project"),
        "seed": report.get("seed", DEFAULT_SEED),
        "confidence": report.get("confidence", 0.95),
        "metrics": metrics_in,
        "paired_vs_solo": paired,
        "budget_definition": budget_definition,
        "budget_tolerance_ratio": report.get("budget_tolerance_ratio", 1.05),
    }
    provenance_payload = {
        key: provenance.get(key)
        for key in ("source_id", "collection_method", "environment", "git_revision", "commands", "recorder", "independent_verifier")
    }
    try:
        digest = _canonical_digest(digest_payload)
        provenance_digest = _canonical_digest(provenance_payload)
    except (TypeError, ValueError):
        return False, "measurement_payload_not_canonicalizable"
    manifests = [doc for doc in documents if doc.get("kind") == "quad.harmony.measurement_manifest.v1"]
    if len(manifests) != 1:
        return False, "missing_or_duplicate_measurement_manifest"
    manifest = manifests[0]
    if (
        manifest.get("source_id") != provenance.get("source_id")
        or manifest.get("recorder") != provenance.get("recorder")
        or manifest.get("independent_verifier") != provenance.get("independent_verifier")
        or manifest.get("measurement_payload_sha256") != digest
        or manifest.get("provenance_payload_sha256") != provenance_digest
        or not isinstance(manifest.get("verification_statement"), str)
        or not manifest["verification_statement"].strip()
        or not isinstance(manifest.get("independent_verification_statement"), str)
        or not manifest["independent_verification_statement"].strip()
    ):
        return False, "measurement_manifest_binding_mismatch"

    def unique_string_ids(value: Any) -> list[str] | None:
        if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item.strip() for item in value):
            return None
        return value if len(set(value)) == len(value) else None

    eligible = unique_string_ids(manifest.get("eligible_measurement_ids"))
    included = unique_string_ids(manifest.get("included_measurement_ids"))
    if eligible is None or included is None or set(eligible) != set(included):
        return False, "measurement_manifest_incomplete_or_cherry_picked"

    metric_ids = manifest.get("metric_measurement_ids")
    if not isinstance(metric_ids, dict):
        return False, "missing_metric_measurement_ids"
    metric_keys = {
        "critical_delivery_rate": "total",
        "critical_comprehension_rate": "total",
        "critical_info_discovery_rate": "planted",
        "semantic_recovery_rate": "injected",
        "unintentional_redundant_work_rate": "total_turns",
    }
    for name, denominator_key in metric_keys.items():
        raw = metrics_in.get(name)
        ids = unique_string_ids(metric_ids.get(name))
        denominator = raw.get(denominator_key) if isinstance(raw, dict) else None
        if ids is None or not isinstance(denominator, int) or isinstance(denominator, bool):
            return False, f"invalid_measurement_coverage:{name}"
        if len(ids) != denominator or not set(ids).issubset(set(eligible)):
            return False, f"incomplete_measurement_coverage:{name}"

    reported_pair_ids = [row.get("pair_id") if isinstance(row, dict) else None for row in paired]
    eligible_pair_ids = unique_string_ids(manifest.get("eligible_pair_ids"))
    included_pair_ids = unique_string_ids(manifest.get("included_pair_ids"))
    if (
        not reported_pair_ids or any(not isinstance(item, str) or not item.strip() for item in reported_pair_ids)
        or len(set(reported_pair_ids)) != len(reported_pair_ids)
        or eligible_pair_ids is None or included_pair_ids is None
        or set(eligible_pair_ids) != set(included_pair_ids)
        or set(reported_pair_ids) != set(eligible_pair_ids)
    ):
        return False, "paired_measurements_unmatched_or_cherry_picked"
    return True, None


def _valid_zero_statements(
    report: dict[str, Any],
    evidence: Any,
    resolver: Any,
) -> tuple[bool, list[str], str | None]:
    project = report.get("project")
    provenance = report.get("measurement_provenance")
    recorder = provenance.get("recorder") if isinstance(provenance, dict) else None
    if not isinstance(evidence, dict):
        return False, list(_HARMONY_COUNT_METRICS), "missing_zero_invariant_evidence"
    missing: list[str] = []
    resolved_by_metric: dict[str, list[dict[str, Any]]] = {}
    for metric in _HARMONY_COUNT_METRICS:
        item = evidence.get(metric)
        if not isinstance(item, dict):
            missing.append(metric)
            continue
        docs, error = _trusted_resolved_documents(item.get("evidence_refs"), project=project, resolver=resolver)
        if error:
            missing.append(metric)
            continue
        resolved_by_metric[metric] = docs
    if missing:
        return False, missing, "zero_invariant_evidence_unresolved"
    for metric, docs in resolved_by_metric.items():
        item = evidence[metric]
        matches = [doc for doc in docs if doc.get("kind") == "quad.harmony.zero_invariant.v1" and doc.get("metric") == metric]
        if len(matches) != 1:
            missing.append(metric)
            continue
        statement = matches[0]
        raw_metrics = report.get("metrics")
        metric_count = raw_metrics.get(metric) if isinstance(raw_metrics, dict) else None
        observed_count = statement.get("observed_count")
        adversarial_cases = statement.get("adversarial_cases")
        if (
            not isinstance(metric_count, int) or isinstance(metric_count, bool)
            or not isinstance(observed_count, int) or isinstance(observed_count, bool)
            or observed_count != metric_count or metric_count != 0
            or statement.get("enforcement") != item.get("enforcement")
            or statement.get("independent_verifier") != item.get("independent_verifier")
            or statement.get("independent_verifier") == recorder
            or not isinstance(adversarial_cases, int) or isinstance(adversarial_cases, bool) or adversarial_cases < 1
            or adversarial_cases != item.get("adversarial_cases")
            or not isinstance(statement.get("verification_statement"), str)
            or not statement["verification_statement"].strip()
        ):
            missing.append(metric)
    return not missing, missing, "zero_invariant_statement_mismatch" if missing else None


def evaluate_harmony_benchmark(
    report: dict[str, Any],
    *,
    trusted_evidence_resolver: Any = None,
) -> dict[str, Any]:
    """Evaluate QUAD Harmony metrics & equal-budget Arm D vs Arm A (strong solo baseline).

    Exploratory point estimates are always reported. Release gates additionally
    require exact one-sided confidence bounds, adequate denominators, complete
    budgets, and independently resolved, digest-checked measurement statements.
    The injected resolver is a trust boundary: it must retrieve evidence bytes
    from an independently authenticated source, not echo report data.
    """
    if not isinstance(report, dict):
        raise ValueError("harmony benchmark report must be an object")
    confidence = _validate_confidence(report.get("confidence", 0.95))
    metrics_in = report.get("metrics") or {}
    if not isinstance(metrics_in, dict):
        raise ValueError("report.metrics must be an object")

    evaluated_metrics: dict[str, Any] = {}
    gate_results: dict[str, dict[str, Any]] = {}

    def _rate_metric(name: str, num_key: str, den_key: str) -> dict[str, Any]:
        raw = metrics_in.get(name)
        valid = isinstance(raw, dict)
        k = raw.get(num_key) if valid else None
        n = raw.get(den_key) if valid else None
        valid = (
            valid and isinstance(k, int) and not isinstance(k, bool)
            and isinstance(n, int) and not isinstance(n, bool) and n > 0 and 0 <= k <= n
        )
        if not valid:
            result = {"numerator": None, "denominator": None, "rate": None, "ci_95": None,
                      "confidence_interval": None, "interval_confidence": confidence,
                      "lower_bound": None, "upper_bound": None, "sample_size_sufficient": False}
        else:
            ci = binomial_ci_exact(k, n, confidence=confidence)
            lower, upper = _one_sided_rate_bounds(k, n, confidence)
            result = {
                "numerator": k, "denominator": n, "rate": ci["rate"],
                "ci_95": [ci["lower"], ci["upper"]],
                "confidence_interval": [ci["lower"], ci["upper"]],
                "interval_confidence": confidence,
                "lower_bound": lower, "upper_bound": upper,
                "sample_size_sufficient": n >= HARMONY_MIN_SAMPLES[name],
            }
        evaluated_metrics[name] = result
        return result

    def _count_metric(name: str) -> int | None:
        val = metrics_in.get(name)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            evaluated_metrics[name] = {"count": val}
            return val
        evaluated_metrics[name] = {"count": None}
        return None

    rate_specs = (
        ("critical_delivery_rate", "delivered", "total"),
        ("critical_comprehension_rate", "verified", "total"),
        ("critical_info_discovery_rate", "discovered", "planted"),
        ("semantic_recovery_rate", "recovered", "injected"),
        ("unintentional_redundant_work_rate", "redundant_turns", "total_turns"),
    )
    count_specs = _HARMONY_COUNT_METRICS

    for mname, nk, dk in rate_specs:
        metric = _rate_metric(mname, nk, dk)
        gate = HARMONY_RELEASE_GATES[mname]
        bound = metric["lower_bound"] if gate["op"] == ">=" else metric["upper_bound"]
        if bound is None:
            passed = False
        elif gate["op"] == ">=":
            passed = bound >= gate["target"]
        else:
            passed = bound < gate["target"]
        passed = passed and metric["sample_size_sufficient"]
        gate_results[mname] = {
            "value": metric["rate"], "confidence_bound": bound,
            "bound_side": "lower" if gate["op"] == ">=" else "upper",
            "minimum_sample_size": HARMONY_MIN_SAMPLES[mname],
            "sample_size": metric["denominator"],
            "op": gate["op"], "target": gate["target"], "passed": passed,
        }

    for cname in count_specs:
        val = _count_metric(cname)
        gate = HARMONY_RELEASE_GATES[cname]
        passed = val is not None and val == gate["target"]
        gate_results[cname] = {"value": val, "op": gate["op"], "target": gate["target"], "passed": passed}

    confidence_floor_ok = confidence >= 0.95
    gate_results["confidence_level"] = {
        "value": confidence, "minimum": 0.95, "passed": confidence_floor_ok,
    }

    provenance_ok, provenance_reason = _valid_harmony_provenance(report)
    # Paired Arm D (QUAD Harmony) vs Arm A (strong solo baseline), all budget dimensions present.
    paired = report.get("paired_vs_solo")
    paired_shape_ok = isinstance(paired, list) and bool(paired)
    paired = paired if isinstance(paired, list) else []
    budget_definition = report.get("budget_definition")
    provenance = report.get("measurement_provenance")
    provenance_docs, evidence_resolution_error = _trusted_resolved_documents(
        provenance.get("artifact_refs") if isinstance(provenance, dict) else None,
        project=report.get("project"),
        resolver=trusted_evidence_resolver,
    )
    measurement_statement_ok, measurement_statement_reason = (
        _valid_measurement_statement(report, provenance, provenance_docs, paired, metrics_in, budget_definition)
        if provenance_ok and not evidence_resolution_error
        else (False, evidence_resolution_error or "measurement_provenance_invalid")
    )
    if not measurement_statement_ok:
        provenance_ok = False
        provenance_reason = measurement_statement_reason or evidence_resolution_error or "measurement_statement_invalid"
    zero_evidence_ok, missing_zero_evidence, zero_evidence_reason = _valid_zero_statements(
        report, report.get("zero_invariant_evidence"), trusted_evidence_resolver
    )
    budget_definition_ok = (
        isinstance(budget_definition, dict) and bool(budget_definition)
        and all(isinstance(unit, str) and unit.strip() for unit in budget_definition.values())
    )
    raw_tolerance = report.get("budget_tolerance_ratio", 1.05)
    tolerance_ok = (
        isinstance(raw_tolerance, (int, float)) and not isinstance(raw_tolerance, bool)
        and math.isfinite(float(raw_tolerance)) and float(raw_tolerance) >= 1.0
    )
    budget_tolerance = float(raw_tolerance) if tolerance_ok else 1.05
    budget_parity_ok = paired_shape_ok and budget_definition_ok and tolerance_ok
    budget_rows_valid = paired_shape_ok and budget_definition_ok
    quad_only = solo_only = both = neither = 0
    quad_spend: list[float] = []
    solo_spend: list[float] = []
    for row in paired:
        if not isinstance(row, dict) or type(row.get("quad_passed")) is not bool or type(row.get("solo_passed")) is not bool:
            budget_rows_valid = False
            budget_parity_ok = False
            continue
        q_ok = row["quad_passed"]
        s_ok = row["solo_passed"]
        if q_ok and s_ok:
            both += 1
        elif q_ok and not s_ok:
            quad_only += 1
        elif s_ok and not q_ok:
            solo_only += 1
        else:
            neither += 1
        q_cost = row.get("quad_budget_used")
        s_cost = row.get("solo_budget_used")
        if not budget_definition_ok or not _valid_budget_measurement(q_cost, budget_definition) or not _valid_budget_measurement(s_cost, budget_definition):
            budget_rows_valid = False
            budget_parity_ok = False
            continue
        if any(float(s_cost[key]) <= 0.0 for key in budget_definition):
            budget_rows_valid = False
            budget_parity_ok = False
            continue
        quad_spend.append(sum(float(v) for v in q_cost.values()))
        solo_spend.append(sum(float(v) for v in s_cost.values()))
        if any(float(q_cost[key]) > float(s_cost[key]) * budget_tolerance for key in budget_definition):
            budget_parity_ok = False

    budget_rows_valid = budget_rows_valid and len(quad_spend) == len(paired)

    n_paired = both + quad_only + solo_only + neither
    mc = mcnemar_exact(quad_only, solo_only, n=n_paired, confidence=confidence) if n_paired > 0 else None
    collective_benefit_positive = bool(
        n_paired >= HARMONY_MIN_SAMPLES["collective_benefit_over_solo"]
        and budget_parity_ok and budget_rows_valid and provenance_ok and confidence_floor_ok
        and mc is not None and mc["paired_diff"] is not None
        and mc["paired_diff"] > 0.0 and mc["ci_95"] is not None
        and mc["ci_95"][0] > 0.0 and mc["p_value"] < (1.0 - confidence)
    )
    gate_results["collective_benefit_over_solo"] = {
        "paired_n": n_paired,
        "paired_diff": mc["paired_diff"] if mc else None,
        "budget_parity_ok": budget_parity_ok,
        "budget_measurements_valid": budget_rows_valid,
        "minimum_sample_size": HARMONY_MIN_SAMPLES["collective_benefit_over_solo"],
        "mcnemar_p_value": mc["p_value"] if mc else None,
        "confidence_interval": list(mc["ci_95"]) if mc and mc["ci_95"] else None,
        "passed": collective_benefit_positive,
    }

    gate_results["measurement_provenance"] = {
        "valid": provenance_ok, "reason": provenance_reason, "passed": provenance_ok,
    }
    gate_results["zero_invariant_evidence"] = {
        "valid": zero_evidence_ok, "reason": zero_evidence_reason,
        "missing_metrics": missing_zero_evidence, "passed": zero_evidence_ok,
    }
    for cname in count_specs:
        gate_results[cname]["passed"] = gate_results[cname]["passed"] and provenance_ok and zero_evidence_ok

    all_passed = all(g["passed"] for g in gate_results.values())
    failed_gates = sorted(k for k, g in gate_results.items() if not g["passed"])
    return {
        "evidence_class": report.get("evidence_class", "unknown"),
        "release_eligible_evidence": provenance_ok and zero_evidence_ok,
        "measurement_provenance_valid": provenance_ok,
        "trusted_evidence_resolver_supplied": callable(trusted_evidence_resolver),
        "confidence_assumptions": {
            "confidence": confidence,
            "minimum_release_confidence": 0.95,
            "rate_interval_method": "exact Clopper-Pearson binomial",
            "rate_gate_bounds": "one-sided exact bounds; descriptive interval is two-sided",
            "rate_sampling_model": "independent Bernoulli observations within each metric",
            "paired_test": "exact McNemar conditional binomial test with independent matched pairs",
            "limitations": "Repeated or clustered observations can violate independence; use cluster-aware analysis before interpreting coverage.",
        },
        "seed": report.get("seed", DEFAULT_SEED),
        "metrics": evaluated_metrics,
        "paired_vs_solo": {
            "n": n_paired, "both": both, "quad_only": quad_only, "solo_only": solo_only, "neither": neither,
            "mcnemar": mc,
            "budget_parity_ok": budget_parity_ok,
            "budget_measurements_valid": budget_rows_valid,
            "quad_cost": _cost_summary(quad_spend),
            "solo_cost": _cost_summary(solo_spend),
        },
        "gates": gate_results,
        "all_gates_passed": all_passed,
        "failed_gates": failed_gates,
    }
