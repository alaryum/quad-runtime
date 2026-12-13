"""Adaptive operating parameters and purpose-aware agent selection.

Rule: a decision that depends on circumstances is resolved from durable observations,
with provenance, inside invariant bounds. Resolution order for every parameter:

  1. an active Supervision POLICY_KNOB canary for the parameter (clamped to bounds),
     so organizational changes are evidence-carrying, reversible and actually take effect;
  2. an estimate from observations when enough comparable observations exist;
  3. the prior, which data displaces as soon as it exists.

Bounds are sanity/safety limits, not tuning. Every resolved value carries ``source``,
``n`` and ``basis`` so the panel and audits can see why the organization behaves as it does.

Statistics used:
  * reply-time deadlines: Kaplan-Meier quantile over exact replies and right-censored
    timeouts, per route (and per task family when it has enough data); never pooled
    across routes, whose latencies differ by orders of magnitude. Timeouts of agents that
    have stopped answering are liveness evidence, not duration evidence, and are excluded.
  * competence: Beta-Binomial posterior per agent x family whose prior is the agent's
    overall rate scaled by the family's difficulty relative to the organization.
    Allocation samples the posterior (deterministic Thompson sampling), which explores
    uncertain/new agents in proportion to their chance of being best; go/no-go and risk
    decisions (Scheduler utility) keep using the conservative lower bound.

Everything here is deterministic and reads only the project view (plus explicit ``now`` and
seed keys), so it adds no model calls and can be recomputed from the event trace.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from . import dispatch as _dispatch
from . import formulas as _formulas
from . import learning as _learning
from . import sessions as _sessions
from .control import running_seconds
from .protocol import MAX_ITEM_CHARS as _CHAT_ITEM_LIMIT


@dataclass(frozen=True)
class Parameter:
    prior: float
    low: float
    high: float
    integer: bool
    meaning: str


PARAMETERS: dict[str, Parameter] = {
    "assignment_lease_s": Parameter(1800, 120, 7 * 86400, True,
        "Work lease for a task assignment; from observed task reply times per route/family."),
    "dispatch_deadline_s": Parameter(1800, 60, 2 * 86400, True,
        "Time after which an unanswered non-task dispatch is treated as timed out and re-routed."),
    "latency_quantile": Parameter(0.9, 0.5, 0.99, False,
        "Share of replies a deadline must cover. Higher waits longer before re-routing."),
    "latency_margin": Parameter(1.5, 1.0, 5.0, False,
        "Multiplier on the covered quantile (route jitter, long reasoning)."),
    "observation_window": Parameter(50, 5, 1000, True,
        "Most recent observations used by estimators, so estimates track change."),
    "local_briefing_chars": Parameter(12000, 2000, 60000, True,
        "Context budget for routes without a provider message limit (local CLI agents)."),
    "engine_idle_max_s": Parameter(30, 2, 600, True,
        "Longest engine sleep after idle ticks when nothing is outstanding."),
    "soft_audit_rate": Parameter(0.5, 0.001, 1.0, False,
        "Canary-only override of the probability that a soft signal is audited. Without a canary the "
        "probability is a posterior sample of how often recent audits of this kind and agent found issues."),
    "attempt_ceiling": Parameter(8, 1, 50, True,
        "Spending bound on attempts per context. The futility rule asks for more attempts when "
        "success is rare; this caps what one context may consume before the owner decides."),
    "continuation_ceiling": Parameter(12, 1, 200, True,
        "Partial/blocked rounds after which a task is reconsidered by strategy reassessment; estimated "
        "from rounds-to-completion of comparable finished tasks (prior until enough exist)."),
    "strategy_futility": Parameter(0.25, 0.01, 0.9, False,
        "Accepted chance that no parallel strategy proposal is acceptable. Parallel proposals cover the "
        "expected risk (their number follows the measured strategy acceptance rate); a rejected round "
        "is followed by another with the critique, which covers the rest."),
    "progress_window_s": Parameter(7200, 900, 86400, True,
        "Running time without verified progress after which a stagnation incident opens. Learned from "
        "measured task and review reply times, scaled by the remaining work's dependency depth and current "
        "uncertainty, and never shorter than the organization's own typical gap between progress events. "
        "Cold start: the conservative prior. The upper bound is a hard deadline adaptation cannot extend."),
    "incident_deadline_s": Parameter(14400, 1800, 86400, True,
        "Running time after which an unresolved incident is escalated unconditionally to the owner. "
        "Learned from observed open-to-resolved incident running times; cold start uses the 4h prior "
        "and the 24h upper bound is a hard maximum that adaptation can shorten but never extend."),
    "attempt_futility": Parameter(0.05, 0.001, 0.5, False,
        "Stop retrying a context once this many consecutive failures would be this improbable "
        "at the observed success rate; the context is then reported to the owner as blocked."),
    "expensive_model_penalty": Parameter(1.0, 0.0, 5.0, False,
        "Cost-aware ranking divisor applied to tier>=3 scarce models (Claude/Neon) on routine "
        "purposes when lower-cost equally capable agents are available."),
    "cli_session_max_turns": Parameter(80, 10, 400, True,
        "Maximum turns in a single persistent CLI session before proactive reset with restore packet."),
    "improvement_interval_s": Parameter(1800, 300, 14400, True,
        "Running seconds between autonomous self-improvement weakness scans."),
}

# Hard per-route message limits are provider facts, not tuning (Fabric caps one item at
# protocol.MAX_ITEM_CHARS). Routes absent here have no provider message limit.
ROUTE_MESSAGE_LIMIT: dict[str, int] = {"carrier_queue": _CHAT_ITEM_LIMIT}

PARAMETER_BOUNDS: dict[str, tuple[float, float, type]] = {
    name: (p.low, p.high, int if p.integer else float) for name, p in PARAMETERS.items()
}


def _utc(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _clamp(name: str, value: float) -> float | int:
    spec = PARAMETERS[name]
    value = min(spec.high, max(spec.low, float(value)))
    return int(round(value)) if spec.integer else value


def _override(view: Mapping[str, Any], name: str) -> Any:
    from . import supervision as _supervision  # local import: supervision imports this module

    knobs = (_supervision.active_overrides(dict(view)) or {}).get("policy_knobs", {}) if isinstance(view, Mapping) else {}
    return knobs.get(name)


def resolve(view: Mapping[str, Any], name: str, estimate: tuple[float, int, str] | None = None) -> dict[str, Any]:
    """Resolve one parameter: canary override > observed estimate > prior."""
    override = _override(view, name)
    if isinstance(override, (int, float)) and not isinstance(override, bool) and math.isfinite(float(override)):
        return {"name": name, "value": _clamp(name, override), "source": "canary", "n": None, "basis": "active POLICY_KNOB canary"}
    if estimate is not None and math.isfinite(estimate[0]):
        value_, n, basis = estimate
        return {"name": name, "value": _clamp(name, value_), "source": "observed", "n": n, "basis": basis}
    return {"name": name, "value": _clamp(name, PARAMETERS[name].prior), "source": "prior", "n": 0, "basis": "prior (insufficient observations)"}


def value(view: Mapping[str, Any], name: str) -> float | int:
    return resolve(view, name)["value"]


# --------------------------------------------------------------------------- liveness

def unresponsive_agents(view: Mapping[str, Any]) -> set[str]:
    """Agents whose last two closed dispatches both timed out with no reply since.

    That pattern is evidence about availability, not about how long work takes.
    """
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    by_agent: dict[str, list[tuple[str, str]]] = {}
    for rec in ((state or {}).get("dispatches") or {}).values():
        if not isinstance(rec, Mapping) or rec.get("status") in {_dispatch.OPEN, "not_handed_off"}:
            continue
        by_agent.setdefault(str(rec.get("agent_id")), []).append((str(rec.get("closed_at", "")), str(rec.get("status"))))
    out = set()
    for agent, rows in by_agent.items():
        rows.sort()
        if len(rows) >= 2 and all(status == "timed_out" for _, status in rows[-2:]):
            out.add(agent)
    return out


# --------------------------------------------------------------------------- latency

def _observations(view: Mapping[str, Any], *, kinds: set[str], route: str, family: str | None,
                  window: int, exclude_agents: set[str]) -> list[tuple[float, bool]]:
    """(seconds, censored) for closed dispatches, newest last.

    Replies (in time or late) are exact; timeouts are right-censored at the elapsed deadline.
    """
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    rows: list[tuple[str, float, bool]] = []
    for record in ((state or {}).get("dispatches") or {}).values():
        if not isinstance(record, Mapping) or record.get("dispatch_kind") not in kinds or record.get("route") != route:
            continue
        if family is not None and record.get("family") != family:
            continue
        outcome = record.get("status")
        if outcome in {"replied", "late", "rejected"}:
            rows.append((str(record.get("closed_at", "")), float(record.get("duration_s", 0.0)), False))
        elif outcome == "timed_out" and str(record.get("agent_id")) not in exclude_agents:
            rows.append((str(record.get("closed_at", "")), float(record.get("duration_s", 0.0)), True))
    rows.sort()
    return [(d, c) for _, d, c in rows[-window:]]


def km_quantile(observations: list[tuple[float, bool]], q: float) -> float | None:
    """Kaplan-Meier estimate of the q-quantile of reply time with right-censoring.

    Returns None when censoring leaves the distribution's q-quantile unidentified.
    """
    ordered = sorted(observations, key=lambda item: (item[0], item[1]))  # events before censoring at ties
    at_risk = len(ordered)
    survival = 1.0
    i = 0
    while i < len(ordered):
        t = ordered[i][0]
        events = censored = 0
        while i < len(ordered) and ordered[i][0] == t:
            if ordered[i][1]:
                censored += 1
            else:
                events += 1
            i += 1
        if events:
            survival *= (1.0 - events / at_risk)
            if 1.0 - survival >= q - 1e-12:
                return t
        at_risk -= events + censored
    return None


def _deadline_estimate(view: Mapping[str, Any], *, kinds: set[str], route: str, family: str | None) -> tuple[float, int, str] | None:
    window = int(value(view, "observation_window"))
    q = float(value(view, "latency_quantile"))
    margin = float(value(view, "latency_margin"))
    # Enough observations for the quantile to be estimable at all.
    min_n = math.ceil(1.0 / max(1e-6, 1.0 - q) - 1e-9)
    dead = unresponsive_agents(view)
    scopes: list[tuple[str | None, str]] = []
    if family:
        scopes.append((family, f"route={route}, family={family}"))
    scopes.append((None, f"route={route}"))
    for scope_family, label in scopes:
        obs = _observations(view, kinds=kinds, route=route, family=scope_family, window=window, exclude_agents=dead)
        exact = [d for d, c in obs if not c]
        if len(obs) < min_n or not exact:
            continue
        quantile = km_quantile(obs, q)
        timeouts = len(obs) - len(exact)
        if quantile is None:
            # Censoring hides the tail: wait at least as long as anything observed so far.
            longest = max(d for d, _ in obs)
            return longest * margin, len(obs), f"KM q{q:.2f} unidentified ({timeouts} timeouts, {label}); longest {longest:.0f}s x{margin:g}"
        return quantile * margin, len(obs), f"KM q{q:.2f}={quantile:.0f}s x{margin:g} over {len(obs)} ({timeouts} censored, {label})"
    return None


def assignment_lease(view: Mapping[str, Any], *, route: str, family: str | None) -> dict[str, Any]:
    return resolve(view, "assignment_lease_s", _deadline_estimate(view, kinds={"task"}, route=route, family=family))


def dispatch_deadline(view: Mapping[str, Any], *, kind: str, route: str, family: str | None = None) -> dict[str, Any]:
    if kind == "task":
        return assignment_lease(view, route=route, family=family)
    return resolve(view, "dispatch_deadline_s", _deadline_estimate(view, kinds={kind}, route=route, family=family))


def running_elapsed(view: Mapping[str, Any], start: str, now: datetime) -> float:
    return running_seconds(view.get("control") if isinstance(view, Mapping) else None, start, now.isoformat())


# --------------------------------------------------------------------------- competence

def task_family(task: Mapping[str, Any] | None) -> str:
    """The one family key shared by every writer and reader of learning outcomes.

    An explicit ``task_family`` wins; otherwise the task's required-capability signature,
    which recurs across tasks (a branch id never does, so it cannot accumulate evidence).
    """
    if not isinstance(task, Mapping):
        return "general"
    if task.get("task_family"):
        return str(task["task_family"])
    caps = sorted({str(c) for c in (task.get("required_capabilities") or []) if str(c)})
    return "caps:" + "+".join(caps) if caps else "general"


def _bucket_counts(state: Mapping[str, Any], *, agent_id: str | None, family: str | None) -> tuple[int, int]:
    attempts = accepted = 0
    for bucket in (state.get("buckets") or {}).values():
        if not isinstance(bucket, Mapping):
            continue
        if agent_id is not None and bucket.get("agent_id") != agent_id:
            continue
        if family is not None and bucket.get("task_family") != family:
            continue
        # Older learning buckets include lease timeouts in attempts. Those rows
        # still describe availability, but contain no work to assess for quality.
        attempts += max(0, int(bucket.get("attempts", 0)) - int(bucket.get("timeouts", 0)))
        accepted += int(bucket.get("accepted", 0))
    return attempts, accepted


def _learning_state(view: Mapping[str, Any]) -> Mapping[str, Any]:
    state = view.get("learning") if isinstance(view, Mapping) else None
    return state if isinstance(state, Mapping) else {}


def family_baseline(view: Mapping[str, Any], family: str) -> dict[str, Any]:
    """Pooled acceptance for a family across agents, shrunk toward the organization's rate."""
    state = _learning_state(view)
    k = _learning.DEFAULT_PRIOR_WEIGHT
    all_n, all_acc = _bucket_counts(state, agent_id=None, family=None)
    org_rate = (all_acc + k * _learning.DEFAULT_FAMILY_BASELINE) / (all_n + k)
    fam_n, fam_acc = _bucket_counts(state, agent_id=None, family=family)
    rate = (fam_acc + k * org_rate) / (fam_n + k)
    return {"value": rate, "org_rate": org_rate, "n": fam_n, "org_n": all_n}


def competence(view: Mapping[str, Any], *, agent_id: str, family: str) -> dict[str, Any]:
    """Posterior for agent x family using leave-one-out empirical Bayes and log-odds adjustment.

    Excludes the target (agent_id, family) bucket from the hyper-prior so outcomes are not
    multi-counted, and scales agent strength by family difficulty in log-odds space so
    prior_mean stays cleanly calibrated in (0, 1).
    """
    state = _learning_state(view)
    k = _learning.DEFAULT_PRIOR_WEIGHT
    attempts, accepted = _bucket_counts(state, agent_id=agent_id, family=family)
    # Leave-one-out counts for org, family, and agent rates.
    all_n, all_acc = _bucket_counts(state, agent_id=None, family=None)
    loo_all_n, loo_all_acc = max(0, all_n - attempts), max(0, all_acc - accepted)
    org_rate = (loo_all_acc + k * _learning.DEFAULT_FAMILY_BASELINE) / (loo_all_n + k)

    fam_n, fam_acc = _bucket_counts(state, agent_id=None, family=family)
    loo_fam_n, loo_fam_acc = max(0, fam_n - attempts), max(0, fam_acc - accepted)
    fam_rate = (loo_fam_acc + k * org_rate) / (loo_fam_n + k)

    agent_n, agent_acc = _bucket_counts(state, agent_id=agent_id, family=None)
    loo_agent_n, loo_agent_acc = max(0, agent_n - attempts), max(0, agent_acc - accepted)
    agent_rate = (loo_agent_acc + k * org_rate) / (loo_agent_n + k)

    def _logit(p: float) -> float:
        clamped = min(0.99, max(0.01, p))
        return math.log(clamped / (1.0 - clamped))

    prior_logit = _logit(agent_rate) + _logit(fam_rate) - _logit(org_rate)
    prior_mean = min(0.99, max(0.01, 1.0 / (1.0 + math.exp(-prior_logit))))
    alpha = accepted + k * prior_mean
    beta = (attempts - accepted) + k * (1.0 - prior_mean)
    return {
        "alpha": alpha, "beta": beta, "mean": alpha / (alpha + beta),
        "p_low": _learning.p_low_from_counts(accepted=accepted, attempts=attempts, family_baseline=prior_mean),
        "attempts": attempts, "accepted": accepted, "prior_mean": prior_mean, "baseline": fam_rate,
    }


def p_low(view: Mapping[str, Any], *, agent_id: str, family: str) -> dict[str, Any]:
    """Conservative acceptance lower bound (for go/no-go and utility); see ``competence``."""
    return competence(view, agent_id=agent_id, family=family)


def thompson(view: Mapping[str, Any], *, agent_id: str, family: str, seed_key: str,
             posterior: Mapping[str, Any] | None = None) -> float:
    """Deterministic posterior sample: explores in proportion to the chance of being best."""
    c = posterior if posterior is not None else competence(view, agent_id=agent_id, family=family)
    digest = hashlib.sha256(f"{seed_key}|{agent_id}|{family}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return rng.betavariate(max(1e-3, c["alpha"]), max(1e-3, c["beta"]))


# --------------------------------------------------------------------------- value & teams

def _declared_checks(view: Mapping[str, Any]) -> dict[str, str]:
    """task_id -> acceptance check the active strategy's branch declared for it."""
    research = view.get("research") if isinstance(view, Mapping) else {}
    research = research if isinstance(research, Mapping) else {}
    strat = (research.get("strategies") or {}).get(research.get("active_strategy_id") or "") or {}
    out: dict[str, str] = {}
    for br in strat.get("branches") or []:
        if isinstance(br, Mapping) and br.get("task_id") and br.get("check_id"):
            out[str(br["task_id"])] = str(br["check_id"])
    for tid, task in (research.get("tasks") or {}).items():
        if isinstance(task, Mapping) and task.get("check_id"):
            out.setdefault(str(tid), str(task["check_id"]))
    return out


def task_values(view: Mapping[str, Any], task_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Relative scientific value of open tasks, from what the organization is trying to prove.

    An owner-set ``value`` is a constraint and wins. Otherwise a task serving an unmet
    acceptance check carries that check's weight, shared among the open tasks serving it; a
    task serving no unmet check (follow-ups, tests of syntheses, exploratory work) carries the
    mean of the others (or an equal share when there is no strategy). Values are relative:
    they rank tasks against each other and against the cost of the agents they would occupy.
    """
    research = view.get("research") if isinstance(view, Mapping) else {}
    research = research if isinstance(research, Mapping) else {}
    tasks = research.get("tasks") or {}
    checks = research.get("progress_checks") or {}
    declared = _declared_checks(view)
    open_ids = [tid for tid, t in tasks.items() if isinstance(t, Mapping) and t.get("status") in {"open", "active", "awaiting_review"}]
    serving: dict[str, list[str]] = {}
    for tid in open_ids:
        cid = declared.get(str(tid))
        if cid and isinstance(checks.get(cid), Mapping) and not checks[cid].get("verified") and not checks[cid].get("is_final_review"):
            serving.setdefault(cid, []).append(str(tid))
    linked = {tid: (float(checks[cid].get("weight", 0)) / len(tids), cid) for cid, tids in serving.items() for tid in tids}
    default = (sum(v for v, _ in linked.values()) / len(linked)) if linked else 100.0 / max(1, len(open_ids))
    out: dict[str, dict[str, Any]] = {}
    for tid in task_ids:
        task = tasks.get(tid) if isinstance(tasks.get(tid), Mapping) else {}
        explicit = task.get("value")
        if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit >= 0:
            out[tid] = {"value": float(explicit), "basis": "owner-set value"}
        elif tid in linked:
            v, cid = linked[tid]
            out[tid] = {"value": round(v, 6), "basis": f"unmet check {cid} weight shared by {len(serving[cid])} open task(s)"}
        else:
            out[tid] = {"value": round(default, 6), "basis": "mean value of check-serving tasks" if linked else "equal share of open work"}
    return out


def team_complementarity(view: Mapping[str, Any]) -> dict[str, Any]:
    """How often a second team member adds independently accepted work (Beta(1,1) posterior).

    Measured on finished multi-member team tasks: a hit when two or more members authored
    work an independent review accepted, a miss when only one did. It discounts each extra
    member's chance of success in the team model (1 = fully independent contribution,
    0 = pure redundancy), so team size follows what teams have actually added.
    """
    research = view.get("research") if isinstance(view, Mapping) else {}
    research = research if isinstance(research, Mapping) else {}
    accepted_by_task: dict[str, set[str]] = {}
    for rv in (research.get("reviews") or {}).values():
        if isinstance(rv, Mapping) and rv.get("decision") == "accept" and rv.get("task_id") and rv.get("author_id"):
            accepted_by_task.setdefault(str(rv["task_id"]), set()).add(str(rv["author_id"]))
    hits = n = 0
    pairs: dict[str, list[int]] = {}
    for team in (research.get("teams") or {}).values():
        if not isinstance(team, Mapping) or len(team.get("members") or []) < 2 or team.get("status") != "completed":
            continue
        members = [m for m in team.get("members") or [] if isinstance(m, Mapping)]
        contributed = accepted_by_task.get(str(team.get("task_id")), set()) & {str(m.get("agent_id")) for m in members}
        if not contributed:
            continue
        n += 1
        hits += len(contributed) >= 2
        # Per pair of expertise profiles: did both members of the pair contribute accepted work?
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                key = expertise_pair(a.get("capabilities") or [], b.get("capabilities") or [])
                row = pairs.setdefault(key, [0, 0])
                row[0] += int(str(a.get("agent_id")) in contributed and str(b.get("agent_id")) in contributed)
                row[1] += 1
    return {"value": (hits + 1) / (n + 2), "n": n, "pairs": pairs,
            "basis": f"{hits}/{n} finished teams had 2+ independently accepted contributors"}


def expertise_pair(caps_a: Iterable[str], caps_b: Iterable[str]) -> str:
    sig = sorted(["+".join(sorted({str(c) for c in caps_a})), "+".join(sorted({str(c) for c in caps_b}))])
    return " | ".join(sig)


def pair_complementarity(comp: Mapping[str, Any], caps_a: Iterable[str], caps_b: Iterable[str]) -> float:
    """Complementarity of two expertise profiles, shrunk toward the organization-wide value.

    Two mathematicians and a mathematician with a compiler specialist are different pairs:
    each pair of capability profiles accumulates its own evidence; with little evidence the
    organization-wide rate stands in (prior weight 2)."""
    hits, n = (comp.get("pairs") or {}).get(expertise_pair(caps_a, caps_b), [0, 0])
    return (hits + 2.0 * float(comp["value"])) / (n + 2.0)


def team_success(probabilities: list[float], complementarity: float | list[float]) -> float:
    """P(team succeeds): the best member, plus each other member's discounted independent chance.

    ``complementarity`` is one value, or one per member (that member's complementarity with
    the team's best member; the best member's own entry is unused)."""
    if not probabilities:
        return 0.0
    cs = list(complementarity) if isinstance(complementarity, list) else [float(complementarity)] * len(probabilities)
    ordered = sorted(((min(1.0, max(0.0, p)), c) for p, c in zip(probabilities, cs)), key=lambda x: -x[0])
    fail = 1.0 - ordered[0][0]
    for p, c in ordered[1:]:
        fail *= 1.0 - c * p
    return 1.0 - fail


def strategy_breadth(view: Mapping[str, Any], available: int) -> dict[str, Any]:
    """How many independent strategy proposals to request in one round.

    k = ceil(log(strategy_futility) / log(1 - p)) with p the measured rate at which strategy
    proposals were selected by independent review (learning family ``strategy``), bounded
    by the qualified agents available. Reliable strategists: one proposal; uncertain ones:
    several independent perspectives, compared by an independent reviewer.
    """
    p = min(0.99, max(0.01, float(family_baseline(view, "strategy")["value"])))
    futility = float(value(view, "strategy_futility"))
    k = max(1, min(max(1, available), math.ceil(math.log(futility) / math.log(1.0 - p))))
    n = family_baseline(view, "strategy")["n"]
    return {"value": k, "source": "observed" if n else "prior", "n": n,
            "basis": f"p_selected={p:.2f} ({n} strategy outcomes), strategy_futility={futility:g}, available={available}"}


def delegated_authority(view: Mapping[str, Any], agent_id: str) -> dict[str, Any]:
    """Whether an agent's own initiatives (new tasks) start without waiting for a strategy decision.

    Authority follows the independently verified record, not the model family or role: the
    agent qualifies once it has accepted work and its posterior acceptance rate is at least
    the organization's. Everything it produces is still independently reviewed.
    """
    state = _learning_state(view)
    k = _learning.DEFAULT_PRIOR_WEIGHT
    base = family_baseline(view, "general")
    n, acc = _bucket_counts(state, agent_id=agent_id, family=None)
    rate = (acc + k * base["org_rate"]) / (n + k)
    granted = acc >= 1 and rate >= base["org_rate"]
    return {"value": granted, "n": n,
            "basis": f"{acc}/{n} accepted; posterior {rate:.2f} vs organization {base['org_rate']:.2f}"}


# --------------------------------------------------------------------------- load & selection

def agent_load(view: Mapping[str, Any], agent_id: str, now: datetime, *, include_dispatches: bool = True) -> int:
    """Outstanding work occupying the agent, with inactive blocked turns released."""
    research = view.get("research") if isinstance(view, Mapping) else {}
    research = research if isinstance(research, Mapping) else {}
    open_dispatches = _dispatch.open_dispatches(view)
    in_flight = {(record.get("context") or {}).get("assignment_id")
                 for record in open_dispatches.values() if record.get("dispatch_kind") == "task"}
    in_flight.update((stage.get("context") or {}).get("assignment_id")
                     for stage in _dispatch.open_stages(view).values() if stage.get("kind") == "task")
    results = research.get("results") or {}
    load = 0
    for asgn in (research.get("assignments") or {}).values():
        if not isinstance(asgn, Mapping) or asgn.get("agent_id") != agent_id or asgn.get("status") != "active":
            continue
        last = results.get(asgn.get("last_result_id")) or {}
        if last.get("status") == "blocked" and asgn.get("assignment_id") not in in_flight:
            continue
        until = _utc(asgn.get("lease_until")) if asgn.get("lease_until") else None
        if until is None or until > now:
            load += 1
    for req in (research.get("help_requests") or {}).values():
        if isinstance(req, Mapping) and req.get("claimant_id") == agent_id and req.get("status") == "claimed":
            until = _utc(req.get("expires_at"))
            if until is None or until > now:
                load += 1
    if include_dispatches:
        for record in open_dispatches.values():
            kind = record.get("dispatch_kind")
            staged_task = kind == "context" and (record.get("context") or {}).get("stage_kind") == "task"
            if record.get("agent_id") == agent_id and kind not in {"task", "help"} and not staged_task:
                load += 1
    return load


def capacity(agent: Mapping[str, Any]) -> int:
    cap = agent.get("capacity", agent.get("max_concurrent", 1))
    return cap if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1 else 1


def last_dispatch_at(view: Mapping[str, Any], agent_id: str) -> str:
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    return str(((state or {}).get("last_sent") or {}).get(agent_id, ""))


def _reviews_of_author(view: Mapping[str, Any], reviewer: str, author: str) -> int:
    research = view.get("research") if isinstance(view, Mapping) else {}
    return sum(
        1 for rv in ((research or {}).get("reviews") or {}).values()
        if isinstance(rv, Mapping) and rv.get("reviewer_id") == reviewer and rv.get("author_id") == author
    )


def task_team(view: Mapping[str, Any], task_id: str | None) -> set[str]:
    """Agents who worked on a task (assignment holders): not independent reviewers of it."""
    if not task_id:
        return set()
    research = view.get("research") if isinstance(view, Mapping) else {}
    team = {
        str(a.get("agent_id")) for a in ((research or {}).get("assignments") or {}).values()
        if isinstance(a, Mapping) and a.get("task_id") == task_id and a.get("agent_id")
    }
    # Helpers shaped the work too.
    for req in ((research or {}).get("help_requests") or {}).values():
        if isinstance(req, Mapping) and req.get("task_id") == task_id:
            team |= {str(r.get("agent_id")) for r in (req.get("replies") or []) if isinstance(r, Mapping) and r.get("agent_id")}
    return team


# Capabilities that qualify an agent for each organizational purpose (any one suffices).
PURPOSE_CAPABILITIES: dict[str, frozenset[str]] = {
    "strategy": frozenset({"research", "strategy", "lead"}),
    "review": frozenset({"review"}),
    "synthesis": frozenset({"research", "synthesis", "strategy", "lead"}),
    "executor": frozenset({"workspace", "local_exec"}),
    "supervision": frozenset({"supervision"}),
}


def rank_agents(
    view: Mapping[str, Any],
    purpose: str,
    *,
    now: datetime,
    family: str = "general",
    required_capabilities: Iterable[str] = (),
    exclude: Iterable[str] = (),
    author_id: str | None = None,
    task_id: str | None = None,
    seed_key: str = "",
) -> list[dict[str, Any]]:
    """Rank eligible agents for a purpose.

    Hard constraints: verified eligibility, free capacity, required capabilities, purpose
    qualification, and for reviews independence from the author and the whole task team.
    Order: responsive agents before agents that stopped answering; for reviews, perspective
    diversity (fewest prior reviews of this author); then a posterior sample of competence
    divided by queueing (sample / (1 + load)); then least recently dispatched.
    """
    from . import agents as _agents
    from . import scheduling as _scheduling

    sessions_state = view.get("sessions") if isinstance(view, Mapping) else {}
    agents = (sessions_state or {}).get("agents") or {}
    excluded = set(exclude)
    if purpose == "review":
        excluded |= {a for a in [author_id] if a} | task_team(view, task_id)
    required = set(required_capabilities)
    qualifying = PURPOSE_CAPABILITIES.get(purpose)
    dead = unresponsive_agents(view)
    penalty_param = float(value(view, "expensive_model_penalty"))
    exempt_purpose = purpose in {"strategy", "implementation", "diagnosis", "supervision"} or family == "strategy_review"

    candidates: list[tuple[str, Mapping[str, Any], int]] = []
    for aid in agents:
        agent = agents[aid]
        if aid in excluded or not isinstance(agent, Mapping):
            continue
        ok, _reason = _sessions.is_eligible(dict(agent), now=now, require_endpoint=False, allow_listening=True)
        if not ok:
            continue
        caps = set(agent.get("capabilities") or [])
        if not required.issubset(caps):
            continue
        if qualifying is not None and not (caps & qualifying):
            continue
        load = agent_load(view, aid, now)
        if load >= capacity(agent):
            continue
        candidates.append((aid, agent, load))

    only_candidate = (len(candidates) == 1)
    ranked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for aid, agent, load in candidates:
        comp = competence(view, agent_id=aid, family=family)
        sample = thompson(view, agent_id=aid, family=family, seed_key=f"{purpose}|{seed_key}")
        ag_tier = _agents.tier(agent)
        pool = str(agent.get("pool") or agent.get("provider_pool") or _agents.pool_of(agent))
        room = _scheduling.pool_headroom(dict(view), pool, now)
        q_pressure = 0.0
        if room is not None:
            if room < 10:
                q_pressure = 2.0
            elif room < 25:
                q_pressure = 0.5
        applied_penalty = 0.0 if (exempt_purpose or only_candidate or ag_tier < 3) else penalty_param
        cost_divisor = 1.0 + applied_penalty + q_pressure
        score = (sample / (1.0 + load)) / cost_divisor
        diversity = _reviews_of_author(view, aid, author_id) if (purpose == "review" and author_id) else 0
        key = (aid in dead, diversity, -round(score, 9), last_dispatch_at(view, aid), aid)
        ranked.append((key, {
            **dict(agent), "id": aid, "load": load,
            "selection": {"purpose": purpose, "family": family, "posterior_mean": round(comp["mean"], 4),
                          "sample": round(sample, 4), "attempts": comp["attempts"], "load": load,
                          "tier": ag_tier, "cost_penalty": round(applied_penalty, 3),
                          "quota_pressure": q_pressure, "score": round(score, 4),
                          "unresponsive": aid in dead, "prior_reviews_of_author": diversity},
        }))
    ranked.sort(key=lambda item: item[0])
    return [agent for _, agent in ranked]


# --------------------------------------------------------------------------- attempts

def transport_failure(record: Mapping[str, Any]) -> bool:
    """Availability evidence, excluding intentional withdrawals and stale sends."""
    status = record.get("status")
    if status in {"timed_out", "uncertain"}:
        return True
    return status == "not_handed_off" and not str(record.get("error") or "").startswith(
        ("withdrawn:", "stale_context_before_effect"))


def dispatch_success_rate(view: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """Share of received replies that could be applied (Laplace prior)."""
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    ok = bad = 0
    for rec in ((state or {}).get("dispatches") or {}).values():
        if not isinstance(rec, Mapping) or rec.get("dispatch_kind") != kind:
            continue
        if rec.get("status") in {"replied", "late"}:
            ok += 1
        elif rec.get("status") == "rejected":
            bad += 1
    return {"value": (ok + 1) / (ok + bad + 2), "n": ok + bad}


def attempt_cap(view: Mapping[str, Any], kind: str, *, success_rate: float | None = None) -> dict[str, Any]:
    """How many failures in one context before further attempts are not worth their cost.

    k = ceil(log(futility) / log(1 - p)): after k consecutive failures, a context that
    succeeds with the observed probability p would have produced them with probability
    below ``attempt_futility``. Reliable kinds stop early; noisy kinds get more tries.
    """
    futility = float(value(view, "attempt_futility"))
    rate = dispatch_success_rate(view, kind) if success_rate is None else {"value": success_rate, "n": None}
    p = min(0.99, max(0.01, float(rate["value"])))
    ceiling = int(value(view, "attempt_ceiling"))
    k = max(1, min(ceiling, math.ceil(math.log(futility) / math.log(1.0 - p))))
    return {"value": k, "source": "observed" if rate["n"] else "prior", "n": rate["n"],
            "basis": f"p_success={p:.2f} ({rate['n']} closed {kind} dispatches), futility={futility:g}, ceiling={ceiling}"}


def task_attempts(view: Mapping[str, Any], task_id: str, task: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Failed attempts at a task (timeouts, broken contracts, non-accepting reviews) against its cap."""
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    # Failures: no answer or a broken contract, a result the agent itself reports as failed,
    # and work an independent review did not accept.
    task_dispatches = [r for r in ((state or {}).get("dispatches") or {}).values() if isinstance(r, Mapping)
                       and (r.get("context") or {}).get("task_id") == task_id
                       and (r.get("dispatch_kind") == "task" or (r.get("dispatch_kind") == "context"
                            and (r.get("context") or {}).get("stage_kind") == "task"))]
    # A reply and its one repair turn are ONE attempt: only the chain's last reply counts.
    repaired = {str((r.get("context") or {}).get("repair_of")) for r in task_dispatches if (r.get("context") or {}).get("repair_of")}
    task_dispatches = [r for r in task_dispatches if str(r.get("dispatch_id")) not in repaired]
    timeouts = sum(1 for r in task_dispatches if r.get("status") == "timed_out")
    transport_failures = sum(1 for r in task_dispatches if transport_failure(r))
    failures = sum(1 for r in task_dispatches if r.get("status") == "rejected")
    research = view.get("research") if isinstance(view, Mapping) else {}
    failed_dispatches = {(r.get("context") or {}).get("assignment_id") for r in task_dispatches
                         if r.get("status") == "rejected" or transport_failure(r)}
    transport_failures += sum(a.get("task_id") == task_id and a.get("cancelled_reason") == "staged_task_dispatch_failed"
                              and a.get("assignment_id") not in failed_dispatches
                              for a in ((research or {}).get("assignments") or {}).values() if isinstance(a, Mapping))
    results = [r for r in ((research or {}).get("results") or {}).values() if isinstance(r, Mapping) and r.get("task_id") == task_id]
    failures += sum(1 for r in results if r.get("status") == "failed")
    failures += sum(1 for rv in ((research or {}).get("reviews") or {}).values()
                    if isinstance(rv, Mapping) and rv.get("task_id") == task_id and rv.get("decision") != "accept")
    # Rounds without a final answer: partial/blocked reports. Not failures, but each is a paid turn.
    rounds = sum(1 for r in results if r.get("status") in {"partial", "blocked"})
    base = family_baseline(view, task_family(task))["value"]
    cap = attempt_cap(view, "task", success_rate=base)
    ceiling_p = continuation_ceiling(view, task_family(task))
    ceiling = int(ceiling_p["value"])
    spend_ceiling = int(value(view, "attempt_ceiling"))
    # Quality failures spend the task's budget (floor 2, so one bad turn is not a verdict);
    # timeouts are liveness (the Scheduler routes around those agents) and count only toward
    # the total-spend ceiling, as do partial/blocked rounds toward theirs.
    exhausted = (failures >= max(2, int(cap["value"])) or failures + transport_failures >= spend_ceiling or rounds >= ceiling)
    return {"failures": failures, "timeouts": timeouts, "transport_failures": transport_failures, "rounds": rounds, "cap": cap,
            "continuation_ceiling": ceiling_p, "exhausted": exhausted}


# --------------------------------------------------------------------------- progress watchdog

def progress_events(view: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Verified progress, oldest first: (time, what). Only independent verification counts:
    the first approved strategy per objective revision (repeated strategy churn does not reset
    the clock), a verified acceptance check, an accepted independent review of a distinct result,
    or a new owner objective (which restarts the clock)."""
    research = (view.get("research") if isinstance(view, Mapping) else None) or {}
    control = (view.get("control") if isinstance(view, Mapping) else None) or {}
    strategies = research.get("strategies") or {}
    events: list[tuple[str, str]] = []
    seen_strat_obj_rev: set[int] = set()
    for item in research.get("progress_history") or []:
        if not isinstance(item, Mapping) or not item.get("at"):
            continue
        kind = item.get("kind")
        if kind == "strategy_approved":
            sid = str(item.get("strategy_id") or "")
            strat = strategies.get(sid) if isinstance(strategies, Mapping) else None
            obj_rev = int((strat or {}).get("objective_revision") or control.get("objective_revision") or 0) if isinstance(strat, Mapping) else 0
            if obj_rev in seen_strat_obj_rev:
                continue  # repeated strategy churn under the same objective does not mask stagnation
            seen_strat_obj_rev.add(obj_rev)
            events.append((str(item["at"]), f"strategy_approved:{sid}"))
        elif kind == "check_verified":
            events.append((str(item["at"]), f"check_verified:{item.get('check_id') or ''}"))
    seen_results: set[str] = set()
    accepted_reviews = sorted(
        (rv for rv in (research.get("reviews") or {}).values()
         if isinstance(rv, Mapping) and rv.get("decision") == "accept" and rv.get("recorded_at")),
        key=lambda rv: (_utc(rv.get("recorded_at")) or datetime.min.replace(tzinfo=timezone.utc), str(rv.get("review_id") or "")),
    )
    for review in accepted_reviews:
        rid = str(review.get("result_id") or "")
        if rid and rid in seen_results:
            continue
        if rid:
            seen_results.add(rid)
        events.append((str(review["recorded_at"]), f"review_accepted:{rid}"))
    if control.get("objective_set_at"):
        events.append((str(control["objective_set_at"]), f"objective_set:rev{control.get('objective_revision')}"))
    events.sort(key=lambda e: (_utc(e[0]) or datetime.min.replace(tzinfo=timezone.utc)))
    return events


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def _critical_dep_depth(tasks: Mapping[str, Any], target_ids: Iterable[str]) -> float:
    """Longest incomplete dependency chain among ``target_ids`` (0 when no incomplete deps)."""
    memo: dict[str, int] = {}

    def depth_of(tid: str, stack: set[str]) -> int:
        if tid in memo:
            return memo[tid]
        if tid in stack:
            return 0
        task = tasks.get(tid)
        if not isinstance(task, Mapping):
            return 0
        stack.add(tid)
        best = 0
        for dep_id in task.get("dependencies") or []:
            dep = tasks.get(str(dep_id))
            if isinstance(dep, Mapping) and dep.get("status") not in {"completed", "retired"}:
                best = max(best, 1 + depth_of(str(dep_id), stack))
        stack.discard(tid)
        memo[tid] = best
        return best

    depths = [depth_of(str(tid), set()) for tid in target_ids]
    return float(max(depths, default=0))


def progress_window(view: Mapping[str, Any], *, family: str | None = None) -> dict[str, Any]:
    """How long the organization (or one task family/branch) may go without verified progress
    before it is a stall.

    expected gap = (median task reply + median review reply) x critical-path depth x uncertainty,
    at least the 75th percentile of the organization's own recent RUNNING-TIME gaps between
    progress events; window = 3 x expected gap. When ``family`` has >=3 observed replies, its
    family-specific median is used instead of the global median. Without enough measurements
    the conservative prior applies; the parameter's upper bound is a hard maximum.
    """
    dstate = (view.get("dispatch") if isinstance(view, Mapping) else None) or {}
    replied = [r for r in (dstate.get("dispatches") or {}).values()
               if isinstance(r, Mapping) and r.get("status") == "replied" and float(r.get("duration_s") or 0) > 0]
    all_task_s = [float(r["duration_s"]) for r in replied if r.get("dispatch_kind") == "task"]
    all_review_s = [float(r["duration_s"]) for r in replied if r.get("dispatch_kind") == "review"]
    fam_task_s = [float(r["duration_s"]) for r in replied if r.get("dispatch_kind") == "task"
                  and family and r.get("family") == family]
    fam_review_s = [float(r["duration_s"]) for r in replied if r.get("dispatch_kind") == "review"
                    and family and (r.get("context") or {}).get("task_family") == family]
    if len(fam_task_s) >= 3:
        task_s, scope = fam_task_s, f"family={family}"
    elif len(all_task_s) >= 3:
        task_s, scope = all_task_s, "all"
    else:
        return resolve(view, "progress_window_s")
    task_l = _median(task_s)
    if len(fam_review_s) >= 3:
        review_l = _median(fam_review_s)
    elif len(all_review_s) >= 3:
        review_l = _median(all_review_s)
    else:
        review_l = task_l
    research = (view.get("research") if isinstance(view, Mapping) else None) or {}
    tasks = research.get("tasks") or {}
    open_tasks = [t for t in tasks.values() if isinstance(t, Mapping) and t.get("status") in {"open", "active"}
                  and (not family or task_family(t) == family)]
    open_ids = [str(t.get("id") or t.get("task_id")) for t in open_tasks if t.get("id") or t.get("task_id")]
    depth = 1.0 + min(2.0, _critical_dep_depth(tasks, open_ids))
    open_help = sum(1 for h in (research.get("help_requests") or {}).values()
                    if isinstance(h, Mapping) and h.get("status") in {"open", "claimed"})
    failures = sum(task_attempts(view, str(t.get("id") or t.get("task_id")), t)["failures"]
                   for t in open_tasks if t.get("id") or t.get("task_id"))
    uncertainty = 1.0 + min(1.5, 0.25 * (open_help + failures))
    expected = (task_l + review_l) * depth * uncertainty
    # Running-time gaps only: pauses between progress events must never inflate the window.
    ev = progress_events(view)
    gaps: list[float] = []
    for (at_a, _), (at_b, _) in zip(ev, ev[1:]):
        dt_b = _utc(at_b)
        if dt_b is None:
            continue
        gap = running_elapsed(view, at_a, dt_b)
        if gap > 0:
            gaps.append(gap)
    gaps.sort()
    basis = (f"3 x expected gap {expected:.0f}s = (task {task_l:.0f}s + review {review_l:.0f}s medians, {scope}) "
             f"x depth {depth:.2f} x uncertainty {uncertainty:.2f}")
    if len(gaps) >= 3:
        p75 = gaps[min(len(gaps) - 1, int(0.75 * len(gaps)))]
        if p75 > expected:
            expected = p75
            basis = f"3 x own p75 running-time gap between progress events {p75:.0f}s (n={len(gaps)})"
    return resolve(view, "progress_window_s", (3.0 * expected, len(task_s), basis))


def incident_deadline(view: Mapping[str, Any]) -> dict[str, Any]:
    """Hard running-time deadline for unresolved incidents (adaptive within bounds, hard cap 24h)."""
    incidents = ((view.get("control") or {}).get("incidents") or {}) if isinstance(view, Mapping) else {}
    durations: list[float] = []
    for inc in incidents.values():
        if not isinstance(inc, Mapping) or inc.get("status") != "resolved" or not inc.get("created_at"):
            continue
        resolved_at = next((h.get("at") for h in reversed(inc.get("history") or [])
                            if isinstance(h, Mapping) and h.get("status") == "resolved" and h.get("at")), None)
        dt_end = _utc(resolved_at)
        if dt_end is None:
            continue
        elapsed = running_elapsed(view, str(inc["created_at"]), dt_end)
        if elapsed > 0:
            durations.append(elapsed)
    if len(durations) < 3:
        return resolve(view, "incident_deadline_s")
    med = _median(durations)
    return resolve(view, "incident_deadline_s", (
        3.0 * med, len(durations),
        f"3 x median incident recovery running time {med:.0f}s (n={len(durations)})",
    ))


def continuation_ceiling(view: Mapping[str, Any], family: str) -> dict[str, Any]:
    """Partial/blocked rounds after which a task goes to strategy reassessment.

    Estimated like a deadline: the Kaplan-Meier ``latency_quantile`` of rounds-to-completion
    over finished tasks (tasks still running are right-censored at their rounds so far),
    times ``latency_margin``, per task family when it has enough data. A task that needs
    far more rounds than comparable work did is not stopped: it is reconsidered (continue,
    reformulate, reassign or retire) by the strategy mechanism with its evidence in view.
    """
    research = view.get("research") if isinstance(view, Mapping) else {}
    research = research if isinstance(research, Mapping) else {}
    rounds_by_task: dict[str, int] = {}
    for r in (research.get("results") or {}).values():
        if isinstance(r, Mapping) and r.get("status") in {"partial", "blocked"}:
            rounds_by_task[str(r.get("task_id"))] = rounds_by_task.get(str(r.get("task_id")), 0) + 1
    q = float(value(view, "latency_quantile"))
    margin = float(value(view, "latency_margin"))
    min_n = math.ceil(1.0 / max(1e-6, 1.0 - q) - 1e-9)
    for scope in (family, None):
        obs: list[tuple[float, bool]] = []
        for tid, task in (research.get("tasks") or {}).items():
            if not isinstance(task, Mapping) or (scope is not None and task_family(task) != scope):
                continue
            n = rounds_by_task.get(str(tid), 0)
            if task.get("status") == "completed":
                obs.append((float(n + 1), False))
            elif task.get("status") in {"open", "active", "awaiting_review"} and n:
                obs.append((float(n + 1), True))
        if len(obs) < min_n or not any(not c for _, c in obs):
            continue
        est = km_quantile(obs, q)
        label = f"family={scope}" if scope else "all families"
        if est is None:
            longest = max(d for d, _ in obs)
            return resolve(view, "continuation_ceiling", (longest * margin, len(obs), f"KM q{q:.2f} unidentified ({label}); longest {longest:.0f} rounds x{margin:g}"))
        return resolve(view, "continuation_ceiling", (est * margin, len(obs), f"KM q{q:.2f}={est:.0f} rounds x{margin:g} over {len(obs)} tasks ({label})"))
    return resolve(view, "continuation_ceiling")


def context_attempts(view: Mapping[str, Any], *, kind: str, key: str, value_: Any) -> dict[str, Any]:
    """Failed attempts and failing agents for one dispatch context (e.g. review of a result)."""
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    quality = transport = 0
    quality_agents: set[str] = set()
    transport_agents: dict[str, str] = {}
    records = [r for r in ((state or {}).get("dispatches") or {}).values() if isinstance(r, Mapping)]
    # A reply and its one repair turn are ONE attempt: only the chain's last reply counts.
    repaired = {str((r.get("context") or {}).get("repair_of")) for r in records if (r.get("context") or {}).get("repair_of")}
    for rec in records:
        if str(rec.get("dispatch_id")) in repaired:
            continue
        ctx = rec.get("context") or {}
        # A failed part of staged material for this context is a failed attempt at it too.
        same_kind = rec.get("dispatch_kind") == kind or (rec.get("dispatch_kind") == "context" and ctx.get("stage_kind") == kind)
        if not same_kind or ctx.get(key) != value_:
            continue
        if rec.get("status") == "rejected":
            quality += 1
            quality_agents.add(str(rec.get("agent_id")))
        elif transport_failure(rec):
            transport += 1
            aid = str(rec.get("agent_id"))
            transport_agents[aid] = max(transport_agents.get(aid, ""), str(rec.get("closed_at") or ""))
    return {"failures": quality + transport, "quality_failures": quality, "transport_failures": transport,
            "agents": quality_agents | set(transport_agents), "quality_agents": quality_agents,
            "transport_agents": transport_agents}


def route_message_limit(route: str) -> int | None:
    return ROUTE_MESSAGE_LIMIT.get(route)


def context_budget(view: Mapping[str, Any], route: str) -> dict[str, Any]:
    """Characters available for a whole dispatch on a route.

    Provider-limited routes use the provider limit (hard fact). Other routes use the
    canary-tunable local budget; changing it requires evidence via a canary, not a guess.
    """
    limit = route_message_limit(route)
    if limit is not None:
        return {"value": limit, "source": "provider_limit", "basis": f"{route} message limit"}
    return resolve(view, "local_briefing_chars")


def _audit_found_issue(audit: Mapping[str, Any]) -> bool | None:
    """Outcome of a settled audit: True if it led to an upheld intervention, False if it settled
    without one, None while it is still open (no evidence yet)."""
    if audit.get("interventions") and not audit.get("intervention_reversed"):
        return True
    if audit.get("status") in {"open", "responded", "intervened", "disputed"}:
        return None
    return False


def soft_audit_decision(view: Mapping[str, Any], *, issue_kind: str, agent_id: str, subject_key: str) -> dict[str, Any]:
    """Whether to audit one soft signal, from current risk evidence; never permanently off.

    The probability is a posterior sample of the rate at which recent soft audits found
    issues, estimated hierarchically: organization -> this issue kind -> this agent (an agent
    whose audits found problems is audited more, one with a clean record less). Only the most
    recent ``observation_window`` settled audits count, so the rate follows change and a
    long clean history cannot switch detection off: the sample is always above zero and
    rises as soon as audits find something again. The draw is seeded by the signal, so the
    decision is deterministic and replayable. A ``soft_audit_rate`` canary overrides it.
    """
    canary = resolve(view, "soft_audit_rate")
    seed = hashlib.sha256(f"soft-audit|{subject_key}|{issue_kind}".encode("utf-8")).digest()
    u = int.from_bytes(seed[8:16], "big") / float(1 << 64)
    if canary["source"] == "canary":
        p = float(canary["value"])
        return {"audit": u < p, "value": p, "source": "canary", "n": None, "basis": canary["basis"]}
    supervision = view.get("supervision") if isinstance(view, Mapping) else {}
    settled: list[tuple[str, Mapping[str, Any], bool]] = []
    for audit in ((supervision or {}).get("audits") or {}).values():
        if not isinstance(audit, Mapping) or audit.get("issue_kind") == "unsupported_completion":
            continue
        found = _audit_found_issue(audit)
        if found is not None:
            settled.append((str(audit.get("opened_at") or audit.get("created_at") or ""), audit, found))
    settled.sort(key=lambda item: item[0])
    settled = settled[-int(value(view, "observation_window")):]
    k = 2.0  # prior weight in pseudo-observations at each level

    def _rate(rows: list[tuple[str, Mapping[str, Any], bool]], prior: float) -> tuple[float, float, int]:
        hits = sum(1 for _, _, f in rows if f)
        return hits + k * prior, (len(rows) - hits) + k * (1.0 - prior), len(rows)

    # Each level's prior comes from the data outside it, so no observation is counted twice.
    kind_rows = [r for r in settled if r[1].get("issue_kind") == issue_kind]
    agent_rows = [r for r in kind_rows if str(r[1].get("agent_id")) == agent_id]
    other_kinds = [r for r in settled if r[1].get("issue_kind") != issue_kind]
    other_agents = [r for r in kind_rows if str(r[1].get("agent_id")) != agent_id]
    a, b, _ = _rate(other_kinds, 0.5)
    a, b, _ = _rate(other_agents, a / (a + b))
    a, b, _ = _rate(agent_rows, a / (a + b))
    n_org, n_kind, n_agent = len(settled), len(kind_rows), len(agent_rows)
    rng = random.Random(int.from_bytes(seed[:8], "big"))
    p = rng.betavariate(max(1e-3, a), max(1e-3, b))
    return {"audit": u < p, "value": round(p, 4), "source": "observed" if settled else "prior", "n": n_org,
            "basis": (f"posterior sample {p:.3f} of issue rate (org {n_org}, {issue_kind} {n_kind}, agent {n_agent} "
                      f"settled audits; mean {a / (a + b):.3f})")}


# --------------------------------------------------------------------------- time and coordination

def pool_latency(view: Mapping[str, Any]) -> dict[str, Any]:
    """Median task reply time per provider pool (Kaplan-Meier, timeouts right-censored).

    Running time only (owner pauses excluded by the ledger). A pool without an identifiable
    median has no entry; ``overall`` pools every observation."""
    agents = ((view.get("sessions") or {}).get("agents") or {}) if isinstance(view, Mapping) else {}
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    window = int(value(view, "observation_window"))
    rows: dict[str, list[tuple[str, float, bool]]] = {}
    for rec in ((state or {}).get("dispatches") or {}).values():
        if not isinstance(rec, Mapping) or rec.get("dispatch_kind") != "task":
            continue
        outcome = rec.get("status")
        if outcome not in {"replied", "late", "rejected", "timed_out"}:
            continue
        agent = agents.get(str(rec.get("agent_id"))) or {}
        pool = str(agent.get("pool") or agent.get("provider_pool") or "default")
        rows.setdefault(pool, []).append((str(rec.get("closed_at", "")), float(rec.get("duration_s", 0.0)), outcome == "timed_out"))
    pools: dict[str, float] = {}
    n: dict[str, int] = {}
    everything: list[tuple[str, float, bool]] = []
    for pool, items in rows.items():
        items = sorted(items)[-window:]
        everything += items
        median = km_quantile([(d, c) for _, d, c in items], 0.5)
        n[pool] = len(items)
        if median is not None:
            pools[pool] = float(median)
    overall = km_quantile([(d, c) for _, d, c in everything], 0.5) if everything else None
    return {"pools": pools, "overall": overall, "n": n,
            "basis": "KM median of task reply time per pool" if everything else "unmeasured: no task replies yet"}


def handoff_rounds(view: Mapping[str, Any]) -> dict[str, Any]:
    """Extra model turns a seat costs when it is part of a team (coordination overhead).

    Rounds per seat = task dispatches per (task, assignment). Team seats are compared with
    solo seats; the difference is shrunk toward no overhead (prior weight 2 seats), so a few
    teams cannot claim a large overhead, and an unmeasured overhead is reported as such."""
    state = view.get("dispatch") if isinstance(view, Mapping) else None
    assignments = ((view.get("research") or {}).get("assignments") or {}) if isinstance(view, Mapping) else {}
    seats: dict[tuple[str, str], int] = {}
    for rec in ((state or {}).get("dispatches") or {}).values():
        if not isinstance(rec, Mapping) or rec.get("dispatch_kind") != "task" or rec.get("status") == "open":
            continue
        ctx = rec.get("context") or {}
        if ctx.get("task_id") and ctx.get("assignment_id"):
            key = (str(ctx["task_id"]), str(ctx["assignment_id"]))
            seats[key] = seats.get(key, 0) + 1

    def _is_team_assignment(aid: str) -> bool:
        asgn = assignments.get(aid)
        if isinstance(asgn, Mapping) and "team_id" in asgn:
            return bool(asgn.get("team_id"))
        return aid.startswith("team-")

    solo = [r for (_t, a), r in seats.items() if not _is_team_assignment(a)]
    team = [r for (_t, a), r in seats.items() if _is_team_assignment(a)]
    if not solo or not team:
        return {"value": 0.0, "n_team_seats": len(team), "n_solo_seats": len(solo),
                "basis": "unmeasured: needs finished solo and team seats"}
    solo_rps = sum(solo) / len(solo)
    extra = (sum(team) - solo_rps * len(team)) / (len(team) + 2.0)
    return {"value": max(0.0, extra), "n_team_seats": len(team), "n_solo_seats": len(solo),
            "basis": f"{sum(team)}/{len(team)} rounds per team seat vs {solo_rps:.2f} solo, shrunk (prior 2 seats)"}


# --------------------------------------------------------------------------- forecasts and outcomes

TEAM_MODELS = ("pairwise", "best_only", "independent")


def proposed_formulas(view: Mapping[str, Any]) -> dict[str, Any]:
    """Team-member formulas proposed by the organization (compiled; invalid ones skipped)."""
    research = view.get("research") if isinstance(view, Mapping) else {}
    out: dict[str, Any] = {}
    for fid, rec in sorted(((research or {}).get("formulas") or {}).items()):
        if isinstance(rec, Mapping) and rec.get("status", "active") == "active":
            try:
                out[f"formula:{fid}"] = _formulas.compile_formula(str(rec.get("expression") or ""))
            except ValueError:
                continue
    return out


def formula_member_q(fn: Any, member_p: Mapping[str, float], cs: Mapping[str, float], best: str) -> dict[str, float] | None:
    """Per-member contribution chances under a proposed formula; None if undefined anywhere."""
    order = sorted(member_p, key=lambda m: (m != best, -member_p[m], m))
    out: dict[str, float] = {}
    for rank, m in enumerate(order):
        q = _formulas.evaluate_probability(fn, {"p": float(member_p[m]), "c": 1.0 if m == best else float(cs.get(m, 1.0)),
                                                "p_best": float(member_p[best]), "n": float(len(member_p)), "rank": float(rank)})
        if q is None:
            return None
        out[m] = q
    return out


def _member_q(model: str, prediction: Mapping[str, Any], formulas: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Each member's predicted chance of contributing independently accepted work.

    The team formula P(team) = 1 - (1 - p_best) * prod(1 - c_j p_j) is the probability that
    at least one member contributes, with these per-member chances: ``pairwise`` p_best for
    the best member and c_j * p_j for the others; ``best_only`` none from the others;
    ``independent`` p_j for everyone."""
    member_p = {str(k): float(v) for k, v in (prediction.get("member_p") or {}).items()}
    if not member_p:
        return {}
    best = str(prediction.get("best") or "")
    if best not in member_p:  # older forecasts: the highest member, ties by id
        best = max(member_p, key=lambda m: (member_p[m], m))
    raw_c = prediction.get("c")
    cs = {str(k): float(v) for k, v in raw_c.items()} if isinstance(raw_c, Mapping) else {}
    if model.startswith("formula:"):
        fn = (formulas or {}).get(model)
        return (formula_member_q(fn, member_p, cs, best) or {}) if fn is not None else {}
    out: dict[str, float] = {}
    for m, p in member_p.items():
        if m == best or model == "independent":
            out[m] = p
        elif model == "best_only":
            out[m] = 0.0
        else:
            out[m] = cs.get(m, 1.0) * p
    return out


def forecast_trials(view: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every recorded assignment forecast with its outcomes (1, 0, or None while pending).

    A trial is a solo assignment or a team formed with a ``prediction``. Outcomes are
    credited per member: a member contributed when an independent review accepted work it
    authored in the trial; rejected work or an explicitly failed result yields zero.
    Expired assignments and releases due to delivery failures are censored. The trial
    succeeds when at least one member contributed."""
    research = view.get("research") if isinstance(view, Mapping) else {}
    research = research if isinstance(research, Mapping) else {}
    reviews = [rv for rv in (research.get("reviews") or {}).values() if isinstance(rv, Mapping)]
    assignments = [a for a in (research.get("assignments") or {}).values() if isinstance(a, Mapping)]
    results = research.get("results") or {}
    tasks = research.get("tasks") or {}
    trials: list[dict[str, Any]] = []
    sources: list[tuple[str, str, list[str], str, Mapping[str, Any], list[Mapping[str, Any]]]] = []
    for team in (research.get("teams") or {}).values():
        if isinstance(team, Mapping) and isinstance(team.get("prediction"), Mapping):
            members = [str(m.get("agent_id")) for m in team.get("members") or [] if isinstance(m, Mapping)]
            own = [a for a in assignments if a.get("team_id") == team.get("team_id")]
            sources.append((str(team["team_id"]), str(team.get("task_id")), members, str(team.get("formed_at", "")),
                            team["prediction"], own))
    for a in assignments:
        if not a.get("team_id") and isinstance(a.get("prediction"), Mapping):
            sources.append((str(a["assignment_id"]), str(a.get("task_id")), [str(a.get("agent_id"))],
                            str(a.get("assigned_at", "")), a["prediction"], [a]))
    for key, task_id, members, start, prediction, own in sorted(sources, key=lambda s: (s[3], s[0])):
        task_status = (tasks.get(task_id) or {}).get("status") if isinstance(tasks.get(task_id), Mapping) else None
        ended = task_status in {"completed", "retired"} or (own and all(a.get("status") != "active" for a in own))
        per: dict[str, int | None] = {}
        for m in members:
            own_m = [a for a in own if str(a.get("agent_id")) == m]
            assignment_ids = {a.get("assignment_id") for a in own_m}
            mine = [rv for rv in reviews if rv.get("task_id") == task_id and str(rv.get("author_id")) == m
                    and str(rv.get("recorded_at", "")) >= start
                    and (not assignment_ids or (results.get(rv.get("result_id")) or {}).get("assignment_id") in assignment_ids)]
            if any(rv.get("decision") == "accept" for rv in mine):
                per[m] = 1
            elif mine or any(a.get("status") == "failed" or a.get("cancelled_reason") in {"no_progress", "blocked_without_help"}
                             for a in own_m) or (ended and not own_m):
                per[m] = 0
            else:
                per[m] = None
        if any(v == 1 for v in per.values()):
            outcome: int | None = 1
        elif all(v == 0 for v in per.values()):
            outcome = 0
        else:
            outcome = None  # teammates still working keep their outcome pending
        trials.append({"key": key, "task_id": task_id, "members": members, "start": start,
                       "prediction": dict(prediction), "outcome": outcome, "member_outcomes": per})
    return trials


def _loglik(pairs: list[tuple[float, int]]) -> float:
    eps = 1e-6
    return sum(math.log(min(1 - eps, max(eps, p))) if y else math.log(min(1 - eps, max(eps, 1 - p))) for p, y in pairs)


def team_model(view: Mapping[str, Any]) -> dict[str, Any]:
    """Which team formula the record supports, chosen by likelihood of per-member outcomes.

    Each formula predicts every member's chance of contributing accepted work (see
    ``_member_q``); it is scored on what each member of a resolved team actually
    contributed, so a formula that credits members who add nothing loses. The default
    (``pairwise``) is replaced only when another is at least 10x more likely (log Bayes
    factor > ln 10, Jeffreys' "strong")."""
    trials = [t for t in forecast_trials(view) if len(t["members"]) >= 2]
    formulas = proposed_formulas(view)
    models = list(TEAM_MODELS) + list(formulas)
    ll: dict[str, float] = {}
    n = 0
    for model in models:
        pairs: list[tuple[float, int]] = []
        complete = True
        for t in trials:
            resolved = {m: y for m, y in t["member_outcomes"].items() if y is not None}
            q = _member_q(model, t["prediction"], formulas)
            if resolved and not set(resolved) <= set(q):
                complete = False  # a formula undefined on some record cannot be compared
                break
            pairs += [(q[m], int(y)) for m, y in resolved.items()]
        if not complete:
            continue
        raw_ll = _loglik(pairs)
        # Apply a light BIC-style complexity penalty for custom proposed AST formulas to prevent in-sample overfitting.
        penalty = 0.5 * math.log(max(2, len(pairs))) if model.startswith("formula:") else 0.0
        ll[model] = round(raw_ll - penalty, 4)
        if model == "pairwise":
            n = len(pairs)
    best = max(ll, key=lambda m: (ll[m], m == "pairwise"))
    chosen = best if ll[best] - ll["pairwise"] > math.log(10.0) else "pairwise"
    return {"value": chosen, "loglik": ll, "n": n,
            "basis": (f"log-likelihood over {n} resolved member contributions: "
                      + ", ".join(f"{m} {ll[m]}" for m in ll))}


def calibration(view: Mapping[str, Any]) -> dict[str, Any]:
    """How well recorded forecasts match outcomes, per estimator.

    ``team_success``: the team forecast the Scheduler acted on, against whether any member
    contributed. ``member_contribution``: each team member's predicted contribution (under
    the formula in use) against its own accepted work. ``competence``: a solo agent's
    posterior mean against its outcome. For each: Brier score, mean forecast, observed rate
    (Beta(1,1) posterior) and whether the mean forecast lies outside the observed rate's 95%
    band -- evidence that the formula or its assumptions, not only its inputs, are wrong."""
    trials = forecast_trials(view)
    formulas = proposed_formulas(view)
    out: dict[str, Any] = {}
    series = {
        "team_success": [(float(t["prediction"].get("p_team", 0.0)), int(t["outcome"])) for t in trials
                         if t["outcome"] is not None and t["prediction"].get("p_team") is not None and len(t["members"]) >= 2],
        "member_contribution": [(_member_q(str(t["prediction"].get("model") or "pairwise"), t["prediction"], formulas).get(m, 0.0), int(y))
                                for t in trials if len(t["members"]) >= 2
                                for m, y in t["member_outcomes"].items() if y is not None],
        "competence": [(float(p), int(t["outcome"])) for t in trials if t["outcome"] is not None and len(t["members"]) == 1
                       for p in (t["prediction"].get("member_p") or {}).values()],
    }
    for name, pairs in series.items():
        n = len(pairs)
        if not n:
            out[name] = {"n": 0, "miscalibrated": False, "basis": "no resolved forecasts"}
            continue
        hits = sum(y for _, y in pairs)
        rate = (hits + 1.0) / (n + 2.0)
        sd = math.sqrt(rate * (1.0 - rate) / (n + 3.0))
        mean_pred = sum(p for p, _ in pairs) / n
        brier = sum((p - y) ** 2 for p, y in pairs) / n
        off = abs(mean_pred - rate) > 1.96 * sd
        out[name] = {"n": n, "mean_forecast": round(mean_pred, 4), "observed_rate": round(rate, 4),
                     "brier": round(brier, 4), "miscalibrated": off,
                     "basis": (f"{hits}/{n} succeeded; mean forecast {mean_pred:.3f} vs observed {rate:.3f} "
                               f"+/- {1.96 * sd:.3f}{' (outside the 95% band)' if off else ''}")}
    return out


__all__ = [
    "PARAMETERS", "PARAMETER_BOUNDS", "PURPOSE_CAPABILITIES", "ROUTE_MESSAGE_LIMIT", "resolve", "value",
    "assignment_lease", "dispatch_deadline", "km_quantile", "family_baseline", "competence", "p_low",
    "thompson", "unresponsive_agents", "running_elapsed", "agent_load", "capacity", "task_family",
    "last_dispatch_at", "rank_agents", "task_team", "context_budget", "route_message_limit",
    "soft_audit_decision", "attempt_cap", "task_values", "team_complementarity", "team_success", "pair_complementarity", "expertise_pair",
    "strategy_breadth", "delegated_authority", "context_attempts", "dispatch_success_rate", "task_attempts",
    "pool_latency", "handoff_rounds", "forecast_trials", "team_model", "calibration", "TEAM_MODELS",
    "proposed_formulas", "formula_member_q",
]
