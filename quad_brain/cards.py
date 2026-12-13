"""Structured scientific knowledge cards and cross-domain structural link discovery.

Stdlib-only implementation of QUAD's Knowledge Card schema, provenance-guarded
structural discovery engine, lexical baseline, and the 6-family Connection Test
Set from the QUAD Implementation Plan (K19).
"""

from __future__ import annotations

from copy import deepcopy
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Iterable

VALID_CAUSAL_ROLES = frozenset({
    "cause",
    "effect",
    "confounder",
    "control",
    "condition",
    "rate",
    "capacity",
    "parameter",
    "metric",
})

VALID_EFFECT_DIRECTIONS = frozenset({
    "positive",
    "negative",
    "mixed",
    "nonlinear",
    "neutral",
    "inverted",
})

VALID_UNCERTAINTY_LEVELS = frozenset({"unknown", "low", "moderate", "high"})

_PROVENANCE_KEYS = ("run_id", "device_id", "input_revision", "component")
_NON_TIME_CONSTANT_ROLES = frozenset({
    "reporting_delay",
    "sensor_delay",
    "telemetry_delay",
    "transport_delay",
    "clock_offset",
    "latency",
})

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "under", "was", "were", "when", "while", "with", "into", "over",
    "same", "only", "more", "less", "than", "both", "each", "should", "may",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _req_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _str_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of strings")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field} items must be non-empty strings")
        cleaned.append(item.strip())
    return cleaned


def _normalize_variable(raw: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"variables[{index}] must be an object")
    name = _req_str(raw.get("name"), f"variables[{index}].name")
    causal_role = raw.get("causal_role")
    if not isinstance(causal_role, str) or causal_role not in VALID_CAUSAL_ROLES:
        raise ValueError(
            f"variables[{index}].causal_role must be one of {sorted(VALID_CAUSAL_ROLES)}"
        )
    unit = raw.get("unit", "")
    if unit is None:
        unit = ""
    if not isinstance(unit, str):
        raise ValueError(f"variables[{index}].unit must be a string")
    value = raw.get("value")
    if value is not None and not isinstance(value, (int, float, str, bool)):
        raise ValueError(f"variables[{index}].value must be a scalar or None")
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValueError(f"variables[{index}].value must be finite")
    return {
        "name": name,
        "unit": unit.strip(),
        "causal_role": causal_role,
        "value": value,
    }


def _normalize_uncertainty(value: Any) -> dict[str, Any]:
    if isinstance(value, str) and value.strip():
        cleaned = value.strip()
        if cleaned.lower() in VALID_UNCERTAINTY_LEVELS:
            return {"level": cleaned.lower(), "basis": cleaned.lower()}
        return {"level": "moderate", "basis": cleaned}
    if isinstance(value, Mapping):
        level = value.get("level")
        if not isinstance(level, str) or level.lower() not in VALID_UNCERTAINTY_LEVELS:
            raise ValueError(
                f"uncertainty.level must be one of {sorted(VALID_UNCERTAINTY_LEVELS)}"
            )
        basis = value.get("basis", level)
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError("uncertainty.basis must be a non-empty string")
        return {"level": level.lower(), "basis": basis.strip()}
    raise ValueError("uncertainty must be a non-empty string or an object with level and basis")


def _normalize_context(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("context must be a dictionary")
    ctx = deepcopy(dict(raw))
    for key in ("run_id", "device_id", "input_revision", "component", "parameter_role"):
        if key in ctx and ctx[key] is not None:
            ctx[key] = _req_str(ctx[key], f"context.{key}")
    for key in ("weights_fixed", "independent_actor", "cache_enabled"):
        if key in ctx and ctx[key] is not None and not isinstance(ctx[key], bool):
            raise ValueError(f"context.{key} must be a boolean or None")
    if "sampling_rate" in ctx and ctx["sampling_rate"] is not None:
        sr = ctx["sampling_rate"]
        if isinstance(sr, bool) or not isinstance(sr, (int, float)) or sr <= 0:
            raise ValueError("context.sampling_rate must be a positive number")
    return ctx


def normalize_card(card: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a normalized deep copy of a scientific Knowledge Card."""
    if not isinstance(card, Mapping):
        raise ValueError("card must be a dictionary")

    required_keys = (
        "card_id",
        "project",
        "author",
        "claim",
        "mechanism",
        "variables",
        "effect_direction",
        "context",
        "conditions",
        "assumptions",
        "falsifier",
        "evidence_refs",
        "uncertainty",
    )
    missing = [key for key in required_keys if key not in card]
    if missing:
        raise ValueError(f"card is missing required fields: {', '.join(missing)}")

    card_id = _req_str(card["card_id"], "card_id")
    project = _req_str(card["project"], "project")
    author = _req_str(card["author"], "author")
    claim = _req_str(card["claim"], "claim")
    mechanism = _req_str(card["mechanism"], "mechanism")

    raw_vars = card["variables"]
    if not isinstance(raw_vars, list) or not raw_vars:
        raise ValueError("variables must be a non-empty list")
    variables = [_normalize_variable(item, idx) for idx, item in enumerate(raw_vars)]

    effect_direction = card["effect_direction"]
    if not isinstance(effect_direction, str) or effect_direction not in VALID_EFFECT_DIRECTIONS:
        raise ValueError(
            f"effect_direction must be one of {sorted(VALID_EFFECT_DIRECTIONS)}"
        )

    context = _normalize_context(card["context"])
    conditions = _str_list(card["conditions"], "conditions")
    assumptions = _str_list(card["assumptions"], "assumptions")
    falsifier = _req_str(card["falsifier"], "falsifier")

    evidence_refs = card["evidence_refs"]
    if not isinstance(evidence_refs, list):
        raise ValueError("evidence_refs must be a list")
    for idx, ref in enumerate(evidence_refs):
        if not isinstance(ref, (str, Mapping)):
            raise ValueError(f"evidence_refs[{idx}] must be a string or object")
        if isinstance(ref, str) and not ref.strip():
            raise ValueError(f"evidence_refs[{idx}] must be non-empty")

    uncertainty = _normalize_uncertainty(card["uncertainty"])

    return {
        "card_id": card_id,
        "project": project,
        "author": author,
        "claim": claim,
        "mechanism": mechanism,
        "variables": variables,
        "effect_direction": effect_direction,
        "context": context,
        "conditions": conditions,
        "assumptions": assumptions,
        "falsifier": falsifier,
        "evidence_refs": deepcopy(evidence_refs),
        "uncertainty": uncertainty,
    }


def _tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def _card_tokens(card: dict[str, Any]) -> set[str]:
    parts = [
        card["claim"],
        card["mechanism"],
        card["falsifier"],
        *card["conditions"],
        *card["assumptions"],
    ]
    for var in card["variables"]:
        parts.append(var["name"])
        if var["unit"]:
            parts.append(var["unit"])
        if isinstance(var["value"], str):
            parts.append(var["value"])
    return _tokens(" ".join(parts))


def _canonical_unit(unit: str) -> tuple[str, float]:
    """Normalize a physical unit to ``(dimension, scale_to_si_base)``."""
    u = unit.strip().lower().replace(" ", "")
    if u in {"hz", "1/s", "s^-1"}:
        return ("frequency", 1.0)
    if u == "khz":
        return ("frequency", 1000.0)
    if u == "mhz":
        return ("frequency", 1e6)
    if u in {"s", "sec", "second", "seconds"}:
        return ("time", 1.0)
    if u in {"ms", "msec", "millisecond", "milliseconds"}:
        return ("time", 1e-3)
    if u in {"min", "minute", "minutes"}:
        return ("time", 60.0)
    if u in {"hr", "h", "hour", "hours"}:
        return ("time", 3600.0)
    if u.endswith("/hr") or u.endswith("/h") or u.endswith("/hour"):
        return ("throughput_rate", 1.0 / 3600.0)
    if u.endswith("/min"):
        return ("throughput_rate", 1.0 / 60.0)
    if u.endswith("/s") or u.endswith("/sec"):
        return ("throughput_rate", 1.0)
    if u in {"%", "percent", "pct"}:
        return ("ratio", 0.01)
    if u in {"", "1", "ratio", "fraction", "dimensionless", "normalized"}:
        return ("ratio", 1.0)
    return (f"unit:{u}", 1.0)


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _provenance_conflict(card_a: dict[str, Any], card_b: dict[str, Any]) -> str | None:
    """Return a conflict reason if provenance keys explicitly disagree."""
    ctx_a = card_a["context"]
    ctx_b = card_b["context"]
    for key in _PROVENANCE_KEYS:
        val_a = ctx_a.get(key)
        val_b = ctx_b.get(key)
        if val_a is not None and val_b is not None and val_a != val_b:
            return f"{key}_mismatch:{val_a}!={val_b}"
    return None


def _is_decay_card(card: dict[str, Any]) -> bool:
    text = f"{card['claim']} {card['mechanism']}".lower()
    keywords = ("decay", "relaxation", "thermal", "exponential", "first-order", "first order", "time constant", "tau")
    if any(k in text for k in keywords):
        return True
    param_role = str(card.get("context", {}).get("parameter_role") or "").lower()
    return param_role in {"time_constant", "decay_constant", "tau"}


def _is_cache_card(card: dict[str, Any]) -> bool:
    text = f"{card['claim']} {card['mechanism']} {' '.join(card['conditions'])}".lower()
    if any(k in text for k in ("cache", "memoiz", "lookup hit", "hit rate", "hit fraction")):
        return True
    return "cache_enabled" in card["context"]


def _is_queue_card(card: dict[str, Any]) -> bool:
    has_rate_or_cap = any(
        v["causal_role"] in {"rate", "capacity"} or _canonical_unit(v["unit"])[0] == "throughput_rate"
        for v in card["variables"]
    )
    return has_rate_or_cap or "independent_actor" in card["context"]


def _is_simpson_card(card: dict[str, Any]) -> bool:
    text = f"{card['claim']} {card['mechanism']} {' '.join(card['conditions'])}".lower()
    has_group_language = any(
        k in text for k in ("group", "stratum", "strata", "aggregate", "overall", "difficulty", "traffic", "composition", "weight")
    )
    return has_group_language or "weights_fixed" in card["context"]


def _hard_negative_reject(card_a: dict[str, Any], card_b: dict[str, Any]) -> str | None:
    """Apply mandatory domain-invariant provenance and hard-negative guards."""
    conflict = _provenance_conflict(card_a, card_b)
    if conflict is not None:
        return conflict

    ctx_a = card_a["context"]
    ctx_b = card_b["context"]

    # Thermal/exponential decay guard: reject reporting/telemetry delay posed as time constant.
    role_a = ctx_a.get("parameter_role")
    role_b = ctx_b.get("parameter_role")
    if (role_a in _NON_TIME_CONSTANT_ROLES or role_b in _NON_TIME_CONSTANT_ROLES) and (
        _is_decay_card(card_a) or _is_decay_card(card_b)
    ):
        return "parameter_role_not_time_constant"

    # Queue catch-up guard: co-signed / non-independent actor does not add capacity.
    if (ctx_a.get("independent_actor") is False or ctx_b.get("independent_actor") is False) and (
        _is_queue_card(card_a) or _is_queue_card(card_b)
    ):
        return "non_independent_actor_double_counting"

    # Cache speedup guard: disabled cache cannot explain reuse speedup.
    if (ctx_a.get("cache_enabled") is False or ctx_b.get("cache_enabled") is False) and (
        _is_cache_card(card_a) or _is_cache_card(card_b)
    ):
        return "cache_disabled"

    # Simpson's paradox guard: fixed weights with both groups improving cannot produce reversal.
    if _is_simpson_card(card_a) and _is_simpson_card(card_b):
        if ctx_a.get("weights_fixed") is True or ctx_b.get("weights_fixed") is True:
            dirs = {card_a["effect_direction"], card_b["effect_direction"]}
            if dirs == {"positive"} or "negative" not in dirs and "inverted" not in dirs:
                return "fixed_weights_no_reversal"

    return None


def _match_nyquist_aliasing(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Detect Nyquist folding ``f_obs == |k * f_sample - f_ref|`` across same-run Hz cards."""
    hz_a = [
        (v, _numeric(v["value"]) * _canonical_unit(v["unit"])[1])
        for v in card_a["variables"]
        if _canonical_unit(v["unit"])[0] == "frequency" and _numeric(v["value"]) is not None
    ]
    hz_b = [
        (v, _numeric(v["value"]) * _canonical_unit(v["unit"])[1])
        for v in card_b["variables"]
        if _canonical_unit(v["unit"])[0] == "frequency" and _numeric(v["value"]) is not None
    ]
    if not hz_a or not hz_b:
        return None

    sampling_rate = card_a["context"].get("sampling_rate") or card_b["context"].get("sampling_rate")
    if sampling_rate is None:
        for v, val in [*hz_a, *hz_b]:
            if "sampl" in v["name"].lower() or v["causal_role"] == "condition":
                sampling_rate = val
                break
    if sampling_rate is None or sampling_rate <= 0:
        return None
    fs = float(sampling_rate)

    for va, fa in hz_a:
        if abs(fa - fs) < 1e-9:
            continue
        for vb, fb in hz_b:
            if abs(fb - fs) < 1e-9:
                continue
            # Check both orientations: (obs=fa, ref=fb) and (obs=fb, ref=fa).
            for f_obs, f_ref, v_obs, v_ref, obs_card, ref_card in (
                (fa, fb, va, vb, card_a, card_b),
                (fb, fa, vb, va, card_b, card_a),
            ):
                if f_ref <= fs / 2.0 or f_obs > fs / 2.0:
                    continue
                folded = f_ref % fs
                alias_freq = min(folded, fs - folded)
                if abs(alias_freq - f_obs) <= max(1e-6, 0.01 * fs):
                    # Safe resample rate strictly above 2 * f_ref (e.g., 160 Hz for 70 Hz).
                    target_fs = int(math.ceil((2.0 * f_ref + 20.0) / 10.0) * 10)
                    return {
                        "score": 0.96,
                        "family": "nyquist_aliasing",
                        "shared_variables": [
                            f"{v_obs['name']} ({f_obs:g} Hz)",
                            f"{v_ref['name']} ({f_ref:g} Hz)",
                            f"sampling_rate ({fs:g} Hz)",
                        ],
                        "causal_alignment": {
                            "roles_a": [v["causal_role"] for v in card_a["variables"]],
                            "roles_b": [v["causal_role"] for v in card_b["variables"]],
                            "relation": "sampling_folding: |f_sample - f_ref| == f_obs under shared run/device",
                        },
                        "hypothesis": (
                            f"The observed {f_obs:g} Hz peak is a Nyquist alias of the same-run "
                            f"{f_ref:g} Hz reference signal sampled at {fs:g} Hz."
                        ),
                        "source_contributions": {
                            obs_card["card_id"]: f"Observed {f_obs:g} Hz spectral peak at {fs:g} Hz sampling.",
                            ref_card["card_id"]: f"Same-run {f_ref:g} Hz reference signal above Nyquist ({fs/2:g} Hz).",
                        },
                        "rival_explanation": (
                            f"An independent physical source genuinely oscillates near {f_obs:g} Hz "
                            f"unrelated to the {f_ref:g} Hz reference."
                        ),
                        "discriminating_prediction": (
                            f"Resampling at {target_fs} Hz (> 2x {f_ref:g} Hz) will eliminate the "
                            f"{f_obs:g} Hz peak and reveal the true {f_ref:g} Hz component."
                        ),
                        "cheapest_test": (
                            f"Acquire a short {target_fs} Hz trace on the same device and compare "
                            f"spectral power at {f_obs:g} Hz versus {f_ref:g} Hz."
                        ),
                    }
    return None


def _match_simpsons_paradox(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Detect aggregate-vs-subgroup sign reversal driven by composition/traffic shift."""
    if not (_is_simpson_card(card_a) and _is_simpson_card(card_b)):
        return None
    dirs = {card_a["effect_direction"], card_b["effect_direction"]}
    opposing = ("positive" in dirs and ("negative" in dirs or "inverted" in dirs)) or (
        "negative" in dirs and "inverted" in dirs
    )
    if not opposing:
        return None
    has_confounder = any(
        v["causal_role"] == "confounder"
        for v in [*card_a["variables"], *card_b["variables"]]
    )
    weights_unfixed = (
        card_a["context"].get("weights_fixed") is False
        or card_b["context"].get("weights_fixed") is False
    )
    if not (has_confounder or weights_unfixed):
        return None

    pos_card, neg_card = (
        (card_a, card_b) if card_a["effect_direction"] == "positive" else (card_b, card_a)
    )
    confounders = [
        v["name"]
        for v in [*card_a["variables"], *card_b["variables"]]
        if v["causal_role"] == "confounder"
    ]
    metrics = [
        v["name"]
        for v in [*card_a["variables"], *card_b["variables"]]
        if v["causal_role"] in {"effect", "metric"}
    ]
    return {
        "score": 0.94,
        "family": "simpsons_paradox",
        "shared_variables": list(dict.fromkeys([*metrics, *confounders])) or ["aggregate_metric", "subgroup_metric"],
        "causal_alignment": {
            "roles_a": [v["causal_role"] for v in card_a["variables"]],
            "roles_b": [v["causal_role"] for v in card_b["variables"]],
            "relation": "confounder_reversal: traffic/group mix shift inverts aggregate vs stratified effect",
        },
        "hypothesis": (
            "The apparent aggregate performance gain is a Simpson's paradox caused by traffic "
            "shifting toward easier strata while every individual stratum regresses."
        ),
        "source_contributions": {
            pos_card["card_id"]: "Reports aggregate improvement alongside changing group composition.",
            neg_card["card_id"]: "Reports declining performance within each difficulty stratum.",
        },
        "rival_explanation": (
            "Measurement definitions differ between aggregate telemetry and stratified evaluations."
        ),
        "discriminating_prediction": (
            "Recomputing the overall score with fixed pre-shift stratum weights will reverse the "
            "sign from positive to negative."
        ),
        "cheapest_test": (
            "Re-aggregate existing logged results using fixed baseline stratum weights."
        ),
    }


def _match_first_order_decay(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Detect exponential decay ``y(t) ≈ exp(-t / tau)`` paired with a time constant ``tau``."""
    for obs_card, model_card in ((card_a, card_b), (card_b, card_a)):
        # Model card must represent a time constant (not a reporting delay, already guarded).
        model_role = model_card["context"].get("parameter_role")
        if model_role is not None and model_role != "time_constant":
            continue
        model_times = [
            (v, _numeric(v["value"]) * _canonical_unit(v["unit"])[1])
            for v in model_card["variables"]
            if _canonical_unit(v["unit"])[0] == "time"
            and _numeric(v["value"]) is not None
            and _numeric(v["value"]) > 0
            and v["causal_role"] in {"parameter", "cause", "condition"}
        ]
        if not model_times:
            continue
        if model_role != "time_constant" and not _is_decay_card(model_card):
            continue

        obs_times = [
            (v, _numeric(v["value"]) * _canonical_unit(v["unit"])[1])
            for v in obs_card["variables"]
            if _canonical_unit(v["unit"])[0] == "time"
            and _numeric(v["value"]) is not None
            and _numeric(v["value"]) > 0
        ]
        obs_ratios = [
            (v, _numeric(v["value"]) * _canonical_unit(v["unit"])[1])
            for v in obs_card["variables"]
            if _canonical_unit(v["unit"])[0] == "ratio"
            and _numeric(v["value"]) is not None
            and 0.0 < _numeric(v["value"]) * _canonical_unit(v["unit"])[1] < 1.0
        ]
        if not obs_times or not obs_ratios:
            continue

        for vt_m, tau in model_times:
            for vt_o, t_elapsed in obs_times:
                expected = math.exp(-t_elapsed / tau)
                for vr_o, ratio in obs_ratios:
                    if abs(ratio - expected) <= 0.03:
                        t_next = 2.0 * t_elapsed
                        pred_next = math.exp(-t_next / tau)
                        return {
                            "score": 0.95,
                            "family": "first_order_decay",
                            "shared_variables": [
                                f"{vt_o['name']} ({t_elapsed:g} s)",
                                f"{vr_o['name']} ({ratio:g})",
                                f"{vt_m['name']} ({tau:g} s)",
                            ],
                            "causal_alignment": {
                                "roles_a": [v["causal_role"] for v in card_a["variables"]],
                                "roles_b": [v["causal_role"] for v in card_b["variables"]],
                                "relation": "first_order_exponential: ratio(t) == exp(-t / tau)",
                            },
                            "hypothesis": (
                                f"The observed decay to {ratio:g} at {t_elapsed:g} s matches a "
                                f"first-order relaxation process with time constant tau={tau:g} s "
                                f"(exp(-{t_elapsed:g}/{tau:g})={expected:.3f})."
                            ),
                            "source_contributions": {
                                obs_card["card_id"]: f"Measured decay ratio {ratio:g} at t={t_elapsed:g} s.",
                                model_card["card_id"]: f"Supplies first-order model time constant tau={tau:g} s.",
                            },
                            "rival_explanation": (
                                "A linear or multi-exponential cooling curve coincidentally passes "
                                f"through {ratio:g} at {t_elapsed:g} s."
                            ),
                            "discriminating_prediction": (
                                f"At {t_next:g} s the normalized amplitude should reach roughly "
                                f"{pred_next:.2f} (exp(-{t_next:g}/{tau:g})={pred_next:.3f})."
                            ),
                            "cheapest_test": (
                                f"Sample the same thermal response at {t_next:g} s and check "
                                f"whether normalized amplitude is within 0.02 of {pred_next:.2f}."
                            ),
                        }
    return None


def _match_queue_capacity(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Detect arrival-rate vs summed independent service-capacity balance."""
    for base_card, add_card in ((card_a, card_b), (card_b, card_a)):
        if add_card["context"].get("independent_actor") is False:
            continue
        arrivals = [
            (v, _numeric(v["value"]), v["unit"])
            for v in base_card["variables"]
            if v["causal_role"] == "rate"
            and _canonical_unit(v["unit"])[0] == "throughput_rate"
            and _numeric(v["value"]) is not None
        ]
        base_caps = [
            (v, _numeric(v["value"]), v["unit"])
            for v in base_card["variables"]
            if v["causal_role"] == "capacity"
            and _canonical_unit(v["unit"])[0] == "throughput_rate"
            and _numeric(v["value"]) is not None
        ]
        extra_caps = [
            (v, _numeric(v["value"]), v["unit"])
            for v in add_card["variables"]
            if v["causal_role"] in {"capacity", "rate"}
            and _canonical_unit(v["unit"])[0] == "throughput_rate"
            and _numeric(v["value"]) is not None
        ]
        if not arrivals or not base_caps or not extra_caps:
            continue

        arr_v, arr_val, arr_unit = arrivals[0]
        arr_scale = _canonical_unit(arr_unit)[1]
        base_v, base_val, base_unit = base_caps[0]
        base_scale = _canonical_unit(base_unit)[1]
        ext_v, ext_val, ext_unit = extra_caps[0]
        ext_scale = _canonical_unit(ext_unit)[1]

        arr_si = arr_val * arr_scale
        total_si = base_val * base_scale + ext_val * ext_scale
        if base_val * base_scale < arr_si and total_si >= arr_si * 0.9:
            total_in_arr_units = total_si / arr_scale
            headroom = total_in_arr_units - arr_val
            return {
                "score": 0.94,
                "family": "queue_capacity",
                "shared_variables": [
                    f"{arr_v['name']} ({arr_val:g} {arr_unit})",
                    f"{base_v['name']} ({base_val:g} {base_unit})",
                    f"{ext_v['name']} ({ext_val:g} {ext_unit})",
                ],
                "causal_alignment": {
                    "roles_a": [v["causal_role"] for v in card_a["variables"]],
                    "roles_b": [v["causal_role"] for v in card_b["variables"]],
                    "relation": "additive_independent_capacity: arrival_rate vs sum(independent_capacities)",
                },
                "hypothesis": (
                    f"Adding independent reviewer capacity ({ext_val:g} {ext_unit}) raises total "
                    f"throughput to {total_in_arr_units:g} {arr_unit} against {arr_val:g} {arr_unit} "
                    f"arrivals (headroom={headroom:g} {arr_unit}), halting unbounded backlog growth "
                    "but leaving insufficient headroom to drain an existing backlog."
                ),
                "source_contributions": {
                    base_card["card_id"]: f"Establishes arrival rate {arr_val:g} {arr_unit} vs baseline {base_val:g} {base_unit}.",
                    add_card["card_id"]: f"Adds independent completion capacity of {ext_val:g} {ext_unit}.",
                },
                "rival_explanation": (
                    "The second reviewer duplicates or co-signs items already counted in baseline throughput."
                ),
                "discriminating_prediction": (
                    "Queue backlog stops growing in steady state once independent completions reach "
                    f"{total_in_arr_units:g} {arr_unit}, but backlog catch-up will stall unless "
                    "extra headroom is added or arrivals slow."
                ),
                "cheapest_test": (
                    "Audit distinct review IDs over one hour to confirm non-overlapping completions "
                    "and measure net backlog delta."
                ),
            }
    return None


def _match_singular_value_sensitivity(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Detect noisy reconstruction component paired with a small singular value on same component."""
    for noise_card, sv_card in ((card_a, card_b), (card_b, card_a)):
        noise_text = f"{noise_card['claim']} {noise_card['mechanism']}".lower()
        sv_text = f"{sv_card['claim']} {sv_card['mechanism']}".lower()
        is_noise = any(k in noise_text for k in ("nois", "amplif", "instab", "perturb", "reconstruct", "variance"))
        is_sv = any(k in sv_text for k in ("singular value", "ill-condition", "condition number", "eigenvalue", "sigma"))
        if not (is_noise and is_sv):
            continue

        comp_a = noise_card["context"].get("component")
        comp_b = sv_card["context"].get("component")
        if comp_a is None or comp_b is None or comp_a != comp_b:
            continue

        small_sv = None
        for v in sv_card["variables"]:
            val = _numeric(v["value"])
            if val is not None and 0.0 < val < 0.1 and (
                "singular" in v["name"].lower() or "sigma" in v["name"].lower() or v["causal_role"] in {"parameter", "cause"}
            ):
                small_sv = (v, val)
                break
        if small_sv is None:
            continue

        sv_var, sv_val = small_sv
        noise_vars = [v["name"] for v in noise_card["variables"] if v["causal_role"] in {"effect", "metric"}]
        return {
            "score": 0.95,
            "family": "singular_value_sensitivity",
            "shared_variables": [
                f"component:{comp_a}",
                f"{sv_var['name']} ({sv_val:g})",
                *noise_vars[:2],
            ],
            "causal_alignment": {
                "roles_a": [v["causal_role"] for v in card_a["variables"]],
                "roles_b": [v["causal_role"] for v in card_b["variables"]],
                "relation": "inverse_conditioning: small singular value amplifies noise by ~1/sigma on same component",
            },
            "hypothesis": (
                f"Noise amplification on component {comp_a} is driven by its small singular value "
                f"({sv_val:g}), which magnifies measurement perturbations by ~1/sigma."
            ),
            "source_contributions": {
                noise_card["card_id"]: f"Documents high reconstruction noise sensitivity on component {comp_a}.",
                sv_card["card_id"]: f"Identifies small singular value ({sv_val:g}) on the same component and revision.",
            },
            "rival_explanation": (
                f"Noise on {comp_a} stems from an external sensor artifact rather than inverse ill-conditioning."
            ),
            "discriminating_prediction": (
                f"Applying Tikhonov / truncated-SVD regularization to {comp_a} will sharply cut "
                "output variance while introducing a small predictable bias."
            ),
            "cheapest_test": (
                f"Sweep damping lambda on component {comp_a} using the same input revision and "
                "plot noise variance versus reconstruction bias."
            ),
        }
    return None


def _match_cache_reuse_speedup(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Detect measured speedup paired with elevated cache hit rate on repeated inputs."""
    for speed_card, cache_card in ((card_a, card_b), (card_b, card_a)):
        if speed_card["context"].get("cache_enabled") is False or cache_card["context"].get("cache_enabled") is False:
            continue
        speed_text = f"{speed_card['claim']} {speed_card['mechanism']} {' '.join(speed_card['conditions'])}".lower()
        cache_text = f"{cache_card['claim']} {cache_card['mechanism']} {' '.join(cache_card['conditions'])}".lower()
        is_speed = any(k in speed_text for k in ("speedup", "latency", "faster", "runtime", "duration", "execution"))
        is_cache = any(k in cache_text for k in ("cache", "memoiz", "hit rate", "hit fraction", "lookup hit"))
        if not (is_speed and is_cache):
            continue
        if speed_card["card_id"] == cache_card["card_id"]:
            continue
        # Ensure we don't match two cache-only cards without a speedup signal.
        speed_vars = [v["name"] for v in speed_card["variables"] if v["causal_role"] in {"effect", "metric"}]
        # The reuse mechanism needs a measured reuse quantity (hit rate / reuse / memo hits),
        # not merely the word "cache" (a KV cache footprint is not a hit-rate mediator).
        cache_vars = [
            v["name"] for v in cache_card["variables"]
            if v["causal_role"] in {"cause", "condition", "metric", "parameter"}
            and _tokens(v["name"]) & {"hit", "hits", "reuse", "memo", "memoization", "memoized"}
        ]
        if not speed_vars or not cache_vars:
            continue
        return {
            "score": 0.94,
            "family": "cache_reuse_speedup",
            "shared_variables": list(dict.fromkeys([*speed_vars[:2], *cache_vars[:2]])),
            "causal_alignment": {
                "roles_a": [v["causal_role"] for v in card_a["variables"]],
                "roles_b": [v["causal_role"] for v in card_b["variables"]],
                "relation": "reuse_mediation: repeated-input cache hit rate mediates measured latency speedup",
            },
            "hypothesis": (
                "The measured speedup is primarily caused by high cache/memoization hit rates on "
                "repeated inputs rather than faster cold-path computation."
            ),
            "source_contributions": {
                speed_card["card_id"]: "Measures runtime speedup on repeated workloads.",
                cache_card["card_id"]: "Measures elevated cache hit rate on the same device with cache enabled.",
            },
            "rival_explanation": (
                "An algorithmic or compiler optimization accelerated both cold and repeated executions."
            ),
            "discriminating_prediction": (
                "Running cold-cache or unique-key inputs will substantially reduce or eliminate the speedup."
            ),
            "cheapest_test": (
                "Benchmark matched unique-key (cold) versus repeated-key (warm) batches on the same device."
            ),
        }
    return None


def _match_general_structural(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Domain-general scientific coupling matcher (works on ANY unseen domain).

    Detects:
    1. Transitive causal chains (effect/output of A is cause/input/parameter of B or vice versa).
    2. Opposing-effect conflicts on a shared target variable.
    3. Reciprocal or compatible dimensional couplings (e.g. frequency <-> 1/time, rate <-> capacity).
    4. Shared mechanism / variable-structure interactions with provenance consistency.
    """
    vars_a = card_a["variables"]
    vars_b = card_b["variables"]

    driver_roles = {"cause", "parameter", "condition", "confounder", "rate", "capacity"}
    outcome_roles = {"effect", "metric"}
    reciprocal_dims = {("frequency", "time"), ("time", "frequency"), ("throughput_rate", "time"), ("time", "throughput_rate")}

    shared_names: list[str] = []
    shared_dims: list[str] = []
    transitive_bridges: list[str] = []
    opposing_targets: list[str] = []

    for va in vars_a:
        na = _tokens(va["name"])
        da = _canonical_unit(va["unit"])[0]
        ra = va["causal_role"]
        for vb in vars_b:
            nb = _tokens(vb["name"])
            db = _canonical_unit(vb["unit"])[0]
            rb = vb["causal_role"]
            name_hit = bool(na and nb and na.intersection(nb))
            dim_hit = (da == db and da != "ratio" and not da.startswith("unit:")) or ((da, db) in reciprocal_dims)
            if name_hit:
                label = f"{va['name']}~{vb['name']}"
                shared_names.append(label)
                # Transitive causal chain: A's outcome feeds B's driver (or vice versa)
                if (ra in outcome_roles and rb in driver_roles) or (rb in outcome_roles and ra in driver_roles):
                    transitive_bridges.append(f"{va['name']}({ra})->{vb['name']}({rb})")
                # Opposing effects on the same outcome variable
                if ra in outcome_roles and rb in outcome_roles:
                    dirs = {card_a["effect_direction"], card_b["effect_direction"]}
                    if {"positive", "negative"} <= dirs or "inverted" in dirs:
                        opposing_targets.append(label)
            elif dim_hit:
                shared_dims.append(f"{va['name']}[{da}]~{vb['name']}[{db}]")

    if not shared_names and not shared_dims:
        return None

    roles_a = {v["causal_role"] for v in vars_a}
    roles_b = {v["causal_role"] for v in vars_b}
    complementary = bool(
        (roles_a & driver_roles and roles_b & outcome_roles)
        or (roles_b & driver_roles and roles_a & outcome_roles)
    )
    if not shared_names and not complementary:
        return None

    relation = "shared_variable_structure"
    score = 0.48 + 0.14 * min(len(shared_names), 2) + 0.08 * min(len(shared_dims), 2)
    if transitive_bridges:
        relation = "transitive_causal_chain"
        score += 0.18
    elif opposing_targets:
        relation = "opposing_effects_on_shared_target"
        score += 0.16
    elif complementary:
        relation = "complementary_causal_chain"
        score += 0.12

    shared_prov = sum(
        1
        for key in _PROVENANCE_KEYS
        if card_a["context"].get(key) is not None
        and card_a["context"].get(key) == card_b["context"].get(key)
    )
    score += 0.04 * min(shared_prov, 2)
    score = min(0.89, round(score, 4))

    shared_vars = list(dict.fromkeys([*transitive_bridges, *opposing_targets, *shared_names, *shared_dims]))
    if transitive_bridges:
        hypothesis = (
            f"Transitive causal coupling via {transitive_bridges[0]}: {card_a['card_id']} ({card_a['mechanism']}) "
            f"may propagate directly into {card_b['card_id']} ({card_b['mechanism']})."
        )
        prediction = (
            f"Intervening upstream on {card_a['card_id']} should shift {transitive_bridges[0]} and produce a "
            f"measurable downstream change in {card_b['card_id']}'s target metric."
        )
    elif opposing_targets:
        hypothesis = (
            f"Compensating or regime-dependent conflict on {opposing_targets[0]}: {card_a['card_id']} "
            f"({card_a['effect_direction']}) and {card_b['card_id']} ({card_b['effect_direction']}) pull the same target in opposite directions."
        )
        prediction = (
            f"Varying the operating regime separating {card_a['card_id']} and {card_b['card_id']} will reveal "
            f"a measurable crossover point on {opposing_targets[0]}."
        )
    else:
        hypothesis = (
            f"Mechanism in {card_a['card_id']} ({card_a['mechanism']}) interacts structurally with "
            f"{card_b['card_id']} ({card_b['mechanism']}) via {', '.join(shared_vars[:3])}."
        )
        prediction = (
            f"Perturbing {shared_vars[0]} under matched conditions should shift the linked effect "
            "consistent with the combined mechanism."
        )
    return {
        "score": score,
        # ``family`` names the matcher (stable for per-family evaluation, K19);
        # the specific coupling is ``causal_alignment.relation``.
        "family": "general_structural",
        "shared_variables": shared_vars,
        "causal_alignment": {
            "roles_a": sorted(roles_a),
            "roles_b": sorted(roles_b),
            "relation": relation,
        },
        "hypothesis": hypothesis,
        "source_contributions": {
            card_a["card_id"]: card_a["claim"],
            card_b["card_id"]: card_b["claim"],
        },
        "rival_explanation": (
            "The shared variables or dimensions reflect coincidental overlap or an unmeasured confounder rather than a direct causal link."
        ),
        "discriminating_prediction": prediction,
        "cheapest_test": (
            f"Run a minimal paired perturbation on {shared_vars[0]} holding provenance and control variables fixed."
        ),
    }


def fit_open_synthesis_prompt(
    cards: list[dict[str, Any]],
    *,
    objective: str,
    candidate_links: list[dict[str, Any]],
    max_chars: int,
    priority_card_ids: list[str] | None = None,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Synthesis prompt that fits ``max_chars`` without cutting text.

    The mandate (output contract) is always included. Cards are added whole, priority cards
    (e.g. those in new links) first; links are shown only when both cards are shown.
    Returns (text, card ids actually shown, links actually shown) so the caller marks only
    what a synthesizer really saw as covered.
    """
    normalized = {c["card_id"]: c for c in (normalize_card(x) for x in cards)}
    mandate = [
        "",
        "## Your Synthesis Mandate",
        "1. Do NOT limit yourself to the shortlisted links—propose any deeper mechanism, invariant, or cross-domain link the index missed.",
        "2. Check provenance and conditions before combining reports. Keep materially conflicting conclusions as rivals.",
        "3. Cite the decisive evidence and any condition that changes the conclusion. Then write:",
        "   HYPOTHESIS: one sharp, testable combined hypothesis | RIVAL: strongest competing explanation |",
        "   PREDICT: quantitative prediction separating them | TEST: cheapest experiment or proof step | NEEDS: capabilities",
    ]
    header = ["# Open-Ended Cross-Domain Scientific Synthesis", f"Objective: {objective.strip()}", "", "## Frozen Independent Reports"]
    fixed = len("\n".join(header + mandate)) + 200
    order = [cid for cid in (priority_card_ids or []) if cid in normalized]
    order += [cid for cid in normalized if cid not in order]
    shown: list[str] = []
    card_lines: list[str] = []
    used = fixed
    for cid in order:
        c = normalized[cid]
        vars_desc = ", ".join(f"{v['name']}={v['value']}{(' ' + v['unit']) if v['unit'] else ''} [{v['causal_role']}]" for v in c["variables"][:8])
        ctx_desc = ", ".join(f"{k}={v}" for k, v in sorted((c.get("context") or {}).items())) if c.get("context") else "none"
        cond_desc = "; ".join(c.get("conditions") or []) or "none"
        assump_desc = "; ".join(c.get("assumptions") or []) or "none"
        unc = c.get("uncertainty") or {}
        unc_desc = f"{unc.get('level', 'unknown')} ({unc.get('basis', '')})"
        ev_desc = ", ".join(str(e) for e in (c.get("evidence_refs") or [])[:4]) or "none"
        line = (f"- **{c['card_id']}** (by {c['author']}, dir={c['effect_direction']}): {c['claim']} "
                f"| mechanism: {c['mechanism']} | vars: {vars_desc} | context: {ctx_desc} "
                f"| conditions: {cond_desc} | assumptions: {assump_desc} | uncertainty: {unc_desc} "
                f"| evidence: {ev_desc} | falsifier: {c['falsifier']}")
        if used + len(line) + 1 > max_chars:
            continue
        card_lines.append(line)
        shown.append(cid)
        used += len(line) + 1
    shown_set = set(shown)
    link_lines: list[str] = []
    shown_links: list[dict[str, Any]] = []
    for lk in candidate_links:
        if not set(lk["pair"]) <= shown_set:
            continue
        line = f"{len(shown_links) + 1}. {lk['pair'][0]} + {lk['pair'][1]} ({lk['family']}, score={lk['score']}): {lk['hypothesis']}"
        if used + len(line) + 1 > max_chars:
            break
        link_lines.append(line)
        shown_links.append(lk)
        used += len(line) + 1
    omitted = len(normalized) - len(shown)
    lines = header + card_lines
    if omitted:
        lines.append(f"- [{omitted} further reports not shown in this message; they remain queued for synthesis]")
    lines += ["", "## Shortlisted Structural Candidates (Starting Points Only — Not Exhaustive)"]
    lines += link_lines or ["- None shortlisted by the deterministic index. Search independently for missed deep analogies or hidden links."]
    lines += mandate
    return "\n".join(lines), shown, shown_links


def synthesis_material(
    cards: list[dict[str, Any]],
    *,
    objective: str,
    candidate_links: list[dict[str, Any]],
    focus_card_ids: list[str] | None = None,
) -> tuple[str, str, list[str], list[dict[str, Any]]]:
    """(material, instruction, focus card ids, links) for an open synthesis request.

    Focus cards (new or in new links) are rendered whole, with every variable; other cards
    contribute their claim for context. Structural candidates are starting points only: the
    mandate asks the synthesizer to look beyond them. Size is the transport's concern (the
    engine stages material that exceeds a message), never a reason to drop a finding.
    """
    normalized = {c["card_id"]: c for c in (normalize_card(x) for x in cards)}
    focus = [cid for cid in (focus_card_ids or []) if cid in normalized] or list(normalized)
    lines = ["# Open-Ended Cross-Domain Scientific Synthesis", f"Objective: {objective.strip()}", "",
             "## Frozen Independent Reports (new findings, complete)"]
    for cid in focus:
        c = normalized[cid]
        vars_desc = ", ".join(f"{v['name']}={v['value']}{(' ' + v['unit']) if v['unit'] else ''} [{v['causal_role']}]" for v in c["variables"])
        ctx_desc = ", ".join(f"{k}={v}" for k, v in sorted((c.get("context") or {}).items())) if c.get("context") else "none"
        cond_desc = "; ".join(c.get("conditions") or []) or "none"
        assump_desc = "; ".join(c.get("assumptions") or []) or "none"
        unc = c.get("uncertainty") or {}
        unc_desc = f"{unc.get('level', 'unknown')} ({unc.get('basis', '')})"
        ev_desc = ", ".join(str(e) for e in (c.get("evidence_refs") or [])) or "none"
        lines.append(
            f"- **{c['card_id']}** (by {c['author']}, dir={c['effect_direction']}): {c['claim']} "
            f"| mechanism: {c['mechanism']} | vars: {vars_desc} | context: {ctx_desc} "
            f"| conditions: {cond_desc} | assumptions: {assump_desc} | uncertainty: {unc_desc} "
            f"| evidence: {ev_desc} | falsifier: {c['falsifier']}"
        )
    context = [cid for cid in normalized if cid not in focus]
    if context:
        lines += ["", "## Earlier Findings (claims & provenance, for context)"]
        for cid in context:
            cc = normalized[cid]
            ctx_desc = ", ".join(f"{k}={v}" for k, v in sorted((cc.get("context") or {}).items())) if cc.get("context") else "none"
            lines.append(
                f"- {cid} (by {cc['author']}, dir={cc['effect_direction']}): {cc['claim']} "
                f"| context: {ctx_desc} | uncertainty: {(cc.get('uncertainty') or {}).get('level', 'unknown')}"
            )
    shown_links = [lk for lk in candidate_links if set(lk.get("pair") or ()) <= set(normalized)]
    lines += ["", "## Shortlisted Structural Candidates (Starting Points Only — Not Exhaustive)"]
    lines += [f"{i}. {lk['pair'][0]} + {lk['pair'][1]} ({lk['family']}, score={lk['score']}): {lk['hypothesis']}"
              for i, lk in enumerate(shown_links, start=1)] or [
        "- None shortlisted by the deterministic index. Search independently for missed deep analogies or hidden links."]
    instruction = "\n".join([
        "## Your Synthesis Mandate",
        "1. Do NOT limit yourself to the shortlisted links: propose any deeper mechanism, invariant, or cross-domain link the index missed.",
        "2. Reject any pair whose provenance/conditions conflict (different runs, disabled interventions, non-independent counts).",
        "3. Explain each cited report's contribution in plain words, then the lines:",
        "   HYPOTHESIS: one sharp, testable combined hypothesis | RIVAL: strongest competing explanation |",
        "   PREDICT: quantitative prediction separating them | TEST: cheapest experiment or proof step | NEEDS: capabilities",
    ])
    return "\n".join(lines), instruction, focus, shown_links


def build_open_synthesis_prompt(
    cards: list[dict[str, Any]],
    *,
    objective: str,
    candidate_links: list[dict[str, Any]] | None = None,
    max_chars: int = 5000,
) -> str:
    """Compile an open-ended cross-domain synthesis prompt for a real reasoning model.

    Deterministic structural matching only shortlists candidates; the reasoning model is
    explicitly instructed to look BEYOND the index for novel mechanisms, analogies,
    hidden confounders, rival explanations, and the cheapest discriminating test.
    """
    normalized = [normalize_card(c) for c in cards]
    links = candidate_links if candidate_links is not None else discover_links(normalized, top_k=3, mode="structural")
    text, _shown, _links = fit_open_synthesis_prompt(
        normalized,
        objective=objective,
        candidate_links=links,
        max_chars=max_chars,
    )
    return text


def _score_lexical(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    """Simple lexical token-overlap baseline (no provenance or structural guards)."""
    toks_a = _card_tokens(card_a)
    toks_b = _card_tokens(card_b)
    if not toks_a or not toks_b:
        return None
    overlap = sorted(toks_a & toks_b)
    if not overlap:
        return None
    union = toks_a | toks_b
    jaccard = len(overlap) / len(union)
    return {
        "pair": (card_a["card_id"], card_b["card_id"]),
        "score": round(jaccard, 4),
        "family": "lexical_overlap",
        "shared_variables": overlap[:6],
        "causal_alignment": {
            "roles_a": sorted({v["causal_role"] for v in card_a["variables"]}),
            "roles_b": sorted({v["causal_role"] for v in card_b["variables"]}),
            "relation": "lexical_token_overlap",
        },
        "hypothesis": (
            f"Lexical overlap ({len(overlap)} shared tokens: {', '.join(overlap[:5])}) suggests "
            f"a possible relation between {card_a['card_id']} and {card_b['card_id']}."
        ),
        "source_contributions": {
            card_a["card_id"]: card_a["claim"],
            card_b["card_id"]: card_b["claim"],
        },
        "rival_explanation": "Surface word overlap may occur without matching provenance or mechanism.",
        "discriminating_prediction": "Verify whether the shared terms refer to the same run and mechanism.",
        "cheapest_test": "Manually inspect provenance and run conditions of both cards.",
    }


def _score_structural(card_a: dict[str, Any], card_b: dict[str, Any]) -> dict[str, Any] | None:
    if _hard_negative_reject(card_a, card_b) is not None:
        return None

    for matcher in (
        _match_nyquist_aliasing,
        _match_simpsons_paradox,
        _match_first_order_decay,
        _match_queue_capacity,
        _match_singular_value_sensitivity,
        _match_cache_reuse_speedup,
        _match_general_structural,
    ):
        matched = matcher(card_a, card_b)
        if matched is not None:
            return {
                "pair": (card_a["card_id"], card_b["card_id"]),
                **matched,
            }
    return None


_SPEED_WORDS = ("speedup", "latency", "faster", "runtime", "duration", "execution")
_NOISE_WORDS = ("nois", "amplif", "instab", "perturb", "reconstruct", "variance")


def _block_keys(card: dict[str, Any]) -> set[str]:
    """Keys two cards must share for any structural matcher to link them.

    Each key is a necessary condition of at least one matcher, so comparing only cards that
    share a key finds exactly the links an all-pairs scan finds:
    variable-name tokens and shared dimensions (general matcher), the reciprocal time
    couplings (frequency/time, throughput/time; also Nyquist, decay, queue), the measured
    component (singular-value sensitivity), Simpson language, and cache/speed language."""
    keys: set[str] = set()
    for v in card["variables"]:
        keys |= {f"n:{tok}" for tok in _tokens(v["name"])}
        dim = _canonical_unit(v["unit"])[0]
        if dim != "ratio" and not dim.startswith("unit:"):
            keys.add(f"d:{dim}")
        if dim in {"frequency", "time"}:
            keys.add("r:frequency-time")
        if dim in {"throughput_rate", "time"}:
            keys.add("r:throughput-time")
    if card["context"].get("component") is not None:
        keys.add(f"c:{card['context']['component']}")
    if _is_simpson_card(card):
        keys.add("k:simpson")
    text = f"{card['claim']} {card['mechanism']} {' '.join(card['conditions'])}".lower()
    if _is_cache_card(card) or any(k in text for k in _SPEED_WORDS):
        keys.add("k:cache-speed")
    return keys


def discover_links(
    cards: list[dict[str, Any]],
    *,
    top_k: int = 3,
    mode: str = "structural",
    focus_card_ids: Iterable[str] | None = None,
    exhaustive: bool = False,
) -> list[dict[str, Any]]:
    """Discover top-k cross-domain candidate links among normalized scientific cards.

    ``mode="structural"`` matches by shared variables, physical dimensions/equations,
    causal roles, and provenance hard-negative guards.
    ``mode="lexical"`` provides a token-overlap baseline for K19 comparison.
    """
    if mode not in {"structural", "lexical"}:
        raise ValueError("mode must be 'structural' or 'lexical'")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(cards, list):
        raise ValueError("cards must be a list")

    normalized = [normalize_card(card) for card in cards]
    candidates: list[dict[str, Any]] = []

    # Structural discovery is indexed: only cards sharing a block key (a necessary condition
    # of some matcher) are compared, and with ``focus_card_ids`` only pairs involving those
    # (new) cards, so accumulated memory is not rescanned. Lexical mode and ``exhaustive``
    # keep the all-pairs baseline.
    if mode == "structural" and not exhaustive:
        focus = {str(c) for c in focus_card_ids} if focus_card_ids is not None else None
        blocks: dict[tuple[str, str], list[int]] = {}
        for idx, card in enumerate(normalized):
            for key in _block_keys(card):
                blocks.setdefault((card["project"], key), []).append(idx)
        pair_set: set[tuple[int, int]] = set()
        for members in blocks.values():
            if focus is not None:
                inside = [i for i in members if normalized[i]["card_id"] in focus]
                for i in inside:
                    pair_set |= {(min(i, j), max(i, j)) for j in members if j != i}
            else:
                pair_set |= {(members[a], members[b]) for a in range(len(members)) for b in range(a + 1, len(members))}
        pairs = sorted(pair_set)
    else:
        pairs = [(i, j) for i in range(len(normalized)) for j in range(i + 1, len(normalized))
                 if focus_card_ids is None or {normalized[i]["card_id"], normalized[j]["card_id"]} & set(focus_card_ids)]

    for i, j in pairs:
            card_a = normalized[i]
            card_b = normalized[j]
            if card_a["project"] != card_b["project"]:
                continue
            link = (
                _score_structural(card_a, card_b)
                if mode == "structural"
                else _score_lexical(card_a, card_b)
            )
            if link is not None:
                candidates.append(link)

    candidates.sort(key=lambda item: (-item["score"], item["pair"][0], item["pair"][1]))
    return candidates[:top_k]


def _make_card(
    card_id: str,
    project: str,
    author: str,
    claim: str,
    mechanism: str,
    variables: list[dict[str, Any]],
    effect_direction: str,
    context: dict[str, Any],
    conditions: list[str],
    assumptions: list[str],
    falsifier: str,
    evidence_refs: list[Any],
    uncertainty: dict[str, Any],
) -> dict[str, Any]:
    return normalize_card({
        "card_id": card_id,
        "project": project,
        "author": author,
        "claim": claim,
        "mechanism": mechanism,
        "variables": variables,
        "effect_direction": effect_direction,
        "context": context,
        "conditions": conditions,
        "assumptions": assumptions,
        "falsifier": falsifier,
        "evidence_refs": evidence_refs,
        "uncertainty": uncertainty,
    })


CONNECTION_BENCHMARK_CASES: list[dict[str, Any]] = [
    {
        "family": "nyquist_aliasing",
        "title": "30 Hz observed peak at 100 Hz sampling + same-run 70 Hz reference",
        "card_a": _make_card(
            card_id="alias-a",
            project="k19-bench",
            author="Q07",
            claim="Spectral analysis shows a dominant 30 Hz observed peak when digitized at 100 Hz sampling.",
            mechanism="Discrete-time ADC capture produces an observed peak at 30 Hz.",
            variables=[
                {"name": "observed_peak_frequency", "unit": "Hz", "causal_role": "effect", "value": 30},
                {"name": "sampling_rate", "unit": "Hz", "causal_role": "condition", "value": 100},
            ],
            effect_direction="positive",
            context={"run_id": "run-101", "device_id": "rig-alpha", "sampling_rate": 100},
            conditions=["100 Hz ADC acquisition", "no analog anti-alias filter"],
            assumptions=["steady sinusoidal excitation"],
            falsifier="Peak disappears when excitation source is muted.",
            evidence_refs=["ev-alias-a1"],
            uncertainty={"level": "low", "basis": "repeated FFT windows"},
        ),
        "positive_b": _make_card(
            card_id="alias-pos",
            project="k19-bench",
            author="Q19",
            claim="Independent drive telemetry logs a steady 70 Hz tone injected into the fixture.",
            mechanism="Actuator harmonic drive emits a 70 Hz carrier tone.",
            variables=[
                {"name": "reference_tone_frequency", "unit": "Hz", "causal_role": "cause", "value": 70},
            ],
            effect_direction="positive",
            context={"run_id": "run-101", "device_id": "rig-alpha"},
            conditions=["active harmonic actuator"],
            assumptions=["calibrated drive oscillator"],
            falsifier="Oscillator counter differs from 70 Hz.",
            evidence_refs=["ev-alias-pos1"],
            uncertainty={"level": "low", "basis": "hardware counter log"},
        ),
        "hard_negative_b": _make_card(
            card_id="alias-neg",
            project="k19-bench",
            author="Q22",
            claim="Spectral analysis shows a 70 Hz observed peak trace at 100 Hz sampling on a separate rig.",
            mechanism="Discrete-time ADC capture trace from another device and run.",
            variables=[
                {"name": "observed_peak_frequency", "unit": "Hz", "causal_role": "cause", "value": 70},
            ],
            effect_direction="positive",
            context={"run_id": "run-209", "device_id": "rig-beta"},
            conditions=["100 Hz ADC acquisition", "separate bench test"],
            assumptions=["uncorrelated experiment"],
            falsifier="Cross-run correlation is zero.",
            evidence_refs=["ev-alias-neg1"],
            uncertainty={"level": "moderate", "basis": "archive trace"},
        ),
        "distractors": [
            _make_card(
                card_id="alias-dist1",
                project="k19-bench",
                author="Q30",
                claim="Power supply ambient temperature stayed at 24 C during spectral acquisition.",
                mechanism="Thermal regulation of lab bench.",
                variables=[
                    {"name": "ambient_temperature", "unit": "C", "causal_role": "control", "value": 24},
                ],
                effect_direction="neutral",
                context={"run_id": "run-101", "device_id": "rig-alpha"},
                conditions=["climate-controlled room"],
                assumptions=["calibrated thermometer"],
                falsifier="Temperature drifts above 28 C.",
                evidence_refs=["ev-alias-d1"],
                uncertainty={"level": "low", "basis": "room sensor"},
            ),
            _make_card(
                card_id="alias-dist2",
                project="k19-bench",
                author="Q31",
                claim="Cable shielding resistance measured 0.4 Ohm across the harness.",
                mechanism="Conductive braid impedance.",
                variables=[
                    {"name": "shield_resistance", "unit": "Ohm", "causal_role": "parameter", "value": 0.4},
                ],
                effect_direction="neutral",
                context={"run_id": "run-101", "device_id": "rig-alpha"},
                conditions=["dry room"],
                assumptions=["four-wire ohmmeter"],
                falsifier="Resistance exceeds 2 Ohm.",
                evidence_refs=["ev-alias-d2"],
                uncertainty={"level": "low", "basis": "bench multimeter"},
            ),
        ],
    },
    {
        "family": "simpsons_paradox",
        "title": "Total performance improves while both difficulty groups decline under traffic shift",
        "card_a": _make_card(
            card_id="simp-a",
            project="k19-bench",
            author="Q07",
            claim="Total headline pass rate improves by 6 points as incoming traffic shifts toward easier tasks.",
            mechanism="Aggregate accuracy rises alongside an influx of low-difficulty queries.",
            variables=[
                {"name": "total_pass_rate", "unit": "%", "causal_role": "effect", "value": 82},
                {"name": "easy_traffic_share", "unit": "%", "causal_role": "confounder", "value": 75},
            ],
            effect_direction="positive",
            context={"run_id": "eval-12", "weights_fixed": False},
            conditions=["unweighted production mix"],
            assumptions=["consistent grading rubric"],
            falsifier="Aggregate accuracy drops when traffic mix is held constant.",
            evidence_refs=["ev-simp-a1"],
            uncertainty={"level": "low", "basis": "10k logged requests"},
        ),
        "positive_b": _make_card(
            card_id="simp-pos",
            project="k19-bench",
            author="Q19",
            claim="Stratified audit reveals lower accuracy inside both novice and expert complexity buckets.",
            mechanism="Per-stratum model quality degraded across all complexity buckets.",
            variables=[
                {"name": "stratum_accuracy_delta", "unit": "%", "causal_role": "effect", "value": -3.5},
                {"name": "complexity_bucket", "unit": "", "causal_role": "condition", "value": "both_declined"},
            ],
            effect_direction="negative",
            context={"run_id": "eval-12", "weights_fixed": False},
            conditions=["stratified complexity audit"],
            assumptions=["identical labeler pool"],
            falsifier="At least one stratum improves on matched prompts.",
            evidence_refs=["ev-simp-pos1"],
            uncertainty={"level": "low", "basis": "paired stratum audit"},
        ),
        "hard_negative_b": _make_card(
            card_id="simp-neg",
            project="k19-bench",
            author="Q22",
            claim="Total pass rate and both difficulty groups improve under fixed traffic weights.",
            mechanism="Uniform quality improvement with fixed group weights.",
            variables=[
                {"name": "total_pass_rate", "unit": "%", "causal_role": "effect", "value": 88},
                {"name": "group_weight", "unit": "%", "causal_role": "control", "value": 50},
            ],
            effect_direction="positive",
            context={"run_id": "eval-12", "weights_fixed": True},
            conditions=["fixed group weights", "controlled traffic mix"],
            assumptions=["balanced benchmark"],
            falsifier="Either group regresses under fixed weights.",
            evidence_refs=["ev-simp-neg1"],
            uncertainty={"level": "low", "basis": "fixed-weight evaluation"},
        ),
        "distractors": [
            _make_card(
                card_id="simp-dist1",
                project="k19-bench",
                author="Q30",
                claim="Logger compression reduced disk footprint by 40% during the evaluation window.",
                mechanism="Zstd compression on JSONL logs.",
                variables=[
                    {"name": "log_disk_bytes", "unit": "MB", "causal_role": "metric", "value": 120},
                ],
                effect_direction="positive",
                context={"run_id": "eval-12"},
                conditions=["zstd level 3"],
                assumptions=["lossless compression"],
                falsifier="Decompressed checksum differs.",
                evidence_refs=["ev-simp-d1"],
                uncertainty={"level": "low", "basis": "checksum verify"},
            ),
        ],
    },
    {
        "family": "first_order_decay",
        "title": "Thermal decay reaches 0.37 at 5 s + shared first-order model with 5 s time constant",
        "card_a": _make_card(
            card_id="therm-a",
            project="k19-bench",
            author="Q07",
            claim="Thermal decay reaches a normalized amplitude of 0.37 at 5 s after step shutoff.",
            mechanism="Passive cooling reduces excess temperature to 0.37 of initial delta at 5 s.",
            variables=[
                {"name": "elapsed_time", "unit": "s", "causal_role": "condition", "value": 5},
                {"name": "normalized_thermal_amplitude", "unit": "ratio", "causal_role": "effect", "value": 0.37},
            ],
            effect_direction="negative",
            context={"run_id": "therm-7", "device_id": "chamber-2"},
            conditions=["step heater shutoff"],
            assumptions=["constant ambient bath"],
            falsifier="Amplitude stays above 0.5 at 5 s.",
            evidence_refs=["ev-therm-a1"],
            uncertainty={"level": "low", "basis": "thermocouple trace"},
        ),
        "positive_b": _make_card(
            card_id="therm-pos",
            project="k19-bench",
            author="Q19",
            claim="Lumped-capacitance relaxation dynamics specify a characteristic 5 s constant.",
            mechanism="Single-pole Newton cooling ODE governed by characteristic constant tau=5 s.",
            variables=[
                {"name": "relaxation_tau", "unit": "s", "causal_role": "parameter", "value": 5},
            ],
            effect_direction="negative",
            context={"run_id": "therm-7", "device_id": "chamber-2", "parameter_role": "time_constant"},
            conditions=["lumped thermal body"],
            assumptions=["uniform internal conductivity"],
            falsifier="Bi number exceeds 0.5 invalidating single-pole model.",
            evidence_refs=["ev-therm-pos1"],
            uncertainty={"level": "low", "basis": "material heat capacity fit"},
        ),
        "hard_negative_b": _make_card(
            card_id="therm-neg",
            project="k19-bench",
            author="Q22",
            claim="Thermal sensor telemetry reporting delay is 5 s after step shutoff.",
            mechanism="Buffered packet transmission adds a 5 s sensor reporting delay to thermal decay logs.",
            variables=[
                {"name": "reporting_delay", "unit": "s", "causal_role": "parameter", "value": 5},
            ],
            effect_direction="neutral",
            context={"run_id": "therm-7", "device_id": "chamber-2", "parameter_role": "reporting_delay"},
            conditions=["step heater shutoff", "buffered telemetry"],
            assumptions=["fixed polling interval"],
            falsifier="Direct wired readout eliminates the 5 s lag.",
            evidence_refs=["ev-therm-neg1"],
            uncertainty={"level": "low", "basis": "packet timestamps"},
        ),
        "distractors": [
            _make_card(
                card_id="therm-dist1",
                project="k19-bench",
                author="Q30",
                claim="Chamber fan voltage held steady at 12 V throughout the test.",
                mechanism="Regulated DC rail.",
                variables=[
                    {"name": "fan_voltage", "unit": "V", "causal_role": "control", "value": 12},
                ],
                effect_direction="neutral",
                context={"run_id": "therm-7", "device_id": "chamber-2"},
                conditions=["bench power supply"],
                assumptions=["stable mains"],
                falsifier="Voltage sags below 11.5 V.",
                evidence_refs=["ev-therm-d1"],
                uncertainty={"level": "low", "basis": "supply log"},
            ),
        ],
    },
    {
        "family": "queue_capacity",
        "title": "Six reviews/hr arrive and four finish + two independent completions/hr",
        "card_a": _make_card(
            card_id="queue-a",
            project="k19-bench",
            author="Q07",
            claim="Six peer reviews arrive per hour while the primary reviewer completes four per hour.",
            mechanism="Arrival rate exceeds single-reviewer service capacity, growing backlog by 2/hr.",
            variables=[
                {"name": "review_arrival_rate", "unit": "reviews/hr", "causal_role": "rate", "value": 6},
                {"name": "primary_completion_capacity", "unit": "reviews/hr", "causal_role": "capacity", "value": 4},
            ],
            effect_direction="negative",
            context={"run_id": "ops-4", "independent_actor": True},
            conditions=["steady submission queue"],
            assumptions=["FIFO review intake"],
            falsifier="Arrival rate drops below 4/hr.",
            evidence_refs=["ev-queue-a1"],
            uncertainty={"level": "low", "basis": "queue ledger"},
        ),
        "positive_b": _make_card(
            card_id="queue-pos",
            project="k19-bench",
            author="Q19",
            claim="An auxiliary verifier independently clears two separate assessments every hour.",
            mechanism="Parallel non-overlapping verifier adds independent throughput.",
            variables=[
                {"name": "auxiliary_clearance_capacity", "unit": "items/hr", "causal_role": "capacity", "value": 2},
            ],
            effect_direction="positive",
            context={"run_id": "ops-4", "independent_actor": True},
            conditions=["disjoint assignment partition"],
            assumptions=["zero duplicate review assignments"],
            falsifier="Verifier claims already-assigned items.",
            evidence_refs=["ev-queue-pos1"],
            uncertainty={"level": "low", "basis": "distinct assignment IDs"},
        ),
        "hard_negative_b": _make_card(
            card_id="queue-neg",
            project="k19-bench",
            author="Q22",
            claim="A second peer reviewer co-signs two already counted reviews per hour from the primary reviewer.",
            mechanism="Co-signing already completed peer reviews adds no net queue capacity.",
            variables=[
                {"name": "cosigned_review_rate", "unit": "reviews/hr", "causal_role": "capacity", "value": 2},
            ],
            effect_direction="neutral",
            context={"run_id": "ops-4", "independent_actor": False},
            conditions=["dual sign-off policy"],
            assumptions=["reviews already counted in primary four per hour"],
            falsifier="Second reviewer takes distinct unassigned items.",
            evidence_refs=["ev-queue-neg1"],
            uncertainty={"level": "low", "basis": "signature audit"},
        ),
        "distractors": [
            _make_card(
                card_id="queue-dist1",
                project="k19-bench",
                author="Q30",
                claim="Average review document length is 1400 words.",
                mechanism="Submission template verbosity.",
                variables=[
                    {"name": "document_words", "unit": "words", "causal_role": "metric", "value": 1400},
                ],
                effect_direction="neutral",
                context={"run_id": "ops-4"},
                conditions=["standard template"],
                assumptions=["English manuscripts"],
                falsifier="Word count drops below 500.",
                evidence_refs=["ev-queue-d1"],
                uncertainty={"level": "low", "basis": "corpus count"},
            ),
        ],
    },
    {
        "family": "singular_value_sensitivity",
        "title": "Noisy reconstruction component + same component's small singular value",
        "card_a": _make_card(
            card_id="sv-a",
            project="k19-bench",
            author="Q07",
            claim="Noisy reconstruction component mode-3 suffers large output variance under tiny perturbations.",
            mechanism="Inverse reconstruction amplifies small input noise in mode-3.",
            variables=[
                {"name": "output_noise_variance", "unit": "ratio", "causal_role": "effect", "value": 48.0},
            ],
            effect_direction="negative",
            context={"component": "mode-3", "input_revision": "rev-4"},
            conditions=["unregularized least-squares solve"],
            assumptions=["additive Gaussian sensor noise"],
            falsifier="Output variance remains bounded under perturbation.",
            evidence_refs=["ev-sv-a1"],
            uncertainty={"level": "low", "basis": "Monte Carlo perturbation"},
        ),
        "positive_b": _make_card(
            card_id="sv-pos",
            project="k19-bench",
            author="Q19",
            claim="Matrix factorization exposes a near-zero singular value sigma=0.004 for basis axis mode-3.",
            mechanism="Near-null singular direction causes severe inverse ill-conditioning.",
            variables=[
                {"name": "singular_value_sigma", "unit": "1", "causal_role": "parameter", "value": 0.004},
            ],
            effect_direction="negative",
            context={"component": "mode-3", "input_revision": "rev-4"},
            conditions=["SVD of forward operator"],
            assumptions=["double-precision SVD"],
            falsifier="Singular value exceeds 0.2 after geometry check.",
            evidence_refs=["ev-sv-pos1"],
            uncertainty={"level": "low", "basis": "LAPACK SVD"},
        ),
        "hard_negative_b": _make_card(
            card_id="sv-neg",
            project="k19-bench",
            author="Q22",
            claim="Noisy reconstruction component has a small singular value 0.003 on a different input revision and component.",
            mechanism="Unrelated small singular value from an older revision and another component.",
            variables=[
                {"name": "singular_value_sigma", "unit": "1", "causal_role": "parameter", "value": 0.003},
            ],
            effect_direction="negative",
            context={"component": "mode-9", "input_revision": "rev-1"},
            conditions=["legacy forward operator"],
            assumptions=["old geometry"],
            falsifier="Revision rev-4 reproduces mode-9 spectrum.",
            evidence_refs=["ev-sv-neg1"],
            uncertainty={"level": "moderate", "basis": "historical archive"},
        ),
        "distractors": [
            _make_card(
                card_id="sv-dist1",
                project="k19-bench",
                author="Q30",
                claim="Input matrix serialization occupies 18 MB on local SSD.",
                mechanism="Float64 dense storage.",
                variables=[
                    {"name": "matrix_file_size", "unit": "MB", "causal_role": "metric", "value": 18},
                ],
                effect_direction="neutral",
                context={"component": "mode-3", "input_revision": "rev-4"},
                conditions=["uncompressed npy"],
                assumptions=["float64"],
                falsifier="Size differs from N*M*8 bytes.",
                evidence_refs=["ev-sv-d1"],
                uncertainty={"level": "low", "basis": "file stat"},
            ),
        ],
    },
    {
        "family": "cache_reuse_speedup",
        "title": "Measured speedup + higher cache hit rate only on repeated input",
        "card_a": _make_card(
            card_id="cache-a",
            project="k19-bench",
            author="Q07",
            claim="Measured execution speedup reaches 2.4x latency reduction on repeated-input batches.",
            mechanism="End-to-end query latency drops sharply when requests repeat prior keys.",
            variables=[
                {"name": "latency_speedup", "unit": "ratio", "causal_role": "effect", "value": 2.4},
            ],
            effect_direction="positive",
            context={"device_id": "gpu-node-1", "cache_enabled": True},
            conditions=["repeated input sequence"],
            assumptions=["fixed batch size"],
            falsifier="Speedup persists on strictly unique keys.",
            evidence_refs=["ev-cache-a1"],
            uncertainty={"level": "low", "basis": "warm benchmark"},
        ),
        "positive_b": _make_card(
            card_id="cache-pos",
            project="k19-bench",
            author="Q19",
            claim="Memoization lookup hit fraction climbs to 89% exclusively under recurring key streams.",
            mechanism="Associative table reuse bypasses recomputation for duplicate entries.",
            variables=[
                {"name": "memoization_hit_fraction", "unit": "%", "causal_role": "cause", "value": 89},
            ],
            effect_direction="positive",
            context={"device_id": "gpu-node-1", "cache_enabled": True},
            conditions=["recurring key stream"],
            assumptions=["deterministic key hashing"],
            falsifier="Hit fraction remains under 10% on recurring keys.",
            evidence_refs=["ev-cache-pos1"],
            uncertainty={"level": "low", "basis": "hardware counter"},
        ),
        "hard_negative_b": _make_card(
            card_id="cache-neg",
            project="k19-bench",
            author="Q22",
            claim="Higher cache hit rate telemetry was logged on repeated input from another device with candidate cache disabled.",
            mechanism="Unrelated cache counter from a different host while candidate cache was disabled.",
            variables=[
                {"name": "cache_hit_rate", "unit": "%", "causal_role": "cause", "value": 85},
            ],
            effect_direction="positive",
            context={"device_id": "cpu-node-9", "cache_enabled": False},
            conditions=["repeated input sequence", "candidate cache disabled"],
            assumptions=["OS page cache telemetry"],
            falsifier="Enabling candidate cache changes counter.",
            evidence_refs=["ev-cache-neg1"],
            uncertainty={"level": "low", "basis": "external node log"},
        ),
        "distractors": [
            _make_card(
                card_id="cache-dist1",
                project="k19-bench",
                author="Q30",
                claim="Host NIC bandwidth utilization remained below 12% during evaluation.",
                mechanism="Local IPC execution avoids network saturation.",
                variables=[
                    {"name": "nic_utilization", "unit": "%", "causal_role": "metric", "value": 12},
                ],
                effect_direction="neutral",
                context={"device_id": "gpu-node-1"},
                conditions=["local socket"],
                assumptions=["10 GbE NIC"],
                falsifier="NIC exceeds 80% utilization.",
                evidence_refs=["ev-cache-d1"],
                uncertainty={"level": "low", "basis": "ethtool stats"},
            ),
        ],
    },
]


def _evaluate_mode(
    cases: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    top_k: int,
) -> dict[str, Any]:
    total = len(cases)
    hits = 0
    top1_hits = 0
    returned_total = 0
    hard_negative_false_matches = 0
    misses_by_family: dict[str, list[str]] = {}
    by_family: dict[str, dict[str, Any]] = {}

    for case in cases:
        family = str(case["family"])
        card_a = case["card_a"]
        pos_b = case["positive_b"]
        neg_b = case["hard_negative_b"]
        distractors = list(case.get("distractors", []))

        pool = [card_a, pos_b, neg_b, *distractors]
        links = discover_links(pool, top_k=top_k, mode=mode)
        returned_total += len(links)

        pos_pair = {card_a["card_id"], pos_b["card_id"]}
        neg_pair = {card_a["card_id"], neg_b["card_id"]}

        found_pos = any(set(link["pair"]) == pos_pair for link in links)
        found_top1 = bool(links) and set(links[0]["pair"]) == pos_pair
        found_neg = any(set(link["pair"]) == neg_pair for link in links)

        if found_pos:
            hits += 1
        else:
            misses_by_family.setdefault(family, []).append(f"{card_a['card_id']}+{pos_b['card_id']}")
        if found_top1:
            top1_hits += 1
        if found_neg:
            hard_negative_false_matches += 1

        by_family[family] = {
            "found_positive": found_pos,
            "top1_positive": found_top1,
            "hard_negative_matched": found_neg,
            "returned_count": len(links),
            "top_pairs": [list(link["pair"]) for link in links],
            "top_scores": [link["score"] for link in links],
        }

    recall = round(hits / total, 4) if total else 0.0
    precision = round(hits / returned_total, 4) if returned_total else 0.0
    top1_accuracy = round(top1_hits / total, 4) if total else 0.0
    return {
        "mode": mode,
        "top_k": top_k,
        "total_cases": total,
        "hits": hits,
        "recall": recall,
        "precision": precision,
        "top1_accuracy": top1_accuracy,
        "misses_by_family": misses_by_family,
        "hard_negative_false_matches": hard_negative_false_matches,
        "by_family": by_family,
    }


def evaluate_connection_benchmark(
    cases: Sequence[Mapping[str, Any]] | None = None,
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate structural discovery vs lexical baseline on the Connection Test Set."""
    dataset = CONNECTION_BENCHMARK_CASES if cases is None else list(cases)
    structural = _evaluate_mode(dataset, mode="structural", top_k=top_k)
    lexical = _evaluate_mode(dataset, mode="lexical", top_k=top_k)

    comparison = {
        "recall_delta": round(structural["recall"] - lexical["recall"], 4),
        "precision_delta": round(structural["precision"] - lexical["precision"], 4),
        "top1_delta": round(structural["top1_accuracy"] - lexical["top1_accuracy"], 4),
        "hard_negative_delta": (
            lexical["hard_negative_false_matches"] - structural["hard_negative_false_matches"]
        ),
        "structural_outperforms_lexical": (
            structural["hard_negative_false_matches"] == 0
            and structural["recall"] >= lexical["recall"]
            and (
                structural["recall"] > lexical["recall"]
                or structural["precision"] > lexical["precision"]
                or structural["hard_negative_false_matches"] < lexical["hard_negative_false_matches"]
            )
        ),
    }

    return {
        "top_k": top_k,
        "total_cases": len(dataset),
        "recall": structural["recall"],
        "precision": structural["precision"],
        "misses_by_family": structural["misses_by_family"],
        "hard_negative_false_matches": structural["hard_negative_false_matches"],
        "by_family": structural["by_family"],
        "structural": structural,
        "lexical": lexical,
        "comparison": comparison,
    }
