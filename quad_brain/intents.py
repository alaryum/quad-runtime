"""Compact task-reply intents translated into QUAD's existing reducer fields.

This module is a boundary adapter only. It does not route messages, grant authority,
or execute actions; engine reducers and their validators remain authoritative.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


# Legacy structured form (still accepted). Agents are given the short plain contracts in plain.CONTRACTS.
TASK_CONTRACT = '''Return terse, factual JSON: {"status":"complete|partial|failed|blocked","summary":"...","evidence":[exact refs]}.
Optional `actions` (<=4): `{type:request_help,question,capabilities}`; `{type:propose,title,objective,required_capabilities,check_id,rationale}`; `{type:challenge,text,evidence}`; `{type:experiment,inputs,command,expected_outputs}`; `{type:fetch_context,refs XOR query,cursor?,limit?,offset?}`. Fetch: refs 1-32 exact strings (<=300 chars each), or exact query (1-300 chars); cursor 0-1000000000; limit 1-50; offset (bytes, one ref only) continues an oversized record at its next_offset. Keep the result. Legacy fields remain accepted.'''

_ACTION_KEYS = {
    "request_help": {"type", "question", "capabilities", "target_agent"},
    "propose": {"type", "title", "objective", "required_capabilities", "check_id", "rationale", "delegate_to", "team_hint"},
    "challenge": {"type", "text", "evidence"},
    "experiment": {"type", "inputs", "command", "expected_outputs"},
    "fetch_context": {"type", "refs", "cursor", "limit", "query", "offset"},
}
_DESTINATIONS = {
    "request_help": "help_request",
    "propose": "proposals",
    "challenge": "strategy_concern",
    "experiment": "experiment_job",
    "fetch_context": "fetch_context",
}
_STRING_LIMITS = {
    "question": 2000,
    "title": 240,
    "objective": 4000,
    "check_id": 160,
    "delegate_to": 160,
    "target_agent": 160,
    "rationale": 2000,
    "text": 3000,
}
_LIST_LIMITS = {"capabilities": 16, "required_capabilities": 16, "evidence": 16, "command": 32, "expected_outputs": 16}
_MAX_FETCH_REFS = 32
_MAX_FETCH_REF_LENGTH = 300
_MAX_FETCH_QUERY_LENGTH = 300
_MAX_FETCH_CURSOR = 1_000_000_000
_MAX_FETCH_LIMIT = 50


def normalize_team_hint(value: Any) -> dict[str, int]:
    """Validate advisory seat counts without turning them into capacity grants."""
    if not isinstance(value, Mapping) or len(value) > _LIST_LIMITS["required_capabilities"]:
        raise ValueError("team_hint must map up to 16 capabilities to positive seat counts")
    result: dict[str, int] = {}
    for capability, seats in value.items():
        if not isinstance(capability, str) or not capability.strip() or len(capability) > 120:
            raise ValueError("team_hint capability must be a non-empty short string")
        if isinstance(seats, bool) or not isinstance(seats, int) or seats < 1:
            raise ValueError("team_hint seat count must be a positive integer")
        result[capability.strip()] = seats
    return result


def normalize_task_reply(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Translate up to four compact actions into legacy reducer fields.

    Unknown action types/keys, malformed bounds, duplicate singleton intents, or
    mixing an intent with its legacy destination are rejected as ambiguous.
    All unrelated and legacy reply fields are preserved for engine validation.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("task reply must be a mapping")
    normalized = dict(payload)
    if "actions" not in payload:
        return normalized

    actions = payload["actions"]
    if not isinstance(actions, list) or len(actions) > 4:
        raise ValueError("actions must be a list of at most 4 items")

    mapped: dict[str, Any] = {}
    for index, action in enumerate(actions):
        if not isinstance(action, Mapping):
            raise ValueError(f"actions[{index}] must be an object")
        kind = action.get("type")
        if not isinstance(kind, str) or kind not in _ACTION_KEYS:
            raise ValueError(f"actions[{index}] has unsupported type {kind!r}")
        unknown = set(action) - _ACTION_KEYS[kind]
        if unknown:
            raise ValueError(f"actions[{index}] has unsupported fields: {', '.join(sorted(map(str, unknown)))}")
        destination = _DESTINATIONS[kind]
        if destination in payload or (destination in mapped and kind != "propose"):
            raise ValueError(f"ambiguous or duplicate task intent for {destination}")

        body = {key: value for key, value in action.items() if key != "type"}
        for key, limit in _STRING_LIMITS.items():
            if key in body:
                value = body[key]
                if not isinstance(value, str) or len(value) > limit:
                    raise ValueError(f"actions[{index}].{key} must be a string of at most {limit} characters")
        for key, limit in _LIST_LIMITS.items():
            if key in body:
                value = body[key]
                if not isinstance(value, list) or len(value) > limit:
                    raise ValueError(f"actions[{index}].{key} must be a list of at most {limit} items")

        if kind == "request_help":
            if not body.get("question"):
                raise ValueError(f"actions[{index}].question is required")
            if "target_agent" in body and not body["target_agent"].strip():
                raise ValueError(f"actions[{index}].target_agent must be non-empty")
            if "capabilities" in body and any(not isinstance(v, str) or len(v) > 120 for v in body["capabilities"]):
                raise ValueError(f"actions[{index}].capabilities must contain short strings")
        elif kind == "propose":
            if not body.get("title") or not body.get("objective"):
                raise ValueError(f"actions[{index}] propose requires title and objective")
            if "required_capabilities" in body and any(not isinstance(v, str) or len(v) > 120 for v in body["required_capabilities"]):
                raise ValueError(f"actions[{index}].required_capabilities must contain short strings")
            if "team_hint" in body:
                body["team_hint"] = normalize_team_hint(body["team_hint"])
        elif kind == "challenge":
            if not body.get("text"):
                raise ValueError(f"actions[{index}].text is required")
            if "evidence" in body and any(
                (isinstance(v, str) and len(v) > 1000) or (not isinstance(v, str) and not (
                    isinstance(v, Mapping) and len(v) <= 8
                    and all(isinstance(k, str) and isinstance(value, str) and len(value) <= 500 for k, value in v.items())
                ))
                for v in body["evidence"]
            ):
                raise ValueError(f"actions[{index}].evidence entries must be references")
        elif kind == "experiment":
            if not isinstance(body.get("inputs"), Mapping) or not body.get("command") or not body.get("expected_outputs"):
                raise ValueError(f"actions[{index}] experiment requires inputs, command, and expected_outputs")
            if len(body["inputs"]) > 32:
                raise ValueError(f"actions[{index}].inputs must have at most 32 fields")
            try:
                encoded_inputs = json.dumps(body["inputs"], ensure_ascii=False, separators=(",", ":"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"actions[{index}].inputs must contain JSON-compatible data") from exc
            if len(encoded_inputs) > 8000:
                raise ValueError(f"actions[{index}].inputs must be at most 8000 encoded characters")
            if any(not isinstance(v, str) or len(v) > 1000 for v in body["command"]):
                raise ValueError(f"actions[{index}].command must contain short strings")
            if any(not isinstance(v, str) or len(v) > 500 for v in body["expected_outputs"]):
                raise ValueError(f"actions[{index}].expected_outputs must contain short strings")
        elif kind == "fetch_context":
            if ("refs" in body) == ("query" in body):
                raise ValueError(f"actions[{index}] fetch_context requires exactly one of refs or query")
            if "refs" in body:
                refs = body["refs"]
                if not isinstance(refs, list) or not 1 <= len(refs) <= _MAX_FETCH_REFS:
                    raise ValueError(f"actions[{index}].refs must be a list of 1 to {_MAX_FETCH_REFS} items")
                if any(not isinstance(ref, str) or not ref or len(ref) > _MAX_FETCH_REF_LENGTH for ref in refs):
                    raise ValueError(f"actions[{index}].refs must contain exact non-empty strings of at most {_MAX_FETCH_REF_LENGTH} characters")
                # Preserve spelling and order; only exact duplicate strings collapse.
                body["refs"] = list(dict.fromkeys(refs))
            if "cursor" in body:
                cursor = body["cursor"]
                if isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor <= _MAX_FETCH_CURSOR:
                    raise ValueError(f"actions[{index}].cursor must be an integer from 0 to {_MAX_FETCH_CURSOR}")
            if "limit" in body:
                limit = body["limit"]
                if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= _MAX_FETCH_LIMIT:
                    raise ValueError(f"actions[{index}].limit must be an integer from 1 to {_MAX_FETCH_LIMIT}")
            if "offset" in body:
                offset = body["offset"]
                if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= _MAX_FETCH_CURSOR:
                    raise ValueError(f"actions[{index}].offset must be an integer from 0 to {_MAX_FETCH_CURSOR}")
                if offset and len(body.get("refs") or []) != 1:
                    raise ValueError(f"actions[{index}].offset needs exactly one ref")
            if "query" in body:
                query = body["query"]
                if not isinstance(query, str) or not query.strip() or len(query) > _MAX_FETCH_QUERY_LENGTH:
                    raise ValueError(f"actions[{index}].query must be a non-empty exact string of at most {_MAX_FETCH_QUERY_LENGTH} characters")
        if kind == "propose":
            mapped.setdefault(destination, []).append(body)
        else:
            mapped[destination] = body

    normalized.pop("actions", None)
    normalized.update(mapped)
    return normalized
