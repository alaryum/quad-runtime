"""Deterministic inter-model wire envelope, batching, and strict reply parsing.

Stdlib-only, I/O-free protocol utilities aligned with QUAD's messaging and
recovery specification (Fabric 5,000 / 16,000 character bounds, per-item
delivery/attempt/hash preservation, echoed-prompt rejection, and single-turn
ACK + result batching).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .plain import _fence_match, _is_closing_fence, _unique_json_object

PROTOCOL_VERSION = 1
MAX_ITEM_CHARS = 5000
MAX_BATCH_CHARS = 16000

VALID_OUT_STATUSES = frozenset({"done", "partial", "blocked", "failed"})

_ENVELOPE_HEADER = "QUAD-ENVELOPE v1"
# The lean wire's closing instruction. An exact copy outside quotations and fences can
# mark an echoed prompt; a literal example inside evidence cannot.
_LEAN_INSTRUCTION = "End your reply with this line: "
_BATCH_HEADER = "QUAD-BATCH v1"
_OUT_HEADER = "QUAD-OUT v1"
_PAYLOAD_BEGIN = "---PAYLOAD-BEGIN---"
_PAYLOAD_END = "---PAYLOAD-END---"
_PAYLOAD_ESCAPE_NOTE = "For source lines starting with a backslash, remove exactly one leading backslash."
_OUT_END = "---QUAD-OUT-END---"
_END_PREFIX = "QUAD-END:"
_HEADER_SAFE_RE = re.compile(r"^[^\r\n\x00]+$")
_MARKER_RE = re.compile(r"^[^\s\x00]{1,128}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_header_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    cleaned = value.strip()
    if not _HEADER_SAFE_RE.fullmatch(cleaned):
        raise ValueError(f"{name} must not contain newlines or control characters")
    return cleaned


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _normalize_ack_ids(value: Sequence[str] | None, field: str = "ack_delivery_ids") -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be a list of delivery IDs")
    seen: dict[str, None] = {}
    for item in value:
        cleaned = _require_header_text(item, f"{field} item")
        if "," in cleaned:
            raise ValueError(f"{field} item must not contain commas: {cleaned!r}")
        seen[cleaned] = None
    return list(seen.keys())


def _normalize_marker(marker: str | None, *, fallback_seed: str) -> str:
    if marker is None:
        digest = hashlib.sha256(fallback_seed.encode("utf-8")).hexdigest()[:16]
        return f"Q-{digest}"
    if not isinstance(marker, str) or not _MARKER_RE.fullmatch(marker):
        raise ValueError("marker must be a non-empty token without whitespace (max 128 chars)")
    return marker


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _encode_payload(payload: str) -> tuple[str, bool]:
    """Protect structural lines without changing their content or line endings."""
    delimiters = {_ENVELOPE_HEADER, _BATCH_HEADER, _OUT_HEADER, "QUAD-OUT", _OUT_END,
                  _PAYLOAD_BEGIN, _PAYLOAD_END, "---BATCH-END---", _PAYLOAD_ESCAPE_NOTE}
    prefixes = (_END_PREFIX, "REPLY-INSTRUCTION:", _LEAN_INSTRUCTION + _END_PREFIX,
                "---BATCH-ITEM ", "QUAD-OUT:", "QUAD-OUT v1:")
    encoded = []
    escaped = False
    for line in payload.splitlines(keepends=True):
        stripped = line.strip()
        structural = stripped in delimiters or stripped.startswith(prefixes)
        escaped |= structural
        encoded.append("\\" + line if structural or line.startswith("\\") else line)
    return ("".join(encoded), True) if escaped else (payload, False)


def _reply_instruction(marker: str, compact: bool) -> str:
    if compact:
        return ("REPLY-INSTRUCTION: Brief decision, differences, evidence refs; no repeated context. "
                f"End with standalone `{_END_PREFIX}{marker}`.")
    return f"REPLY-INSTRUCTION: End your reply with a standalone final line `{_END_PREFIX}{marker}`"


def decode_envelope_payload(wire_text: str, *, content_sha256: str, marker: str) -> str:
    """Recover the exact payload from a single envelope and verify its original UTF-8 hash."""
    clean_marker = _normalize_marker(marker, fallback_seed="")
    if wire_text.startswith(_ENVELOPE_HEADER + "\n"):
        header, start, remainder = wire_text.partition(f"\n{_PAYLOAD_BEGIN}\n")
        payload, end, instruction = remainder.rpartition(f"\n{_PAYLOAD_END}\n")
        headers = header.split("\n")
        if (not start or not end or instruction not in {_reply_instruction(clean_marker, True),
                                                       _reply_instruction(clean_marker, False)}
                or f"marker: {clean_marker}" not in headers or f"content_sha256: {content_sha256}" not in headers):
            raise ValueError("wire envelope framing or metadata does not match the expected payload")
        escaped = _PAYLOAD_ESCAPE_NOTE in headers
    else:
        footer = f"\n\n{_LEAN_INSTRUCTION}{_END_PREFIX}{clean_marker}"
        if not wire_text.endswith(footer):
            raise ValueError("lean envelope is missing its expected closing instruction")
        payload = wire_text[:-len(footer)]
        note = _PAYLOAD_ESCAPE_NOTE + "\n"
        escaped = payload.startswith(note)
        if escaped:
            payload = payload[len(note):]

    decoded = ("".join(line[1:] if line.startswith("\\") else line for line in payload.splitlines(keepends=True))
               if escaped else payload)
    if _encode_payload(decoded) != (payload, escaped):
        raise ValueError("wire envelope payload escapes are not canonical")
    if hashlib.sha256(decoded.encode("utf-8")).hexdigest() != content_sha256:
        raise ValueError("decoded payload SHA-256 does not match its original UTF-8 bytes")
    return decoded


def build_envelope(
    *,
    project: str,
    objective_revision: int,
    sender: str,
    recipient: str,
    endpoint_generation: int,
    delivery_id: str,
    attempt_id: str,
    payload_text: str,
    marker: str | None = None,
    ack_delivery_ids: list[str] | None = None,
    max_payload_chars: int | None = MAX_ITEM_CHARS,
    trace_id: str | None = None,
    causation_id: str | None = None,
    compact: bool = False,
    lean: bool = False,
) -> dict[str, Any]:
    """Build one deterministic QUAD wire envelope with SHA-256 content hash.

    ``lean=True`` shows the model only the payload and one closing line to end with: the
    correlation metadata (project, generation, delivery, hashes) stays in this envelope dict
    and the durable dispatch record, which is where every consumer reads it. Reply
    verification needs only the marker, so nothing is lost and the model reads no protocol.

    ``max_payload_chars`` is the route's provider message limit (default: the chat/Fabric
    item limit); ``None`` means the route has no provider limit (local CLI agents).

    ``compact=True`` opts into a short, universal model-output instruction. It does not
    abbreviate protocol headers or remove machine metadata. Existing callers retain the
    v1 wire rendering by default. Engine workers can opt in by passing ``compact=True``
    to this function when they construct an active Brain dispatch.

    Enforces ``len(payload_text) <= MAX_ITEM_CHARS`` so oversized outputs are
    stored once in ``ArtifactStore`` and referenced by a short SHA-256 pointer.
    """
    clean_project = _require_header_text(project, "project")
    clean_rev = _require_nonnegative_int(objective_revision, "objective_revision")
    clean_sender = _require_header_text(sender, "sender")
    clean_recipient = _require_header_text(recipient, "recipient")
    clean_gen = _require_positive_int(endpoint_generation, "endpoint_generation")
    clean_delivery = _require_header_text(delivery_id, "delivery_id")
    clean_attempt = _require_header_text(attempt_id, "attempt_id")
    if not isinstance(payload_text, str):
        raise ValueError("payload_text must be a string")
    if not isinstance(compact, bool):
        raise ValueError("compact must be a bool")
    if max_payload_chars is not None and len(payload_text) > max_payload_chars:
        raise ValueError(
            f"payload_text length {len(payload_text)} exceeds the route limit ({max_payload_chars}); "
            "store original bytes in ArtifactStore and send a short SHA-256 reference instead"
        )
    acks = _normalize_ack_ids(ack_delivery_ids)

    safe_payload, escaped = _encode_payload(payload_text)

    content_sha256 = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
    seed = f"{clean_project}|{clean_rev}|{clean_sender}|{clean_recipient}|{clean_gen}|{clean_delivery}|{clean_attempt}|{content_sha256}"
    clean_marker = _normalize_marker(marker, fallback_seed=seed)

    header_lines = [
        _ENVELOPE_HEADER,
        f"project: {clean_project}",
        f"objective_revision: {clean_rev}",
        f"sender: {clean_sender}",
        f"recipient: {clean_recipient}",
        f"generation: {clean_gen}",
        f"delivery_id: {clean_delivery}",
        f"attempt_id: {clean_attempt}",
        f"content_sha256: {content_sha256}",
    ]
    if trace_id:
        header_lines.append(f"trace_id: {_require_header_text(trace_id, 'trace_id')}")
    if causation_id:
        header_lines.append(f"causation_id: {_require_header_text(causation_id, 'causation_id')}")
    if acks:
        header_lines.append(f"ack_deliveries: {','.join(acks)}")
    header_lines.append(f"marker: {clean_marker}")
    if escaped:
        header_lines.append(_PAYLOAD_ESCAPE_NOTE)
    header_lines.append(_PAYLOAD_BEGIN)

    footer = f"\n{_PAYLOAD_END}\n{_reply_instruction(clean_marker, compact)}"
    wire_text = "\n".join(header_lines) + "\n" + safe_payload + footer
    if lean:
        prefix = _PAYLOAD_ESCAPE_NOTE + "\n" if escaped else ""
        wire_text = f"{prefix}{safe_payload}\n\n{_LEAN_INSTRUCTION}{_END_PREFIX}{clean_marker}"

    if escaped and max_payload_chars is not None:
        bounded_chars = len(wire_text) if lean else len(safe_payload) + len(_PAYLOAD_ESCAPE_NOTE) + 1
        if bounded_chars > max_payload_chars:
            raise ValueError(f"escaped payload exceeds the route limit ({max_payload_chars}); "
                             "store original bytes in ArtifactStore and send a short SHA-256 reference instead")
    decode_envelope_payload(wire_text, content_sha256=content_sha256, marker=clean_marker)

    return {
        "version": PROTOCOL_VERSION,
        "project": clean_project,
        "objective_revision": clean_rev,
        "sender": clean_sender,
        "recipient": clean_recipient,
        "endpoint_generation": clean_gen,
        "delivery_id": clean_delivery,
        "attempt_id": clean_attempt,
        "trace_id": _require_header_text(trace_id, "trace_id") if trace_id else None,
        "causation_id": _require_header_text(causation_id, "causation_id") if causation_id else None,
        "content_sha256": content_sha256,
        "marker": clean_marker,
        "ack_delivery_ids": acks,
        "payload_text": payload_text,
        "payload_chars": len(payload_text),
        "payload_utf8_bytes": len(payload_text.encode("utf-8")),
        "payload_escaped": escaped,
        "wire_text": wire_text,
        "wire_chars": len(wire_text),
        "wire_utf8_bytes": len(wire_text.encode("utf-8")),
        "render_mode": "lean" if lean else ("compact" if compact else "v1"),
    }


def _optional_header_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return _require_header_text(value, name)


def _validate_envelope_dict(env: Any) -> dict[str, Any]:
    if not isinstance(env, Mapping):
        raise ValueError("each envelope must be a mapping returned by build_envelope")
    project = _require_header_text(env.get("project"), "envelope.project")
    recipient = _require_header_text(env.get("recipient"), "envelope.recipient")
    sender = _require_header_text(env.get("sender"), "envelope.sender")
    generation = _require_positive_int(env.get("endpoint_generation"), "envelope.endpoint_generation")
    objective_revision = _require_nonnegative_int(env.get("objective_revision"), "envelope.objective_revision")
    delivery_id = _require_header_text(env.get("delivery_id"), "envelope.delivery_id")
    attempt_id = _require_header_text(env.get("attempt_id"), "envelope.attempt_id")
    content_sha256 = env.get("content_sha256")
    if not isinstance(content_sha256, str) or not _SHA256_RE.fullmatch(content_sha256):
        raise ValueError("envelope.content_sha256 must be a 64-char lowercase hex digest")
    marker = _normalize_marker(env.get("marker"), fallback_seed=f"{project}|{delivery_id}|{attempt_id}")
    wire_text = env.get("wire_text")
    if not isinstance(wire_text, str) or not wire_text:
        raise ValueError("envelope.wire_text must be a non-empty string")
    acks = _normalize_ack_ids(env.get("ack_delivery_ids", []))
    return {
        "project": project,
        "objective_revision": objective_revision,
        "sender": sender,
        "recipient": recipient,
        "endpoint_generation": generation,
        "delivery_id": delivery_id,
        "attempt_id": attempt_id,
        "trace_id": _optional_header_text(env.get("trace_id"), "envelope.trace_id"),
        "causation_id": _optional_header_text(env.get("causation_id"), "envelope.causation_id"),
        "content_sha256": content_sha256,
        "marker": marker,
        "ack_delivery_ids": acks,
        "wire_text": wire_text,
    }


def _render_batch_wire(items: list[dict[str, Any]]) -> str:
    if len(items) == 1:
        return items[0]["wire_text"]
    first = items[0]
    delivery_ids = ",".join(item["delivery_id"] for item in items)
    header = [
        _BATCH_HEADER,
        f"project: {first['project']}",
        f"recipient: {first['recipient']}",
        f"generation: {first['endpoint_generation']}",
        f"item_count: {len(items)}",
        f"delivery_ids: {delivery_ids}",
    ]
    parts = ["\n".join(header)]
    for idx, item in enumerate(items, start=1):
        parts.append(
            f"---BATCH-ITEM {idx}/{len(items)} "
            f"delivery_id={item['delivery_id']} "
            f"attempt_id={item['attempt_id']} "
            f"content_sha256={item['content_sha256']}---\n"
            f"{item['wire_text']}"
        )
    parts.append("---BATCH-END---")
    return "\n".join(parts)


def _finalize_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    wire_text = _render_batch_wire(items)
    first = items[0]
    seed = "|".join(
        f"{item['delivery_id']}:{item['attempt_id']}:{item['content_sha256']}"
        for item in items
    )
    batch_id = f"batch-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"
    return {
        "version": PROTOCOL_VERSION,
        "batch_id": batch_id,
        "project": first["project"],
        "recipient": first["recipient"],
        "endpoint_generation": first["endpoint_generation"],
        "item_count": len(items),
        "delivery_ids": [item["delivery_id"] for item in items],
        "attempt_ids": [item["attempt_id"] for item in items],
        "content_sha256s": [item["content_sha256"] for item in items],
        "items": [
            {
                "delivery_id": item["delivery_id"],
                "attempt_id": item["attempt_id"],
                "sender": item["sender"],
                "objective_revision": item["objective_revision"],
                "trace_id": item["trace_id"],
                "causation_id": item["causation_id"],
                "content_sha256": item["content_sha256"],
                "marker": item["marker"],
                "ack_delivery_ids": list(item["ack_delivery_ids"]),
            }
            for item in items
        ],
        "wire_text": wire_text,
        "wire_chars": len(wire_text),
        "wire_utf8_bytes": len(wire_text.encode("utf-8")),
    }


def coalesce_envelopes(
    envelopes: list[dict[str, Any]],
    *,
    max_batch_chars: int = MAX_BATCH_CHARS,
) -> list[dict[str, Any]]:
    """Batch compatible envelopes sharing ``(project, recipient, endpoint_generation)``.

    Preserves every item's ``delivery_id``, ``attempt_id``, and ``content_sha256``,
    never merges different recipients, projects, or generations, and guarantees
    each returned batch's ``wire_text`` fits within ``max_batch_chars``.
    """
    limit = _require_positive_int(max_batch_chars, "max_batch_chars")
    if not isinstance(envelopes, list):
        raise ValueError("envelopes must be a list")
    if not envelopes:
        return []

    validated = [_validate_envelope_dict(env) for env in envelopes]
    for env in validated:
        if len(env["wire_text"]) > limit:
            raise ValueError(
                f"single envelope {env['delivery_id']} ({len(env['wire_text'])} chars) "
                f"exceeds max_batch_chars ({limit})"
            )

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    group_order: list[tuple[str, str, int]] = []
    for env in validated:
        key = (env["project"], env["recipient"], env["endpoint_generation"])
        if key not in grouped:
            grouped[key] = []
            group_order.append(key)
        grouped[key].append(env)

    batches: list[dict[str, Any]] = []
    for key in group_order:
        current: list[dict[str, Any]] = []
        for env in grouped[key]:
            candidate = [*current, env]
            if current and len(_render_batch_wire(candidate)) > limit:
                batches.append(_finalize_batch(current))
                current = [env]
            else:
                current = candidate
        if current:
            batches.append(_finalize_batch(current))
    return batches


def batch_ack_with_result(
    *,
    delivery_id: str,
    result_summary: str,
    status: str = "done",
    evidence_refs: list[dict[str, Any]] | None = None,
    ack_delivery_ids: list[str] | None = None,
    marker: str,
    next_action: str | None = None,
    help_request: dict[str, Any] | None = None,
    card: dict[str, Any] | None = None,
    project: str | None = None,
    generation: int | None = None,
) -> str:
    """Render a compact structured ``QUAD-OUT`` block combining ACK + result in one turn."""
    clean_delivery = _require_header_text(delivery_id, "delivery_id")
    if not isinstance(result_summary, str) or not result_summary.strip():
        raise ValueError("result_summary must be a non-empty string")
    if not isinstance(status, str) or status not in VALID_OUT_STATUSES:
        raise ValueError(f"status must be one of {sorted(VALID_OUT_STATUSES)}")
    clean_marker = _normalize_marker(marker, fallback_seed=clean_delivery)

    combined_acks = _normalize_ack_ids([clean_delivery, *(ack_delivery_ids or [])])

    if evidence_refs is not None:
        if not isinstance(evidence_refs, list) or any(not isinstance(ref, Mapping) for ref in evidence_refs):
            raise ValueError("evidence_refs must be a list of objects")
    if help_request is not None and not isinstance(help_request, Mapping):
        raise ValueError("help_request must be a mapping")
    if card is not None and not isinstance(card, Mapping):
        raise ValueError("card must be a mapping")

    lines = [
        _OUT_HEADER,
        f"delivery_id: {clean_delivery}",
    ]
    if project is not None:
        lines.append(f"project: {_require_header_text(project, 'project')}")
    if generation is not None:
        lines.append(f"generation: {_require_positive_int(generation, 'generation')}")
    lines.append(f"status: {status}")
    lines.append(f"ack_deliveries: {','.join(combined_acks)}")
    # Encode summary safely on one line (JSON-string if multiline so round-trip is exact).
    summary_text = result_summary.strip()
    if "\n" in summary_text or "\r" in summary_text:
        lines.append(f"summary_json: {_canonical_json(summary_text)}")
    else:
        lines.append(f"summary: {summary_text}")
    if next_action is not None:
        clean_next = next_action.strip()
        if clean_next:
            if "\n" in clean_next or "\r" in clean_next:
                lines.append(f"next_action_json: {_canonical_json(clean_next)}")
            else:
                lines.append(f"next_action: {clean_next}")
    if evidence_refs is not None:
        lines.append(f"evidence_refs: {_canonical_json([dict(ref) for ref in evidence_refs])}")
    if help_request is not None:
        lines.append(f"help_request: {_canonical_json(dict(help_request))}")
    if card is not None:
        lines.append(f"card: {_canonical_json(dict(card))}")
    lines.append(_OUT_END)
    lines.append(f"{_END_PREFIX}{clean_marker}")
    return "\n".join(lines)


def _classify_reply_lines(raw_lines: list[str], marker: str) -> tuple[list[tuple[int, str]], bool]:
    """Remove recognized prompt echoes while preserving quoted and fenced evidence."""
    active: list[tuple[int, str]] = []
    end_line = f"{_END_PREFIX}{marker}"
    lean_footer = f"{_LEAN_INSTRUCTION}{end_line}"
    echo_until = -1
    fence = None
    for idx, line in enumerate(raw_lines):
        if fence is not None:
            if _is_closing_fence(line, *fence):
                fence = None
            continue
        opening = _fence_match(line)
        if opening is not None:
            fence = opening[:2]
        elif line.strip() == lean_footer:
            echo_until = idx
    saw_echoed = echo_until >= 0

    in_envelope = False
    in_payload = False
    in_batch = False
    fence = None
    quoted: list[tuple[int, str]] = []

    def flush_quote() -> None:
        nonlocal saw_echoed
        if not quoted:
            return
        contents = [line.strip().lstrip("> \t") for _, line in quoted]
        if lean_footer in contents or (
            any(line in {_ENVELOPE_HEADER, _BATCH_HEADER} for line in contents)
            and any(line == f"marker: {marker}" or (line.startswith("REPLY-INSTRUCTION:") and end_line in line)
                    for line in contents)
        ):
            saw_echoed = True
        else:
            for item, content in zip(quoted, contents):
                if content.startswith(_END_PREFIX):
                    saw_echoed = True
                else:
                    active.append(item)
        quoted.clear()

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()

        if idx <= echo_until:
            continue

        if fence is not None:
            active.append((idx, line))
            if _is_closing_fence(line, *fence):
                fence = None
            continue

        if stripped.startswith(">") and not (in_batch or in_envelope):
            quoted.append((idx, line))
            continue
        flush_quote()

        if stripped == _BATCH_HEADER:
            in_batch = True
            saw_echoed = True
            continue
        if in_batch:
            saw_echoed = True
            if stripped == "---BATCH-END---":
                in_batch = False
            continue

        if stripped == _ENVELOPE_HEADER:
            in_envelope = True
            in_payload = False
            saw_echoed = True
            continue

        if in_envelope:
            saw_echoed = True
            if stripped == _PAYLOAD_BEGIN:
                in_payload = True
                continue
            if stripped == _PAYLOAD_END:
                in_payload = False
                continue
            if not in_payload and stripped.startswith("REPLY-INSTRUCTION:"):
                in_envelope = False
                continue
            if not in_payload and stripped.startswith(_OUT_HEADER):
                # Model immediately began QUAD-OUT after echoing headers without REPLY-INSTRUCTION
                in_envelope = False
                active.append((idx, line))
                continue
            continue

        # Even outside a full QUAD-ENVELOPE block, standalone echoed instruction/header lines
        # cannot count as a genuine completion marker.
        opening = _fence_match(line)
        if opening is not None:
            fence = opening[:2]
        elif stripped.startswith("REPLY-INSTRUCTION:") and end_line in stripped:
            saw_echoed = True
            continue

        active.append((idx, line))

    flush_quote()
    return active, saw_echoed


def _parse_quad_out(block_lines: list[str]) -> tuple[dict[str, Any] | None, str | None]:
    """Parse key-value lines (or JSON body) inside a QUAD-OUT block."""
    if not block_lines:
        return None, "malformed_quad_out: empty QUAD-OUT block"

    joined = "\n".join(block_lines).strip()
    if joined.startswith("{"):
        try:
            data = json.loads(joined, object_pairs_hook=_unique_json_object)
        except ValueError as exc:
            return None, f"malformed_quad_out: invalid JSON body ({exc})"
        if not isinstance(data, dict):
            return None, "malformed_quad_out: JSON body must be an object"
        return data, None

    parsed: dict[str, Any] = {}
    for raw_line in block_lines:
        line = raw_line.strip()
        if not line:
            continue
        if ":" not in line:
            return None, f"malformed_quad_out: expected 'key: value' line, got {line!r}"
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if not key:
            return None, f"malformed_quad_out: empty key in line {line!r}"
        if key in parsed:
            return None, f"malformed_quad_out: duplicate key {key!r}"
        parsed[key] = val
    return parsed, None


def _parse_json_field(
    raw: Any,
    field: str,
    expected_type: type,
    *,
    force_decode_str: bool = False,
) -> tuple[Any, str | None]:
    if not force_decode_str and isinstance(raw, expected_type):
        return raw, None
    if not isinstance(raw, str):
        return None, f"malformed_quad_out: {field} must be {expected_type.__name__}"
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"malformed_quad_out: {field} is not valid JSON ({exc.msg})"
    if not isinstance(value, expected_type):
        return None, f"malformed_quad_out: {field} must decode to {expected_type.__name__}"
    return value, None


def _parse_ack_field(raw: Any) -> tuple[list[str], str | None]:
    if raw is None or raw == "":
        return [], None
    if isinstance(raw, list):
        if any(not isinstance(item, str) or not item.strip() for item in raw):
            return [], "malformed_quad_out: ack_deliveries list must contain non-empty strings"
        return list(dict.fromkeys(item.strip() for item in raw)), None
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("["):
            parsed, err = _parse_json_field(stripped, "ack_deliveries", list)
            if err:
                return [], err
            if any(not isinstance(item, str) or not item.strip() for item in parsed):
                return [], "malformed_quad_out: ack_deliveries list must contain non-empty strings"
            return list(dict.fromkeys(item.strip() for item in parsed)), None
        items = [part.strip() for part in stripped.split(",") if part.strip()]
        return list(dict.fromkeys(items)), None
    return [], "malformed_quad_out: invalid ack_deliveries format"


def parse_reply(
    raw_text: str,
    *,
    expected_project: str,
    expected_generation: int,
    expected_delivery_id: str,
    expected_marker: str,
    expected_role: str = "assistant",
    source_role: str = "assistant",
    clipped: bool = False,
) -> dict[str, Any]:
    """Strictly verify a reply and extract optional structured ``QUAD-OUT`` fields.

    Rejects wrong source role, clipped responses, echoed prompt/envelope markers,
    missing or stale markers, and mismatched project/generation/delivery metadata.
    """
    clean_project = _require_header_text(expected_project, "expected_project")
    clean_gen = _require_positive_int(expected_generation, "expected_generation")
    clean_delivery = _require_header_text(expected_delivery_id, "expected_delivery_id")
    clean_marker = _normalize_marker(expected_marker, fallback_seed=clean_delivery)
    clean_expected_role = _require_header_text(expected_role, "expected_role")
    clean_source_role = source_role.strip() if isinstance(source_role, str) else ""

    base: dict[str, Any] = {
        "valid": False,
        "reason": None,
        "project": clean_project,
        "generation": clean_gen,
        "delivery_id": clean_delivery,
        "marker": clean_marker,
        "source_role": clean_source_role,
        "body_text": "",
        "has_quad_out": False,
        "status": None,
        "summary": None,
        "evidence_refs": [],
        "next_action": None,
        "ack_deliveries": [],
        "help_request": None,
        "card": None,
    }

    def fail(reason: str) -> dict[str, Any]:
        return {**base, "valid": False, "reason": reason}

    if clean_source_role != clean_expected_role:
        return fail(f"role_mismatch: expected {clean_expected_role!r}, got {clean_source_role!r}")

    if clipped:
        return fail("clipped_reply: response was truncated or clipped before completion")

    if not isinstance(raw_text, str) or not raw_text.strip():
        return fail("empty_reply: reply text is empty")

    raw_lines = raw_text.splitlines()
    active_lines, saw_echoed = _classify_reply_lines(raw_lines, clean_marker)

    expected_end_line = f"{_END_PREFIX}{clean_marker}"
    matched_marker_pos: int | None = None
    other_markers: list[str] = []

    fence = None
    matches = 0
    for pos, (_, line) in enumerate(active_lines):
        stripped = line.strip()
        if fence is not None:
            if _is_closing_fence(line, *fence):
                fence = None
            continue
        opening = _fence_match(line)
        if opening is not None:
            fence = opening[:2]
            continue
        if stripped == expected_end_line:
            matched_marker_pos = pos
            matches += 1
        elif stripped.startswith(_END_PREFIX):
            found = stripped[len(_END_PREFIX):].strip()
            if found:
                other_markers.append(found)

    if matches > 1:
        # Two completions in one reply: which answer is meant is ambiguous, so neither is taken.
        return fail(f"multiple_markers: the completion line `{expected_end_line}` appears {matches} times")

    if matched_marker_pos is None:
        if other_markers:
            return fail(
                f"stale_or_mismatched_marker: expected {clean_marker!r}, found {other_markers[-1]!r}"
            )
        # Check if expected marker appeared inside echoed/quoted content or inline header.
        if clean_marker in raw_text:
            if saw_echoed or f"marker: {clean_marker}" in raw_text or f"REPLY-INSTRUCTION:" in raw_text:
                return fail(
                    "echoed_prompt_marker: expected marker appeared only inside echoed or quoted prompt content"
                )
            return fail(
                f"improper_marker_format: expected standalone line `{expected_end_line}`"
            )
        return fail(f"missing_marker: expected standalone line `{expected_end_line}`")

    raw_marker_pos = active_lines[matched_marker_pos][0]
    if any(line.strip() for line in raw_lines[raw_marker_pos + 1:]):
        return fail("nonterminal_marker: nonempty content follows the completion line")

    # Content before the matched completion marker (excluding echoed prompt blocks).
    content_lines = [line for _, line in active_lines[:matched_marker_pos]]
    body_text = "\n".join(content_lines).strip()
    if not body_text:
        if saw_echoed:
            return fail("echoed_prompt_only: reply contained only echoed prompt and bare marker")
        return fail("empty_reply_body: no reply content preceded completion marker")

    result = {**base, "body_text": body_text}

    # Check if a structured QUAD-OUT block is present in content_lines.
    out_start: int | None = None
    out_end: int | None = None
    fence = None
    for idx, line in enumerate(content_lines):
        stripped = line.strip()
        if fence is not None:
            if _is_closing_fence(line, *fence):
                fence = None
            continue
        opening = _fence_match(line)
        if opening is not None:
            fence = opening[:2]
            continue
        if stripped in {_OUT_HEADER, "QUAD-OUT"}:
            if out_start is not None:
                return fail("multiple_quad_out_blocks")
            out_start = idx
        elif out_start is not None and stripped == _OUT_END:
            out_end = idx

    if out_start is not None:
        block_slice = content_lines[out_start + 1 : out_end] if out_end is not None else content_lines[out_start + 1 :]
        parsed, err = _parse_quad_out(block_slice)
        if err is not None or parsed is None:
            return fail(err or "malformed_quad_out")

        # Verify declared identity/routing metadata if present.
        if "project" in parsed and str(parsed["project"]).strip() != clean_project:
            return fail(
                f"project_mismatch: expected {clean_project!r}, got {parsed['project']!r}"
            )
        if "generation" in parsed:
            raw_gen = parsed["generation"]
            try:
                parsed_gen = int(raw_gen) if not isinstance(raw_gen, bool) else -1
            except (TypeError, ValueError):
                return fail(f"malformed_quad_out: invalid generation {raw_gen!r}")
            if parsed_gen != clean_gen:
                return fail(
                    f"generation_mismatch: expected {clean_gen}, got {parsed_gen}"
                )
        if "delivery_id" in parsed and str(parsed["delivery_id"]).strip() != clean_delivery:
            return fail(
                f"delivery_id_mismatch: expected {clean_delivery!r}, got {parsed['delivery_id']!r}"
            )

        status = parsed.get("status")
        if status is not None:
            status_str = str(status).strip()
            if status_str not in VALID_OUT_STATUSES:
                return fail(
                    f"invalid_status: {status_str!r} not in {sorted(VALID_OUT_STATUSES)}"
                )
            result["status"] = status_str

        if "summary_json" in parsed:
            val, err = _parse_json_field(parsed["summary_json"], "summary_json", str, force_decode_str=True)
            if err:
                return fail(err)
            result["summary"] = val
        elif "summary" in parsed:
            result["summary"] = str(parsed["summary"]).strip()

        if "next_action_json" in parsed:
            val, err = _parse_json_field(parsed["next_action_json"], "next_action_json", str, force_decode_str=True)
            if err:
                return fail(err)
            result["next_action"] = val
        elif "next_action" in parsed:
            result["next_action"] = str(parsed["next_action"]).strip()

        if "ack_deliveries" in parsed:
            acks, err = _parse_ack_field(parsed["ack_deliveries"])
            if err:
                return fail(err)
            result["ack_deliveries"] = acks

        if "evidence_refs" in parsed:
            refs, err = _parse_json_field(parsed["evidence_refs"], "evidence_refs", list)
            if err:
                return fail(err)
            result["evidence_refs"] = refs

        if "help_request" in parsed:
            help_req, err = _parse_json_field(parsed["help_request"], "help_request", dict)
            if err:
                return fail(err)
            result["help_request"] = help_req

        if "card" in parsed:
            card_obj, err = _parse_json_field(parsed["card"], "card", dict)
            if err:
                return fail(err)
            result["card"] = card_obj

        result["has_quad_out"] = True

    result["valid"] = True
    result["reason"] = None
    return result
