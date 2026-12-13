"""Structured Codex MCP evidence used by the CLI Carrier and its capability probe."""
from __future__ import annotations

import hashlib
import html
import json
import re
from typing import Any, Iterable, Mapping


CONVERSATION_TOOLS = frozenset({"list_threads", "read_thread", "send_message_to_thread"})


def completed_calls(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for event in events:
        item = event.get("item")
        if event.get("type") != "item.completed" or not isinstance(item, dict):
            continue
        if item.get("type") != "mcp_tool_call" or item.get("server") != "codex_app":
            continue
        tool = item.get("tool")
        if not isinstance(tool, str) or tool not in CONVERSATION_TOOLS:
            continue
        args = item.get("arguments")
        if not isinstance(args, dict):
            continue
        raw = item.get("result")
        failed = bool(item.get("error") or item.get("is_error") or item.get("status") == "failed")
        if isinstance(raw, dict):
            failed = failed or bool(raw.get("isError") or raw.get("is_error") or raw.get("error"))
        result = unwrap_result(raw)
        if isinstance(result, dict):
            failed = failed or bool(result.get("isError") or result.get("is_error") or result.get("error"))
        calls.append({"tool": tool, "args": args, "raw": raw, "result": result, "failed": failed,
                      "error": item.get("error")})
    return calls


def jsonl_events(stdout: str) -> Iterable[dict[str, Any]]:
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            yield value


def unwrap_result(raw: Any) -> Any:
    """Extract structured payloads from direct and standard MCP results."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    if not isinstance(raw, dict):
        return raw
    for key in ("structuredContent", "structured_content"):
        if isinstance(raw.get(key), (dict, list)):
            return raw[key]
    content = raw.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                value = unwrap_result(item.get("text"))
                if isinstance(value, (dict, list)):
                    return value
    return raw


def codex_send_receipt_input(item: dict[str, Any]) -> str | None:
    """Return input only from a complete typed Desktop send receipt."""
    if (item.get("type"), item.get("namespace"), item.get("name")) != (
        "functionCallOutput", "codex_app", "send_message_to_thread"
    ) or any(item.get(key) for key in ("truncated", "isTruncated", "clipped")):
        return None
    output = item.get("output")
    inputs = re.findall(r"<input>(.*?)</input>", output, re.S) if isinstance(output, str) else []
    return html.unescape(inputs[0]) if len(inputs) == 1 else None


def message_turns(result: Any, endpoint: str, *, kind: str = "chatgpt",
                  native_receipt_sha256: str | None = None) -> tuple[list[tuple[bool, list[tuple[str, str]]]], bool] | None:
    """Read typed messages by turn, with completeness of each turn and the whole history."""
    if not isinstance(result, dict) or not isinstance(result.get("thread"), dict):
        return None
    thread = result["thread"]
    if thread.get("id") != endpoint or thread.get("kind") != kind:
        return None
    turns = result.get("turns")
    page = result.get("page")
    if not isinstance(turns, list) or not isinstance(page, dict):
        return None
    order = str(page.get("order") or "").lower()
    if order.startswith(("newest", "desc")):
        turns = reversed(turns)
    elif not order.startswith(("oldest", "asc")):
        return None
    visible: list[tuple[bool, list[tuple[str, str]]]] = []
    complete = page.get("hasMore") is False and not page.get("nextCursor")
    for turn in turns:
        if not isinstance(turn, dict) or not isinstance(turn.get("items"), list):
            return None
        turn_complete = not (turn.get("nextItemCursor") or turn.get("hasMoreItems") or turn.get("itemsTruncated") or turn.get("truncated")
                             or turn.get("isTruncated") or turn.get("clipped"))
        messages_in_turn: list[tuple[str, str]] = []
        native_receipts = []
        for item in turn["items"]:
            if not isinstance(item, dict):
                return None
            truncated = item.get("truncated") or item.get("isTruncated") or item.get("clipped")
            turn_complete = turn_complete and not truncated
            if item.get("type") == "userMessage":
                content = item.get("content")
                if not isinstance(content, list):
                    return None
                parts = [entry["text"] for entry in content if isinstance(entry, dict)
                         and entry.get("type") == "text" and isinstance(entry.get("text"), str)]
                if any(not isinstance(entry, dict) or (entry.get("type") == "text" and not isinstance(entry.get("text"), str))
                       for entry in content):
                    turn_complete = False
                messages_in_turn.append(("user", "\n".join(parts)))
            elif item.get("type") == "agentMessage" and turn.get("status") == "completed" and item.get("phase") != "commentary":
                if not isinstance(item.get("text"), str):
                    turn_complete = False
                elif not truncated:
                    messages_in_turn.append(("assistant", item["text"]))
            elif kind == "codex" and native_receipt_sha256:
                payload = codex_send_receipt_input(item)
                if payload is not None:
                    if hashlib.sha256(payload.encode("utf-8")).hexdigest() == native_receipt_sha256:
                        native_receipts.append((len(messages_in_turn), payload))
                    else:
                        native_receipts.append(None)
        if len(native_receipts) == 1 and native_receipts[0] is not None and not any(role == "user" for role, _ in messages_in_turn):
            offset, payload = native_receipts[0]
            messages_in_turn.insert(offset, ("user", payload))
        visible.append((bool(turn_complete), messages_in_turn))
        complete = complete and turn_complete
    return visible, bool(complete)


def messages(result: Any, endpoint: str) -> tuple[list[tuple[str, str]], bool] | None:
    """Read typed messages in order for consumers that do not correlate replies."""
    transcript = message_turns(result, endpoint)
    if transcript is None:
        return None
    turns, complete = transcript
    return [message for _, items in turns for message in items], complete


def listed_endpoints(result: Any) -> set[str]:
    if not isinstance(result, dict):
        return set()
    rows: list[Any] = []
    for key in ("threads", "pinnedThreads"):
        if isinstance(result.get(key), list):
            rows.extend(result[key])
    endpoints = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        endpoint = row.get("threadId") or row.get("id")
        if isinstance(endpoint, str) and endpoint and "://" not in endpoint:
            endpoints.add(endpoint)
    return endpoints


def _error_code(call: Mapping[str, Any]) -> str | None:
    if not call["failed"]:
        return None
    # Only explicit pre-send rejection codes permit the queue to retry a send.
    # Generic error strings (including IDs containing "429") can appear after submission.
    codes = set()
    for item in (call.get("error"), call.get("result"), call.get("raw")):
        if not isinstance(item, Mapping):
            continue
        nested = item.get("error")
        code = (nested if isinstance(nested, Mapping) else item).get("code")
        if isinstance(code, str) and code in {"THREAD_BUSY", "RATE_LIMIT_ERROR", "NO_ROLLOUT_FOUND"}:
            codes.add(code)
    return codes.pop() if len(codes) == 1 else "SEND_UNCERTAIN"
