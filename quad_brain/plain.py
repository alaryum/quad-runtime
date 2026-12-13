"""Plain reply language: a model answers in its own words plus a few verb lines.

The model is the conscious side: it thinks, explains and decides. Everything structural
(ids, schemas, arithmetic, bookkeeping) is the organization's job, so this module turns a
plain reply into the payload dicts the engine already validates. JSON replies stay valid:
``parse`` is only used when a reply carries no structured object for its kind.

Two rules keep this honest:

* Formatting is forgiven, meaning is never guessed. ``**Done.**``, ``done``, ``Status: done``
  and ``DONE`` are the same signal; but a missing or contradictory decision (no status, DONE
  and FAILED together, ACCEPT without saying which option) is reported back as an issue for a
  one-line repair, never filled in.
* Nothing semantic is fabricated. Evidence is only what the model cited; commitments only what
  it wrote. Neutral structural defaults (equal check weights, the mandatory final review check)
  are listed in ``_inferred`` so every filled-in field is visible.

A verb line is deliberate, never a sentence that happens to start with a verb word:
``VERB: value``, the verb alone (``DONE``, ``**Done.**``), or the verb and ONE token (``ACCEPT 2``,
``CHECK 30: title``). "Run the tests again" or "FAILED attempts were noisy" stay prose. Lines inside
fenced code blocks are never verbs (they are content). Structured extras a verb does not cover
(a knowledge card, applied lessons, ...) travel in one explicit ``DATA:`` line followed by a fenced
JSON object, so plain replies keep every capability of JSON replies.

Underscore keys (``_issues``, ``_inferred``, ``_cited_refs``) are for the engine, which removes
them before validation.
"""
from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping
from typing import Any

from . import recovery as _recovery

# Key field(s) that mark a JSON object as a structured reply of that kind.
_KEY_FIELDS: dict[str, tuple[str, ...]] = {
    "task": ("status",),
    "review": ("decision",),
    "help": ("outcome",),
    "audit": ("response_type",),
    "context": ("part", "digest"),
    "strategy": ("acceptance_checks", "keep_current"),
    "synthesis": ("hypothesis",),
    "incident_recovery": ("recovery_proposal", "diagnosis"),
    "incident_recovery_review": ("decision",),
    "owner_message": ("receipt", "summary"),
    "message": ("summary", "messages"),
    "handshake": ("ok",),
    "experiment_exec": ("exit_code", "status"),
    "appeal_ruling": ("decision",),
    "improvement_proposal": ("surface", "target"),
}

# Short contracts: what the model may write. Kept tiny on purpose (instruction burden).
CONTRACTS: dict[str, str] = {
    "task": (
        "Lead with the result and evidence; keep exact values and caveats. End DONE, PARTIAL, FAILED or BLOCKED.\n"
        "Optional lines: TRIED: | ASSUME: | UNSURE: | NEXT: | CLAIM: | FIND:/GET: <ref> | ASK: <q> | "
        "SAY: <to> :: <msg> | PROPOSE: <title> :: <goal> | CHALLENGE: | RUN:+FILE:+OUT:+SCOPE:/VERIFY:/RISK: | DATA: + ```json.\n"
        "For context only, write FIND/GET and PARTIAL. Omit results and other actions."
    ),
    "help": "Answer in plain words, citing refs you used. If you cannot help, end with FAILED.",
    "audit": ("Answer plainly, then classify your response: EVIDENCE: <project-scoped refs> | REPRO: <project-scoped refs> | "
              "METHOD: <why> | BLOCKER: <what is missing and why>. If no usable evidence is available, use BLOCKER. "
              "Do not ask for another retry."),
    "review": "Check cited evidence supports the verdict. End ACCEPT, REVISE or CHALLENGE. Optional: LESSON: <title> :: <guidance>.",
    "message": "Reply in plain words. Optional: REPLY: <id> :: <text> | SAY: <to> :: <text> | ASK: <q>. If nothing to add, reply OK.",
    "handshake": "Reply with exactly one line: ok <nonce>",
    "experiment_exec": "First line: EXIT: <exit code>. Then up to 20 lines of the most relevant output. Last line: DONE or FAILED.",
    "appeal_ruling": "Explain your ruling in plain words. Last line: UPHOLD, REVISE or REOPEN.",
    "improvement_proposal": "Lines: SURFACE: PROMPT_AMENDMENT|POLICY_KNOB|PROTOCOL_PROCEDURE|ORG_STRUCTURE|SOURCE_CODE | TARGET: | CHANGE: | EXPECT: <metric> <up|down> | WHY:.",
    "strategy": (
        "One field per line.\nBOTTLENECK: <constraint>\nBASELINE: <reference>\nCHECK: <test>\nFINAL: <independent test>\n"
        "BRANCH: <title> :: <deliverable> [check N] [minutes N] [needs caps] [after refs]\n"
        "[check N] takes one number. [after refs] links branch numbers or task IDs. Count from 1.\n"
        "Estimate useful minutes. Give each blocker a [prerequisite <condition>] and pass test.\n"
        "ASSUME: <condition> or OWNER: <question>."
    ),
    "strategy_reassess": (
        "Either KEEP: <why>, or a revised strategy in the same lines (repeat a check's exact title to keep its verified "
        "evidence). Optional: RETIRE: <task ids> | ADOPT: <task ids>."
    ),
    "synthesis": "Lines: HYPOTHESIS: | PREDICT: <discriminating prediction> | RIVAL: | TEST: <cheapest test> | NEEDS: <capabilities>.",
    "incident_recovery": (
        "Diagnose in plain words; FIX: <one bounded recovery>; VERIFY: <how we will know>; cite refs. "
        "Optional steps (<=4, run in order after independent review):\n{ops}"
    ),
    "incident_recovery_review": "Critique in plain words. Last line: ACCEPT or CHALLENGE.",
    "context": "Reply with the facts, numbers and caveats from this part the coming request may need.",
    "context_ack": "Keep this part in mind; reply OK.",
}

PREREQUISITE_TASK = (
    "Report what you checked and observed. Cite the evidence you examined. When the investigation is finished, give "
    "PREREQUISITE: VERIFIED, UNAVAILABLE, or UNKNOWN on its own line, then DONE. VERIFIED means the stated condition "
    "was observed and is supported by cited evidence. For UNKNOWN, name the missing access, evidence or capability."
)
PREREQUISITE_REVIEW = (
    "Independently check whether the evidence supports the reported prerequisite outcome. To ACCEPT, add VERIFY: "
    "<what you checked and observed>. For VERIFIED or UNAVAILABLE, cite the evidence you checked with EVIDENCE: <references>."
)

# Added by the dispatcher only where acting on the reply is high-risk (see harmony.classify_risk_tier).
ACK_LINES = ("High-risk: also write SCOPE: <the goal in your words>, VERIFY: <how the outcome is checked>, "
             "RISK: <how it could fail>.")

PEER_MESSAGE_STYLE = (
    "Peer messages use one plain-text line: one recipient, one finding, request, or answer. "
    "Skip greetings, headings, bullets, tables, and recap. Keep exact IDs, values, units, and source references. "
    "Refer to the saved evidence for detail."
)

RESEARCH_WORK_SCOPE = (
    "Give each Quadron a hard, bounded research or computation problem with a deliverable that changes a decision. "
    "Group related lookups, definitions and simple checks into the investigation they support. Specify available inputs, "
    "a matched baseline, competing explanations and a reproducible test or calculation. Require positive and negative "
    "evidence, failure conditions and a usable artifact where practical. Reserve owner-PC execution for a route with "
    "verified access and permission. While it runs, give Quadron independent analysis, source verification or executable "
    "benchmark preparation it can complete from the available inputs."
)

DEEP_RESEARCH = (
    "Investigate the assigned question in depth. Gather the strongest available primary sources and project evidence. "
    "Cross-check important claims, reproduce key calculations, and test the strongest alternative on the same baseline. "
    "When it improves the answer and the available tools permit it, write runnable code and execute a reproducible test "
    "or experiment within the permitted scope. Record inputs, commands, outputs, assumptions and failure cases. "
    "Explain findings in detail and separate measured results from estimates and missing evidence. "
    "For DONE, include exactly one COMPARE: line, one FALSIFY: line and one EVIDENCE: line with resolvable source or "
    "project artifact refs. Keep each structured line under 480 characters. Use PARTIAL or BLOCKED for essential gaps. "
    "Put the standalone status immediately before the final QUAD-END marker."
)

DEEP_REVIEW = (
    "Verify the comparison, the falsification condition and at least one cited source independently. "
    "ACCEPT requires VERIFY: <exact check and observation> and EVIDENCE: <refs you actually inspected>. "
    "Use REVISE with the specific missing check when those conditions are not met."
)

_STATUS = {"DONE": "complete", "COMPLETE": "complete", "COMPLETED": "complete", "PARTIAL": "partial",
           "FAILED": "failed", "FAIL": "failed", "BLOCKED": "blocked"}
_DECISIONS = {"ACCEPT": "accept", "ACCEPTED": "accept", "REVISE": "revise", "CHALLENGE": "challenge"}
# "Status: done" / "Decision: accept" carry the real verb in their value.
_FIELD_ALIASES = {"STATUS", "DECISION", "OUTCOME", "VERDICT", "RESULT"}
# Internal refs (resolved against state) and common external citations (claimed, never verified).
_REF_RE = re.compile(r"(?<![\w/])((?:artifacts?|research|result|knowledge|claim|evidence|sha256|check|review"
                     r"|bench|run|file|log|commit|doi|arxiv|drive|https?)"
                     r":[A-Za-z0-9/][A-Za-z0-9_.:@#/+?=&%~-]{1,240})")
# A prose caption may spell the digest label and its complete value separately.
_LABELED_SHA256 = re.compile(r"(?<![\w:/-])sha-?256(?:\s*:\s*|\s+)([0-9a-f]{64})(?![\w-])", re.I)
# Any case, but only in a deliberate form: "VERB: value", "VERB" alone, or "VERB <one token>[: value]".
_VERB_RE = re.compile(r"^(?P<verb>(?i:ROLE DECISION|[A-Z]{2,12}(?: OWNER)?))(?:[ \t]+(?P<tag>\[[^\]]{1,200}\]))?"
                      r"(?:[ \t]+(?P<arg>[^\s:\[]{1,80}))?[ \t]*(?::[ \t]*(?P<rest>.*)|[.!]?[ \t]*)$")
_ALIAS_VALUE_RE = re.compile(r"^(?P<head>[A-Za-z]+)[.!]?(?:[ \t]*(?:[,;:\u2014-]|$)[ \t]*(?P<tail>.*))?$")
_MAX_ACTIONS = 4

Verb = tuple[str, str, int, str]  # (VERB, rest, line number, original line)


def is_structured(kind: str, payload: Any) -> bool:
    """True when ``payload`` is a JSON reply that already speaks the kind's structured contract."""
    if not isinstance(payload, Mapping):
        return False
    keys = _KEY_FIELDS.get(str(kind or ""))
    return bool(keys) and any(k in payload for k in keys)


def contract(kind: str) -> str:
    text = CONTRACTS.get(kind, "")
    if "{ops}" in text:
        text = text.replace("{ops}", recovery_ops_help())
    return text


def _clean_line(line: str) -> str:
    s = line.strip().lstrip("-*#").strip()
    return s.replace("**", "").replace("__", "").replace("`", "").strip()


def _clean_task_line(line: str) -> str:
    """Clean a task verb while keeping literal GET/FIND values intact."""
    raw = line.strip().lstrip("#").strip()
    if raw.startswith(("- ", "* ")):
        raw = raw[2:].strip()
    m = re.match(r"^(?P<open>\*\*|__)?\s*(?P<verb>GET|FIND)(?P<close>\*\*|__)?\s*:(?P<after>\*\*|__)?(?P<rest>.*)$",
                 raw, re.IGNORECASE)
    if m:
        # Markdown may wrap the verb before or after its colon. Keep the ref/query itself
        # byte-for-byte apart from surrounding whitespace; _ref_list removes code ticks.
        return f"{m.group('verb').upper()}: {m.group('rest').strip()}"
    return _clean_line(line)


def _split(text: str, *, preserve_task_fetch_values: bool = False) -> tuple[list[Verb], list[tuple[int, str]], dict[int, str]]:
    """(candidate verb lines, prose (line_no, line), fenced blocks keyed by their start line)."""
    verbs: list[Verb] = []
    prose: list[tuple[int, str]] = []
    blocks: dict[int, str] = {}
    fence, start, buf = None, 0, []
    lines = str(text or "").splitlines()
    last_content = next((i for i in reversed(range(len(lines))) if lines[i].strip()), -1)
    for no, line in enumerate(lines):
        if fence is not None:
            if _is_closing_fence(line, *fence):
                blocks[start] = "\n".join(buf)
                fence, buf = None, []
            else:
                buf.append(line)
            prose.append((no, line))
            continue
        opening = _fence_match(line)
        if opening is not None:
            fence, start = opening[:2], no
            prose.append((no, line))
            continue
        cleaned = _clean_task_line(line) if preserve_task_fetch_values else _clean_line(line)
        if preserve_task_fetch_values:
            # A terminal qualified status from a task author still carries its scope limitation.
            qualified = re.fullmatch(r"(DONE|PARTIAL|FAILED|BLOCKED)\s+(?:[—–]\s+(.+)|\((.+)\)[.]?)", cleaned)
            if qualified and no == last_content and not re.search(
                    r"\b(?:not done|status is|actually (?:partial|blocked|failed)|not (?:yet )?finished)\b",
                    qualified[2] or qualified[3], re.IGNORECASE):
                qualifier = qualified[2] or qualified[3]
                verbs.append((qualified[1], qualifier, no, line))
                prose.append((no, line))
                continue
        m = _VERB_RE.match(cleaned)
        if m:
            arg, rest = (m.group("arg") or "").strip(), (m.group("rest") or "").strip()
            if arg and not re.search(r"[\d_-]", arg.rstrip(".!,")):
                # "ACCEPT 2", "ACCEPT s-a", "CHECK 30:" take an id-like token; "Partial view." is prose.
                prose.append((no, line))
                continue
            value = f"{arg}: {rest}" if arg and rest else (arg or rest)
            if m.group("tag"):  # "ASK [needs gpu]: ..." keeps its tag for the kind's parser
                value = f"{m.group('tag')} {value}".strip()
            verbs.append((m.group("verb").upper(), value, no, line))
        else:
            prose.append((no, line))
    if fence is not None and buf:
        blocks[start] = "\n".join(buf)
    return verbs, prose, blocks


def decode_chat_relay_pipes(text: str) -> str:
    """Recover connector-escaped pipes on message directives outside code blocks."""
    if "&#124;" not in text:
        return text
    verbs, _, _ = _split(text)
    lines = text.splitlines(keepends=True)
    for verb, _, number, _ in verbs:
        if verb in {"SAY", "URGENT", "REPLY", "RESOLVED"}:
            lines[number] = lines[number].replace("&#124;", "|")
    return "".join(lines)


def _known(verbs: list[Verb], allowed: set[str], prose: list[tuple[int, str]]) -> list[tuple[str, str, int]]:
    """Keep allowed verbs; any other line goes back to the prose exactly as written."""
    kept: list[tuple[str, str, int]] = []
    for verb, rest, no, original in verbs:
        if verb in _FIELD_ALIASES and rest:
            m = _ALIAS_VALUE_RE.match(rest)
            if m and m.group("head").upper() in allowed:
                kept.append((m.group("head").upper(), (m.group("tail") or "").strip(), no))
                continue
        if verb in allowed:
            kept.append((verb, rest, no))
            continue
        first = verb.split()[0]
        if " " in verb and first in allowed:
            kept.append((first, (verb[len(first):] + " " + rest).strip(), no))
            continue
        prose.append((no, original))
    return kept


def _text(prose: list[tuple[int, str]]) -> str:
    return "\n".join(line for _, line in sorted(prose, key=lambda p: p[0])).strip()


def refs_in(text: str) -> list[str]:
    """Namespaced references a model cited in free text, in order, without duplicates."""
    return list(dict.fromkeys(m.rstrip(".,;:)") for m in _REF_RE.findall(str(text or ""))))


def _ref_list(rest: str, *, ids: bool = False) -> list[str]:
    """Namespaced refs (``domain:id``) in a verb's value; ``ids`` also accepts bare ids (task ids)."""
    parts = [p.strip().strip("`.,;()") for p in re.split(r"[,\s]+", rest)]
    return [p for p in parts if p and (ids or ":" in p)]


def _pair(rest: str) -> tuple[str, str]:
    left, sep, right = rest.partition("::")
    return left.strip(), (right.strip() if sep else "")


def _brackets(rest: str) -> tuple[str, dict[str, str]]:
    """Strip ``[key value]`` groups: ``[check 2] [needs a, b]`` -> ({'check': '2', 'needs': 'a, b'})."""
    found: dict[str, str] = {}

    def take(m: re.Match[str]) -> str:
        key, _, val = m.group(1).strip().partition(" ")
        found[key.lower()] = val.strip()
        return ""
    return re.sub(r"\[([^\]]+)\]", take, rest).strip().lstrip(":").strip(), found


def _caps(value: str) -> list[str]:
    return [c.strip() for c in value.split(",") if c.strip()][:16]


def _single(found: list[str], what: str, options: str, issues: list[str]) -> str | None:
    """One explicit signal, or an issue. Contradictions are never resolved by position."""
    distinct = list(dict.fromkeys(found))
    if len(distinct) > 1:
        issues.append(f"contradictory {what}: {' and '.join(distinct)}; give exactly one ({options})")
        return None
    return distinct[0] if distinct else None


def _messages(verbs: list[tuple[str, str, int]], issues: list[str], notes: list[str]) -> list[dict[str, Any]]:
    """Extract peer messages without treating an acknowledgement as completion."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    say_reply_count = 0
    urgent_count = 0
    for verb, rest, no in verbs:
        if verb not in {"SAY", "URGENT", "REPLY", "RESOLVED"}:
            continue
        target, body = _pair(rest)
        if verb == "RESOLVED" and not body:
            continue  # A bare RESOLVED line refers to research help, not a message result.
        if not target or not body:
            issues.append(f"{verb} requires '<to> :: <message>' (line {no + 1})")
            continue
        key = (verb, target, body)
        if key in seen:
            continue
        seen.add(key)
        if verb == "URGENT":
            urgent_count += 1
            if urgent_count > 1:
                notes.append(f"message {len(out) + 1} (URGENT) not sent: limit (max 1 per reply)")
                continue
            out.append({"kind": "urgent", "to": target, "re": None, "body": body, "line": no})
        elif verb in {"REPLY", "RESOLVED"}:
            say_reply_count += 1
            if say_reply_count > 3:
                notes.append(f"message {len(out) + 1} (REPLY) not sent: limit (max 3 SAY+REPLY per reply)")
                continue
            out.append({"kind": "reply", "to": "", "re": target, "body": body, "line": no,
                        **({"resolution": "resolved"} if verb == "RESOLVED" else {})})
        else:
            say_reply_count += 1
            if say_reply_count > 3:
                notes.append(f"message {len(out) + 1} (SAY) not sent: limit (max 3 SAY+REPLY per reply)")
                continue
            out.append({"kind": "say", "to": target, "re": None, "body": body, "line": no})
    return out


def _team_hint(value: str) -> dict[str, int]:
    """Parse '[team research 5, local_exec 2, review 1]' into {'research': 5, ...}."""
    hint: dict[str, int] = {}
    for item in value.split(","):
        parts = item.strip().split()
        if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 0:
            hint[parts[0].strip()] = int(parts[1])
        elif len(parts) == 1 and parts[0].strip():
            hint[parts[0].strip()] = 1
    return hint


# ---------------------------------------------------------------------------- kinds

def _task(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    allowed = set(_STATUS) | {
        "FIND", "GET", "ASK", "PROPOSE", "CHALLENGE", "RUN", "FILE", "OUT", "SCOPE", "VERIFY", "RISK",
        "EVIDENCE", "REFS", "CLAIM", "UNSURE", "NEXT", "TRIED", "RESOLVED", "UNRESOLVED", "COMPARE", "FALSIFY",
        "PREREQUISITE", "PATCH", "ASSUME", "SAY", "URGENT", "REPLY", "TRANSFER", "USED",
    }
    raw, prose, blocks = _split(text, preserve_task_fetch_values=True)
    verbs = _known(raw, allowed, prose)
    payload: dict[str, Any] = {}
    issues: list[str] = []
    inferred: list[str] = []
    notes: list[str] = []
    actions: list[dict[str, Any]] = []
    statuses: list[str] = []
    reasons: list[str] = []
    evidence: list[str] = []
    run: list[str] | None = None
    files: dict[str, str] = {}
    outs: list[str] = []
    tried: list[str] = []
    assumptions: list[str] = []
    transfers: list[dict[str, str]] = []
    resolutions: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for verb, _rest, _no in verbs:
        key = "FIND/GET" if verb in {"FIND", "GET"} else verb
        counts[key] = counts.get(key, 0) + 1
    for key in ("RUN", "ASK", "CHALLENGE", "FIND/GET", "CLAIM", "PATCH", "COMPARE", "FALSIFY", "PREREQUISITE"):
        if counts.get(key, 0) > 1:
            issues.append(f"one {key} per reply (got {counts[key]}); keep the one you mean")
    messages = _messages(verbs, issues, notes)
    for verb, rest, no in verbs:
        if verb in _STATUS:
            statuses.append(_STATUS[verb])
            if rest:
                reasons.append(rest)
        elif verb == "FIND" and rest:
            actions.append({"type": "fetch_context", "query": rest[:300]})
        elif verb == "GET" and rest:
            target = rest.strip().strip("`")
            m = re.fullmatch(r"(.*?)(?:\s+from\s+|\s+offset\s*=\s*|\?offset=)(\d{1,12})\s*", target)
            refs = _ref_list(m.group(1) if m else target)
            act: dict[str, Any] = {"type": "fetch_context", "refs": refs[:32]}
            if m:
                if len(refs) == 1:
                    act["offset"] = int(m.group(2))
                else:
                    issues.append("GET with an offset requires one reference")
            elif re.search(r"\s+from\s+|\s+offset\s*=|\?offset=", target):
                issues.append("GET offset must be a nonnegative integer")
            actions.append(act)
        elif verb == "ASK" and rest:
            body, opts = _brackets(rest)
            target_agent, q_body = _pair(body)
            if q_body:
                act = {"type": "request_help", "question": q_body[:2000], "target_agent": target_agent[:160]}
            else:
                act = {"type": "request_help", "question": body[:2000]}
            if opts.get("needs"):
                act["capabilities"] = _caps(opts["needs"])
            actions.append(act)
        elif verb == "PROPOSE" and rest:
            body, opts = _brackets(rest)
            title, goal = _pair(body)
            act = {"type": "propose", "title": title[:240], "objective": (goal or title)[:4000]}
            if opts.get("needs"):
                act["required_capabilities"] = _caps(opts["needs"])
            if opts.get("team"):
                hint = _team_hint(opts["team"])
                if hint:
                    act["team_hint"] = hint
                    act["required_capabilities"] = sorted(set(act.get("required_capabilities", [])) | set(hint.keys()))
            if opts.get("check"):
                act["check_id"] = opts["check"][:160]
            if opts.get("to"):
                act["delegate_to"] = opts["to"][:160]
            actions.append(act)
        elif verb == "CHALLENGE" and rest:
            body, opts = _brackets(rest)
            ch_act: dict[str, Any] = {"type": "challenge", "text": (body or rest)[:3000], "evidence": refs_in(rest)[:16]}
            if opts.get("appeal"):
                ch_act["appeal_of"] = opts["appeal"][:160]
            actions.append(ch_act)
        elif verb == "ASSUME" and rest:
            assumptions.append(rest[:500])
        elif verb == "TRANSFER" and rest:
            src, dst = _pair(rest)
            if not src or not dst:
                issues.append(f"TRANSFER requires '<drive path> :: <destination>' (line {no + 1})")
            elif len(transfers) >= 2:
                notes.append(f"transfer {len(transfers) + 1} not queued: limit (max 2 per reply)")
            else:
                transfers.append({"source": src[:300], "dest_key": dst[:120]})
        elif verb == "RUN" and rest:
            try:
                run = shlex.split(rest, posix=True)
            except ValueError:
                issues.append(f"RUN command could not be split into arguments: {rest[:120]}")
        elif verb == "PATCH" and rest:
            nxt = no + 1
            if nxt not in blocks:
                issues.append("PATCH needs its exact base revision and immediately following fenced unified diff")
                continue
            content = blocks.pop(nxt)
            end = nxt + len(content.splitlines()) + 1
            lines = text.splitlines()
            opening = _fence_match(lines[nxt])
            if not opening or end >= len(lines) or not _is_closing_fence(lines[end], *opening[:2]):
                issues.append("PATCH must have a closed diff fence")
                continue
            prose[:] = [(n, ln) for n, ln in prose if not nxt <= n <= end]
            payload["improvement_patch"] = {"base_revision": rest, "diff": content + "\n"}
        elif verb == "FILE" and rest:
            nxt = min((s for s in blocks if s > no), default=None)
            if nxt is None:
                issues.append(f"FILE {rest[:80]} has no code block after it")
                continue
            content = blocks.pop(nxt)
            name = rest.strip("` ")
            if name in files:
                issues.append(f"FILE {name[:80]} is given twice")
            files[name] = content
            # The file is the experiment's input, not part of the answer.
            end = nxt + len(content.splitlines()) + 1  # the closing fence line
            prose[:] = [(n, ln) for n, ln in prose if not nxt <= n <= end]
        elif verb == "OUT" and rest:
            outs.extend(_ref_list(rest, ids=True))
        elif verb in {"EVIDENCE", "REFS"}:
            cited = _LABELED_SHA256.sub(lambda m: "sha256:" + m[1].lower(), rest)
            entries = _ref_list(cited)
            populated = [ref for ref in entries if ref.partition(":")[2]]
            evidence.extend(populated or entries)
        elif verb == "CLAIM":
            payload["claim"] = rest
        elif verb == "USED":
            result_id, reason = _pair(rest)
            if result_id and len(result_id) <= 160 and not any(ch.isspace() for ch in result_id) and reason:
                payload.setdefault("peer_uses", []).append({"result_id": result_id, "reason": reason})
            else:
                prose.append((no, text.splitlines()[no]))
        elif verb in {"COMPARE", "FALSIFY"}:
            payload[{"COMPARE": "comparison", "FALSIFY": "falsifier"}[verb]] = rest
        elif verb == "PREREQUISITE":
            outcome = rest.casefold()
            if outcome in {"verified", "unavailable", "unknown"}:
                payload["prerequisite_outcome"] = outcome
            else:
                issues.append("PREREQUISITE requires VERIFIED, UNAVAILABLE or UNKNOWN")
        elif verb == "UNSURE":
            payload["uncertainty"] = rest
        elif verb == "NEXT":
            payload["next_action"] = rest
        elif verb == "TRIED":
            tried.append(rest)
        elif verb in {"RESOLVED", "UNRESOLVED"}:
            if verb == "RESOLVED" and _pair(rest)[1]:
                continue
            for hid in _ref_list(rest, ids=True):
                resolutions.append({"help_id": hid, "resolution": verb.lower()})
    ack = _ack(verbs)
    if run:
        if not outs:
            issues.append("RUN needs OUT: <file> naming what the experiment must produce")
        actions.append({"type": "experiment", "command": run[:32], "inputs": files, "expected_outputs": outs[:16]})
    elif files or outs:
        issues.append("FILE/OUT given without RUN: <command>")
    status = _single(statuses, "status", "DONE, PARTIAL, FAILED or BLOCKED", issues)
    fetching = any(a["type"] == "fetch_context" for a in actions)
    context_fetch_only = bool(actions) and all(a["type"] == "fetch_context" for a in actions)
    has_result_or_other_intent = bool(
        payload or evidence or run or files or outs or tried or assumptions or transfers
        or resolutions or messages or notes or ack
    )
    if fetching and statuses:
        # One explicit PARTIAL is the required task status for a pure context request. Never
        # accept a mixed result/action here: the engine will serve the page and won't record it.
        context_only_partial = (
            context_fetch_only and statuses == ["partial"] and not _text(prose) and not reasons
            and not has_result_or_other_intent
        )
        if not context_only_partial:
            issues.append("FIND/GET asks for more context first: use only GET/FIND plus PARTIAL, or answer without FIND/GET")
    elif fetching and not statuses and context_fetch_only and has_result_or_other_intent:
        issues.append("FIND/GET asks for more context first: do not combine it with result or action lines")
    if status is None and not statuses:
        if context_fetch_only and not has_result_or_other_intent:
            # Asking for more context is not a result: nothing is recorded until the model answers.
            status = "partial"
            inferred.append("status=partial (context request only; no result is recorded)")
        else:
            issues.append("end with one status line: DONE, PARTIAL, FAILED or BLOCKED")
    summary = _text(prose) or "; ".join(reasons)
    if reasons and status not in {None, "complete"}:
        payload["uncertainty"] = (str(payload.get("uncertainty") or "") + " " + "; ".join(reasons)).strip()
    if status:
        payload["status"] = status
    payload["summary"] = summary
    if evidence:
        payload["evidence"] = list(dict.fromkeys(evidence))
    cited = [r for r in refs_in(summary) if r not in evidence]
    if cited:
        payload["_cited_refs"] = cited
    if ack:
        payload["semantic_ack"] = ack
    if tried:
        payload["failed_methods"] = tried
    if assumptions:
        payload["assumptions"] = assumptions
    if messages:
        payload["messages"] = messages
    if transfers:
        payload["transfers"] = transfers
    if notes:
        payload["_notes"] = {"delivery": notes}
    if resolutions:
        payload["help_resolutions"] = resolutions
    if actions:
        payload["actions"] = actions[: _MAX_ACTIONS + 1]  # one over the limit is rejected, never silently cut
    return _finish(payload, issues, inferred)


def _ack(verbs: list[tuple[str, str, int]]) -> dict[str, Any]:
    """The comprehension ACK, exactly as written (risk is acknowledged only by writing a RISK line)."""
    ack: dict[str, Any] = {}
    for verb, rest, _ in verbs:
        if verb == "SCOPE" and rest:
            ack["scope"] = rest
        elif verb == "VERIFY" and rest:
            ack["verification_plan"] = rest
        elif verb == "RISK" and rest:
            ack["failure_mode"] = rest
            ack["risk_acknowledged"] = True
    return ack


def _finish(payload: dict[str, Any], issues: list[str], inferred: list[str]) -> dict[str, Any]:
    if issues:
        payload["_issues"] = issues
    if inferred:
        payload["_inferred"] = inferred
    return payload


def _review(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, set(_DECISIONS) | {"LESSON", "CHECK", "CONTEXT", "EVIDENCE", "REFS", "SCOPE", "VERIFY", "RISK", "SAY", "URGENT", "REPLY", "RESOLVED"}, prose)
    issues: list[str] = []
    notes: list[str] = []
    messages = _messages(verbs, issues, notes)
    picks = [(_DECISIONS[v], rest) for v, rest, _ in verbs if v in _DECISIONS]
    decision = _single([d for d, _ in picks], "decision", "ACCEPT, REVISE or CHALLENGE", issues)
    if decision is None and not picks:
        issues.append("end with one decision line: ACCEPT, REVISE or CHALLENGE")
    arg = next((r for d, r in picks if d == decision and r), "")
    payload: dict[str, Any] = {"critique": _text(prose)}
    if decision:
        payload["decision"] = decision
    options = [str(x) for x in (ctx.get("strategy_ids") or [])]
    if ctx.get("current_strategy_id"):
        options.append(str(ctx["current_strategy_id"]))
    if decision == "accept" and options:
        pick = arg.split()[0].strip("`.,#:") if arg.split() else ""
        if pick in options:
            payload["strategy_id"] = pick
        elif pick.isdigit() and 1 <= int(pick) <= len(options):
            payload["strategy_id"] = options[int(pick) - 1]
        elif pick:
            # An explicit choice is never replaced, not even by the only valid option.
            issues.append(f"ACCEPT names {pick!r}, which is not an option; use a number 1-{len(options)} or an id")
        elif len(options) == 1:
            payload["strategy_id"] = options[0]  # nothing stated and one option: no choice is made for the model
        else:
            issues.append(f"say which option you accept: ACCEPT <number 1-{len(options)} or id>")
    evidence: list[str] = []
    context_checks: dict[str, str] = {}
    for verb, rest, _ in verbs:
        if verb == "LESSON" and rest:
            title, guidance = _pair(rest)
            payload["lesson_title"], payload["lesson_guidance"] = title[:240], guidance or title
        elif verb == "CHECK" and rest:
            payload["verified_check_id"] = rest.split()[0].strip("`.,")
        elif verb == "CONTEXT":
            key, explanation = _pair(rest)
            if not key or not explanation or key in context_checks:
                issues.append("Each CONTEXT line needs one distinct reference and its explanation.")
            else:
                context_checks[key] = explanation
        elif verb in {"EVIDENCE", "REFS"}:
            evidence.extend(_ref_list(rest))
    if context_checks:
        payload["context_checks"] = context_checks
    if evidence:
        payload["evidence"] = evidence
    ack = _ack(verbs)
    if ack:
        payload["semantic_ack"] = ack
    if messages:
        payload["messages"] = messages
    if notes:
        payload["_notes"] = {"delivery": notes}
    payload["summary"] = payload["critique"] or arg
    return _finish(payload, issues, [])


def _help(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"FAILED", "FAIL", "DONE", "EVIDENCE", "REFS", "SAY", "URGENT", "REPLY", "RESOLVED"}, prose)
    issues: list[str] = []
    notes: list[str] = []
    messages = _messages(verbs, issues, notes)
    outcome = "answered"
    evidence: list[str] = []
    for verb, rest, no in verbs:
        if verb in {"FAILED", "FAIL"}:
            outcome = "failed"
            if rest:
                prose.append((no, rest))
        elif verb in {"EVIDENCE", "REFS"}:
            evidence.extend(_ref_list(rest))
    summary = _text(prose)
    if not summary and outcome != "failed":
        issues.append("the answer is empty")
    payload: dict[str, Any] = {"outcome": outcome, "summary": summary, "evidence": list(dict.fromkeys(evidence + refs_in(summary)))}
    if messages:
        payload["messages"] = messages
    if notes:
        payload["_notes"] = {"delivery": notes}
    return _finish(payload, issues, [])


_AUDIT = {"EVIDENCE": "evidence_ref", "REPRO": "reproduction", "METHOD": "justified_method_change", "BLOCKER": "honest_blocker"}


def _audit_ref(ref: str, project: Any) -> dict[str, str] | None:
    project_id = str(project or "").strip()
    if not project_id:
        return None
    domain, sep, ident = ref.partition(":")
    domain, ident = domain.strip(), ident.strip()
    if not sep or not domain or not ident:
        return None
    domain = {"artifact": "artifacts", "result": "research"}.get(domain, domain)
    return {"project": project_id, "domain": domain, "id": ident}


def _audit(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, set(_AUDIT), prose)
    issues: list[str] = []
    rtype = _single([_AUDIT[v] for v, _, _ in verbs], "response", "EVIDENCE, REPRO, METHOD or BLOCKER", issues)
    if not verbs:
        issues.append("classify the response with EVIDENCE/REPRO refs, METHOD: <why>, or BLOCKER: <what is missing and why>; do not request another retry")
    refs: list[str] = []
    for verb, rest, no in verbs:
        if verb in {"EVIDENCE", "REPRO"}:
            found = _ref_list(rest)
            if not found:
                issues.append(f"{verb} requires a project-scoped record reference; if none is available, use BLOCKER: <what is missing and why>")
            refs.extend(found)
        elif verb == "METHOD" and not rest.strip():
            issues.append("METHOD requires a brief explanation")
        elif verb == "BLOCKER" and not rest.strip():
            issues.append("BLOCKER must state what is missing and why")
        elif rest:
            prose.append((no, rest))
    payload: dict[str, Any] = {"summary": _text(prose)}
    if rtype:
        payload["response_type"] = rtype
    if refs:
        project = ctx.get("_project")
        if not str(project or "").strip():
            issues.append("trusted project scope is unavailable; audit references cannot be resolved")
        else:
            parsed_refs = [_audit_ref(ref, project) for ref in refs]
            if any(ref is None for ref in parsed_refs):
                issues.append("each audit reference must use a non-empty domain:id form")
            else:
                payload["evidence_refs"] = parsed_refs
    return _finish(payload, issues, [])


_STOP = frozenset("""about after also been before being both could does each from have here into just like more most
much must only other over part parts request same should some such than that their them then there these they this
those through under very want were what when where which while with within without would your material coming need
needs reply keep mind""".split())
_WORD_RE = re.compile(r"\d[\d.,%]*|[a-z][a-z0-9_-]{3,}")
_ACK_RE = re.compile(r"^\W*(ok|okay|received|noted|understood|got it|ready)\b", re.IGNORECASE)


def _content_words(text: str) -> set[str]:
    return {w.strip(".,%") for w in _WORD_RE.findall(str(text or "").lower()) if w not in _STOP}


def grounding(digest: str, source: str) -> float | None:
    """Share of the digest's content words that occur in the source part (None: nothing to judge)."""
    words = _content_words(digest)
    return round(len(words & _content_words(source)) / len(words), 4) if words else None


DIGEST_UNGROUNDED = "the digest does not reflect this part; restate its facts, numbers and caveats"


def digest_grounded(digest: str, source: str) -> bool:
    """Topical grounding floor for staged-part digests (anti-refusal / anti-off-topic check).

    A refusal, a misunderstanding or an off-topic answer shares almost nothing with the part,
    so it is never accepted as a digest (whatever format the reply used). Lexical grounding
    is a minimum floor filter only — it is never treated as demonstrated comprehension.
    """
    words = _content_words(digest)
    shared = len(words & _content_words(source))
    score = grounding(digest, source)
    return score is not None and score >= 0.4 and shared >= min(3, len(words))


def _context(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    # The part number is the organization's bookkeeping; the model never echoes it.
    body = str(text or "").strip()
    issues: list[str] = []
    inferred: list[str] = []
    if ctx.get("digest_required"):
        source = str(ctx.get("_part_text") or "")
        if source and not digest_grounded(body, source):
            issues.append(DIGEST_UNGROUNDED)
        elif not source:
            inferred.append("digest grounding not checked (part text unavailable)")
    elif not _ACK_RE.match(body):
        issues.append("acknowledge the part with OK (no summary needed)")
    return _finish({"part": ctx.get("part"), "digest": body}, issues, inferred)


def _weights(checks: list[dict[str, Any]], inferred: list[str], issues: list[str]) -> None:
    """Fill unstated weights so they sum to 100. Stated weights are priorities: never changed."""
    given = [c["weight"] for c in checks if c.get("weight")]
    if len(given) == len(checks):
        if sum(given) != 100:
            issues.append(f"check weights add up to {sum(given)}, not 100; restate them")
        return
    if not given:
        final = [c for c in checks if c["is_final_review"]]
        for c in final:
            c["weight"] = 20
        rest = [c for c in checks if not c["is_final_review"]]
        share, extra = divmod(100 - 20 * len(final), max(1, len(rest)))
        for i, c in enumerate(rest):
            c["weight"] = share + (1 if i < extra else 0)
        inferred.append("check weights (none stated): equal shares, final review 20")
    else:
        missing = [c for c in checks if not c.get("weight")]
        remaining = 100 - sum(given)
        if missing and remaining >= len(missing):
            share, extra = divmod(remaining, len(missing))
            for i, c in enumerate(missing):
                c["weight"] = share + (1 if i < extra else 0)
            inferred.append(f"unstated check weights share the remaining {remaining}")
        else:
            policy = " (the final review needs one)" if any(c["is_final_review"] and not c.get("weight") for c in checks) else ""
            issues.append(f"stated check weights leave {remaining} for {len(missing)} unweighted check(s){policy}; "
                          "restate the weights")
            return
    drift = 100 - sum(c["weight"] for c in checks)
    if drift:
        biggest = max(checks, key=lambda c: c["weight"])
        biggest["weight"] = max(1, biggest["weight"] + drift)


def _strategy(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {"KEEP", "BOTTLENECK", "BASELINE", "LAYER", "CHECK", "FINAL", "BRANCH", "ASSUME", "OWNER", "ASK OWNER",
               "RETIRE", "ADOPT", "WHY", "ROLE DECISION"}
    raw, prose, _ = _split(text)
    verbs = _known(raw, allowed, prose)
    known_checks = {str(t): str(i) for t, i in (ctx.get("_known_checks") or {}).items()}
    payload: dict[str, Any] = {}
    issues: list[str] = []
    inferred: list[str] = []
    checks: list[dict[str, Any]] = []
    branches: list[dict[str, Any]] = []
    layers: list[str] = []
    assumptions: list[str] = []
    questions: list[str] = []
    for verb, rest, _ in verbs:
        if verb == "KEEP":
            payload["keep_current"] = True
            if rest:
                payload["rationale"] = rest
        elif verb in {"BOTTLENECK", "BASELINE"} and rest:
            payload[verb.lower()] = rest
        elif verb == "LAYER" and rest:
            layers.append(rest)
        elif verb in {"CHECK", "FINAL"} and rest:
            m = re.match(r"^(\d{1,3})\s*[:\-]?\s*(.*)$", rest)
            weight, title = (int(m.group(1)), m.group(2).strip()) if m else (0, rest)
            if title:
                checks.append({"title": title, "weight": weight, "is_final_review": verb == "FINAL"})
        elif verb == "BRANCH" and rest:
            # The chat relay may Markdown-escape plan tag delimiters.
            rest = re.sub(r"\\\[((?:check|needs|after|prerequisite|minutes) [^\[\]]*?)\\\]",
                          r"[\1]", rest, flags=re.IGNORECASE)
            body, opts = _brackets(rest)
            title, goal = _pair(body)
            br: dict[str, Any] = {"title": title, "objective": goal or title}
            if "minutes" in opts:
                from .research import validate_expected_minutes

                value = opts["minutes"]
                try:
                    minutes = int(value) if value.isascii() and value.isdecimal() else 0
                except ValueError:
                    minutes = 0
                try:
                    br["expected_minutes"] = validate_expected_minutes(minutes)
                except ValueError as exc:
                    issues.append(f"BRANCH {title[:60]} [minutes ...]: {exc}")
            if opts.get("needs"):
                br["required_capabilities"] = _caps(opts["needs"])
            if opts.get("check"):
                br["_check"] = opts["check"]
            if opts.get("after"):
                br["dependencies"] = _ref_list(opts["after"], ids=True)
            if "prerequisite" in opts:
                br["prerequisite"] = opts["prerequisite"]
            branches.append(br)
        elif verb == "ASSUME" and rest:
            assumptions.append(rest)
        elif verb in {"OWNER", "ASK OWNER"} and rest:
            questions.append(rest)
        elif verb == "RETIRE":
            payload["retire_task_ids"] = _ref_list(rest, ids=True)
        elif verb == "ADOPT":
            payload["activate_task_ids"] = _ref_list(rest, ids=True)
        elif verb == "WHY" and rest:
            payload["rationale"] = rest
        elif verb == "ROLE DECISION":
            from .org_roles import CLASSES, ROLES

            role, separator, selected = rest.partition("=")
            role, selected = role.strip().lower(), selected.strip().lower()
            decisions = payload.setdefault("role_decisions", {})
            if not separator or role not in ROLES or (selected != "none" and selected not in CLASSES) or role in decisions:
                issues.append("ROLE DECISION expects a unique coordination, planning, or deep_research role and luna, sol, quadron, or none")
            else:
                decisions[role] = None if selected == "none" else selected
    if payload.get("keep_current") and checks:
        issues.append("KEEP and new CHECK lines together: either keep the strategy or revise it")
    if payload.get("keep_current") and payload.get("role_decisions"):
        issues.append("A ROLE DECISION needs a proposal that an independent reviewer can accept")
    if checks:
        if not payload.get("bottleneck"):
            issues.append("name the bottleneck: BOTTLENECK: <what limits progress>")
        if not payload.get("baseline"):
            payload["baseline"] = "(not stated)"
            inferred.append("baseline not stated")
        if not any(c["is_final_review"] for c in checks):
            # Organization policy (not the model's choice): every strategy ends in an independent review.
            checks.append({"title": "Final independent review: the objective is met", "weight": 0, "is_final_review": True})
            inferred.append("final independent review check added by policy")
        _weights(checks, inferred, issues)
        if issues:
            return _finish(payload, issues, inferred)
        n = 0
        for c in checks:
            if c["title"] in known_checks:
                c["check_id"] = known_checks[c["title"]]  # same title: verified evidence carries over
            elif c["is_final_review"]:
                c["check_id"] = "final"
            else:
                n += 1
                c["check_id"] = f"c{n}"
        ids = [c["check_id"] for c in checks]
        if len(set(ids)) != len(ids):
            for i, c in enumerate(checks):
                c["check_id"] = f"{c['check_id']}-{i + 1}" if ids.count(c["check_id"]) > 1 else c["check_id"]
            ids = [c["check_id"] for c in checks]
        payload["acceptance_checks"] = checks
        work = [c["check_id"] for c in checks if not c["is_final_review"]]
        for br in branches:
            ref = str(br.pop("_check", "")).strip()
            if ref.isdigit() and 1 <= int(ref) <= len(checks):
                br["check_id"] = checks[int(ref) - 1]["check_id"]
            elif ref in ids:
                br["check_id"] = ref
            elif ref:
                issues.append(f"BRANCH {br['title'][:60]} names an unknown check {ref!r}")
            elif len(work) == 1:
                br["check_id"] = work[0]  # only one check it can evidence: not a choice
            # otherwise the branch stays unbound rather than bound by guess
    elif not payload.get("keep_current"):
        issues.append("give the strategy's CHECK lines (or KEEP: <why> to keep the current one)")
    for br in branches:
        br.pop("_check", None)
    text_all = _text(prose)
    if text_all:
        payload.setdefault("rationale", text_all)
    payload.update({"branches": branches, "solution_layers": layers, "assumptions": assumptions, "owner_questions": questions,
                    "summary": text_all})
    return _finish(payload, issues, inferred)


def _synthesis(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"HYPOTHESIS", "PREDICT", "RIVAL", "TEST", "NEEDS"}, prose)
    field = {"HYPOTHESIS": "hypothesis", "PREDICT": "discriminating_prediction", "RIVAL": "rival_explanation",
             "TEST": "cheapest_test"}
    payload: dict[str, Any] = {"summary": _text(prose)}
    for verb, rest, _ in verbs:
        if verb == "NEEDS":
            payload["required_capabilities"] = _caps(rest)
        elif rest:
            payload[field[verb]] = rest
    issues = [] if payload.get("hypothesis") else ["state the combined idea: HYPOTHESIS: <one sentence>"]
    return _finish(payload, issues, [])


# ------------------------------------------------------------------ recovery steps
# The primitives and their composition rules live in recovery.py (one source of truth).


def recovery_ops_help() -> str:
    return _recovery.usage()


def _incident(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"FIX", "VERIFY", "EVIDENCE", "REFS", "DIAGNOSIS"} | set(_recovery.VERBS), prose)
    payload: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    evidence: list[str] = []
    for verb, rest, no in verbs:
        if verb == "FIX" and rest:
            payload["recovery_proposal"] = rest
        elif verb == "VERIFY" and rest:
            payload["verification_plan"] = rest
        elif verb == "DIAGNOSIS" and rest:
            prose.append((no, rest))
        elif verb in {"EVIDENCE", "REFS"}:
            evidence.extend(_ref_list(rest))
        elif verb in _recovery.VERBS and rest:
            steps.append(_recovery.parse_step(verb, rest))
    diagnosis = _text(prose)
    issues = [] if payload.get("recovery_proposal") or steps else ["propose one bounded recovery: FIX: <what>"]
    payload["diagnosis"] = diagnosis
    payload["summary"] = diagnosis
    payload["evidence_refs"] = list(dict.fromkeys(evidence + refs_in(diagnosis)))
    if steps:
        payload["actions"] = steps
        payload.setdefault("recovery_proposal", "; ".join(s["op"] for s in steps))
    return _finish(payload, issues, [])


def _incident_review(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"ACCEPT", "ACCEPTED", "CHALLENGE", "EVIDENCE", "REFS"}, prose)
    issues: list[str] = []
    found = [{"ACCEPT": "accept", "ACCEPTED": "accept", "CHALLENGE": "challenge"}[v]
             for v, _, _ in verbs if v in {"ACCEPT", "ACCEPTED", "CHALLENGE"}]
    decision = _single(found, "decision", "ACCEPT or CHALLENGE", issues)
    if not found:
        issues.append("end with one decision line: ACCEPT or CHALLENGE")
    critique = _text(prose)
    evidence = [r for verb, rest, _ in verbs if verb in {"EVIDENCE", "REFS"} for r in _ref_list(rest)]
    payload: dict[str, Any] = {"critique": critique, "summary": critique,
                               "evidence_refs": list(dict.fromkeys(evidence + refs_in(critique)))}
    if decision:
        payload["decision"] = decision
    return _finish(payload, issues, [])


def _owner_message(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    payload = _message(text, ctx)
    payload["receipt"] = str(text or "").strip()
    return payload


def _message(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"SAY", "URGENT", "REPLY", "ASK", "RESOLVED", "UNRESOLVED"}, prose)
    issues: list[str] = []
    notes: list[str] = []
    messages = _messages(verbs, issues, notes)
    asks: list[dict[str, Any]] = []
    resolutions: list[dict[str, str]] = []
    for verb, rest, no in verbs:
        if verb == "ASK" and rest:
            body, opts = _brackets(rest)
            target_agent, q_body = _pair(body)
            act: dict[str, Any] = {"type": "request_help", "question": (q_body or body)[:2000]}
            if q_body:
                act["target_agent"] = target_agent[:160]
            if opts.get("needs"):
                act["capabilities"] = _caps(opts["needs"])
            asks.append(act)
        elif verb in {"RESOLVED", "UNRESOLVED"}:
            if verb == "RESOLVED" and _pair(rest)[1]:
                continue  # The explicit result is already captured in messages.
            for hid in _ref_list(rest, ids=True):
                resolutions.append({"help_id": hid, "resolution": verb.lower()})
    payload: dict[str, Any] = {"summary": _text(prose)}
    if messages:
        payload["messages"] = messages
    if asks:
        payload["actions"] = asks[:1]
    if resolutions:
        payload["help_resolutions"] = resolutions
    if notes:
        payload["_notes"] = {"delivery": notes}
    return _finish(payload, issues, [])


def _handshake(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    nonce = str(ctx.get("nonce") or "").strip()
    ok = bool(nonce and f"ok {nonce}" in cleaned.lower()) if nonce else cleaned.lower().startswith("ok ")
    issues = [] if ok else [f"reply must contain 'ok {nonce}'" if nonce else "reply must start with 'ok <nonce>'"]
    return _finish({"ok": ok, "reply": cleaned}, issues, [])


def _experiment_exec(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"EXIT", "DONE", "FAILED", "FAIL"}, prose)
    issues: list[str] = []
    exit_code: int | None = None
    statuses: list[str] = []
    for verb, rest, _ in verbs:
        if verb == "EXIT":
            tok = (rest.split()[0] if rest.split() else "").strip()
            try:
                exit_code = int(tok)
            except ValueError:
                issues.append(f"EXIT must be an integer, got {tok!r}")
        elif verb in {"DONE", "FAILED", "FAIL"}:
            statuses.append("complete" if verb == "DONE" else "failed")
    status = _single(statuses, "status", "DONE or FAILED", issues)
    if exit_code is None:
        issues.append("first line must be EXIT: <int>")
    if status is None and not statuses:
        issues.append("last line must be DONE or FAILED")
    return _finish({"exit_code": exit_code, "status": status or "failed", "output": _text(prose)[:4000]}, issues, [])


def _appeal_ruling(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"UPHOLD", "REVISE", "REOPEN", "SAY"}, prose)
    issues: list[str] = []
    notes: list[str] = []
    messages = _messages(verbs, issues, notes)
    picks = [v.lower() for v, _, _ in verbs if v in {"UPHOLD", "REVISE", "REOPEN"}]
    decision = _single(picks, "ruling", "UPHOLD, REVISE or REOPEN", issues)
    if decision is None and not picks:
        issues.append("end with one ruling line: UPHOLD, REVISE or REOPEN")
    payload: dict[str, Any] = {"decision": decision, "summary": _text(prose)}
    if messages:
        payload["messages"] = messages
    if notes:
        payload["_notes"] = {"delivery": notes}
    return _finish(payload, issues, [])


def _improvement_proposal(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    raw, prose, _ = _split(text)
    verbs = _known(raw, {"SURFACE", "TARGET", "CHANGE", "EXPECT", "WHY"}, prose)
    issues: list[str] = []
    payload: dict[str, Any] = {"summary": _text(prose)}
    allowed_surfaces = {"PROMPT_AMENDMENT", "POLICY_KNOB", "PROTOCOL_PROCEDURE", "ORG_STRUCTURE", "SOURCE_CODE"}
    for verb, rest, _ in verbs:
        if verb == "SURFACE":
            s = rest.strip().upper()
            if s not in allowed_surfaces:
                issues.append(f"SURFACE must be one of {sorted(allowed_surfaces)}")
            else:
                payload["surface"] = s
        elif verb == "TARGET" and rest:
            payload["target"] = rest.strip()[:200]
        elif verb == "CHANGE" and rest:
            payload["change"] = rest.strip()[:2000]
        elif verb == "EXPECT" and rest:
            payload["expect"] = rest.strip()[:300]
        elif verb == "WHY" and rest:
            payload["why"] = rest.strip()[:1000]
    for req in ("surface", "target", "change", "expect", "why"):
        if not payload.get(req):
            issues.append(f"missing required line: {req.upper()}:")
    return _finish(payload, issues, [])


def _workspace(text: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    verbs, prose, _ = _split(text)
    issues: list[str] = []
    notes: list[str] = []
    proposals: list[dict[str, str]] = []
    moves: list[tuple[str, str]] = []
    known = _known(verbs, {"CLAIM", "PROPOSE", "PASS", "FINDING", "HELP", "SAY", "REPLY", "RESOLVED"}, prose)
    messages = _messages(known, issues, notes)
    for verb, value, _line in known:
        if verb in {"SAY", "REPLY", "RESOLVED"}:
            continue
        if verb == "PROPOSE":
            body, options = _brackets(value)
            title, objective = _pair(body)
            if not title or not objective:
                issues.append("Give the proposal a title and a concrete goal.")
            else:
                proposals.append({"title": title, "objective": objective,
                                  **({"delegate_to": options["to"]} if options.get("to") else {})})
        else:
            moves.append((verb, value))
    if len(moves) + len(proposals) != 1:
        issues.append("Choose one workspace action.")
    fields: dict[str, Any] = {"proposals": proposals} if proposals else {}
    if moves:
        verb, value = moves[0]
        fields[{"CLAIM": "claim", "PASS": "pass", "FINDING": "finding", "HELP": "help"}[verb]] = value or verb == "PASS"
    if messages:
        fields["messages"] = messages
    if notes:
        fields["_notes"] = {"delivery": notes}
    return _finish(fields, issues, [])


_PARSERS = {
    "workspace": _workspace,
    "task": _task, "review": _review, "help": _help, "audit": _audit, "context": _context, "strategy": _strategy,
    "synthesis": _synthesis, "incident_recovery": _incident, "incident_recovery_review": _incident_review,
    "owner_message": _owner_message,
    "message": _message, "handshake": _handshake, "experiment_exec": _experiment_exec,
    "appeal_ruling": _appeal_ruling, "improvement_proposal": _improvement_proposal,
}


_DATA_LINE_RE = re.compile(r"^DATA\s*:?\s*$", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _fence_match(line: str) -> tuple[str, int, str] | None:
    m = _FENCE_OPEN_RE.match(line.strip())
    if not m:
        return None
    marker = m.group(1)
    return marker[0], len(marker), m.group(2).strip()


def _is_closing_fence(line: str, char: str, length: int) -> bool:
    stripped = line.strip()
    return len(stripped) >= length and set(stripped) == {char}


def split_data(text: str) -> tuple[str, dict[str, Any], list[str]]:
    """Take explicit ``DATA:`` + fenced JSON object blocks out of a reply.

    Only a block announced by its own top-level DATA line (never inside an outer code fence)
    and closed by a matching fence counts; a JSON example elsewhere in the prose is just text.
    Returns (text without the blocks, merged objects, issues).
    """
    lines = str(text or "").splitlines()
    keep: list[str] = []
    data: dict[str, Any] = {}
    issues: list[str] = []
    in_fence: tuple[str, int] | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if in_fence is not None:
            if _is_closing_fence(line, in_fence[0], in_fence[1]):
                in_fence = None
            keep.append(line)
            i += 1
            continue
        outer = _fence_match(line)
        if outer is not None:
            in_fence = (outer[0], outer[1])
            keep.append(line)
            i += 1
            continue
        if _DATA_LINE_RE.match(_clean_line(line)):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            opened = _fence_match(lines[j]) if j < len(lines) else None
            if opened is not None:
                fchar, flen, _info = opened
                k = j + 1
                while k < len(lines) and not _is_closing_fence(lines[k], fchar, flen):
                    k += 1
                if k >= len(lines):
                    issues.append("DATA block is missing its closing ``` fence")
                    i = k
                    continue
                try:
                    obj = json.loads("\n".join(lines[j + 1:k]), object_pairs_hook=_unique_json_object)
                except ValueError as exc:
                    issues.append(f"DATA block is not valid JSON ({exc})")
                    obj = None
                if obj is not None and not isinstance(obj, dict):
                    issues.append("DATA block must be one JSON object")
                elif isinstance(obj, dict):
                    clash = sorted(set(obj) & set(data))
                    if clash:
                        issues.append(f"DATA gives {', '.join(clash)} twice")
                    data.update(obj)
                i = k + 1
                continue
            issues.append("DATA: must be followed by a ```json block")
        keep.append(line)
        i += 1
    return "\n".join(keep), data, issues


def parse(kind: str, text: str, ctx: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Plain reply -> structured payload for ``kind`` (None when the kind has no plain form)."""
    fn = _PARSERS.get(str(kind or ""))
    if fn is None or not str(text or "").strip():
        return None
    body, data, data_issues = split_data(str(text))
    payload = fn(body, ctx or {})
    if data:
        if kind == "task" and any(
            isinstance(action, Mapping) and action.get("type") == "fetch_context"
            for action in (payload.get("actions") or [])
        ):
            data_issues.append("FIND/GET context request cannot be combined with DATA fields")
        # Verb lines and DATA must not say different things about the same field.
        for key, value in data.items():
            if key.startswith("_"):
                data_issues.append(f"DATA field {key} is reserved")
            elif key in payload and payload[key] != value and key not in {"summary"}:
                data_issues.append(f"DATA {key} contradicts the reply's own lines")
            elif key not in payload:
                payload[key] = value
    if data_issues:
        payload["_issues"] = list(payload.get("_issues") or []) + data_issues
    return payload
