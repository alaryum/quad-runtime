"""Drive-first scientific memory publication outbox and deterministic renderers (WS-4.4 & WS-8).

Local SQLite tables (`drive_files`, `drive_dirty`, `drive_meta`) track event cursors,
publication status, retries, and last written SHA-256. Google Drive is the authoritative
human- and Quadron-readable home of scientific memory.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence
from urllib.parse import quote

from . import prompts as _prompts
from .drive import FolderDrive

_PAGE_SIZE = 200
_WORKING_MAX_CHARS = 12000


def _now_iso(clock: Callable[[], datetime] | None = None) -> str:
    dt = (clock() if clock else datetime.now(timezone.utc)).astimezone(timezone.utc)
    return dt.isoformat(timespec="seconds")


def save_drive_config(profile_dir: Path, *, root: str | Path, display_root: str = "QUAD",
                      account_hint: str = "", local_write_test: Mapping[str, Any] | None = None) -> Path:
    cfg_path = Path(profile_dir) / "drive.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "root": str(Path(root).resolve(strict=False)),
        "display_root": display_root or "QUAD",
        "account_hint": str(account_hint or "").strip(),
        "configured_at": _now_iso(),
        "local_write_test": dict(local_write_test) if isinstance(local_write_test, Mapping) else None,
    }
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cfg_path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    try:
        temporary.replace(cfg_path)
    finally:
        temporary.unlink(missing_ok=True)
    return cfg_path


def load_drive_config(profile_dir: Path) -> dict[str, Any] | None:
    cfg_path = Path(profile_dir) / "drive.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- pure renderers

def render_project_md(snapshot: Mapping[str, Any], project: str, *, now: str, rev: int = 1) -> str:
    ctrl = snapshot.get("control") or {}
    res = snapshot.get("research") or {}
    sess = (snapshot.get("sessions") or {}).get("agents") or {}
    obj = str(ctrl.get("objective") or "(not set)")
    obj_rev = int(ctrl.get("objective_revision") or 0)
    mode = str(ctrl.get("mode") or "paused")
    lines = [
        f"<!-- QUAD-MANAGED | projects/{project}/PROJECT.md | rev {rev} -->",
        f"# Project: {project} (updated {now})",
        f"- Mode: {mode} | Objective rev: {obj_rev}",
        f"- Objective: {obj}",
        "",
        "## Acceptance Checks",
    ]
    checks = res.get("progress_checks") or res.get("acceptance_checks") or {}
    if isinstance(checks, Mapping) and checks:
        for cid, chk in sorted(checks.items()):
            if isinstance(chk, Mapping):
                status = "verified" if chk.get("verified") else chk.get("status", "unverified")
                lines.append(f"- `{cid}` [{status}] (w={chk.get('weight', 0)}): {chk.get('title', '')}")
    else:
        lines.append("- (no acceptance checks yet)")
    lines.extend(["", "## Active Tasks"])
    tasks = res.get("tasks") or {}
    if isinstance(tasks, Mapping) and tasks:
        for tid, t in sorted(tasks.items())[:50]:
            if isinstance(t, Mapping):
                lines.append(f"- `{tid}` [{t.get('status', 'open')}]: {t.get('title') or t.get('objective', '')[:120]}")
    else:
        lines.append("- (no tasks yet)")
    lines.extend(["", "## Enrolled Agents"])
    if isinstance(sess, Mapping) and sess:
        for aid, a in sorted(sess.items()):
            if isinstance(a, Mapping):
                caps = ",".join(a.get("capabilities") or [])
                lvl = a.get("readiness_level") or a.get("readiness") or a.get("state")
                lines.append(f"- `{aid}` ({a.get('provider') or a.get('transport')}, {lvl}): [{caps}]")
    else:
        lines.append("- (no agents enrolled)")
    lines.extend([
        "",
        "## Links",
        "- Knowledge index: `knowledge/INDEX.md`",
        "- Negative results: `knowledge/NEGATIVE.md`",
        "- Claims graph: `knowledge/CLAIMS_GRAPH.md`",
        "- Collaborative shared workspace: `shared/` and `teams/`",
    ])
    return "\n".join(lines) + "\n"


def _latest_claim(slot: Mapping[str, Any], claim_id: str = "") -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    """Unpack either a knowledge.py {current_revision, revisions} slot or a flat claim dict."""
    if isinstance(slot.get("revisions"), Mapping) and slot["revisions"]:
        revs = slot["revisions"]
        cur_key = str(slot.get("current_revision") or max(revs.keys(), key=lambda k: int(k) if str(k).isdigit() else 0))
        cur = revs.get(cur_key) or next(iter(revs.values()))
        history = [revs[k] for k in sorted(revs.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)]
        return cur, history
    return slot, list(slot.get("history") or [])


def _claim_id(record: Mapping[str, Any]) -> str:
    claim = record.get("claim")
    if isinstance(claim, Mapping):
        return str(claim.get("claim_id") or "")
    return str(record.get("claim_id") or "")


def _reference_label(value: Any) -> str:
    if not isinstance(value, Mapping):
        return str(value or "")
    identity = value.get("claim_id") or value.get("id") or value.get("contradiction_id") or value.get("seq")
    if identity is None:
        return ""
    revision = value.get("revision")
    key = f"{identity}@{revision}" if revision is not None else str(identity)
    kind = value.get("type")
    return f"{kind} {key}" if kind and kind != "claim" else key


def _withdrawn_contradictions(state: Mapping[str, Any]) -> set[str]:
    return {
        str(r["target"]["contradiction_id"]) for r in (state.get("retractions") or {}).values()
        if isinstance(r, Mapping) and isinstance(r.get("target"), Mapping) and r["target"].get("contradiction_id")
    }


def _contradiction_edge(record: Mapping[str, Any], retracted: bool = False) -> str | None:
    left = _reference_label(record.get("claim") or record.get("claim_id"))
    right = _reference_label(record.get("rival_claim") or record.get("evidence") or record.get("other_claim_id"))
    if not left or not right:
        return None
    explanation = record.get("explanation") or record.get("reason") or ""
    suffix = " [withdrawn]" if retracted else ""
    return f"`{left}` --contradicts--> `{right}` ({explanation}){suffix}"


def _evidence_kind(evidence: Mapping[str, Any]) -> str:
    return str(evidence.get("evidence_kind") or evidence.get("kind") or "evidence")


def _evidence_statement(evidence: Mapping[str, Any]) -> str:
    return str(evidence.get("statement") or evidence.get("summary") or evidence.get("detail") or "")


def render_claim_md(claim: Mapping[str, Any], knowledge_state: Mapping[str, Any], *, project: str, rev: int = 1) -> str:
    cur, history = _latest_claim(claim)
    cid = str(cur.get("claim_id") or cur.get("id") or claim.get("claim_id") or claim.get("id") or "")
    statement = str(cur.get("text") or cur.get("statement") or "")
    lines = [
        f"<!-- QUAD-MANAGED | projects/{project}/knowledge/claims/{cid}.md | rev {rev} -->",
        f"# Claim `{cid}`",
        "",
        statement,
        "",
        f"**{cur.get('status', 'proposed')}** · r{cur.get('revision', 1)} · `{cur.get('author') or cur.get('actor') or 'unknown'}`",
    ]
    unc = cur.get("uncertainty")
    if isinstance(unc, Mapping):
        factors = unc.get("factors") or []
        parts = [unc.get("level"), unc.get("basis"), *(factors if isinstance(factors, list) else [factors])]
        details = dict.fromkeys(str(part).strip() for part in parts if part and str(part).strip() != statement.strip())
        if details:
            lines.append(f"- Uncertainty: {' · '.join(details)}")
    elif unc:
        lines.append(f"- Uncertainty: {unc}")
    refs = cur.get("source_links") or cur.get("evidence") or []
    if refs:
        labels = [_reference_label(r.get("target") if isinstance(r, Mapping) and "target" in r else r) for r in refs]
        lines.append("- Evidence refs: " + ", ".join(dict.fromkeys(label for label in labels if label)))
    previous = [record for record in history if isinstance(record, Mapping) and record != cur]
    if previous:
        label = f" (last 5 of {len(previous)})" if len(previous) > 5 else ""
        lines.extend(["", f"## Prior revisions{label}"])
        for record in previous[-5:]:
            author = record.get("author") or record.get("actor") or "unknown"
            event = f" · event {record['seq']}" if record.get("seq") is not None else ""
            lines.append(f"- r{record.get('revision', '?')} · {record.get('status', 'proposed')} · `{author}`{event}")
    lines.extend(["", f"[Exact claim and revision records](../claim-audit/{quote(cid, safe='')}.json)"])
    ev_map = knowledge_state.get("evidence") or {}
    linked_ev = [(eid, e) for eid, e in ev_map.items() if isinstance(e, Mapping) and _claim_id(e) == cid]
    if linked_ev:
        lines.extend(["", "## Attached Evidence"])
        for eid, e in sorted(linked_ev):
            label = _reference_label(e.get("claim") or cid)
            withdrawn = " [withdrawn]" if e.get("retracted_by") else ""
            lines.append(f"- `{eid}` ({_evidence_kind(e)}, claim `{label}`){withdrawn}: {_evidence_statement(e)}")
    contras = [(con_id, c) for con_id, c in (knowledge_state.get("contradictions") or {}).items()
               if isinstance(c, Mapping) and cid in {
                   _claim_id(c), (c.get("rival_claim") or {}).get("claim_id"), c.get("other_claim_id"),
               }]
    if contras:
        lines.extend(["", "## Contradictions"])
        withdrawn = _withdrawn_contradictions(knowledge_state)
        for con_id, record in sorted(contras):
            edge = _contradiction_edge(record, con_id in withdrawn)
            if edge:
                lines.append(f"- `{con_id}`: {edge}")
    return "\n".join(lines) + "\n"


def render_result_md(result: Mapping[str, Any], reviews: Sequence[Mapping[str, Any]], *, project: str, rev: int = 1) -> str:
    rid = str(result.get("id") or result.get("result_id") or "")
    lines = [
        f"<!-- QUAD-MANAGED | projects/{project}/results/{rid}.md | rev {rev} -->",
        f"# Result `{rid}`",
        f"- Task: `{result.get('task_id', '')}` | Author: `{result.get('author_id') or result.get('agent_id') or ''}` | Status: **{result.get('status', '')}**",
        "",
        "## Summary",
        str(result.get("summary") or ""),
    ]
    ev = result.get("evidence") or []
    if ev:
        lines.extend(["", "## Evidence", *[f"- {x}" for x in ev]])
    if reviews:
        lines.extend(["", "## Independent Reviews"])
        for rv in reviews:
            lines.append(f"- `{rv.get('reviewer_id') or rv.get('agent_id')}` -> **{rv.get('decision', '')}**: {rv.get('critique') or rv.get('summary') or ''}")
    return "\n".join(lines) + "\n"


def _paginate_lines(header: list[str], items: list[str], base_name: str) -> dict[str, str]:
    """Split entries into 200-item pages (INDEX.md, INDEX-2.md, ...) with navigation links; nothing dropped."""
    if not items:
        return {f"{base_name}.md": "\n".join(header + ["- (none yet)"]) + "\n"}
    pages: dict[str, str] = {}
    total_pages = (len(items) + _PAGE_SIZE - 1) // _PAGE_SIZE
    for p in range(total_pages):
        chunk = items[p * _PAGE_SIZE : (p + 1) * _PAGE_SIZE]
        fname = f"{base_name}.md" if p == 0 else f"{base_name}-{p + 1}.md"
        nav = []
        if total_pages > 1:
            nav.append(f"Page {p + 1}/{total_pages}")
            if p > 0:
                prev_f = f"{base_name}.md" if p == 1 else f"{base_name}-{p}.md"
                nav.append(f"Prev: `{prev_f}`")
            if p + 1 < total_pages:
                nav.append(f"Next: `{base_name}-{p + 2}.md`")
        body = list(header)
        if nav:
            body.append(" | ".join(nav))
            body.append("")
        body.extend(chunk)
        pages[fname] = "\n".join(body) + "\n"
    return pages


def render_knowledge_index_pages(snapshot: Mapping[str, Any], project: str, *, now: str, rev: int = 1) -> dict[str, str]:
    know = snapshot.get("knowledge") or {}
    res = snapshot.get("research") or {}
    items: list[str] = []
    for cid, c in sorted((know.get("claims") or {}).items()):
        if isinstance(c, Mapping):
            cur, _ = _latest_claim(c, cid)
            txt = str(cur.get("text") or cur.get("statement") or "").replace("\n", " ")[:180]
            items.append(f"- [CLAIM `{cid}`] ({cur.get('status', 'proposed')}): {txt} -> `claims/{cid}.md`")
    for rid, r in sorted((res.get("results") or {}).items()):
        if isinstance(r, Mapping):
            txt = str(r.get("summary") or "").replace("\n", " ")[:180]
            items.append(f"- [RESULT `{rid}`] ({r.get('status', '')}, by `{r.get('author_id', '')}`): {txt} -> `../results/{rid}.md`")
    header = [
        f"<!-- QUAD-MANAGED | projects/{project}/knowledge/INDEX.md | rev {rev} -->",
        f"# Knowledge Index — {project} (updated {now})",
        "",
    ]
    return _paginate_lines(header, items, "INDEX")


def render_negative_md(snapshot: Mapping[str, Any], project: str, *, now: str, rev: int = 1) -> str:
    know = snapshot.get("knowledge") or {}
    lines = [
        f"<!-- QUAD-MANAGED | projects/{project}/knowledge/NEGATIVE.md | rev {rev} -->",
        f"# Negative Results & Refuted Claims — {project} (updated {now})",
        "",
    ]
    found = False
    for cid, c in sorted((know.get("claims") or {}).items()):
        if isinstance(c, Mapping):
            cur, _ = _latest_claim(c, cid)
            if str(cur.get("status") or "") in {"refuted", "withdrawn"}:
                found = True
                lines.append(f"- `{cid}` [{cur.get('status')}]: {cur.get('text', '')} -> `claims/{cid}.md`")
    for eid, e in sorted((know.get("evidence") or {}).items()):
        if isinstance(e, Mapping) and (e.get("result") == "negative" or _evidence_kind(e) in {"negative_result", "counterexample"}):
            found = True
            claim = _reference_label(e.get("claim") or _claim_id(e))
            withdrawn = " [withdrawn]" if e.get("retracted_by") else ""
            lines.append(f"- Evidence `{eid}` (claim `{claim}`){withdrawn}: {_evidence_statement(e)}")
            if e.get("method") and e.get("conditions"):
                lines.append(f"  - Method: {e['method']} | Conditions: {e['conditions']}")
    if not found:
        lines.append("- (no negative or refuted results recorded yet)")
    return "\n".join(lines) + "\n"


def render_claims_graph_md(snapshot: Mapping[str, Any], project: str, *, now: str, rev: int = 1) -> str:
    know = snapshot.get("knowledge") or {}
    lines = [
        f"<!-- QUAD-MANAGED | projects/{project}/knowledge/CLAIMS_GRAPH.md | rev {rev} -->",
        f"# Claims Graph — {project} (updated {now})",
        "",
    ]
    edges: list[str] = []
    for cid, c in sorted((know.get("claims") or {}).items()):
        if not isinstance(c, Mapping):
            continue
        cur, _ = _latest_claim(c, cid)
        node = f"{cid}@{cur.get('revision')}" if cur.get("revision") is not None else cid
        for ref in cur.get("source_links") or []:
            target = _reference_label(ref.get("target") if isinstance(ref, Mapping) else ref)
            relation = ref.get("relation", "evidence") if isinstance(ref, Mapping) else "evidence"
            if target:
                edges.append(f"- `{node}` --{relation}--> `{target}`")
        if cur.get("supersedes"):
            edges.append(f"- `{node}` --supersedes--> `{cur['supersedes']}`")
    withdrawn = _withdrawn_contradictions(know)
    for cid, con in sorted((know.get("contradictions") or {}).items()):
        if isinstance(con, Mapping) and (edge := _contradiction_edge(con, cid in withdrawn)):
            edges.append(f"- {edge}")
    lines.extend(edges or ["- (no links recorded yet)"])
    return "\n".join(lines) + "\n"


def render_frontier_md(snapshot: Mapping[str, Any], project: str, *, now: str, rev: int = 1) -> str | None:
    res = snapshot.get("research") or {}
    rows: list[str] = []
    for rid, r in sorted((res.get("results") or {}).items()):
        if not isinstance(r, Mapping):
            continue
        metrics = r.get("metrics")
        if isinstance(metrics, Mapping) and metrics:
            m_str = ", ".join(f"{k}={v}" for k, v in sorted(metrics.items()))
            rows.append(f"- `{rid}` ({r.get('author_id', '')}, {r.get('status', '')}): {m_str}")
    if not rows:
        return None
    header = [
        f"<!-- QUAD-MANAGED | projects/{project}/knowledge/FRONTIER.md | rev {rev} -->",
        f"# Empirical Frontier — {project} (updated {now})",
        "",
    ]
    return "\n".join(header + rows) + "\n"


def render_working_md(
    snapshot: Mapping[str, Any],
    project: str,
    agent_id: str,
    *,
    now: str,
    rev: int = 1,
    latest_notebook: str | None = None,
) -> tuple[str, str | None]:
    """Render agent WORKING.md (<=12,000 chars); overflow tried/failed lines returned for WORKING-ARCHIVE."""
    sess = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id) or {}
    gen = int(sess.get("generation") or 1)
    res = snapshot.get("research") or {}
    know = snapshot.get("knowledge") or {}
    sigs = snapshot.get("signals") or {}

    # Active assignments
    assigns = [a for a in (res.get("assignments") or {}).values()
               if isinstance(a, Mapping) and a.get("agent_id") == agent_id and a.get("status") == "active"]
    cps = [cp for cp in (know.get("checkpoints") or {}).values()
           if isinstance(cp, Mapping) and cp.get("researcher_id") == agent_id]
    cps.sort(key=lambda x: str(x.get("at") or x.get("created_at") or x.get("id") or ""), reverse=True)
    latest_cp = cps[0] if cps else {}

    lines = [
        f"<!-- QUAD-MANAGED | agents/{agent_id}/WORKING.md | rev {rev} | do not edit; write NOTEBOOK-*.md -->",
        f"# Working memory — {agent_id} in {project} (gen {gen}, updated {now})",
        "## Now",
    ]
    if assigns:
        tasks = res.get("tasks") or {}
        for a in assigns:
            tid = str(a.get("task_id") or "")
            title = str((tasks.get(tid) or {}).get("title") or "")
            lines.append(f"- Assignment `{a.get('assignment_id') or a.get('id', '')}`: task `{tid}` \"{title}\" - lease until {a.get('lease_until', '')}")
    else:
        lines.append("- No active assignment")
    if latest_cp.get("next_action"):
        lines.append(f"- Next action: {latest_cp['next_action']}")

    # Recent results (max 5)
    my_results = [r for r in (res.get("results") or {}).values()
                  if isinstance(r, Mapping) and (r.get("author_id") == agent_id or r.get("agent_id") == agent_id)]
    my_results.sort(key=lambda x: str(x.get("recorded_at") or x.get("created_at") or x.get("result_id") or ""), reverse=True)
    lines.extend(["", "## Recent results (newest first, max 5)"])
    for r in my_results[:5]:
        rid = r.get("id") or r.get("result_id") or ""
        summ = str(r.get("summary") or "").replace("\n", " ")[:300]
        lines.append(f"- `{rid}` {r.get('status', '')}: {summ} -> `results/{rid}.md`")
    if not my_results:
        lines.append("- (none)")

    # Assumptions, tried/failed, open questions
    assumptions: list[str] = []
    tried: list[str] = []
    unsure: list[str] = []
    for cp in cps:
        for a in cp.get("assumptions") or []:
            if a and str(a) not in assumptions:
                assumptions.append(str(a))
        for fm in cp.get("failed_methods") or []:
            if fm and str(fm) not in tried:
                tried.append(str(fm))
        if cp.get("uncertainty"):
            u = str(cp["uncertainty"])
            if u not in unsure:
                unsure.append(u)
    lines.extend(["", "## Assumptions (active)", *([f"- {a}" for a in assumptions[:20]] or ["- (none)"])])

    # Open help & messages
    open_helps = [h for h in (res.get("help_requests") or {}).values()
                  if isinstance(h, Mapping) and h.get("status") in {"open", "claimed"}
                  and (h.get("requester_id") == agent_id or h.get("claimant_id") == agent_id)]
    messages = sigs.get("messages") or {}
    pending_count = 0
    for delivery in (sigs.get("deliveries") or {}).values():
        if not isinstance(delivery, Mapping) or delivery.get("recipient") != agent_id:
            continue
        state = delivery.get("state") or delivery.get("status")
        message = messages.get(delivery.get("message_id")) or {}
        actionable = message.get("kind") in {"ask", "urgent"} or message.get("origin") == "owner_panel"
        if state == "pending" or (state in {"received", "processing"} and actionable):
            pending_count += 1
    lines.extend(["", "## Open questions / uncertainty", *([f"- {u}" for u in unsure[:15]] or ["- (none)"])])
    lines.extend(["", "## Help & messages (open)"])
    for h in open_helps[:10]:
        lines.append(f"- help `{h.get('help_id') or h.get('id')}` [{h.get('status')}]: {str(h.get('question', ''))[:160]}")
    lines.append(f"- pending/unanswered inbox messages: {pending_count}")

    # Teams
    my_teams = []
    for team in (res.get("teams") or {}).values():
        if not isinstance(team, Mapping):
            continue
        members = [m.get("agent_id") if isinstance(m, Mapping) else m for m in team.get("members") or []]
        if agent_id in members:
            my_teams.append((team, members))
    lines.extend(["", "## Team"])
    for team, members in my_teams[:5]:
        names = ",".join(str(m) for m in members if m)
        lines.append(f"- Team `{team.get('team_id') or team.get('id')}`: members={names}")
    if not my_teams:
        lines.append("- (solo)")

    # Pointers
    my_claims = [cid for cid, c in sorted((know.get("claims") or {}).items())
                 if isinstance(c, Mapping)
                 and agent_id in (_latest_claim(c)[0].get("author"), _latest_claim(c)[0].get("actor"))][:10]
    nb_str = latest_notebook or "(none yet)"
    lines.extend([
        "",
        "## Pointers",
        f"- Notebook: `{nb_str}`",
        f"- Claims: {', '.join(f'knowledge/claims/{c}.md' for c in my_claims) or '(none)'}",
        f"- Profile: `../../AGENTS/{agent_id}/PROFILE.md`",
    ])

    # Fit tried/failed within 12k budget; archive overflow
    base_text = "\n".join(lines) + "\n"
    kept_tried: list[str] = []
    archived_tried: list[str] = []
    budget_left = max(400, _WORKING_MAX_CHARS - len(base_text) - 200)
    used = 0
    for item in tried:
        row = f"- {item}\n"
        if used + len(row) <= budget_left:
            kept_tried.append(f"- {item}")
            used += len(row)
        else:
            archived_tried.append(f"- {item}")
    tried_block = ["", "## Tried / failed (newest first)"] + (kept_tried or ["- (none)"])
    if archived_tried:
        tried_block.append(f"- Older tried/failed entries archived in `agents/{agent_id}/WORKING-ARCHIVE-1.md`.")
    final_text = base_text + "\n".join(tried_block) + "\n"
    archive_text = None
    if archived_tried:
        archive_text = (
            f"<!-- QUAD-MANAGED | agents/{agent_id}/WORKING-ARCHIVE-1.md | updated {now} -->\n"
            f"# Archived Tried / Failed — {agent_id} in {project}\n\n"
            + "\n".join(archived_tried) + "\n"
        )
    return final_text, archive_text


def render_profile_md(
    agent_id: str,
    project_snapshots: Mapping[str, Mapping[str, Any]],
    *,
    now: str,
    rev: int = 1,
) -> str:
    """Render cross-project AGENTS/<agent_id>/PROFILE.md."""
    provider = "unknown"
    transport = "unknown"
    caps_lines: list[str] = []
    lessons: list[str] = []
    notable: list[str] = []
    active_projects: list[str] = []
    track_by_family: dict[str, list[int]] = {}

    for proj, snap in sorted(project_snapshots.items()):
        ag = ((snap.get("sessions") or {}).get("agents") or {}).get(agent_id)
        if isinstance(ag, Mapping):
            active_projects.append(f"`{proj}` (gen {ag.get('generation', 1)}, {ag.get('readiness_level') or ag.get('state')})")
            provider = str(ag.get("provider") or provider)
            transport = str(ag.get("transport") or transport)
            ev = ag.get("capability_evidence") or {}
            for c in ag.get("capabilities") or []:
                at = (ev.get(c) or {}).get("at", "") if isinstance(ev, Mapping) else ""
                entry = f"- `{c}`" + (f" (verified {at})" if at else "")
                if entry not in caps_lines:
                    caps_lines.append(entry)
        exp = (snap.get("expertise") or {}).get("dossiers") or {}
        dossier = exp.get(agent_id) if isinstance(exp, Mapping) else None
        if isinstance(dossier, Mapping):
            lesson_records = dossier.get("lessons") or {}
            for l in lesson_records.values() if isinstance(lesson_records, Mapping) else lesson_records:
                if isinstance(l, Mapping):
                    kind = l.get("lesson_kind") or l.get("kind")
                    tag = {"proven_method": "PROVEN", "verified_pitfall": "PITFALL"}.get(kind, "NOTE")
                    lessons.append(f"- [{tag}] {l.get('title', '')} — {l.get('guidance', '')} (project `{proj}`)")
        results_state = snap.get("research") or {}
        reviewed = {rv.get("result_id") for rv in (results_state.get("reviews") or {}).values()
                    if isinstance(rv, Mapping) and rv.get("decision") == "accept"}
        for rid, r in sorted((results_state.get("results") or {}).items()):
            if (isinstance(r, Mapping) and r.get("author_id") == agent_id
                    and (r.get("status") == "accepted" or (r.get("status") == "complete" and rid in reviewed))):
                notable.append(f"- `{proj}` / `{rid}`: {str(r.get('summary', ''))[:160]} -> `../../projects/{proj}/results/{rid}.md`")
        buckets = (snap.get("learning") or {}).get("buckets") or {}
        if isinstance(buckets, Mapping):
            for bkey, bval in buckets.items():
                if isinstance(bval, Mapping) and (bval.get("agent_id") == agent_id or str(bkey).startswith(f"{agent_id}|")):
                    fam = str(bval.get("task_family") or str(bkey).split("|", 1)[-1])
                    acc = track_by_family.setdefault(fam, [0, 0])
                    acc[0] += int(bval.get("accepted", bval.get("successes")) or 0)
                    acc[1] += int(bval.get("attempts", bval.get("trials")) or 0)

    lines = [
        f"<!-- QUAD-MANAGED | AGENTS/{agent_id}/PROFILE.md | rev {rev} -->",
        f"# {agent_id} — {provider} ({transport}) | updated {now}",
        "",
        "## Verified capabilities",
        *(caps_lines or ["- (none recorded)"]),
        "",
        "## Expertise (verified lessons; all projects)",
        *(lessons[:40] or ["- (none recorded yet)"]),
        "",
        "## Track record",
        *([f"- `{fam}`: {ok}/{n} accepted" for fam, (ok, n) in sorted(track_by_family.items())] or ["- (no trials yet)"]),
        "",
        "## Notable results with acceptance evidence",
        *(notable[:20] or ["- (none yet)"]),
        "",
        "## Active projects",
        *(active_projects or ["- (none)"]),
        "",
        "## Your own notes: `NOTES.md` (you may edit freely)",
    ]
    return "\n".join(lines) + "\n"


def render_org_lessons_md(project_snapshots: Mapping[str, Mapping[str, Any]], *, kind: str, now: str, rev: int = 1) -> str:
    title = "Verified Proven Methods" if kind == "proven_method" else "Verified Pitfalls & Org Mistakes"
    fname = "ORG/LESSONS.md" if kind == "proven_method" else "ORG/MISTAKES.md"
    lines = [f"<!-- QUAD-MANAGED | {fname} | rev {rev} -->", f"# {title} (updated {now})", ""]
    entries: list[str] = []
    for proj, snap in sorted(project_snapshots.items()):
        dossiers = (snap.get("expertise") or {}).get("dossiers") or {}
        if isinstance(dossiers, Mapping):
            for aid, d in sorted(dossiers.items()):
                if not isinstance(d, Mapping):
                    continue
                lesson_records = d.get("lessons") or {}
                for l in lesson_records.values() if isinstance(lesson_records, Mapping) else lesson_records:
                    if isinstance(l, Mapping) and (l.get("lesson_kind") or l.get("kind")) == kind:
                        entries.append(f"- **{l.get('title', '')}** (by `{aid}`, project `{proj}`): {l.get('guidance', '')}")
    lines.extend(entries or ["- (none recorded yet)"])
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- publisher

class DriveMemoryPublisher:
    """Event-driven Drive publication outbox backed by profile SQLite tables."""

    def __init__(self, db_path: str | Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._init_db()

    def _now(self) -> datetime:
        return self._clock().astimezone(timezone.utc)

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=15)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=15000")
            yield db
            db.commit()
        finally:
            db.close()

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS drive_files (
                path TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                project TEXT,
                last_sha TEXT,
                rev INTEGER NOT NULL DEFAULT 0,
                written_at TEXT,
                state TEXT NOT NULL DEFAULT 'written',
                last_error TEXT
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS drive_dirty (
                path TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                project TEXT,
                reason TEXT NOT NULL,
                since TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt_at TEXT
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS drive_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )""")

    def mark_dirty(self, path: str, *, scope: str, project: str | None, reason: str) -> None:
        now = _now_iso(self._clock)
        with self._connect() as db:
            db.execute(
                "INSERT INTO drive_dirty(path,scope,project,reason,since,attempts,next_attempt_at) "
                "VALUES(?,?,?,?,?,0,NULL) "
                "ON CONFLICT(path) DO UPDATE SET reason=excluded.reason",
                (path, scope, project, reason[:200], now),
            )

    def mark_dirty_from_events(self, runtime: Any, project: str) -> int:
        """Scan new runtime events since cursor and enqueue dirty Drive paths."""
        # Replay once to refresh documents skipped or misrendered by the old mapper.
        cursor_key = f"event_cursor:2:{project}"
        with self._connect() as db:
            row = db.execute("SELECT value FROM drive_meta WHERE key=?", (cursor_key,)).fetchone()
            cursor = int(row["value"]) if row else 0
            format_key = f"claim_card_format:2:{project}"
            if db.execute("INSERT OR IGNORE INTO drive_meta(key,value) VALUES(?,?)", (format_key, "1")).rowcount:
                prefix = f"projects/{project}/knowledge/claims/"
                db.execute(
                    "INSERT OR IGNORE INTO drive_dirty(path,scope,project,reason,since) "
                    "SELECT path,scope,project,?,? FROM drive_files WHERE project=? "
                    "AND substr(path,1,?)=? AND substr(path,-3)='.md'",
                    ("claim_card_format", _now_iso(self._clock), project, len(prefix), prefix),
                )
        total = 0
        snapshot: Mapping[str, Any] | None = None
        while True:
            events = runtime.events(project, after=cursor, limit=1000)
            if not events:
                break
            for ev in events:
                seq = int(ev.get("seq") or cursor)
                cursor = max(cursor, seq)
                kind = str(ev.get("kind") or "")
                body = ev.get("body") or {}
                if not isinstance(body, Mapping):
                    body = {}
                if (kind == "knowledge.retracted" or kind.startswith("research.help_")) and snapshot is None:
                    snapshot = runtime.snapshot(project)
                self._map_event(project, kind, body, snapshot or {})
                total += 1
            if len(events) < 1000:
                break
        if total:
            with self._connect() as db:
                db.execute("INSERT OR REPLACE INTO drive_meta(key,value) VALUES(?,?)", (cursor_key, str(cursor)))
        return total

    def _map_event(
        self, project: str, kind: str, body: Mapping[str, Any], snapshot: Mapping[str, Any],
    ) -> None:
        def mark_working(*agents: Any) -> None:
            for agent in dict.fromkeys(a for a in agents if isinstance(a, str) and a):
                self.mark_dirty(f"projects/{project}/agents/{agent}/WORKING.md",
                                scope="project", project=project, reason=kind)

        if kind in {"control.objective_set", "control.mode_changed", "research.strategy_approved", "research.check_verified",
                    "research.check_retracted", "research.project_completed", "research.opened", "research.assigned",
                    "research.assignment_expired", "research.assignment_cancelled", "research.result_recorded",
                    "research.review_recorded", "research.task_retired", "research.task_activated",
                    "sessions.ready", "sessions.replaced"}:
            self.mark_dirty(f"projects/{project}/PROJECT.md", scope="project", project=project, reason=kind)
        if kind in {"sessions.ready", "sessions.replaced"} and body.get("agent_id"):
            aid = str(body["agent_id"])
            self.mark_dirty(f"AGENTS/{aid}/PROFILE.md", scope="agent", project=None, reason=kind)
            mark_working(aid)
        elif kind in {"knowledge.claim_recorded", "knowledge.evidence_recorded",
                      "knowledge.contradiction_recorded", "knowledge.retracted"}:
            know = snapshot.get("knowledge") or {}
            claim = body.get("claim") or body
            evidence = body.get("evidence") or {}
            contradiction = body.get("contradiction") or {}
            retraction = body.get("retraction") or {}
            target = retraction.get("target") or {}
            if target.get("type") == "evidence":
                evidence = (know.get("evidence") or {}).get(target.get("id"), {})
            elif target.get("type") == "contradiction":
                contradiction = (know.get("contradictions") or {}).get(target.get("contradiction_id"), {})
            ids = {
                _claim_id(claim), _claim_id(evidence), _claim_id(contradiction), _claim_id(target),
                _claim_id(contradiction.get("rival_claim") or {}),
                *(_claim_id(dep) for dep in retraction.get("flagged_dependents") or []),
            }
            for cid in sorted(i for i in ids if i):
                self.mark_dirty(f"projects/{project}/knowledge/claims/{cid}.md", scope="project", project=project, reason=kind)
            self.mark_dirty(f"projects/{project}/knowledge/INDEX.md", scope="project", project=project, reason=kind)
            self.mark_dirty(f"projects/{project}/knowledge/CLAIMS_GRAPH.md", scope="project", project=project, reason=kind)
            if (kind in {"knowledge.claim_recorded", "knowledge.retracted"}
                    or evidence.get("result") == "negative" or _evidence_kind(evidence) in {"negative_result", "counterexample"}):
                self.mark_dirty(f"projects/{project}/knowledge/NEGATIVE.md", scope="project", project=project, reason=kind)
            self.mark_dirty("LIBRARY/INDEX.md", scope="org", project=None, reason=kind)
        elif kind in {"research.result_recorded", "research.review_recorded", "research.source_evaluated"}:
            result = body.get("result") or body.get("review") or body
            rid = str(result.get("result_id") or result.get("id") or "")
            if rid:
                self.mark_dirty(f"projects/{project}/results/{rid}.md", scope="project", project=project, reason=kind)
            self.mark_dirty(f"projects/{project}/knowledge/INDEX.md", scope="project", project=project, reason=kind)
            self.mark_dirty(f"projects/{project}/knowledge/FRONTIER.md", scope="project", project=project, reason=kind)
            self.mark_dirty("LIBRARY/INDEX.md", scope="org", project=None, reason=kind)
            author = result.get("author_id") or result.get("agent_id")
            mark_working(author)
            if author:
                self.mark_dirty(f"AGENTS/{author}/PROFILE.md", scope="agent", project=None, reason=kind)
        elif kind in {"knowledge.checkpoint_saved", "research.assigned", "research.assignment_expired",
                      "research.assignment_cancelled", "research.assignment_renewed"}:
            record = body.get("checkpoint") or body.get("assignment") or body
            mark_working(record.get("researcher_id"), record.get("agent_id"))
        elif kind.startswith("research.help_"):
            request = body.get("help_request") or ((snapshot.get("research") or {}).get("help_requests") or {}).get(body.get("help_id"), {})
            mark_working(request.get("requester_id"), request.get("target_agent"), request.get("claimant_id"),
                         (body.get("claim") or {}).get("agent_id"), (body.get("reply") or {}).get("agent_id"))
        elif kind.startswith("signals.") and body.get("recipient"):
            mark_working(body["recipient"])
        elif kind in {"expertise.lesson_recorded", "expertise.transfer_recorded"}:
            aid = str(body.get("agent_id") or "")
            if aid:
                self.mark_dirty(f"AGENTS/{aid}/PROFILE.md", scope="agent", project=None, reason=kind)
            self.mark_dirty("ORG/LESSONS.md", scope="org", project=None, reason=kind)
            self.mark_dirty("ORG/MISTAKES.md", scope="org", project=None, reason=kind)
            self.mark_dirty("LIBRARY/INDEX.md", scope="org", project=None, reason=kind)
        elif kind == "artifacts.recorded":
            source = body.get("source")
            rel = self._notebook_path(source)
            if rel:
                agent = rel.split("/")[1]
                self.mark_dirty(f"projects/{project}/agents/{agent}/WORKING.md", scope="project", project=project, reason=kind)
        elif kind.startswith("supervision.canary_"):
            self.mark_dirty("ORG/LESSONS.md", scope="org", project=None, reason=kind)

    @staticmethod
    def _notebook_path(source: Any) -> str | None:
        if not isinstance(source, Mapping) or source.get("kind") != "folder_drive":
            return None
        path = str(source.get("path") or "")
        parts = path.split("/")
        if len(parts) == 3 and parts[0] == "agents" and parts[2].startswith("NOTEBOOK-") and parts[2].endswith(".md"):
            return path
        return None

    def published_paths(self, project: str) -> set[str]:
        prefix = f"projects/{project}/"
        with self._connect() as db:
            rows = db.execute(
                "SELECT path FROM drive_files WHERE project=? AND last_sha IS NOT NULL", (project,),
            ).fetchall()
        return {row["path"][len(prefix):] for row in rows if row["path"].startswith(prefix)}

    def publish_org_docs(self, drive: FolderDrive, *, role_policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Ensure versioned ORG docs & role files are published to Drive if changed."""
        docs = _prompts.render_org_docs()
        if role_policy is not None:
            from .org_roles import DRIVE_PATH, render_org_policy

            docs[DRIVE_PATH] = render_org_policy(role_policy)
            docs["ORG/START_HERE.md"] += "\n[Owner and team role preferences](ROLE_PREFERENCES.md)\n"
        written = 0
        unchanged = 0
        errors: list[str] = []
        now = _now_iso(self._clock)
        with self._connect() as db:
            for rel, text in docs.items():
                row = db.execute("SELECT last_sha, rev FROM drive_files WHERE path=?", (rel,)).fetchone()
                last_sha = str(row["last_sha"]) if row and row["last_sha"] else None
                rev = int(row["rev"] or 0) + 1 if row else 1
                try:
                    target = drive.root_path(rel)
                    res = drive.write_managed(target, text.encode("utf-8"), last_sha=last_sha)
                    if res.get("unchanged"):
                        unchanged += 1
                    else:
                        written += 1
                    db.execute(
                        "INSERT INTO drive_files(path,scope,project,last_sha,rev,written_at,state,last_error) "
                        "VALUES(?,?,?,?,?,?,?,NULL) "
                        "ON CONFLICT(path) DO UPDATE SET last_sha=excluded.last_sha, rev=excluded.rev, "
                        "written_at=excluded.written_at, state='written', last_error=NULL",
                        (rel, "org", None, res["sha256"], rev, now, "written"),
                    )
                except Exception as exc:
                    errors.append(f"{rel}: {exc}")
                    db.execute(
                        "INSERT INTO drive_files(path,scope,project,last_sha,rev,written_at,state,last_error) "
                        "VALUES(?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(path) DO UPDATE SET state='failed', last_error=excluded.last_error",
                        (rel, "org", None, last_sha, rev, now, "failed", str(exc)[:300]),
                    )
        return {"written": written, "unchanged": unchanged, "errors": errors}

    def publish_replacement_memory(self, drive: FolderDrive, runtime: Any, project: str, agent_id: str) -> None:
        """Publish just the two memory files named in a replacement prompt, even while paused."""
        profile = f"AGENTS/{agent_id}/PROFILE.md"
        working = f"projects/{project}/agents/{agent_id}/WORKING.md"
        for rel in (profile, working):
            drive.root_path(rel)  # validate both owner-controlled identifiers before writing the queue
        self.mark_dirty(profile, scope="agent", project=None, reason="replacement")
        self.mark_dirty(working, scope="project", project=project, reason="replacement")
        result = self.publish_cycle(drive, runtime, runtime.projects(), only_paths={profile, working})
        if result["written"] != 2 or any(not drive.root_path(rel).is_file() for rel in (profile, working)):
            raise OSError("Could not publish replacement PROFILE.md and WORKING.md in the local Drive mirror")

    def publish_cycle(
        self,
        drive: FolderDrive,
        runtime: Any,
        projects: Sequence[str],
        *,
        budget_s: float = 10.0,
        latest_notebooks: Mapping[tuple[str, str], str] | None = None,
        library_renderer: Callable[[Mapping[str, Mapping[str, Any]]], str] | None = None,
        only_paths: set[str] | None = None,
    ) -> dict[str, Any]:
        """Publish due dirty files within time budget using current snapshots; exponential backoff on error."""
        started = time.monotonic()
        now_dt = self._now()
        now = now_dt.isoformat(timespec="seconds")
        if only_paths is None:
            for p in projects:
                self.mark_dirty_from_events(runtime, p)

        with self._connect() as db:
            dirty_rows = db.execute(
                "SELECT * FROM drive_dirty WHERE next_attempt_at IS NULL OR next_attempt_at <= ? "
                "ORDER BY since ASC",
                (now,),
            ).fetchall()
        if not dirty_rows:
            return {"written": 0, "failed": 0, "skipped": 0}
        snapshots: dict[str, dict[str, Any]] = {p: runtime.snapshot(p) for p in projects}
        written = failed = skipped = 0
        for row in dirty_rows:
            if row["project"] is not None and row["project"] not in snapshots:
                continue  # A partial cycle must leave other projects queued for their own snapshot.
            if only_paths is not None and row["path"] not in only_paths:
                continue
            if (time.monotonic() - started) >= budget_s:
                break
            rel = str(row["path"])
            proj = row["project"]
            with self._connect() as db:
                f_row = db.execute("SELECT last_sha, rev FROM drive_files WHERE path=?", (rel,)).fetchone()
            last_sha = str(f_row["last_sha"]) if f_row and f_row["last_sha"] else None
            next_rev = (int(f_row["rev"] or 0) + 1) if f_row else 1
            try:
                files_to_write = self._render_target(
                    rel, proj, snapshots, now=now, rev=next_rev,
                    latest_notebooks=latest_notebooks or {},
                    library_renderer=library_renderer,
                )
                if not files_to_write:
                    skipped += 1
                    with self._connect() as db:
                        db.execute("DELETE FROM drive_dirty WHERE path=?", (rel,))
                    continue
                for out_rel, content in files_to_write.items():
                    target = drive.root_path(out_rel)
                    croot = drive.project_root(proj, create=True) if proj else drive.root
                    # Each rendered path has its own publication baseline. Secondary
                    # outputs can also predate this publisher or be edited manually.
                    with self._connect() as db:
                        out_row = db.execute("SELECT last_sha, rev FROM drive_files WHERE path=?", (out_rel,)).fetchone()
                    out_sha = str(out_row["last_sha"]) if out_row and out_row["last_sha"] else None
                    out_rev = (int(out_row["rev"] or 0) + 1) if out_row else next_rev
                    res = drive.write_managed(target, content.encode("utf-8"), last_sha=out_sha, conflict_root=croot)
                    with self._connect() as db:
                        db.execute(
                            "INSERT INTO drive_files(path,scope,project,last_sha,rev,written_at,state,last_error) "
                            "VALUES(?,?,?,?,?,?,?,NULL) "
                            "ON CONFLICT(path) DO UPDATE SET last_sha=excluded.last_sha, rev=excluded.rev, "
                            "written_at=excluded.written_at, state='written', last_error=NULL",
                            (out_rel, str(row["scope"]), proj, res["sha256"], out_rev, now, "written"),
                        )
                with self._connect() as db:
                    db.execute("DELETE FROM drive_dirty WHERE path=?", (rel,))
                written += 1
            except Exception as exc:
                failed += 1
                attempts = int(row["attempts"] or 0) + 1
                backoff = min(60 * (2 ** (attempts - 1)), 3600)
                nxt = (now_dt + timedelta(seconds=backoff)).isoformat(timespec="seconds")
                with self._connect() as db:
                    db.execute(
                        "UPDATE drive_dirty SET attempts=?, next_attempt_at=? WHERE path=?",
                        (attempts, nxt, rel),
                    )
                    db.execute(
                        "INSERT INTO drive_files(path,scope,project,last_sha,rev,written_at,state,last_error) "
                        "VALUES(?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(path) DO UPDATE SET state='failed', last_error=excluded.last_error",
                        (rel, str(row["scope"]), proj, last_sha, next_rev, now, "failed", str(exc)[:300]),
                    )
        return {"written": written, "failed": failed, "skipped": skipped}

    def _render_target(
        self,
        rel: str,
        project: str | None,
        snapshots: Mapping[str, Mapping[str, Any]],
        *,
        now: str,
        rev: int,
        latest_notebooks: Mapping[tuple[str, str], str],
        library_renderer: Callable[[Mapping[str, Mapping[str, Any]]], str] | None,
    ) -> dict[str, str]:
        if rel == "ORG/LESSONS.md":
            return {rel: render_org_lessons_md(snapshots, kind="proven_method", now=now, rev=rev)}
        if rel == "ORG/MISTAKES.md":
            return {rel: render_org_lessons_md(snapshots, kind="verified_pitfall", now=now, rev=rev)}
        if rel == "LIBRARY/INDEX.md":
            if callable(library_renderer):
                return {rel: library_renderer(snapshots)}
            return {}
        if rel.startswith("AGENTS/") and rel.endswith("/PROFILE.md"):
            aid = rel.split("/")[1]
            return {rel: render_profile_md(aid, snapshots, now=now, rev=rev)}
        if not project or project not in snapshots:
            return {}
        snap = snapshots[project]
        prefix = f"projects/{project}/"
        sub = rel[len(prefix):] if rel.startswith(prefix) else rel
        if sub == "PROJECT.md":
            return {rel: render_project_md(snap, project, now=now, rev=rev)}
        if sub == "knowledge/INDEX.md":
            pages = render_knowledge_index_pages(snap, project, now=now, rev=rev)
            return {f"projects/{project}/knowledge/{fname}": txt for fname, txt in pages.items()}
        if sub == "knowledge/NEGATIVE.md":
            return {rel: render_negative_md(snap, project, now=now, rev=rev)}
        if sub == "knowledge/CLAIMS_GRAPH.md":
            return {rel: render_claims_graph_md(snap, project, now=now, rev=rev)}
        if sub == "knowledge/FRONTIER.md":
            txt = render_frontier_md(snap, project, now=now, rev=rev)
            return {rel: txt} if txt else {}
        if sub.startswith("knowledge/claims/") and sub.endswith(".md"):
            cid = sub[len("knowledge/claims/"):-3]
            know = snap.get("knowledge") or {}
            claim = (know.get("claims") or {}).get(cid)
            if isinstance(claim, Mapping):
                audit_path = f"{prefix}knowledge/claim-audit/{cid}.json"
                exact = json.dumps(claim, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                # Publish the linked record before the card. Any failed write leaves this dirty path queued.
                return {audit_path: exact, rel: render_claim_md(claim, know, project=project, rev=rev)}
            return {}
        if sub.startswith("results/") and sub.endswith(".md"):
            rid = sub[len("results/"):-3]
            res_state = snap.get("research") or {}
            result = (res_state.get("results") or {}).get(rid)
            if isinstance(result, Mapping):
                revs = [rv for rv in (res_state.get("reviews") or {}).values()
                        if isinstance(rv, Mapping) and rv.get("result_id") == rid]
                return {rel: render_result_md(result, revs, project=project, rev=rev)}
            return {}
        if sub.startswith("agents/") and sub.endswith("/WORKING.md"):
            parts = sub.split("/")
            if len(parts) == 3:
                aid = parts[1]
                nb = latest_notebooks.get((project, aid))
                if not nb:
                    artifacts = ((snap.get("artifacts") or {}).get("items") or {}).values()
                    imported = (
                        self._notebook_path(source) for artifact in artifacts
                        for source in artifact.get("sources") or []
                    )
                    candidate = max((path for path in imported if path and path.startswith(f"agents/{aid}/")), default=None)
                    if candidate:
                        nb = f"projects/{project}/{candidate}"
                w_txt, arch_txt = render_working_md(snap, project, aid, now=now, rev=rev, latest_notebook=nb)
                out = {rel: w_txt}
                if arch_txt:
                    out[f"projects/{project}/agents/{aid}/WORKING-ARCHIVE-1.md"] = arch_txt
                return out
        return {}

    def status(self) -> dict[str, Any]:
        with self._connect() as db:
            pending = int(db.execute("SELECT COUNT(*) FROM drive_dirty").fetchone()[0])
            failed = int(db.execute("SELECT COUNT(*) FROM drive_files WHERE state='failed'").fetchone()[0])
            written = int(db.execute("SELECT COUNT(*) FROM drive_files WHERE state='written'").fetchone()[0])
            err_row = db.execute("SELECT path, last_error FROM drive_files WHERE state='failed' ORDER BY written_at DESC LIMIT 1").fetchone()
        return {
            "pending": pending,
            "failed": failed,
            "written": written,
            "last_error": f"{err_row['path']}: {err_row['last_error']}" if err_row else None,
        }
