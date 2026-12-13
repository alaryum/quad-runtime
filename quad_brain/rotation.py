"""Quadron 48-hour manual rotation assistant (K6).

Automates pre-rotation draining, scoped checkpointing, generation replacement
fencing, single-action Turkish owner guidance + clean English handoff prompt
generation, post-proof authority rebinding, and provenance-tagged archiving of
late replies from fenced generations without modifying active tasks.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import re
from typing import Any, Mapping


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("runtime clock must return a timezone-aware datetime")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _now_iso(runtime: Any) -> str:
    clock = getattr(runtime, "clock", None)
    dt = clock() if callable(clock) else datetime.now(timezone.utc)
    return _iso(dt)


def _require_owner(principal: Mapping[str, Any], project: str) -> dict[str, Any]:
    if not isinstance(principal, Mapping):
        raise PermissionError("owner principal is required")
    for field in ("id", "role", "project"):
        val = principal.get(field)
        if not isinstance(val, str) or not val.strip():
            raise PermissionError(f"owner principal is missing {field}")
    gen = principal.get("generation")
    if isinstance(gen, bool) or not isinstance(gen, int) or gen < 1:
        raise PermissionError("owner principal generation must be a positive integer")
    clean = {
        "id": principal["id"].strip(),
        "role": principal["role"].strip(),
        "project": principal["project"].strip(),
        "generation": gen,
    }
    if clean["project"] != project:
        raise PermissionError("owner principal is not authorized for this project")
    if clean["role"] != "owner":
        raise PermissionError("Quadron rotation requires owner authority")
    return clean


def _command(
    runtime: Any,
    project: str,
    principal: Mapping[str, Any],
    command_id: str,
    kind: str,
    body: dict[str, Any],
) -> dict[str, Any]:
    return {
        "v": 1,
        "id": command_id,
        "project": project,
        "actor": principal["id"],
        "generation": principal["generation"],
        "kind": kind,
        "at": _now_iso(runtime),
        "body": body,
    }


def _safe_token(value: str, limit: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("_")[:limit] or "item"


def _clean_str_list(values: list[str] | None) -> list[str]:
    if not values:
        return []
    result: list[str] = []
    for item in values:
        if isinstance(item, str) and item.strip():
            text = item.strip()
            if text not in result:
                result.append(text)
    return result


def _truncate(text: str, limit: int) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _collect_agent_work(snapshot: Mapping[str, Any], agent_id: str) -> dict[str, Any]:
    research = snapshot.get("research") or {}
    tasks_map = research.get("tasks") or {}
    assignments_map = research.get("assignments") or {}
    help_map = research.get("help_requests") or {}

    active_assignments: list[dict[str, Any]] = []
    active_tasks: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()
    for assignment_id in sorted(assignments_map):
        assignment = assignments_map[assignment_id]
        if assignment.get("agent_id") == agent_id and assignment.get("status") == "active":
            active_assignments.append(dict(assignment))
            task_id = assignment.get("task_id")
            if isinstance(task_id, str) and task_id not in seen_task_ids and task_id in tasks_map:
                seen_task_ids.add(task_id)
                active_tasks.append(dict(tasks_map[task_id]))

    open_help_requests: list[dict[str, Any]] = []
    for help_id in sorted(help_map):
        req = help_map[help_id]
        if req.get("status") in {"open", "claimed", "awaiting_requester"} and (
            req.get("requester_id") == agent_id or req.get("claimant_id") == agent_id
        ):
            open_help_requests.append(dict(req))

    signals = snapshot.get("signals") or {}
    deliveries_map = signals.get("deliveries") or {}
    messages_map = signals.get("messages") or {}
    pending_signals: list[dict[str, Any]] = []
    for delivery_id in sorted(deliveries_map):
        delivery = deliveries_map[delivery_id]
        if delivery.get("recipient") == agent_id and delivery.get("state") in {"pending", "received", "processing"}:
            msg = messages_map.get(delivery.get("message_id"), {})
            pending_signals.append({
                "delivery_id": delivery_id,
                "message_id": delivery.get("message_id"),
                "state": delivery.get("state"),
                "subject": msg.get("subject", ""),
                "sender": msg.get("sender", ""),
            })

    effects_map = (snapshot.get("runtime") or {}).get("effects") or {}
    unresolved_effects: list[dict[str, Any]] = []
    for fx_id in sorted(effects_map):
        effect = effects_map[fx_id]
        if effect.get("claimant") == agent_id and effect.get("state") in {
            "reserved",
            "handoff_authorized",
            "uncertain",
        }:
            unresolved_effects.append({"effect_id": fx_id, **dict(effect)})

    # Scope checkpoints strictly to this researcher (E6 / K6: never pick another agent's newer checkpoint).
    knowledge = snapshot.get("knowledge") or {}
    checkpoints_map = knowledge.get("checkpoints") or {}
    agent_token_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(agent_id)}(?![A-Za-z0-9])")
    scoped_checkpoints: list[dict[str, Any]] = []
    for cp in checkpoints_map.values():
        if not isinstance(cp, Mapping):
            continue
        if (
            cp.get("researcher_id") == agent_id
            or cp.get("actor") == agent_id
            or agent_token_re.search(str(cp.get("checkpoint_id", "")))
            or agent_token_re.search(str(cp.get("title", "")))
        ):
            scoped_checkpoints.append(dict(cp))
    scoped_checkpoints.sort(key=lambda item: int(item.get("seq", 0)), reverse=True)

    return {
        "active_assignments": active_assignments,
        "active_tasks": active_tasks,
        "open_help_requests": open_help_requests,
        "pending_signals": pending_signals,
        "unresolved_effects": unresolved_effects,
        "scoped_checkpoints": scoped_checkpoints,
    }


def _build_next_step(work: Mapping[str, Any], open_requests: list[str]) -> str:
    tasks = work["active_tasks"]
    assignments = work["active_assignments"]
    help_reqs = work["open_help_requests"]
    pending = work["pending_signals"]
    if tasks:
        primary = tasks[0]
        matching_assign = next(
            (a["assignment_id"] for a in assignments if a.get("task_id") == primary["id"]),
            assignments[0]["assignment_id"] if assignments else "unassigned",
        )
        return (
            f"Resume task {primary['id']} (assignment {matching_assign}): "
            f"{primary.get('title', '')} — {primary.get('objective', '')}"
        )
    if help_reqs:
        req = help_reqs[0]
        return f"Address open help request {req['help_id']} on task {req['task_id']}: {req.get('question', '')}"
    if pending:
        sig = pending[0]
        return f"Process pending signal delivery {sig['delivery_id']} ({sig.get('subject') or sig.get('message_id')})."
    if open_requests:
        return f"Handle open request: {open_requests[0]}"
    return "Confirm readiness and await the next scheduled research assignment."


def replacement_memory_summary(snapshot: Mapping[str, Any], agent_id: str) -> str:
    """Build a small generation-independent recovery cue for a replacement conversation."""
    work = _collect_agent_work(snapshot, agent_id)
    checkpoint = next(iter(work["scoped_checkpoints"]), {})
    lines = []
    for key, label in (("next_action", "Checkpoint next action"), ("summary", "Checkpoint summary")):
        if checkpoint.get(key):
            lines.append(f"{label}: {str(checkpoint[key])[:450]}")
    lines.append(_build_next_step(work, []))
    if work["open_help_requests"]:
        ids = ", ".join(str(item.get("help_id", "")) for item in work["open_help_requests"][:5])
        lines.append(f"Open help requests: {ids}")
    return _truncate("\n".join(lines), 1500)


def _render_manual_resume_prompt(
    *,
    project: str,
    agent_id: str,
    previous_generation: int,
    next_generation: int,
    new_endpoint_ref: str,
    challenge_id: str,
    challenge: str,
    checkpoint_id: str,
    work: Mapping[str, Any],
    working_notes: str,
    expertise: list[str],
    failed_methods: list[str],
    open_requests: list[str],
    next_step: str,
) -> str:
    lines: list[str] = [
        f"QUAD HANDOFF & GENERATION ROTATION — {agent_id} (gen {previous_generation} -> gen {next_generation})",
        f"Project: {project}",
        f"Stable Identity: {agent_id}",
        f"Active Generation: {next_generation} (replaces fenced gen {previous_generation})",
        f"Bound Endpoint: {new_endpoint_ref}",
        f"Scoped Checkpoint: {checkpoint_id}",
        "",
        "=== VERIFICATION CHALLENGE (REQUIRED FIRST REPLY) ===",
        f"Challenge ID: {challenge_id}",
        f"Challenge Token: {challenge}",
        "Reply with:",
        f"1. Identity: {agent_id}",
        f"2. Challenge Response: {challenge}",
        "3. Understood: concise account of your active task(s) and next step",
        "4. Memory Account: confirm what you restored from this handoff and note any pre-checkpoint gap",
        "",
        "=== ACTIVE ASSIGNMENTS ===",
    ]
    if work["active_assignments"]:
        tasks_by_id = {t["id"]: t for t in work["active_tasks"]}
        for a in work["active_assignments"]:
            task = tasks_by_id.get(a["task_id"], {})
            lines.append(
                f"- Assignment {a['assignment_id']} | Task {a['task_id']}: "
                f"{task.get('title', '(untitled)')} — {task.get('objective', '')}"
            )
    else:
        lines.append("- None")

    lines.append("")
    lines.append("=== WORKING NOTES ===")
    lines.append(working_notes.strip() if working_notes.strip() else "- None recorded.")

    lines.append("")
    lines.append("=== EXPERTISE ===")
    if expertise:
        for item in expertise:
            lines.append(f"- {item}")
    else:
        lines.append("- None recorded.")

    lines.append("")
    lines.append("=== FAILED METHODS (DO NOT REPEAT WITHOUT NEW EVIDENCE) ===")
    if failed_methods:
        for item in failed_methods:
            lines.append(f"- {item}")
    else:
        lines.append("- None recorded.")

    lines.append("")
    lines.append("=== OPEN REQUESTS & PENDING SIGNALS ===")
    any_open = False
    for req_text in open_requests:
        lines.append(f"- Request: {req_text}")
        any_open = True
    for hreq in work["open_help_requests"]:
        lines.append(
            f"- Help {hreq['help_id']} (task {hreq['task_id']}, status={hreq['status']}): {hreq.get('question', '')}"
        )
        any_open = True
    for sig in work["pending_signals"]:
        lines.append(
            f"- Signal {sig['delivery_id']} (state={sig['state']}): {sig.get('subject') or sig.get('message_id')}"
        )
        any_open = True
    if not any_open:
        lines.append("- None")

    if work["unresolved_effects"]:
        lines.append("")
        lines.append("=== UNRESOLVED EFFECTS (OBSERVE/RECONCILE — DO NOT BLINDLY REPEAT) ===")
        for fx in work["unresolved_effects"]:
            lines.append(f"- Effect {fx['effect_id']} (state={fx['state']}, epoch={fx['epoch']})")

    lines.extend([
        "",
        "=== EXACT NEXT STEP ===",
        next_step,
    ])
    return "\n".join(lines)


def _render_owner_instruction_tr(
    *,
    project: str,
    agent_id: str,
    previous_generation: int,
    next_generation: int,
    new_endpoint_ref: str,
    challenge_id: str,
    checkpoint_id: str,
    work: Mapping[str, Any],
    open_requests: list[str],
) -> str:
    task_count = len(work["active_tasks"])
    open_count = len(open_requests) + len(work["open_help_requests"]) + len(work["pending_signals"])
    unresolved_count = len(work["unresolved_effects"])
    lines = [
        f"Sahip Talimatı ({project} / {agent_id} — 48 saatlik rotasyon, nesil {previous_generation} -> {next_generation}):",
        f"1. Yeni sohbet uç noktasına ({new_endpoint_ref}) aşağıdaki hazır İngilizce devir metnini tek seferde yapıştırın.",
        f"2. {agent_id} yanıtında doğrulama kodunu (challenge_id={challenge_id}) ve sıradaki adımı doğruladıktan sonra rotasyonu tamamlayın.",
        f"Durum özeti: {task_count} aktif görev, {open_count} açık istek/sinyal, kontrol noktası `{checkpoint_id}`.",
    ]
    if unresolved_count:
        lines.append(
            f"Uyarı: {unresolved_count} adet tamamlanmamış etki var; yeni nesil onaylanana kadar kör tekrar yapılmayacaktır."
        )
    return "\n".join(lines)


def prepare_rotation(
    runtime: Any,
    project: str,
    agent_id: str,
    *,
    owner_principal: dict[str, Any],
    new_endpoint_ref: str,
    challenge_id: str,
    challenge: str,
    working_notes: str = "",
    expertise: list[str] | None = None,
    failed_methods: list[str] | None = None,
    open_requests: list[str] | None = None,
) -> dict[str, Any]:
    """Drain outgoing generation, save scoped checkpoint, start ``sessions.replace``, and generate resume prompt."""
    owner = _require_owner(owner_principal, project)
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise ValueError("agent_id must be a non-empty string")
    agent_id = agent_id.strip()

    snapshot = runtime.snapshot(project)
    agents = (snapshot.get("sessions") or {}).get("agents") or {}
    agent = agents.get(agent_id)
    if agent is None:
        raise KeyError(f"unknown agent: {agent_id}")

    current_generation = int(agent["generation"])
    next_generation = current_generation + 1
    work = _collect_agent_work(snapshot, agent_id)
    clean_expertise = _clean_str_list(expertise)
    clean_failed = _clean_str_list(failed_methods)
    clean_open_requests = _clean_str_list(open_requests)
    next_step = _build_next_step(work, clean_open_requests)

    # 1. Stop new assignments to the outgoing generation during drain if currently ready.
    drain_events: list[dict[str, Any]] = []
    if agent.get("state") == "ready":
        drain_cmd = _command(
            runtime,
            project,
            owner,
            f"rot-drain:{_safe_token(agent_id)}:g{current_generation}:{_safe_token(challenge_id)}",
            "sessions.observe",
            {
                "agent_id": agent_id,
                "generation": current_generation,
                "observation": "busy",
            },
        )
        drain_events = runtime.submit(drain_cmd, principal=owner)

    # 2. Record a scoped pre-rotation checkpoint in knowledge (or reuse if identical already saved).
    checkpoint_id = f"rot-{_safe_token(agent_id)}-g{current_generation}-g{next_generation}-{_safe_token(challenge_id)}"
    checkpoint_events: list[dict[str, Any]] = []
    prior_checkpoint_id = (
        work["scoped_checkpoints"][0]["checkpoint_id"] if work["scoped_checkpoints"] else None
    )

    if "knowledge" in getattr(runtime, "domains", {}):
        existing_cps = (snapshot.get("knowledge") or {}).get("checkpoints") or {}
        if checkpoint_id not in existing_cps:
            task_ids = [t["id"] for t in work["active_tasks"]]
            assign_ids = [a["assignment_id"] for a in work["active_assignments"]]
            summary_parts = [
                f"Pre-rotation checkpoint for {agent_id} (gen {current_generation} -> {next_generation}).",
                f"Active tasks: {', '.join(task_ids) if task_ids else 'none'}.",
                f"Active assignments: {', '.join(assign_ids) if assign_ids else 'none'}.",
            ]
            if working_notes.strip():
                summary_parts.append(f"Notes: {working_notes.strip()}")
            if clean_expertise:
                summary_parts.append(f"Expertise: {', '.join(clean_expertise)}")
            if clean_failed:
                summary_parts.append(f"Failed methods: {'; '.join(clean_failed)}")
            if clean_open_requests:
                summary_parts.append(f"Open requests: {'; '.join(clean_open_requests)}")

            # Everything the outgoing generation knows goes into its own field, whole: the
            # successor's restore packet can only return what the checkpoint kept.
            assumptions: list[str] = [f"scope:agent={agent_id};gen={current_generation}->{next_generation}"]

            cp_cmd = _command(
                runtime,
                project,
                owner,
                f"rot-cp:{checkpoint_id}",
                "knowledge.checkpoint",
                {
                    "checkpoint_id": checkpoint_id,
                    "title": _truncate(f"{agent_id} rotation g{current_generation}->g{next_generation}", 240),
                    "summary": " ".join(summary_parts),
                    "next_action": next_step,
                    "dependencies": [],
                    "assumptions": assumptions,
                    **({"expertise_notes": clean_expertise} if clean_expertise else {}),
                    **({"failed_methods": clean_failed} if clean_failed else {}),
                    **({"working_notes": working_notes.strip()} if working_notes.strip() else {}),
                    **({"open_requests": clean_open_requests} if clean_open_requests else {}),
                },
            )
            checkpoint_events = runtime.submit(cp_cmd, principal=owner)

    # 3. Start sessions.replace for generation = current + 1.
    replace_cmd = _command(
        runtime,
        project,
        owner,
        f"rot-replace:{_safe_token(agent_id)}:g{next_generation}:{_safe_token(challenge_id)}",
        "sessions.replace",
        {
            "agent_id": agent_id,
            "generation": next_generation,
            "endpoint_ref": new_endpoint_ref,
            "challenge_id": challenge_id,
            "challenge": challenge,
        },
    )
    replace_events = runtime.submit(replace_cmd, principal=owner)

    manual_resume_prompt = _render_manual_resume_prompt(
        project=project,
        agent_id=agent_id,
        previous_generation=current_generation,
        next_generation=next_generation,
        new_endpoint_ref=new_endpoint_ref,
        challenge_id=challenge_id,
        challenge=challenge,
        checkpoint_id=checkpoint_id,
        work=work,
        working_notes=working_notes,
        expertise=clean_expertise,
        failed_methods=clean_failed,
        open_requests=clean_open_requests,
        next_step=next_step,
    )
    owner_instruction_tr = _render_owner_instruction_tr(
        project=project,
        agent_id=agent_id,
        previous_generation=current_generation,
        next_generation=next_generation,
        new_endpoint_ref=new_endpoint_ref,
        challenge_id=challenge_id,
        checkpoint_id=checkpoint_id,
        work=work,
        open_requests=clean_open_requests,
    )

    return {
        "project": project,
        "agent_id": agent_id,
        "previous_generation": current_generation,
        "next_generation": next_generation,
        "new_endpoint_ref": new_endpoint_ref,
        "challenge_id": challenge_id,
        "checkpoint_id": checkpoint_id,
        "prior_scoped_checkpoint_id": prior_checkpoint_id,
        "active_tasks": work["active_tasks"],
        "active_assignments": work["active_assignments"],
        "pending_signals": work["pending_signals"],
        "open_help_requests": work["open_help_requests"],
        "unresolved_effects": work["unresolved_effects"],
        "working_notes": working_notes,
        "expertise": clean_expertise,
        "failed_methods": clean_failed,
        "open_requests": clean_open_requests,
        "next_step": next_step,
        "manual_resume_prompt": manual_resume_prompt,
        "owner_instruction_tr": owner_instruction_tr,
        "owner_action": {
            "action_count": 1,
            "target_endpoint": new_endpoint_ref,
            "summary_tr": owner_instruction_tr,
        },
        "drain_events": drain_events,
        "checkpoint_events": checkpoint_events,
        "replace_events": replace_events,
    }


def complete_rotation(
    runtime: Any,
    project: str,
    agent_id: str,
    *,
    owner_principal: dict[str, Any],
    challenge_id: str,
    challenge_response: str,
    understood: str,
    memory_account: str,
    tools_verified: list[str] | None = None,
    workspace_proof: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify the replacement generation via ``sessions.prove`` and fence the old generation via ``control.grant``."""
    owner = _require_owner(owner_principal, project)
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise ValueError("agent_id must be a non-empty string")
    agent_id = agent_id.strip()

    snapshot = runtime.snapshot(project)
    agents = (snapshot.get("sessions") or {}).get("agents") or {}
    agent = agents.get(agent_id)
    if agent is None:
        raise KeyError(f"unknown agent: {agent_id}")
    replacement = agent.get("replacement")
    if not isinstance(replacement, Mapping):
        raise ValueError(f"agent {agent_id!r} has no pending replacement rotation")

    fenced_generation = int(agent["generation"])
    new_generation = int(replacement["generation"])

    prove_body: dict[str, Any] = {
        "agent_id": agent_id,
        "generation": new_generation,
        "challenge_id": challenge_id,
        "response": challenge_response,
        "identity": agent_id,
        "understood": understood,
        "memory": memory_account,
    }
    if tools_verified is not None:
        prove_body["tools_verified"] = list(tools_verified)
    if workspace_proof is not None:
        prove_body["workspace_proof"] = dict(workspace_proof)
    prove_cmd = _command(
        runtime,
        project,
        owner,
        f"rot-prove:{_safe_token(agent_id)}:g{new_generation}:{_safe_token(challenge_id)}",
        "sessions.prove",
        prove_body,
    )

    # Grant control authority to the new generation, atomically fencing old generation writes.
    grants = (snapshot.get("control") or {}).get("grants") or {}
    existing_grant = grants.get(agent_id) or {}
    roles = replacement.get("roles") or agent.get("roles") or []
    grant_role = existing_grant.get("role") or (roles[0] if roles else "researcher")
    if grant_role == "owner":
        grant_role = "researcher"

    grant_events: list[dict[str, Any]] = []
    if existing_grant != {"role": grant_role, "generation": new_generation}:
        grant_cmd = _command(
            runtime,
            project,
            owner,
            f"rot-grant:{_safe_token(agent_id)}:g{new_generation}:{_safe_token(challenge_id)}",
            "control.grant",
            {
                "id": agent_id,
                "role": grant_role,
                "generation": new_generation,
            },
        )
        if hasattr(runtime, "submit_batch"):
            prove_events, grant_events = runtime.submit_batch([prove_cmd, grant_cmd], principal=owner)
        else:
            prove_events = runtime.submit(prove_cmd, principal=owner)
            grant_events = runtime.submit(grant_cmd, principal=owner)
    else:
        prove_events = runtime.submit(prove_cmd, principal=owner)

    updated_snapshot = runtime.snapshot(project)
    work = _collect_agent_work(updated_snapshot, agent_id)
    tasks_by_id = {t["id"]: t for t in work["active_tasks"]}
    rebound_tasks = [
        {
            "task_id": a["task_id"],
            "assignment_id": a["assignment_id"],
            "title": tasks_by_id.get(a["task_id"], {}).get("title", ""),
            "objective": tasks_by_id.get(a["task_id"], {}).get("objective", ""),
            "previous_generation": fenced_generation,
            "new_generation": new_generation,
        }
        for a in work["active_assignments"]
    ]

    updated_agent = updated_snapshot["sessions"]["agents"][agent_id]
    return {
        "project": project,
        "agent_id": agent_id,
        "new_generation": new_generation,
        "fenced_generation": fenced_generation,
        "endpoint_ref": updated_agent["endpoint_ref"],
        "role": grant_role,
        "readiness": updated_agent["readiness"],
        "state": updated_agent["state"],
        "tools_verified": _clean_str_list(tools_verified),
        "understood": understood,
        "memory_account": memory_account,
        "rebound_tasks": rebound_tasks,
        "pending_signals": work["pending_signals"],
        "open_help_requests": work["open_help_requests"],
        "prove_events": prove_events,
        "grant_events": grant_events,
    }


def archive_stale_reply(
    runtime: Any,
    project: str,
    *,
    agent_id: str,
    stale_generation: int,
    task_id: str,
    assignment_id: str,
    content_text: str,
    owner_principal: dict[str, Any],
) -> dict[str, Any]:
    """Preserve a late old-generation reply with provenance WITHOUT modifying or closing the current task."""
    owner = _require_owner(owner_principal, project)
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise ValueError("agent_id must be a non-empty string")
    if isinstance(stale_generation, bool) or not isinstance(stale_generation, int) or stale_generation < 1:
        raise ValueError("stale_generation must be a positive integer")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if not isinstance(assignment_id, str) or not assignment_id.strip():
        raise ValueError("assignment_id must be a non-empty string")
    if not isinstance(content_text, str) or not content_text.strip():
        raise ValueError("content_text must be a non-empty string")

    agent_id = agent_id.strip()
    task_id = task_id.strip()
    assignment_id = assignment_id.strip()

    snapshot = runtime.snapshot(project)
    agent = ((snapshot.get("sessions") or {}).get("agents") or {}).get(agent_id)
    if agent is None:
        raise KeyError(f"unknown agent: {agent_id}")
    active_generation = int(agent["generation"])
    if stale_generation >= active_generation:
        raise ValueError(
            f"generation {stale_generation} is not stale for {agent_id} (active={active_generation})"
        )

    content_bytes = content_text.encode("utf-8")
    content_sha256 = hashlib.sha256(content_bytes).hexdigest()
    artifact_id = f"sha256:{content_sha256}"
    provenance = {
        "kind": "stale_generation_reply",
        "project": project,
        "agent_id": agent_id,
        "stale_generation": stale_generation,
        "active_generation": active_generation,
        "task_id": task_id,
        "assignment_id": assignment_id,
        "artifact_id": artifact_id,
        "content_sha256": content_sha256,
        "content_size": len(content_bytes),
        "adopted": False,
        "requires_explicit_adoption": True,
        "task_modified": False,
    }

    events: list[dict[str, Any]] = []
    domains = getattr(runtime, "domains", {})
    key_suffix = f"{_safe_token(agent_id)}-g{stale_generation}-{_safe_token(task_id)}-{content_sha256[:12]}"

    if "artifacts" in domains:
        art_cmd = _command(
            runtime,
            project,
            owner,
            f"stale-art:{key_suffix}",
            "artifacts.record",
            {
                "ref": {
                    "id": artifact_id,
                    "sha256": content_sha256,
                    "size": len(content_bytes),
                    "project": project,
                },
                "source": provenance,
            },
        )
        events.extend(runtime.submit(art_cmd, principal=owner))

    claim_id: str | None = None
    if "knowledge" in domains:
        claim_id = f"stale-reply-{key_suffix}"[:160]
        claim_text = _truncate(
            f"[ARCHIVED STALE REPLY | agent={agent_id} | stale_gen={stale_generation} | "
            f"active_gen={active_generation} | task={task_id} | assignment={assignment_id} | "
            f"ADOPTED=FALSE]\n{content_text.strip()}",
            3000,
        )
        claim_cmd = _command(
            runtime,
            project,
            owner,
            f"stale-claim:{key_suffix}",
            "knowledge.claim",
            {
                "claim_id": claim_id,
                "revision": 1,
                "claim_kind": "claim",
                "status": "uncertain",
                "text": claim_text,
                "uncertainty": {
                    "level": "high",
                    "basis": (
                        f"Late reply from fenced generation {stale_generation} of {agent_id}; "
                        f"archived with provenance and requires explicit adoption before affecting task {task_id}."
                    ),
                    "factors": [
                        f"agent_id={agent_id}",
                        f"stale_generation={stale_generation}",
                        f"active_generation={active_generation}",
                        f"task_id={task_id}",
                        f"assignment_id={assignment_id}",
                        "adopted=false",
                    ],
                },
                "source_links": [
                    {
                        "target": {
                            "type": "artifact",
                            "project": project,
                            "id": artifact_id,
                            "sha256": content_sha256,
                            "size": len(content_bytes),
                        },
                        "relation": "archived_stale_reply",
                    }
                ],
            },
        )
        events.extend(runtime.submit(claim_cmd, principal=owner))

    return {
        "archived": True,
        "adopted": False,
        "requires_explicit_adoption": True,
        "task_modified": False,
        "project": project,
        "agent_id": agent_id,
        "stale_generation": stale_generation,
        "active_generation": active_generation,
        "task_id": task_id,
        "assignment_id": assignment_id,
        "artifact_id": artifact_id,
        "claim_id": claim_id,
        "content_sha256": content_sha256,
        "content_size": len(content_bytes),
        "provenance": provenance,
        "events": events,
    }


__all__ = [
    "archive_stale_reply",
    "complete_rotation",
    "prepare_rotation",
]
