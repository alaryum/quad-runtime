"""Safe engine-side adapters for untrusted Drive intake and owner-approved transfers."""
from __future__ import annotations

import hashlib
from pathlib import PurePosixPath
from typing import Any, Mapping


_DRIVE_PRIORITY = {"say": 35, "ask": 45, "reply": 45}


def _target_for(message: Mapping[str, Any], snapshot: Mapping[str, Any]) -> str | None:
    """Resolve only an exact, currently known agent id; never expand aliases/capabilities."""
    sessions = snapshot.get("sessions") or {}
    agents = sessions.get("agents") or {}
    if message.get("kind") in {"say", "ask"}:
        candidate = message.get("to")
    elif message.get("kind") == "reply":
        # A Drive REPLY names a QUAD message id. Reply only to its actual agent sender.
        ref = message.get("re")
        source = ((snapshot.get("signals") or {}).get("messages") or {}).get(ref)
        candidate = source.get("sender") if isinstance(source, Mapping) else None
    else:
        return None
    if not isinstance(candidate, str) or candidate not in agents:
        return None
    state = str((agents[candidate] or {}).get("state", ""))
    if state in {"retired", "revoked", "deleted", "quarantined"}:
        return None
    return candidate


def pump_drive_ingest(engine: Any, actions: list[str], *, max_items: int = 20) -> dict[str, Any]:
    """Submit bounded, untrusted Drive messages as idempotent signals and receipt-ack them.

    This function only publishes SAY/ASK/REPLY as low-priority inbox signals. It never
    interprets file content as an engine command, and Drive cannot choose owner authority,
    urgency, destinations outside known agent ids, or priority.
    """
    drive = engine.ports.get("drive")
    ingestor = engine.ports.get("drive_ingestor")
    if drive is None or ingestor is None:
        return {"scanned": 0, "submitted": 0, "rejected": 0}
    if isinstance(max_items, bool) or not isinstance(max_items, int) or not 1 <= max_items <= 100:
        raise ValueError("max_items must be an integer from 1 to 100")
    batch = ingestor.scan_cycle(drive, engine.project, max_items_per_cycle=max_items)
    snapshot = engine._snapshot()
    submitted = rejected = 0
    for item in batch["messages"][:max_items]:
        path = str(item.get("source_path") or "")
        sha = str(item.get("sha256") or "")
        kind = str(item.get("kind") or "")
        target = _target_for(item, snapshot)
        if kind not in _DRIVE_PRIORITY or target is None or not path or len(sha) != 64:
            if path and sha:
                ingestor.reject_message(path, sha, "unsupported kind or recipient is not a known agent",
                                        root_id=drive.root_id)
            rejected += 1
            continue
        if message_id := item.get("mirror_of"):
            original = ((snapshot.get("signals") or {}).get("messages") or {}).get(message_id) or {}
            sender = original.get("sender")
            original_text = (original.get("content") or {}).get("text")
            if (original.get("project") == engine.project and original.get("origin") == "agent_message"
                    and isinstance(sender, str) and PurePosixPath(path).name.startswith(sender + "-")
                    and original.get("kind") == kind
                    and target in (original.get("recipients") or [])
                    and isinstance(original_text, str)
                    and hashlib.sha256(original_text.encode("utf-8")).hexdigest() == item.get("mirror_sha256")):
                ingestor.ack_message(path, sha, message_id, root_id=drive.root_id)
                actions.append(f"drive_message_mirrored:{message_id}")
                continue

        digest = hashlib.sha256(f"{engine.project}\0{path}\0{sha}".encode("utf-8")).hexdigest()
        command_id = f"drive-in-{digest[:40]}"
        claimed_sender = str(item.get("claimed_sender") or "unknown")[:120]
        text = (
            f"[UNVERIFIED DRIVE OUTBOX; claimed sender={claimed_sender}; path={path}; sha256={sha}]\n"
            f"{str(item.get('body') or '')[:8000]}"
        )
        body = {
            "message_id": command_id,
            "logical_id": f"drive:{engine.project}:{digest}",
            "recipients": [target],
            "kind": kind,
            "priority": _DRIVE_PRIORITY[kind],
            "subject": f"Unverified Drive {kind} from {claimed_sender}"[:240],
            "content": {"text": text, "refs": []},
            "source_route": "drive",
            "origin": "drive_unverified",
        }
        # The owner principal is the trusted local mediator. The external origin and
        # claimed sender remain explicit data in the signal; neither is authenticated.
        engine._submit(engine.owner_principal, command_id, "signals.publish", body)
        # Retrying after a crash reuses the same command id/body; Runtime returns its
        # durable receipt, then this acknowledgement safely closes the Drive inbox item.
        ingestor.ack_message(path, sha, command_id, root_id=drive.root_id)
        actions.append(f"drive_message_queued:{target}:{digest[:12]}")
        submitted += 1
    return {"scanned": batch["scanned"], "submitted": submitted, "rejected": rejected}


def execute_owner_transfer(
    engine: Any,
    *,
    owner_principal: Mapping[str, Any],
    source: str,
    dest_key: str,
) -> dict[str, Any]:
    """Execute an explicitly owner-approved Drive→local transfer.

    Call only after the owner surface has authenticated its caller. No Drive file is
    parsed for approval; source and destination arrive as explicit owner action fields.
    """
    configured = engine.owner_principal
    if (
        owner_principal.get("role") != "owner"
        or owner_principal.get("id") != configured.get("id")
        or owner_principal.get("generation") != configured.get("generation")
        or owner_principal.get("project") != engine.project
    ):
        raise PermissionError("owner principal does not match the configured project owner")
    drive = engine.ports.get("drive")
    manager = engine.ports.get("transfer_manager")
    if drive is None or manager is None:
        raise RuntimeError("Drive transfer is unavailable in this profile")
    request = manager.request_to_local(
        engine.project, source=source, dest_key=dest_key, requester=str(owner_principal["id"]),
    )
    return manager.execute_to_local(drive, str(request["transfer_id"]))


def publish_owner_artifacts_to_drive(
    engine: Any,
    *,
    owner_principal: Mapping[str, Any],
    artifacts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Publish already-stored project ArtifactStore references on an owner action.

    The request accepts references and display paths only; local filesystem paths or
    caller-provided bytes are never read. Call only after owner-surface authentication.
    """
    configured = engine.owner_principal
    if (
        owner_principal.get("role") != "owner"
        or owner_principal.get("id") != configured.get("id")
        or owner_principal.get("generation") != configured.get("generation")
        or owner_principal.get("project") != engine.project
    ):
        raise PermissionError("owner principal does not match the configured project owner")
    drive = engine.ports.get("drive")
    manager = engine.ports.get("transfer_manager")
    store = engine.ports.get("artifact_store")
    if drive is None or manager is None or store is None:
        raise RuntimeError("Drive artifact transfer is unavailable in this profile")
    return manager.publish_artifacts_to_drive(
        drive, engine.project, artifacts=artifacts, artifact_store=store,
        requester=str(owner_principal["id"]),
    )
