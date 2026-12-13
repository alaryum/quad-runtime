"""Real Host Carrier Bridge wired to ``quad_brain.Runtime``.

Reuses the proven ``quad_v2/carrier_loop.py`` deterministic action-rendering
pattern (plain-text verbatim cargo + SHA-256 + explicit outcome reporting)
while enforcing ``quad_brain.Runtime``'s atomic ``claim_effect`` handoff
boundary, one active turn per physical endpoint, fail-closed uncertainty
reconciliation, and multi-Carrier failover.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from . import procedures


SEND_OUTCOMES = ("SENT", "THREAD_BUSY", "NO_ROLLOUT_FOUND", "RATE_LIMIT_ERROR", "SEND_UNCERTAIN")
CONFIRMED_NON_DELIVERY_OUTCOMES = frozenset({"THREAD_BUSY", "NO_ROLLOUT_FOUND", "RATE_LIMIT_ERROR"})
AUTHORIZED_OBSERVER_ROLES = frozenset({"owner", "carrier", "luna", "supervisor"})

_GENERIC_MARKER_RE = re.compile(
    r"\b(?:QUAD[-_][A-Za-z0-9._-]+|MARKER[-_][A-Za-z0-9._-]+|END[-_][A-Za-z0-9._-]+|"
    r"ACK[-_][A-Za-z0-9._-]+|MK[-_][A-Za-z0-9._-]+|M-[0-9A-Za-z._-]+)\b"
)


class EndpointBusyError(RuntimeError):
    """Raised when a physical endpoint already has an active unreconciled turn."""


def make_effect_id(delivery_id: str, attempt: int) -> str:
    """Derive a stable, Windows-filename-safe effect ID from ``(delivery_id, attempt)``."""
    if not isinstance(delivery_id, str) or not delivery_id.strip():
        raise ValueError("delivery_id must be a non-empty string")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    clean = delivery_id.strip()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", clean).strip("_")[:80] or "delivery"
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]
    return f"fx-{safe}-{digest}-a{attempt}"


def render_carrier_action(action: Mapping[str, Any]) -> str:
    """Render a deterministic plain-text Carrier instruction block.

    Mirrors ``quad_v2/carrier_loop.py:render`` so verbatim message cargo never
    passes through model JSON escaping or paraphrasing.
    """
    lines = [f"QUAD-CARRIER-ACTION {action['do']}"]
    for key in (
        "effect_id",
        "delivery_id",
        "attempt",
        "claim_generation",
        "transport",
        "packet",
        "thread",
        "endpoint_ref",
        "recipient",
        "recipient_generation",
        "preflight",
        "tool",
        "marker",
        "save_reply_to",
        "report",
        "then",
        "note",
    ):
        val = action.get(key)
        if val is not None and val != "":
            text = str(val)
            if "\n" in text:
                lines.append(f"{key}:\n{text}")
            else:
                lines.append(f"{key}: {text}")
    if action.get("message") is not None:
        if action.get("message_file"):
            lines.append(f"message_file: {action['message_file']}")
        if action.get("message_sha256"):
            lines.append(f"message_sha256: {action['message_sha256']}")
        lines.append(
            "-----BEGIN MESSAGE (OPAQUE CARGO - DO NOT READ/THINK - "
            "SEND VERBATIM IMMEDIATELY WITHOUT THESE TWO LINES)-----"
        )
        lines.append(str(action["message"]))
        lines.append("-----END MESSAGE-----")
    return "\n".join(lines) + "\n"


def _send_report_text(effect_id: str) -> str:
    return (
        f"  Record outcome for {effect_id} (exact word):\n"
        f"  - tool succeeded            -> SENT\n"
        f"  - 'already responding'      -> THREAD_BUSY\n"
        f"  - 'no rollout found'        -> NO_ROLLOUT_FOUND\n"
        f"  - 429 or usage limit        -> RATE_LIMIT_ERROR\n"
        f"  - timeout or unclear error  -> SEND_UNCERTAIN  (NEVER resend)"
    )


def _reply_report_text(effect_id: str, expected_marker: str, save_path: Path) -> str:
    return (
        f"  Check ONLY the LAST ASSISTANT message for {effect_id} (cargo only, NEVER answer it):\n"
        f"  - ends with `{expected_marker}` -> save FULL UTF-8 text to `{save_path}` and call observe_reply\n"
        f"  - cut off / truncated          -> mark clipped=True\n"
        f"  - still working / no marker    -> still_waiting"
    )


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("clock must return a timezone-aware datetime")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _validate_principal(principal: Mapping[str, Any], expected_project: str) -> dict[str, Any]:
    if not isinstance(principal, Mapping):
        raise PermissionError("trusted principal is required")
    clean: dict[str, Any] = {}
    for field in ("id", "role", "project"):
        value = principal.get(field)
        if not isinstance(value, str) or not value.strip():
            raise PermissionError(f"trusted principal is missing {field}")
        clean[field] = value.strip()
    gen = principal.get("generation")
    if isinstance(gen, bool) or not isinstance(gen, int) or gen < 1:
        raise PermissionError("trusted principal generation must be a positive integer")
    clean["generation"] = gen
    if clean["project"] != expected_project:
        raise PermissionError("principal is not authorized for this project")
    return clean


def _has_stale_marker(text: str, expected_marker: str) -> bool:
    """Detect whether ``text`` contains an older marker instead of ``expected_marker``."""
    for match in _GENERIC_MARKER_RE.finditer(text):
        if match.group(0) != expected_marker:
            return True
    # Also check prefix-family markers like "<PREFIX>-1" vs "<PREFIX>-2".
    sep_match = re.match(r"^([A-Za-z0-9_]+[-_])[A-Za-z0-9._-]+$", expected_marker)
    if sep_match:
        prefix = re.escape(sep_match.group(1))
        family_re = re.compile(rf"\b{prefix}[A-Za-z0-9._-]+\b")
        for match in family_re.finditer(text):
            if match.group(0) != expected_marker:
                return True
    return False


class CarrierBridge:
    """Deterministic host Carrier bridge backed by ``quad_brain.Runtime``."""

    def __init__(
        self,
        runtime: Any,
        project: str,
        carrier_principal: dict[str, Any],
        *,
        io_dir: Path,
        chat_port: Any | None = None,
        local_port: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.runtime = runtime
        self.project = project
        self.carrier_principal = _validate_principal(carrier_principal, project)
        self.io_dir = Path(io_dir)
        self.io_dir.mkdir(parents=True, exist_ok=True)
        self.chat_port = chat_port
        self.local_port = local_port
        self.clock = clock or getattr(runtime, "clock", None) or (lambda: datetime.now(timezone.utc))

    def _now(self) -> datetime:
        dt = self.clock()
        if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError("CarrierBridge clock must return a timezone-aware datetime")
        return dt.astimezone(timezone.utc)

    def _command(self, principal: dict[str, Any], command_id: str, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        return {
            "v": 1,
            "id": command_id,
            "project": self.project,
            "actor": principal["id"],
            "generation": principal["generation"],
            "kind": kind,
            "at": _iso(self._now()),
            "body": body,
        }

    def _authorize_observer(self, principal: Mapping[str, Any], snapshot: Mapping[str, Any]) -> dict[str, Any]:
        trusted = _validate_principal(principal, self.project)
        if trusted["role"] not in AUTHORIZED_OBSERVER_ROLES:
            raise PermissionError(f"role {trusted['role']!r} is not authorized to observe Carrier effects")
        if trusted["role"] == "owner":
            return trusted
        grants = snapshot.get("control", {}).get("grants", {})
        grant = grants.get(trusted["id"])
        if not grant or grant.get("role") != trusted["role"] or grant.get("generation") != trusted["generation"]:
            raise PermissionError("observer principal role and generation do not match a project grant")
        return trusted

    def _meta_path(self, effect_id: str) -> Path:
        return self.io_dir / f"{effect_id}.meta.json"

    def _message_path(self, effect_id: str) -> Path:
        return self.io_dir / f"{effect_id}.message.txt"

    def _reply_path(self, effect_id: str) -> Path:
        return self.io_dir / f"{effect_id}.reply.txt"

    def _reconciliation_path(self, effect_id: str) -> Path:
        return self.io_dir / f"{effect_id}.reconciliation.json"

    def _write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.write_text(json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")

    def _read_json(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _artifact_sources(self, snapshot: Mapping[str, Any], kind: str) -> list[dict[str, Any]]:
        artifacts_state = snapshot.get("artifacts") or {}
        items = artifacts_state.get("items") or {}
        matches: list[dict[str, Any]] = []
        for entry in items.values():
            if not isinstance(entry, Mapping):
                continue
            ref = entry.get("ref") or {}
            for src in entry.get("sources") or ():
                if isinstance(src, Mapping) and src.get("kind") == kind:
                    matches.append({**dict(src), "_ref": dict(ref)})
        return matches

    def _known_send_metadata(self, snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Collect send metadata from both Runtime artifacts and local io_dir."""
        known: dict[str, dict[str, Any]] = {}
        for src in self._artifact_sources(snapshot, "carrier_send_plan"):
            fx_id = src.get("effect_id")
            if isinstance(fx_id, str) and fx_id:
                known[fx_id] = dict(src)
        for path in sorted(self.io_dir.glob("*.meta.json")):
            data = self._read_json(path)
            if data and data.get("project") == self.project and isinstance(data.get("effect_id"), str):
                known.setdefault(data["effect_id"], data)
        return known

    def _known_reconciliations(self, snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Collect verified reply reconciliations from both Runtime artifacts and local io_dir."""
        reconciled: dict[str, dict[str, Any]] = {}
        for src in self._artifact_sources(snapshot, "carrier_reply_reconciliation"):
            fx_id = src.get("effect_id")
            if isinstance(fx_id, str) and fx_id and src.get("outcome") == "verified_reply":
                reconciled[fx_id] = dict(src)
        for path in sorted(self.io_dir.glob("*.reconciliation.json")):
            data = self._read_json(path)
            if (
                data
                and data.get("project") == self.project
                and data.get("outcome") == "verified_reply"
                and isinstance(data.get("effect_id"), str)
            ):
                reconciled.setdefault(data["effect_id"], data)
        return reconciled

    def _active_effect_on_endpoint(self, endpoint_ref: str, snapshot: Mapping[str, Any]) -> str | None:
        effects = snapshot.get("runtime", {}).get("effects", {})
        meta_by_fx = self._known_send_metadata(snapshot)
        reconciled = self._known_reconciliations(snapshot)
        now = self._now()
        for fx_id, meta in meta_by_fx.items():
            if meta.get("endpoint_ref") != endpoint_ref:
                continue
            effect = effects.get(fx_id)
            if effect is None:
                continue
            state = effect.get("state")
            if state == "not_handed_off":
                continue
            if fx_id in reconciled:
                continue
            if state == "reserved":
                try:
                    if _parse_iso(effect["lease_until"]) <= now:
                        continue
                except (KeyError, ValueError):
                    pass
                return fx_id
            if state in {"handoff_authorized", "handed_off", "uncertain"}:
                return fx_id
        return None

    def _next_attempt_for_delivery(self, delivery_id: str, snapshot: Mapping[str, Any]) -> int:
        effects = snapshot.get("runtime", {}).get("effects", {})
        attempt = 1
        latest_existing: tuple[int, str] | None = None
        while True:
            candidate = make_effect_id(delivery_id, attempt)
            if candidate in effects:
                latest_existing = (attempt, candidate)
                attempt += 1
            else:
                break
        if latest_existing is None:
            return 1
        prev_attempt, prev_effect_id = latest_existing
        ok, reason = self.can_retry_effect(prev_effect_id)
        if not ok:
            raise PermissionError(
                f"cannot replay delivery {delivery_id!r} after {prev_effect_id}: {reason}"
            )
        return prev_attempt + 1

    def can_retry_effect(self, effect_id: str) -> tuple[bool, str]:
        """Return whether a new attempt is permitted after ``effect_id``.

        Never allows blind replay of ``uncertain``, ``handoff_authorized``, or
        ``handed_off`` effects. Permits retry only when there is explicit
        non-delivery evidence.
        """
        snapshot = self.runtime.snapshot(self.project)
        effect = snapshot.get("runtime", {}).get("effects", {}).get(effect_id)
        if effect is None:
            return False, "unknown_effect"
        state = effect.get("state")
        if state in {"uncertain", "handoff_authorized", "handed_off"}:
            return False, "uncertain_requires_reconciliation"
        if state == "reserved":
            try:
                if _parse_iso(effect["lease_until"]) <= self._now():
                    return False, "reservation_expired_not_observed"
            except (KeyError, ValueError):
                pass
            return False, "reservation_active"
        if state == "not_handed_off":
            obs = effect.get("observation") or {}
            evidence = obs.get("evidence") if isinstance(obs, Mapping) else {}
            if not isinstance(evidence, Mapping):
                return False, "missing_non_delivery_evidence"
            outcome = str(evidence.get("carrier_outcome", evidence.get("outcome", ""))).upper()
            confirmed = (
                evidence.get("non_delivery_confirmed") is True
                or outcome in CONFIRMED_NON_DELIVERY_OUTCOMES
                or outcome in {"BUSY", "DISCONNECTED"}
            )
            if confirmed:
                return True, "confirmed_not_handed_off"
            return False, "missing_non_delivery_evidence"
        return False, f"unsupported_effect_state:{state}"

    def reserve_send(
        self,
        *,
        delivery_id: str,
        recipient: str,
        recipient_generation: int,
        endpoint_ref: str,
        payload_text: str,
        objective_revision: int = 1,
        lease_seconds: int = 120,
    ) -> dict[str, Any]:
        """Reserve an effect slot in ``Runtime`` without claiming the handoff yet."""
        validation = procedures.validate_procedure_call(
            "send",
            {
                "delivery_id": delivery_id,
                "recipient": recipient,
                "recipient_generation": recipient_generation,
                "endpoint_ref": endpoint_ref,
                "payload_text": payload_text,
            },
            principal=self.carrier_principal,
        )
        if not validation["valid"]:
            if not validation["authorized"]:
                raise PermissionError("; ".join(validation["errors"]))
            raise ValueError("; ".join(validation["errors"]))
        if isinstance(objective_revision, bool) or not isinstance(objective_revision, int) or objective_revision < 0:
            raise ValueError("objective_revision must be a non-negative integer")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds < 1:
            raise ValueError("lease_seconds must be a positive integer")

        snapshot = self.runtime.snapshot(self.project)
        control_state = snapshot.get("control", {})
        if control_state.get("mode") != "running":
            raise PermissionError(
                f"project {self.project!r} is not running (mode={control_state.get('mode')!r})"
            )
        epoch = int(control_state["epoch"])

        active_fx = self._active_effect_on_endpoint(endpoint_ref, snapshot)
        if active_fx is not None:
            raise EndpointBusyError(
                f"endpoint {endpoint_ref!r} already has an active turn ({active_fx})"
            )

        attempt = self._next_attempt_for_delivery(delivery_id, snapshot)
        effect_id = make_effect_id(delivery_id, attempt)
        lease_until = _iso(self._now() + timedelta(seconds=lease_seconds))

        reserve_cmd = self._command(
            self.carrier_principal,
            f"carrier-reserve:{effect_id}",
            "runtime.effect.reserve",
            {
                "effect_id": effect_id,
                "epoch": epoch,
                "claimant": self.carrier_principal["id"],
                "generation": self.carrier_principal["generation"],
                "lease_until": lease_until,
            },
        )
        events = self.runtime.submit(reserve_cmd, principal=self.carrier_principal)
        return {
            "effect_id": effect_id,
            "delivery_id": delivery_id,
            "attempt": attempt,
            "epoch": epoch,
            "recipient": recipient,
            "recipient_generation": recipient_generation,
            "endpoint_ref": endpoint_ref,
            "payload_text": payload_text,
            "objective_revision": objective_revision,
            "lease_until": lease_until,
            "reserve_events": events,
        }

    def claim_and_plan_send(self, reservation: Mapping[str, Any]) -> dict[str, Any]:
        """Atomically claim a reserved effect and materialize the verbatim action plan."""
        effect_id = str(reservation["effect_id"])
        epoch = int(reservation["epoch"])
        permit = self.runtime.claim_effect(
            self.project,
            effect_id,
            epoch=epoch,
            principal=self.carrier_principal,
        )

        payload_text = str(reservation["payload_text"])
        payload_bytes = payload_text.encode("utf-8")
        payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
        message_path = self._message_path(effect_id)
        message_path.write_bytes(payload_bytes)

        endpoint_ref = str(reservation["endpoint_ref"])
        recipient = str(reservation["recipient"])
        recipient_generation = int(reservation["recipient_generation"])
        delivery_id = str(reservation["delivery_id"])
        attempt = int(reservation["attempt"])
        objective_revision = int(reservation.get("objective_revision", 1))

        snapshot = self.runtime.snapshot(self.project)
        session = (snapshot.get("sessions") or {}).get("agents", {}).get(recipient) or {}
        transport = session.get("transport") or ("local" if self.local_port is not None and self.chat_port is None else "chat")

        meta = {
            "kind": "carrier_send_plan",
            "project": self.project,
            "effect_id": effect_id,
            "delivery_id": delivery_id,
            "attempt": attempt,
            "epoch": epoch,
            "objective_revision": objective_revision,
            "recipient": recipient,
            "recipient_generation": recipient_generation,
            "endpoint_ref": endpoint_ref,
            "transport": transport,
            "claimant": self.carrier_principal["id"],
            "claimant_generation": self.carrier_principal["generation"],
            "payload_sha256": payload_sha256,
            "payload_size": len(payload_bytes),
            "message_file": str(message_path),
            "authorized_at": permit["authorized_at"],
        }
        self._write_json(self._meta_path(effect_id), meta)

        if "artifacts" in getattr(self.runtime, "domains", {}):
            art_cmd = self._command(
                self.carrier_principal,
                f"carrier-send-meta:{effect_id}",
                "artifacts.record",
                {
                    "ref": {
                        "id": f"sha256:{payload_sha256}",
                        "sha256": payload_sha256,
                        "size": len(payload_bytes),
                        "project": self.project,
                    },
                    "source": meta,
                },
            )
            self.runtime.submit(art_cmd, principal=self.carrier_principal)

        tool_call = (
            f'send_message_to_thread(threadId="{endpoint_ref}", '
            f"message=<EXACT text between BEGIN/END lines; OMIT model and thinking>)"
            if transport == "chat"
            else f'send_to_existing(endpoint_ref="{endpoint_ref}", request_id="{effect_id}", payload=<EXACT text>)'
        )
        action: dict[str, Any] = {
            "do": "send",
            "effect_id": effect_id,
            "delivery_id": delivery_id,
            "attempt": attempt,
            "packet": effect_id,
            "project": self.project,
            "epoch": epoch,
            "objective_revision": objective_revision,
            "recipient": recipient,
            "recipient_generation": recipient_generation,
            "endpoint_ref": endpoint_ref,
            "thread": endpoint_ref,
            "transport": transport,
            "claimant": self.carrier_principal["id"],
            "claimant_generation": self.carrier_principal["generation"],
            "lease_until": reservation["lease_until"],
            "permit": permit,
            "tool": tool_call,
            "report": _send_report_text(effect_id),
            "message": payload_text,
            "message_file": str(message_path),
            "message_sha256": payload_sha256,
        }
        rendered = render_carrier_action(action)
        action["rendered"] = rendered
        action["__text__"] = rendered
        return action

    def reserve_and_plan_send(
        self,
        *,
        delivery_id: str,
        recipient: str,
        recipient_generation: int,
        endpoint_ref: str,
        payload_text: str,
        objective_revision: int = 1,
        lease_seconds: int = 120,
    ) -> dict[str, Any]:
        """Reserve, atomically claim, write verbatim cargo, and render the host send action."""
        reservation = self.reserve_send(
            delivery_id=delivery_id,
            recipient=recipient,
            recipient_generation=recipient_generation,
            endpoint_ref=endpoint_ref,
            payload_text=payload_text,
            objective_revision=objective_revision,
            lease_seconds=lease_seconds,
        )
        return self.claim_and_plan_send(reservation)

    def dispatch_via_port(
        self,
        action: Mapping[str, Any],
        *,
        auto_record: bool = True,
    ) -> dict[str, Any]:
        """Execute a planned send action through an attached ``chat_port`` or ``local_port``."""
        effect_id = str(action["effect_id"])
        recipient = str(action["recipient"])
        recipient_generation = int(action["recipient_generation"])
        endpoint_ref = str(action["endpoint_ref"])
        message = str(action["message"])
        transport = str(action.get("transport", "chat"))

        port_result: dict[str, Any]
        evidence: dict[str, Any] = {
            "endpoint_ref": endpoint_ref,
            "payload_sha256": action.get("message_sha256"),
        }
        try:
            if transport == "local" or (self.chat_port is None and self.local_port is not None):
                if self.local_port is None:
                    raise RuntimeError("local_port is not attached to CarrierBridge")
                port_result = dict(
                    self.local_port.send_to_existing(
                        agent_id=recipient,
                        generation=recipient_generation,
                        endpoint_ref=endpoint_ref,
                        request_id=effect_id,
                        payload=message,
                    )
                )
                raw_outcome = str(port_result.get("outcome", "")).upper()
                outcome = {
                    "QUEUED": "SENT",
                    "REPLY_READY": "SENT",
                    "BUSY": "THREAD_BUSY",
                    "STOPPED": "THREAD_BUSY",
                    "DISCONNECTED": "NO_ROLLOUT_FOUND",
                }.get(raw_outcome, "SEND_UNCERTAIN")
                evidence["source"] = "local_port"
                evidence["tool"] = "local_port.send_to_existing"
                evidence["port_outcome"] = raw_outcome
                if port_result.get("reply_text") is not None:
                    evidence["reply_sha256"] = port_result.get("reply_sha256")
            else:
                if self.chat_port is None:
                    raise RuntimeError("chat_port is not attached to CarrierBridge")
                port_result = dict(
                    self.chat_port.send(
                        agent_id=recipient,
                        generation=recipient_generation,
                        thread_ref=endpoint_ref,
                        message=message,
                        idempotency_key=effect_id,
                    )
                )
                raw_outcome = str(port_result.get("outcome", "SEND_UNCERTAIN")).upper()
                outcome = raw_outcome if raw_outcome in SEND_OUTCOMES else "SEND_UNCERTAIN"
                evidence["source"] = "chat_port"
                evidence["tool"] = "chat_port.send"
                evidence["port_outcome"] = raw_outcome
        except RuntimeError:
            raise
        except Exception as exc:
            port_result = {"outcome": "SEND_UNCERTAIN", "error": f"{type(exc).__name__}: {exc}"}
            outcome = "SEND_UNCERTAIN"
            evidence["source"] = "port_exception"
            evidence["error"] = f"{type(exc).__name__}: {exc}"

        result: dict[str, Any] = {
            "effect_id": effect_id,
            "outcome": outcome,
            "port_result": port_result,
            "recorded": None,
        }
        if auto_record:
            result["recorded"] = self.record_send_outcome(
                effect_id=effect_id,
                outcome=outcome,
                evidence=evidence,
            )
        return result

    def plan_observe_reply(
        self,
        *,
        effect_id: str,
        endpoint_ref: str,
        expected_marker: str,
        recipient: str = "",
        recipient_generation: int | None = None,
    ) -> dict[str, Any]:
        """Render a deterministic ``read_thread`` observation action for a host Carrier."""
        save_path = self._reply_path(effect_id)
        action: dict[str, Any] = {
            "do": "read_reply",
            "effect_id": effect_id,
            "packet": effect_id,
            "thread": endpoint_ref,
            "endpoint_ref": endpoint_ref,
            "recipient": recipient,
            "recipient_generation": recipient_generation,
            "marker": expected_marker,
            "tool": f'read_thread(threadId="{endpoint_ref}", turnLimit=2, maxOutputCharsPerItem=20000)',
            "save_reply_to": str(save_path),
            "report": _reply_report_text(effect_id, expected_marker, save_path),
        }
        rendered = render_carrier_action(action)
        action["rendered"] = rendered
        action["__text__"] = rendered
        return action

    def record_send_outcome(
        self,
        *,
        effect_id: str,
        outcome: str,
        evidence: dict[str, Any] | None = None,
        observer_principal: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record the host send outcome against ``runtime.effect.observe``.

        - ``SENT`` -> ``handed_off`` (never completes a task by itself).
        - ``THREAD_BUSY`` / ``RATE_LIMIT_ERROR`` / ``NO_ROLLOUT_FOUND`` ->
          ``not_handed_off`` with explicit rejection evidence (permits controlled retry).
        - ``SEND_UNCERTAIN`` -> ``uncertain`` (blocks blind replay until reconciled).
        """
        if not isinstance(outcome, str) or outcome.upper() not in SEND_OUTCOMES:
            raise ValueError(f"outcome must be one of {SEND_OUTCOMES}")
        norm = outcome.upper()
        runtime_outcome = {
            "SENT": "handed_off",
            "THREAD_BUSY": "not_handed_off",
            "NO_ROLLOUT_FOUND": "not_handed_off",
            "RATE_LIMIT_ERROR": "not_handed_off",
            "SEND_UNCERTAIN": "uncertain",
        }[norm]

        principal = _validate_principal(observer_principal or self.carrier_principal, self.project)
        obs_evidence: dict[str, Any] = dict(evidence or {})
        obs_evidence.setdefault("source", "carrier_bridge")
        obs_evidence["carrier_outcome"] = norm
        obs_evidence["effect_id"] = effect_id
        obs_evidence["completes_task"] = False
        obs_evidence["non_delivery_confirmed"] = runtime_outcome == "not_handed_off"
        obs_evidence["requires_reconciliation"] = runtime_outcome == "uncertain"

        cmd = self._command(
            principal,
            f"carrier-obs:{effect_id}:{runtime_outcome}",
            "runtime.effect.observe",
            {
                "effect_id": effect_id,
                "outcome": runtime_outcome,
                "evidence": obs_evidence,
            },
        )
        events = self.runtime.submit(cmd, principal=principal)
        return {
            "effect_id": effect_id,
            "carrier_outcome": norm,
            "runtime_state": runtime_outcome,
            "completes_task": False,
            "can_retry": runtime_outcome == "not_handed_off",
            "requires_reconciliation": runtime_outcome == "uncertain",
            "events": events,
        }

    def observe_reply(
        self,
        *,
        effect_id: str,
        delivery_id: str,
        recipient: str,
        recipient_generation: int,
        endpoint_ref: str,
        raw_reply: dict[str, Any],
        expected_marker: str,
        observer_principal: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate and reconcile an observed reply, supporting multi-Carrier failover.

        A second authorized Carrier (via ``observer_principal`` or another
        ``CarrierBridge`` sharing the same ``Runtime``) can observe and reconcile
        an in-flight ``handed_off`` or ``uncertain`` effect started by a stopped
        Carrier without re-sending.
        """
        snapshot = self.runtime.snapshot(self.project)
        observer = self._authorize_observer(observer_principal or self.carrier_principal, snapshot)

        effects = snapshot.get("runtime", {}).get("effects", {})
        effect = effects.get(effect_id)
        if effect is None:
            raise KeyError(f"unknown effect id: {effect_id}")
        state = effect.get("state")
        if state not in {"handoff_authorized", "handed_off", "uncertain"}:
            raise ValueError(f"effect {effect_id} is not in an observable handoff state (state={state!r})")

        if not isinstance(raw_reply, Mapping) or not raw_reply:
            return self._reject_reply(
                "still_waiting",
                reason="empty_reply",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
            )

        # 1. Role must be assistant (rejects echoed user prompts).
        role = raw_reply.get("role")
        if role != "assistant":
            return self._reject_reply(
                "still_waiting",
                reason="echoed_prompt_or_non_assistant_role",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
                extra={"observed_role": role},
            )

        # 2. Project must match strictly.
        if raw_reply.get("project") != self.project:
            return self._reject_reply(
                "still_waiting",
                reason="project_mismatch",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
                extra={"observed_project": raw_reply.get("project")},
            )

        # 3. Generation must match recipient_generation (and active session generation if known).
        observed_gen = raw_reply.get("generation")
        if isinstance(observed_gen, bool) or observed_gen != recipient_generation:
            return self._reject_reply(
                "wrong_generation",
                reason="generation_mismatch",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
                extra={"observed_generation": observed_gen},
            )
        session = (snapshot.get("sessions") or {}).get("agents", {}).get(recipient)
        if isinstance(session, Mapping) and session.get("generation") is not None:
            if session.get("generation") != recipient_generation:
                return self._reject_reply(
                    "wrong_generation",
                    reason="session_generation_advanced",
                    effect_id=effect_id,
                    delivery_id=delivery_id,
                    recipient=recipient,
                    recipient_generation=recipient_generation,
                    endpoint_ref=endpoint_ref,
                    expected_marker=expected_marker,
                    observer=observer,
                    extra={
                        "observed_generation": observed_gen,
                        "active_session_generation": session.get("generation"),
                    },
                )

        # Optional recipient/sender identity check if supplied in metadata.
        observed_sender = raw_reply.get("sender") or raw_reply.get("agent_id")
        if observed_sender is not None and observed_sender != recipient:
            return self._reject_reply(
                "still_waiting",
                reason="sender_mismatch",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
                extra={"observed_sender": observed_sender},
            )

        text = str(raw_reply.get("text") or "")

        # 4. Reject echoed prompt text even if it mentions the marker.
        if raw_reply.get("is_echo") is True or self._matches_sent_prompt(effect_id, text, snapshot):
            return self._reject_reply(
                "still_waiting",
                reason="echoed_prompt",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
            )

        # 5. Reject clipped/truncated history or replies.
        if (
            raw_reply.get("clipped") is True
            or raw_reply.get("truncated") is True
            or (len(text) >= 20000 and expected_marker not in text)
        ):
            return self._reject_reply(
                "clipped",
                reason="reply_clipped",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
                extra={"text_length": len(text)},
            )

        # 6. Validate delivery_id and expected_marker (reject old/stale markers).
        observed_delivery_id = raw_reply.get("delivery_id")
        if observed_delivery_id is not None and observed_delivery_id != delivery_id:
            return self._reject_reply(
                "stale_marker",
                reason="delivery_id_mismatch",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
                extra={"observed_delivery_id": observed_delivery_id},
            )

        observed_marker = raw_reply.get("marker")
        if observed_marker is not None and observed_marker != expected_marker:
            return self._reject_reply(
                "stale_marker",
                reason="marker_mismatch",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
                extra={"observed_marker": observed_marker},
            )

        if expected_marker not in text:
            if _has_stale_marker(text, expected_marker):
                return self._reject_reply(
                    "stale_marker",
                    reason="old_marker_in_text",
                    effect_id=effect_id,
                    delivery_id=delivery_id,
                    recipient=recipient,
                    recipient_generation=recipient_generation,
                    endpoint_ref=endpoint_ref,
                    expected_marker=expected_marker,
                    observer=observer,
                )
            return self._reject_reply(
                "still_waiting",
                reason="expected_marker_missing",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
            )

        if observed_delivery_id is None and delivery_id not in text:
            return self._reject_reply(
                "still_waiting",
                reason="missing_delivery_id",
                effect_id=effect_id,
                delivery_id=delivery_id,
                recipient=recipient,
                recipient_generation=recipient_generation,
                endpoint_ref=endpoint_ref,
                expected_marker=expected_marker,
                observer=observer,
            )

        # 7. Verified reply: deduplicate or record conflict if already reconciled.
        reply_bytes = text.encode("utf-8")
        reply_sha256 = hashlib.sha256(reply_bytes).hexdigest()
        reconciled_map = self._known_reconciliations(snapshot)
        existing = reconciled_map.get(effect_id)
        if existing is not None:
            prior_sha = existing.get("reply_sha256")
            if prior_sha == reply_sha256:
                return {
                    **existing,
                    "outcome": "verified_reply",
                    "verified": True,
                    "reconciled": True,
                    "duplicate": True,
                    "conflict": False,
                    "completes_task": False,
                    "reply_text": text,
                }
            # Preserve hash conflict for review instead of silently overwriting.
            conflict_path = self.io_dir / f"{effect_id}.conflict-{reply_sha256[:12]}.txt"
            conflict_path.write_bytes(reply_bytes)
            return {
                "outcome": "verified_reply",
                "verified": True,
                "reconciled": True,
                "duplicate": False,
                "conflict": True,
                "effect_id": effect_id,
                "delivery_id": delivery_id,
                "prior_reply_sha256": prior_sha,
                "reply_sha256": reply_sha256,
                "conflict_file": str(conflict_path),
                "observed_by": observer["id"],
                "completes_task": False,
            }

        now_iso = _iso(self._now())
        reply_path = self._reply_path(effect_id)
        reply_path.write_bytes(reply_bytes)

        record: dict[str, Any] = {
            "kind": "carrier_reply_reconciliation",
            "outcome": "verified_reply",
            "project": self.project,
            "effect_id": effect_id,
            "delivery_id": delivery_id,
            "recipient": recipient,
            "recipient_generation": recipient_generation,
            "endpoint_ref": endpoint_ref,
            "expected_marker": expected_marker,
            "reply_file": str(reply_path),
            "reply_sha256": reply_sha256,
            "reply_size": len(reply_bytes),
            "observed_by": observer["id"],
            "observed_by_generation": observer["generation"],
            "original_claimant": effect["claimant"],
            "original_claimant_generation": effect["generation"],
            "original_effect_state": state,
            "failover": observer["id"] != effect["claimant"],
            "reconciled_at": now_iso,
        }
        self._write_json(self._reconciliation_path(effect_id), record)

        if state in {"handoff_authorized", "uncertain"}:
            obs_cmd = self._command(
                observer,
                f"carrier-reply-obs:{effect_id}:handed_off",
                "runtime.effect.observe",
                {
                    "effect_id": effect_id,
                    "outcome": "handed_off",
                    "evidence": {
                        "source": "carrier_reply_reconciliation",
                        "reply_sha256": reply_sha256,
                        "expected_marker": expected_marker,
                        "observed_by": observer["id"],
                    },
                },
            )
            self.runtime.submit(obs_cmd, principal=observer)

        if "artifacts" in getattr(self.runtime, "domains", {}):
            art_cmd = self._command(
                observer,
                f"carrier-reply:{effect_id}:{reply_sha256[:16]}",
                "artifacts.record",
                {
                    "ref": {
                        "id": f"sha256:{reply_sha256}",
                        "sha256": reply_sha256,
                        "size": len(reply_bytes),
                        "project": self.project,
                    },
                    "source": record,
                },
            )
            self.runtime.submit(art_cmd, principal=observer)

        return {
            **record,
            "verified": True,
            "reconciled": True,
            "duplicate": False,
            "conflict": False,
            "completes_task": False,
            "reply_text": text,
        }

    def _matches_sent_prompt(self, effect_id: str, reply_text: str, snapshot: Mapping[str, Any]) -> bool:
        if not reply_text:
            return False
        stripped = reply_text.strip()
        msg_path = self._message_path(effect_id)
        if msg_path.is_file():
            try:
                sent_text = msg_path.read_text(encoding="utf-8")
                if stripped == sent_text.strip():
                    return True
            except OSError:
                pass
        meta = self._known_send_metadata(snapshot).get(effect_id)
        if meta and meta.get("payload_sha256"):
            reply_sha = hashlib.sha256(reply_text.encode("utf-8")).hexdigest()
            if reply_sha == meta["payload_sha256"]:
                return True
        return False

    def _reject_reply(
        self,
        outcome: str,
        *,
        reason: str,
        effect_id: str,
        delivery_id: str,
        recipient: str,
        recipient_generation: int,
        endpoint_ref: str,
        expected_marker: str,
        observer: Mapping[str, Any],
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "outcome": outcome,
            "verified": False,
            "reconciled": False,
            "reason": reason,
            "effect_id": effect_id,
            "delivery_id": delivery_id,
            "project": self.project,
            "recipient": recipient,
            "recipient_generation": recipient_generation,
            "endpoint_ref": endpoint_ref,
            "expected_marker": expected_marker,
            "observed_by": observer["id"],
            "observed_by_generation": observer["generation"],
            "completes_task": False,
        }
        if extra:
            payload.update(extra)
        return payload


__all__ = [
    "AUTHORIZED_OBSERVER_ROLES",
    "CONFIRMED_NON_DELIVERY_OUTCOMES",
    "CarrierBridge",
    "EndpointBusyError",
    "SEND_OUTCOMES",
    "make_effect_id",
    "render_carrier_action",
]
