"""Versioned local procedures and execution-evidence verification for QUAD.

Gives Luna, Carrier, and authorized local agents explicit, testable procedure
contracts for outbound send, endpoint observation, local watcher verification,
artifact transfer, recovery, and declared experiment execution.

An agent self-claim is never treated as execution evidence; verification always
requires typed tool receipts, live process + observed event state, or verified
SHA-256 artifact hashes.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SEND_OUTCOMES = frozenset({
    "SENT",
    "THREAD_BUSY",
    "NO_ROLLOUT_FOUND",
    "RATE_LIMIT_ERROR",
    "SEND_UNCERTAIN",
    "QUEUED",
    "BUSY",
    "DISCONNECTED",
})
_CONFIRMED_REJECTION_OUTCOMES = frozenset({
    "THREAD_BUSY",
    "NO_ROLLOUT_FOUND",
    "RATE_LIMIT_ERROR",
    "BUSY",
    "DISCONNECTED",
})
_HANDED_OFF_OUTCOMES = frozenset({"SENT", "QUEUED"})


@dataclass(frozen=True)
class ProcedureSpec:
    """Immutable specification of one versioned local procedure."""

    name: str
    version: str
    required_inputs: tuple[str, ...]
    required_permissions: tuple[str, ...]
    lease_seconds: int
    outputs: tuple[str, ...]
    retry_rules: dict[str, Any]
    stop_conditions: tuple[str, ...]
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "required_inputs": list(self.required_inputs),
            "required_permissions": list(self.required_permissions),
            "lease_seconds": self.lease_seconds,
            "outputs": list(self.outputs),
            "retry_rules": dict(self.retry_rules),
            "stop_conditions": list(self.stop_conditions),
        }


PROCEDURES: dict[str, ProcedureSpec] = {
    "send": ProcedureSpec(
        name="send",
        version="1.0.0",
        description="Reserve, claim, and dispatch one verbatim outbound turn on a bound endpoint.",
        required_inputs=(
            "delivery_id",
            "recipient",
            "recipient_generation",
            "endpoint_ref",
            "payload_text",
        ),
        required_permissions=("owner", "carrier", "luna"),
        lease_seconds=120,
        outputs=("effect_id", "message_file", "message_sha256", "carrier_outcome", "runtime_state"),
        retry_rules={
            "max_attempts": 5,
            "retryable_outcomes": ["THREAD_BUSY", "RATE_LIMIT_ERROR", "NO_ROLLOUT_FOUND"],
            "block_retry_on": ["SEND_UNCERTAIN", "SENT", "QUEUED"],
            "require_non_delivery_evidence": True,
            "backoff_seconds": [5, 15, 30, 60, 120],
        },
        stop_conditions=(
            "owner_stop",
            "project_paused",
            "epoch_changed",
            "endpoint_slot_busy",
            "uncertain_outcome_requires_reconciliation",
            "lease_expired",
        ),
    ),
    "observe": ProcedureSpec(
        name="observe",
        version="1.0.0",
        description="Read a bound endpoint thread or persistent local session and capture typed metadata.",
        required_inputs=("endpoint_ref", "recipient", "recipient_generation"),
        required_permissions=("owner", "carrier", "luna", "supervisor"),
        lease_seconds=60,
        outputs=("endpoint_ref", "reachability", "activity", "raw_reply", "observed_at"),
        retry_rules={
            "max_attempts": 3,
            "retryable_outcomes": ["RATE_LIMIT_ERROR", "TRANSIENT_READ_ERROR"],
            "require_non_delivery_evidence": False,
            "backoff_seconds": [5, 15, 30],
        },
        stop_conditions=(
            "lease_expired",
            "endpoint_disconnected",
            "generation_mismatch",
            "project_mismatch",
        ),
    ),
    "watch": ProcedureSpec(
        name="watch",
        version="1.0.0",
        description="Start or verify a local durable event watcher with live PID and observed event sequence.",
        required_inputs=("project", "endpoint_ref", "watch_target"),
        required_permissions=("owner", "carrier", "luna", "local_agent"),
        lease_seconds=300,
        outputs=("pid", "alive", "observed_event_seq", "watch_target"),
        retry_rules={
            "max_attempts": 3,
            "retryable_outcomes": ["WATCHER_EXITED", "PROCESS_START_FAILED"],
            "require_non_delivery_evidence": False,
            "backoff_seconds": [5, 15, 30],
        },
        stop_conditions=(
            "owner_stop",
            "process_exited",
            "no_observed_event_seq",
            "lease_expired",
        ),
    ),
    "transfer": ProcedureSpec(
        name="transfer",
        version="1.0.0",
        description="Stage and verify bidirectional Drive/local artifact transfer by revision and SHA-256.",
        required_inputs=("project", "artifact_id", "source_path", "target_path", "expected_sha256"),
        required_permissions=("owner", "carrier", "luna", "local_agent"),
        lease_seconds=300,
        outputs=("artifact_id", "expected_sha256", "actual_sha256", "size_bytes", "verified"),
        retry_rules={
            "max_attempts": 4,
            "retryable_outcomes": ["PARTIAL_TRANSFER", "TRANSIENT_IO_ERROR"],
            "require_non_delivery_evidence": False,
            "backoff_seconds": [5, 15, 45, 90],
        },
        stop_conditions=(
            "owner_stop",
            "sha256_mismatch",
            "path_escape_detected",
            "disk_space_exhausted",
            "lease_expired",
        ),
    ),
    "recover": ProcedureSpec(
        name="recover",
        version="1.0.0",
        description="Execute exclusive leased endpoint or Carrier recovery with capped backoff.",
        required_inputs=("agent_id", "generation", "endpoint_ref", "reason"),
        required_permissions=("owner", "carrier", "luna", "supervisor"),
        lease_seconds=60,
        outputs=("agent_id", "generation", "claim_id", "reachability", "recovered"),
        retry_rules={
            "max_attempts": 7,
            "retryable_outcomes": ["DISCONNECTED", "PROBE_FAILED"],
            "require_non_delivery_evidence": False,
            "backoff_seconds": [5, 10, 20, 40, 80, 160, 300],
        },
        stop_conditions=(
            "owner_stop",
            "active_recovery_claim_held_by_peer",
            "generation_replaced",
            "no_reachable_route_escalate_owner",
            "lease_expired",
        ),
    ),
    "run_experiment": ProcedureSpec(
        name="run_experiment",
        version="1.0.0",
        description="Run a declared local experiment against verified inputs and hash all outputs.",
        required_inputs=("project", "experiment_id", "input_manifest_sha256", "command", "workspace"),
        required_permissions=("owner", "luna", "local_agent", "claude", "neon"),
        lease_seconds=900,
        outputs=("experiment_id", "exit_code", "environment", "output_hashes", "log_sha256"),
        retry_rules={
            "max_attempts": 2,
            "retryable_outcomes": ["INFRA_INTERRUPTED"],
            "require_non_delivery_evidence": False,
            "backoff_seconds": [15, 60],
        },
        stop_conditions=(
            "owner_stop",
            "input_hash_mismatch",
            "workspace_escape_detected",
            "nonzero_exit_code",
            "lease_expired",
        ),
    ),
}


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _is_nonneg_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _has_path_traversal(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    return ".." in parts


def _validate_principal(principal: Any) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if not isinstance(principal, Mapping):
        return None, ["principal must be a mapping with id, role, project, and generation"]
    clean: dict[str, Any] = {}
    for field in ("id", "role", "project"):
        val = principal.get(field)
        if not _is_nonempty_str(val):
            errors.append(f"principal.{field} must be a non-empty string")
        else:
            clean[field] = val.strip()
    gen = principal.get("generation")
    if not _is_positive_int(gen):
        errors.append("principal.generation must be a positive integer")
    else:
        clean["generation"] = gen
    extra_perms = principal.get("permissions", ())
    if isinstance(extra_perms, (list, tuple, set, frozenset)):
        clean["permissions"] = tuple(
            p.strip() for p in extra_perms if isinstance(p, str) and p.strip()
        )
    else:
        clean["permissions"] = ()
    return (None if errors else clean), errors


def validate_procedure_call(
    name: str,
    inputs: dict[str, Any],
    *,
    principal: dict[str, Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate permissions, inputs, and lease/stop constraints for a local procedure.

    When ``dry_run=True``, performs full validation without triggering any side
    effects and returns the execution plan derived from the procedure spec.
    """
    spec = PROCEDURES.get(name)
    if spec is None:
        return {
            "valid": False,
            "authorized": False,
            "procedure": name,
            "version": None,
            "dry_run": bool(dry_run),
            "executed": False,
            "missing_inputs": [],
            "errors": [f"unknown procedure: {name!r}"],
        }

    errors: list[str] = []
    clean_principal, principal_errors = _validate_principal(principal)
    errors.extend(principal_errors)

    authorized = False
    if clean_principal is not None:
        role = clean_principal["role"]
        perms = set(clean_principal["permissions"])
        allowed = set(spec.required_permissions)
        if role in allowed or bool(perms & allowed):
            authorized = True
        else:
            errors.append(
                f"principal role {role!r} lacks required permission for {name!r} "
                f"(allowed: {', '.join(spec.required_permissions)})"
            )

    missing_inputs: list[str] = []
    if not isinstance(inputs, Mapping):
        errors.append("inputs must be a mapping")
        inputs_map: Mapping[str, Any] = {}
    else:
        inputs_map = inputs

    for key in spec.required_inputs:
        if key not in inputs_map or inputs_map[key] is None:
            missing_inputs.append(key)
        elif isinstance(inputs_map[key], str) and not inputs_map[key].strip():
            missing_inputs.append(key)
        elif isinstance(inputs_map[key], (list, dict)) and not inputs_map[key]:
            missing_inputs.append(key)

    if missing_inputs:
        errors.append(f"missing required inputs: {', '.join(missing_inputs)}")

    # Procedure-specific input checks.
    if name in {"send", "observe"} and "recipient_generation" in inputs_map and inputs_map["recipient_generation"] is not None:
        if not _is_positive_int(inputs_map["recipient_generation"]):
            errors.append("recipient_generation must be a positive integer")

    if name == "recover" and "generation" in inputs_map and inputs_map["generation"] is not None:
        if not _is_positive_int(inputs_map["generation"]):
            errors.append("generation must be a positive integer")

    if name == "transfer":
        if "expected_sha256" in inputs_map and inputs_map["expected_sha256"] is not None:
            if not _is_sha256(inputs_map["expected_sha256"]):
                errors.append("expected_sha256 must be 64 lowercase hexadecimal characters")
        for path_key in ("source_path", "target_path"):
            if _has_path_traversal(inputs_map.get(path_key)):
                errors.append(f"{path_key} must not contain path traversal segments ('..')")

    if name == "run_experiment":
        if "input_manifest_sha256" in inputs_map and inputs_map["input_manifest_sha256"] is not None:
            if not _is_sha256(inputs_map["input_manifest_sha256"]):
                errors.append("input_manifest_sha256 must be 64 lowercase hexadecimal characters")
        if _has_path_traversal(inputs_map.get("workspace")):
            errors.append("workspace must not contain path traversal segments ('..')")

    if clean_principal is not None and "project" in inputs_map and _is_nonempty_str(inputs_map["project"]):
        if inputs_map["project"].strip() != clean_principal["project"]:
            errors.append("input project does not match principal project scope")

    valid = not errors
    result: dict[str, Any] = {
        "valid": valid,
        "authorized": authorized,
        "procedure": spec.name,
        "version": spec.version,
        "dry_run": bool(dry_run),
        "executed": False,
        "lease_seconds": spec.lease_seconds,
        "required_permissions": list(spec.required_permissions),
        "outputs": list(spec.outputs),
        "retry_rules": dict(spec.retry_rules),
        "stop_conditions": list(spec.stop_conditions),
        "missing_inputs": missing_inputs,
        "errors": errors,
    }
    if dry_run:
        result["plan"] = {
            "procedure": spec.name,
            "version": spec.version,
            "would_execute": valid,
            "lease_seconds": spec.lease_seconds,
            "expected_outputs": list(spec.outputs),
            "stop_conditions": list(spec.stop_conditions),
        }
    return result


def _is_self_claim_only(receipt: Mapping[str, Any]) -> bool:
    if receipt.get("evidence_type") == "self_claim":
        return True
    if receipt.get("source") in {"agent_claim", "self_report", "self_claim"}:
        return True
    if receipt.get("ready_file_only") is True:
        return True
    return False


def verify_execution_evidence(name: str, receipt: dict[str, Any]) -> dict[str, Any]:
    """Verify typed execution evidence for one local procedure.

    Explicitly rejects agent self-claims that lack typed tool receipts, live
    process/event state, or verified SHA-256 artifact hashes.
    """
    spec = PROCEDURES.get(name)
    if spec is None:
        return {
            "verified": False,
            "procedure": name,
            "version": None,
            "reason": "unknown_procedure",
            "details": f"unknown procedure: {name!r}",
        }

    if not isinstance(receipt, Mapping) or not receipt:
        return {
            "verified": False,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "unverified_self_claim",
            "details": "execution receipt must be a non-empty typed object",
        }

    if _is_self_claim_only(receipt):
        return {
            "verified": False,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "unverified_self_claim",
            "details": "agent self-claim or ready-file-only report is not execution evidence",
        }

    if name == "watch":
        pid = receipt.get("pid")
        alive = receipt.get("alive")
        observed_seq = receipt.get("observed_event_seq")
        missing: list[str] = []
        if not _is_positive_int(pid):
            missing.append("pid")
        if alive is not True:
            missing.append("alive")
        if not _is_positive_int(observed_seq):
            missing.append("observed_event_seq")
        if missing:
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "unverified_self_claim",
                "missing_evidence": missing,
                "details": (
                    "watcher start requires running process pid, alive=True, and "
                    "observed_event_seq from the runtime event stream"
                ),
            }
        return {
            "verified": True,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "watcher_process_and_event_verified",
            "evidence_kind": "process_state",
            "pid": pid,
            "alive": True,
            "observed_event_seq": observed_seq,
        }

    if name == "send":
        tool = receipt.get("tool")
        outcome = receipt.get("outcome")
        effect_id = receipt.get("effect_id")
        payload_sha256 = receipt.get("payload_sha256")
        missing = []
        if not _is_nonempty_str(tool):
            missing.append("tool")
        if not _is_nonempty_str(effect_id):
            missing.append("effect_id")
        if not _is_sha256(payload_sha256):
            missing.append("payload_sha256")
        if not isinstance(outcome, str) or outcome.upper() not in _SEND_OUTCOMES:
            missing.append("outcome")
        if missing:
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "unverified_self_claim",
                "missing_evidence": missing,
                "details": "send requires typed tool receipt with tool, effect_id, payload_sha256, and outcome",
            }
        norm_outcome = outcome.upper()
        if norm_outcome == "SEND_UNCERTAIN":
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "uncertain_outcome",
                "requires_reconciliation": True,
                "completes_task": False,
                "evidence_kind": "typed_tool_receipt",
                "outcome": norm_outcome,
            }
        if norm_outcome in _CONFIRMED_REJECTION_OUTCOMES:
            return {
                "verified": True,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "confirmed_non_delivery_receipt",
                "handed_off": False,
                "completes_task": False,
                "evidence_kind": "typed_tool_receipt",
                "outcome": norm_outcome,
            }
        return {
            "verified": True,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "typed_tool_receipt_verified",
            "handed_off": norm_outcome in _HANDED_OFF_OUTCOMES,
            "completes_task": False,
            "evidence_kind": "typed_tool_receipt",
            "outcome": norm_outcome,
        }

    if name == "observe":
        tool = receipt.get("tool")
        endpoint_ref = receipt.get("endpoint_ref")
        has_anchor = (
            _is_sha256(receipt.get("raw_sha256"))
            or _is_nonempty_str(receipt.get("observed_at"))
            or _is_nonempty_str(receipt.get("turn_id"))
        )
        missing = []
        if not _is_nonempty_str(tool):
            missing.append("tool")
        if not _is_nonempty_str(endpoint_ref):
            missing.append("endpoint_ref")
        if not has_anchor:
            missing.append("raw_sha256|observed_at|turn_id")
        if missing:
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "unverified_self_claim",
                "missing_evidence": missing,
                "details": "observe requires typed tool receipt with tool, endpoint_ref, and observation anchor",
            }
        return {
            "verified": True,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "typed_observation_verified",
            "evidence_kind": "typed_tool_receipt",
            "tool": tool.strip(),
            "endpoint_ref": endpoint_ref.strip(),
        }

    if name == "transfer":
        artifact_id = receipt.get("artifact_id")
        expected_sha = receipt.get("expected_sha256")
        actual_sha = receipt.get("actual_sha256")
        size_bytes = receipt.get("size_bytes")
        missing = []
        if not _is_nonempty_str(artifact_id):
            missing.append("artifact_id")
        if not _is_sha256(expected_sha):
            missing.append("expected_sha256")
        if not _is_sha256(actual_sha):
            missing.append("actual_sha256")
        if not _is_nonneg_int(size_bytes):
            missing.append("size_bytes")
        if missing:
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "unverified_self_claim",
                "missing_evidence": missing,
                "details": "transfer requires artifact_id, expected_sha256, actual_sha256, and size_bytes",
            }
        if actual_sha != expected_sha:
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "sha256_mismatch",
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "details": "transferred artifact digest does not match expected SHA-256",
            }
        return {
            "verified": True,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "artifact_sha256_verified",
            "evidence_kind": "verified_artifact",
            "artifact_id": artifact_id.strip(),
            "sha256": actual_sha,
            "size_bytes": size_bytes,
        }

    if name == "recover":
        agent_id = receipt.get("agent_id")
        generation = receipt.get("generation")
        claim_id = receipt.get("claim_id")
        probe_tool = receipt.get("probe_tool")
        reachability = receipt.get("reachability")
        missing = []
        if not _is_nonempty_str(agent_id):
            missing.append("agent_id")
        if not _is_positive_int(generation):
            missing.append("generation")
        if not _is_nonempty_str(claim_id):
            missing.append("claim_id")
        if not _is_nonempty_str(probe_tool):
            missing.append("probe_tool")
        if reachability not in {"reachable", "disconnected"}:
            missing.append("reachability")
        if missing:
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "unverified_self_claim",
                "missing_evidence": missing,
                "details": "recover requires agent_id, generation, claim_id, probe_tool, and reachability",
            }
        if reachability != "reachable":
            return {
                "verified": False,
                "procedure": spec.name,
                "version": spec.version,
                "reason": "endpoint_still_unreachable",
                "evidence_kind": "typed_tool_receipt",
                "reachability": reachability,
            }
        return {
            "verified": True,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "recovery_probe_verified",
            "evidence_kind": "typed_tool_receipt",
            "agent_id": agent_id.strip(),
            "generation": generation,
            "claim_id": claim_id.strip(),
        }

    # run_experiment
    command = receipt.get("command")
    exit_code = receipt.get("exit_code")
    environment = receipt.get("environment")
    output_hashes = receipt.get("output_hashes")
    log_sha = receipt.get("log_sha256")
    valid_hashes = (
        isinstance(output_hashes, Mapping)
        and bool(output_hashes)
        and all(_is_nonempty_str(k) and _is_sha256(v) for k, v in output_hashes.items())
    )
    missing = []
    if not (_is_nonempty_str(command) or (isinstance(command, list) and command and all(_is_nonempty_str(x) for x in command))):
        missing.append("command")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        missing.append("exit_code")
    if not (isinstance(environment, Mapping) and bool(environment)):
        missing.append("environment")
    if not (valid_hashes or _is_sha256(log_sha)):
        missing.append("output_hashes|log_sha256")
    if missing:
        return {
            "verified": False,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "unverified_self_claim",
            "missing_evidence": missing,
            "details": "run_experiment requires command, exit_code, environment, and verified output/log SHA-256",
        }
    if exit_code != 0:
        return {
            "verified": False,
            "procedure": spec.name,
            "version": spec.version,
            "reason": "nonzero_exit_code",
            "exit_code": exit_code,
            "evidence_kind": "typed_execution_receipt",
        }
    return {
        "verified": True,
        "procedure": spec.name,
        "version": spec.version,
        "reason": "experiment_execution_verified",
        "evidence_kind": "typed_execution_receipt",
        "exit_code": 0,
        "output_hashes": dict(output_hashes) if valid_hashes else {},
        "log_sha256": log_sha if _is_sha256(log_sha) else None,
    }


__all__ = [
    "PROCEDURES",
    "ProcedureSpec",
    "validate_procedure_call",
    "verify_execution_evidence",
]
