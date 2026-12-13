"""Pure agent capability, provider profile, and readiness vocabulary.

No I/O, clock, or runtime dependencies. Used by sessions, engine, registration,
adaptive ranking, and probes to keep provider/transport/capability rules in one place.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

CODEX_PROFILES: dict[str, dict[str, str]] = {
    "luna": {"model": "gpt-6-luna", "effort": "max"},
    "sol": {"model": "gpt-6.2-sol", "effort": "medium"},
}
CODEX_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"})
_MODEL_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\Z")

CAPABILITIES: frozenset[str] = frozenset({
    "research",
    "strategy",
    "review",
    "synthesis",
    "code",
    "drive_read",
    "drive_write",
    "drive_edit",
    "local_files",
    "local_exec",
    "thread_tools",
    "supervision",
})

EVIDENCE_CAPS: frozenset[str] = frozenset({
    "drive_read",
    "drive_write",
    "drive_edit",
    "local_files",
    "local_exec",
    "thread_tools",
})

PROVIDERS: dict[str, dict[str, Any]] = {
    "chatgpt": {
        "transport": "chat",
        "pool": "chatgpt",
        "tier": 0,
        "defaults": ["research", "strategy", "review", "synthesis", "code"],
        "candidates": ["drive_read", "drive_write", "drive_edit"],
    },
    "codex": {
        "transport": "local",
        "pool": "codex",
        "tier": 1,
        "defaults": ["research", "review", "synthesis", "code"],
        "candidates": ["local_files", "local_exec", "thread_tools", "supervision", "strategy"],
    },
    "claude": {
        "transport": "local",
        "pool": "claude",
        "tier": 3,
        "defaults": ["research", "strategy", "review", "synthesis", "code"],
        "candidates": ["local_files", "local_exec", "supervision"],
    },
    "neon": {
        "transport": "local",
        "pool": "neon",
        "tier": 3,
        "defaults": ["research", "strategy", "review", "synthesis", "code"],
        "candidates": ["local_files", "local_exec", "supervision"],
    },
}

READINESS: tuple[str, ...] = ("registered", "bound", "transport_verified", "ready")

_VALID_EVIDENCE_KINDS: dict[str, frozenset[str]] = {
    "drive_read": frozenset({"drive_challenge"}),
    "drive_write": frozenset({"drive_hello_file"}),
    "drive_edit": frozenset({"drive_edit_line"}),
    "local_files": frozenset({"local_file_proof"}),
    "local_exec": frozenset({"local_file_proof", "local_command_probe"}),
    "thread_tools": frozenset({"codex_tool_probe"}),
    "supervision": frozenset({"owner_attested"}),
}

_URL_RE = re.compile(r"(?i)^https?://|chatgpt\.com/c/|chat\.openai\.com/c/")


def is_url_like(endpoint_ref: str) -> bool:
    """Return True if endpoint_ref looks like a conversation URL rather than a provider thread id."""
    text = str(endpoint_ref or "").strip()
    return bool(_URL_RE.search(text))


def codex_cli_options(profile: Any = None, model: Any = None, effort: Any = None) -> dict[str, str]:
    """Resolve a local profile to explicit CLI arguments; the provider verifies availability."""
    if profile not in (None, "", "luna", "sol", "custom"):
        raise ValueError("unknown Codex model profile")
    defaults = CODEX_PROFILES.get(profile, {})
    model = defaults.get("model") if model in (None, "") else model
    effort = defaults.get("effort") if effort in (None, "") else effort
    if model is None and effort is None and profile != "custom":
        return {}
    if not isinstance(model, str) or not _MODEL_SLUG.fullmatch(model):
        raise ValueError("invalid Codex model identifier")
    if not isinstance(effort, str) or effort not in CODEX_EFFORTS:
        raise ValueError("invalid Codex reasoning effort")
    return {"model": model, "effort": effort}


def provider_of(agent: Mapping[str, Any] | None) -> str:
    """Determine canonical provider id from an agent record, inferring from roles/transport/pool for legacy records."""
    if not isinstance(agent, Mapping):
        return "chatgpt"
    explicit = str(agent.get("provider") or "").strip().lower()
    if explicit in PROVIDERS:
        return explicit
    roles = [str(r).strip().lower() for r in (agent.get("roles") or [])]
    if "claude" in roles:
        return "claude"
    if "neon" in roles:
        return "neon"
    if "local_luna" in roles or "codex" in roles:
        return "codex"
    if "quadron" in roles:
        return "chatgpt"
    pool = str(agent.get("pool") or agent.get("provider_pool") or "").strip().lower()
    if pool.startswith("neon"):
        return "neon"
    if pool in PROVIDERS:
        return pool
    endpoint = str(agent.get("endpoint_ref") or "").strip().lower()
    if endpoint.startswith("local:claude"):
        return "claude"
    if endpoint.startswith("local:codex"):
        return "codex"
    if endpoint.startswith("local:neon"):
        return "neon"
    if str(agent.get("transport") or "").strip().lower() == "local":
        return "codex"
    return "chatgpt"


def default_capabilities(provider: str) -> list[str]:
    """Return sorted default capabilities granted without extra evidence for a provider."""
    spec = PROVIDERS.get(str(provider or "").strip().lower())
    if spec is None:
        raise ValueError(f"unknown provider: {provider!r}")
    return sorted(spec["defaults"])


def candidate_capabilities(provider: str) -> list[str]:
    """Return sorted candidate capabilities that require evidence/attestation for a provider."""
    spec = PROVIDERS.get(str(provider or "").strip().lower())
    if spec is None:
        raise ValueError(f"unknown provider: {provider!r}")
    return sorted(spec["candidates"])


def tier(agent: Mapping[str, Any] | None) -> int:
    """Return cost tier for an agent (0=chatgpt, 1=codex, 3=claude/neon)."""
    prov = provider_of(agent)
    return int(PROVIDERS[prov]["tier"])


def pool_of(agent: Mapping[str, Any] | None) -> str:
    """Return canonical quota pool name for an agent."""
    if isinstance(agent, Mapping):
        explicit = str(agent.get("pool") or agent.get("provider_pool") or "").strip()
        if explicit:
            return explicit
    prov = provider_of(agent)
    return str(PROVIDERS[prov]["pool"])


def validate_evidence(cap: str, evidence: Any) -> dict[str, Any]:
    """Validate capability evidence dict; raise ValueError if missing or invalid."""
    if cap not in CAPABILITIES:
        raise ValueError(f"unknown capability: {cap!r}")
    if not isinstance(evidence, Mapping):
        raise ValueError(f"capability {cap!r} requires an evidence object")
    kind = str(evidence.get("kind") or "").strip()
    ref = str(evidence.get("ref") or "").strip()
    at = str(evidence.get("at") or "").strip()
    allowed = _VALID_EVIDENCE_KINDS.get(cap)
    if allowed is not None and kind not in allowed:
        raise ValueError(f"capability {cap!r} requires evidence kind in {sorted(allowed)}, got {kind!r}")
    if not kind:
        raise ValueError(f"capability {cap!r} evidence requires non-empty kind")
    if not ref:
        raise ValueError(f"capability {cap!r} evidence requires non-empty ref")
    if not at:
        raise ValueError(f"capability {cap!r} evidence requires non-empty timestamp 'at'")
    out = dict(evidence)
    out["kind"] = kind
    out["ref"] = ref
    out["at"] = at
    return out
