"""Validate a capability report without invoking a provider."""
from typing import Any, Mapping

CAPABILITY_ACTIONS = frozenset({"discover", "send", "read_reply"})


def is_verified_codex_tools_probe(report: Mapping[str, Any]) -> bool:
    actions = report.get("verified_actions")
    return (
        report.get("probe") == "codex-tools"
        and report.get("verdict") == "verified"
        and report.get("cli_carrier_eligible") is True
        and report.get("args_visible") is True
        and report.get("result_visible") is True
        and isinstance(actions, list)
        and all(isinstance(action, str) for action in actions)
        and set(actions) == CAPABILITY_ACTIONS
    )
