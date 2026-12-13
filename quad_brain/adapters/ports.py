"""Narrow seams for future real transports; implementations do not live here."""
from __future__ import annotations

from typing import Any, Protocol


class ChatPort(Protocol):
    """Conversation adapter. Implementations must preserve thread identity."""

    def send(self, *, agent_id: str, generation: int, thread_ref: str,
             message: str, idempotency_key: str) -> dict[str, Any]: ...

    def latest_reply(self, *, agent_id: str, generation: int,
                     thread_ref: str) -> dict[str, Any] | None: ...


class LocalSessionPort(Protocol):
    """Observe and address an existing persistent local session only."""

    def observe_existing(self, *, agent_id: str, generation: int,
                         endpoint_ref: str) -> dict[str, Any]: ...

    def send_to_existing(self, *, agent_id: str, generation: int, endpoint_ref: str,
                         request_id: str, payload: str) -> dict[str, Any]: ...
