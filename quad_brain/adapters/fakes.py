"""In-memory transports for deterministic session integration tests."""
from __future__ import annotations

from typing import Any


class FakeChatPort:
    """Fake conversation transport with explicit busy/disconnected outcomes."""

    def __init__(self) -> None:
        self.status: dict[tuple[str, int], str] = {}
        self.sent: list[dict[str, Any]] = []
        self.replies: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._by_key: dict[str, dict[str, Any]] = {}

    def set_status(self, agent_id: str, generation: int, status: str) -> None:
        if status not in {"ready", "busy", "disconnected"}:
            raise ValueError("fake chat status must be ready, busy, or disconnected")
        self.status[(agent_id, generation)] = status

    def send(self, *, agent_id: str, generation: int, thread_ref: str,
             message: str, idempotency_key: str) -> dict[str, Any]:
        if idempotency_key in self._by_key:
            return dict(self._by_key[idempotency_key])
        status = self.status.get((agent_id, generation), "ready")
        outcome = {"outcome": {"busy": "THREAD_BUSY", "disconnected": "NO_ROLLOUT_FOUND"}.get(status, "SENT")}
        call = {"agent_id": agent_id, "generation": generation, "thread_ref": thread_ref,
                "message": message, "idempotency_key": idempotency_key}
        self.sent.append(call)
        self._by_key[idempotency_key] = outcome
        return dict(outcome)

    def latest_reply(self, *, agent_id: str, generation: int,
                     thread_ref: str) -> dict[str, Any] | None:
        if self.status.get((agent_id, generation)) == "disconnected":
            return None
        reply = self.replies.get((agent_id, generation, thread_ref))
        return dict(reply) if reply is not None else None

    def set_reply(self, agent_id: str, generation: int, thread_ref: str,
                  reply: dict[str, Any]) -> None:
        self.replies[(agent_id, generation, thread_ref)] = dict(reply)


class FakeLocalSessionPort:
    """Fake local callback port. It never launches or duplicates a process."""

    def __init__(self) -> None:
        self.status: dict[str, str] = {}
        self.observations: list[dict[str, Any]] = []
        self.deliveries: list[dict[str, Any]] = []

    def set_status(self, endpoint_ref: str, status: str) -> None:
        if status not in {"ready", "busy", "disconnected"}:
            raise ValueError("fake local status must be ready, busy, or disconnected")
        self.status[endpoint_ref] = status

    def observe_existing(self, *, agent_id: str, generation: int,
                         endpoint_ref: str) -> dict[str, Any]:
        status = self.status.get(endpoint_ref, "disconnected")
        result = {"agent_id": agent_id, "generation": generation,
                  "endpoint_ref": endpoint_ref,
                  "reachability": "disconnected" if status == "disconnected" else "reachable",
                  "activity": {"ready": "idle", "busy": "busy", "disconnected": "unknown"}[status]}
        self.observations.append(result)
        return dict(result)

    def send_to_existing(self, *, agent_id: str, generation: int, endpoint_ref: str,
                         request_id: str, payload: str) -> dict[str, Any]:
        status = self.status.get(endpoint_ref, "disconnected")
        if status == "disconnected":
            return {"outcome": "DISCONNECTED"}
        if status == "busy":
            return {"outcome": "BUSY"}
        self.deliveries.append({"agent_id": agent_id, "generation": generation,
                                "endpoint_ref": endpoint_ref, "request_id": request_id,
                                "payload": payload})
        return {"outcome": "QUEUED"}
