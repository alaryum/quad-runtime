"""Link a user-created ChatGPT conversation to a pending QUADREG slot."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import re
import time
from urllib.parse import urlsplit

from .carrier_evidence import message_turns
from .carrier_evidence import _error_code


CHAT_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)


def chat_id(url: str) -> str:
    parsed = urlsplit(url)
    match = re.fullmatch(rf"/c/({CHAT_ID.pattern})/?", parsed.path, re.I)
    if parsed.scheme != "https" or parsed.netloc.casefold() not in {"chatgpt.com", "www.chatgpt.com"} or match is None:
        raise ValueError("ChatGPT sohbetinin adres çubuğundaki https://chatgpt.com/c/… bağlantısını yapıştırın.")
    return match[1].lower()


def enrollment_intent(control):
    intent = control.get("launch_intent") or {}
    if (control.get("mode") == "paused" and intent.get("status") == "pending"
            and intent.get("participants_finalized") is True and intent.get("epoch") == control.get("epoch")
            and intent.get("objective_revision") == control.get("objective_revision")):
        return intent
    return None


def initial_turn(result, endpoint: str, token: str):
    """Return the first provider-observed user message and its complete reply, if any."""
    seen = first_user_turn(result, endpoint)
    return seen if seen and seen[0].splitlines()[:1] == [token] else None


def first_user_turn(result, endpoint: str):
    transcript = message_turns(result, endpoint)
    if not transcript or result["page"].get("hasMore") is not False or result["page"].get("nextCursor"):
        return None
    for completed, messages in transcript[0]:
        users = [text for role, text in messages if role == "user"]
        if not users:
            continue
        if not completed or len(users) != 1:
            return None
        final = "\n".join(text for role, text in messages if role == "assistant")
        return users[0], final
    return None


def authorized_slot(intent, agent_id, reg):
    if not intent or not reg:
        return False
    token_hash = sha256(reg["token"].encode()).hexdigest()
    return any(part.get("agent_id") == agent_id and part.get("model_key") == "quadron"
               and part.get("generation") == reg["generation"] and part.get("registration_token_sha256") == token_hash
               for part in intent.get("participants", ()))


class QuadronDiscovery:
    """Match recent user-opened chats to the current cohort without storing unrelated text."""

    def __init__(self, runtime, principal, project, manager, queue, call, *, monotonic=time.monotonic):
        self.runtime = runtime
        self.principal = principal
        self.project = project
        self.manager = manager
        self.queue = queue
        self.call = call
        self.monotonic = monotonic
        self.intent_id = None
        self.next_list = 0.0
        self.next_read = 0.0
        self.recent = {}
        self.seen = {}
        self.replies = {}
        self.status = "waiting"

    def _intent(self):
        return enrollment_intent(self.runtime.snapshot_domains(self.project, "control").get("control") or {})

    def _failed(self, call, now):
        throttled = _error_code(call) == "RATE_LIMIT_ERROR"
        delay = 60 if throttled else 20
        self.next_list = self.next_read = now + delay
        self.status = "rate_limited" if throttled else "unavailable"

    def _refresh(self, intent_id, since_ms, now):
        recent = {}
        args = {"mode": "history", "source": "chatgpt", "limit": 50}
        for _ in range(2):
            if (self._intent() or {}).get("id") != intent_id:
                return False
            call = self.call("list_threads", args)
            result = call.get("result")
            if call["failed"] or not isinstance(result, dict) or not isinstance(result.get("threads"), list):
                self._failed(call, now)
                return False
            for row in result["threads"]:
                if not isinstance(row, dict) or row.get("kind") != "chatgpt":
                    continue
                endpoint, created = row.get("id"), row.get("createdAt")
                if isinstance(endpoint, str) and CHAT_ID.fullmatch(endpoint) and type(created) is int and created >= since_ms:
                    updated = row.get("updatedAt")
                    recent[endpoint] = updated if type(updated) is int else created
            cursor = result.get("nextCursor")
            if not isinstance(cursor, str) or not cursor or cursor == args.get("cursor"):
                break
            args = {**args, "cursor": cursor}
        self.recent = recent
        self.seen = {key: version for key, version in self.seen.items() if key in recent}
        self.next_list = now + 20
        return True

    def _read_first(self, endpoint, intent_id, now):
        args = {"threadId": endpoint, "turnLimit": 2, "maxOutputCharsPerItem": 6000}
        for _ in range(3):
            if (self._intent() or {}).get("id") != intent_id:
                return None
            call = self.call("read_thread", args)
            if call["failed"]:
                if _error_code(call) == "RATE_LIMIT_ERROR":
                    self._failed(call, now)
                return None
            result = call["result"]
            seen = first_user_turn(result, endpoint)
            if seen is not None:
                return seen
            page = result.get("page") if isinstance(result, dict) else None
            cursor = page.get("nextCursor") if isinstance(page, dict) else None
            if not isinstance(cursor, str) or not cursor or cursor == args.get("cursor"):
                break
            args = {**args, "cursor": cursor}
        return None

    def step(self):
        self.status = self._scan()
        return self.status

    def _scan(self):
        intent = self._intent()
        if not intent:
            return self.status
        intent_id = intent["id"]
        if self.intent_id != intent_id:
            self.intent_id = intent_id
            self.next_list = self.next_read = 0.0
            self.recent.clear()
            self.seen.clear()
            self.replies.clear()
        now = self.monotonic()
        if now < min(self.next_list, self.next_read):
            return self.status
        pending, linked = self.manager.manual_discovery_slots(self.project, intent)
        if not pending:
            self.next_read = self.next_list = now + 5
            return "waiting"
        since_ms = min(round(datetime.fromisoformat(row["created_at"]).timestamp() * 1000) for row in pending.values())
        if now >= self.next_list and not self._refresh(intent_id, since_ms, now):
            return self.status
        if now < self.next_read:
            return self.status
        self.next_read = now + 4
        for endpoint, version in self.recent.items():
            seen_version, retry_after = self.seen.get(endpoint, (None, 0))
            if endpoint in linked or (seen_version == version and now < retry_after):
                continue
            seen = self._read_first(endpoint, intent_id, now)
            if seen is None:
                if self.next_read > now + 4:
                    return self.status
                # A just-created chat may still be streaming. Other candidates must progress.
                self.seen[endpoint] = (version, now + 60)
                return "searching"
            first, reply = seen
            row = pending.get(first.partition("\n")[0].rstrip("\r"))
            self.seen[endpoint] = (version, float("inf"))
            if row is None:
                return "searching"
            try:
                self.manager.bind_discovered(
                    self.runtime, self.principal, row["token"], thread_id=endpoint, manual_intent_id=intent_id,
                    evidence={"kind": "desktop_first_user_quadreg", "first_message_sha256": sha256(first.encode()).hexdigest()},
                    carrier_queue=self.queue,
                )
            except (PermissionError, ValueError, KeyError):
                # STOP, a new cohort or a manual binding can win the same race.
                return "searching"
            if reply.strip().endswith("\nQUAD-END:" + row["onboard_marker"]):
                self.replies[endpoint, row["token"]] = reply.strip()
            return "linked"
        self.next_read = self.next_list
        return "waiting"

    def take_reply(self, endpoint, token):
        return self.replies.pop((endpoint, token), None)
