"""Project-scoped owner commands and a conservative dashboard projection."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from threading import Lock
from pathlib import Path
import re
import secrets
from typing import Any, Callable, Iterable
from uuid import uuid4

from quad_brain import agents as _agents, prompts as _prompts, research as _research, router as _router, sessions as _sessions


DOMAIN_LABELS: tuple[tuple[str, str], ...] = (
    ("control", "Kontrol ve amaç"),
    ("sessions", "Ajan oturumları"),
    ("signals", "Mesajlar ve teslim"),
    ("scheduling", "Zamanlama ve kaynak ölçümleri"),
    ("research", "İşler ve ekipler"),
    ("knowledge", "İddialar ve kanıt"),
    ("artifacts", "Dosyalar ve kanıt baytları"),
    ("drive", "Drive bağlantısı"),
    ("supervision", "Denetim ve itirazlar"),
)

MAX_TEXT = 20_000
MAX_ADDRESS = 240


class OwnerController:
    """Translate owner intent into the shared Runtime command dictionary.

    ``available_domains`` is supplied by composition. Omitting it is fail-closed:
    the controller can show a snapshot, but it will not submit commands.
    """

    def __init__(
        self,
        runtime: Any,
        principal: dict[str, Any],
        project: str,
        *,
        available_domains: Iterable[str] | None = None,
        port_status: dict[str, dict[str, Any]] | None = None,
        engine: Any | None = None,
        host_probe: dict[str, Any] | None = None,
        harmony_dashboard: dict[str, Any] | None = None,
        start_engine_on_launch: bool = False,
        now: Callable[[], datetime] | None = None,
        new_id: Callable[[], str] | None = None,
    ) -> None:
        self.runtime = runtime
        self.principal = dict(principal)
        self.project = str(project).strip()
        self.available_domains = frozenset(available_domains or ())
        self.port_status = dict(port_status or {})
        self.engine = engine
        self.harmony_dashboard = harmony_dashboard
        self._start_engine_on_launch = start_engine_on_launch
        self.host_probe = dict(host_probe) if isinstance(host_probe, dict) else None
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._new_id = new_id or (lambda: uuid4().hex)
        self._event_lock = Lock()
        self._setup_lock = Lock()
        self._event_cursor = 0
        self._event_history: dict[int, dict[str, Any]] = {}
        self._event_history_truncated = False
        if not self.project:
            raise ValueError("project is required")

    def _authorize(self) -> None:
        if self.principal.get("role") != "owner":
            raise PermissionError("owner role is required")
        if self.principal.get("project") != self.project:
            raise PermissionError("owner principal is not authorized for this project")
        if not self.principal.get("id") or not isinstance(self.principal.get("generation"), int):
            raise PermissionError("owner principal identity and generation are required")

    def _text(self, body: dict[str, Any], name: str, *, limit: int = MAX_TEXT) -> str:
        value = body.get(name)
        if not isinstance(value, str):
            raise ValueError(f"{name} must be text")
        value = value.strip()
        if not value or len(value) > limit:
            raise ValueError(f"{name} is required and must be at most {limit} characters")
        return value

    def _make_command(self, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        self._authorize()
        domain = kind.partition(".")[0]
        if domain not in self.available_domains:
            raise RuntimeError(f"{domain} package is unavailable; command was not submitted")
        at = self._now()
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("owner clock must return a timezone-aware datetime")
        command = {
            "v": 1,
            "id": self._new_id(),
            "project": self.project,
            "actor": self.principal["id"],
            "generation": self.principal["generation"],
            "kind": kind,
            "at": at.astimezone(timezone.utc).isoformat(timespec="microseconds"),
            "body": body,
        }
        return command

    def _submit(self, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        command = self._make_command(kind, body)
        saved = list(self.runtime.submit(command, principal=dict(self.principal)) or [])
        self._remember_events(saved)
        # Owner input is new information: end any idle back-off of the engine at once.
        wake = getattr(self.engine, "wake", None)
        if callable(wake):
            wake()
        return {"ok": True, "command": command, "events": saved}

    def _setup_action(self, action: str, values: dict[str, Any], *, _lock_already_held: bool = False) -> dict[str, Any]:
        """Guided onboarding: no arbitrary shell commands, no invented provider proof."""
        self._authorize()
        if self.engine is None or "sessions" not in self.available_domains:
            raise RuntimeError("Demo modunda gerçek ajan bağlanamaz. Ana profili açın.")
        if not _lock_already_held and not self._setup_lock.acquire(blocking=False):
            raise RuntimeError("Başka bir bağlantı işlemi sürüyor.")
        try:
            view = self.runtime.snapshot(self.project)
            if view.get("control", {}).get("mode") == "running":
                raise ValueError("Ajan bağlantısını değiştirmeden önce projeyi duraklatın.")
            aid = self._text(values, "agent_id", limit=120)
            agents = view.get("sessions", {}).get("agents", {})
            agent = agents.get(aid)
            manager = self.engine.ports.get("registration")
            if action in {"setup_quadron_cancel", "setup_quadron_replace"}:
                if manager is None or not agent or agent.get("transport") != "chat" or self.engine.canary_until is not None:
                    raise ValueError("Bu ajan için QUADREG sohbet yenilemesi kullanılamıyor.")
                if view.get("control", {}).get("mode") != "paused":
                    raise ValueError("Sohbeti yenilemeden önce projeyi duraklatın.")
                if action == "setup_quadron_cancel":
                    manager.cancel_replacement(self.runtime, self.principal, self.project, aid)
                    self.engine.wake()
                    return {"ok": True}
                if agent.get("replacement"):
                    raise ValueError("Bu ajan için zaten bekleyen bir yenileme var.")
                from .rotation import replacement_memory_summary

                drive = self.engine.ports.get("drive")
                reg = manager.start_quadron(
                    self.runtime, self.principal, self.project, agent_id=aid, purpose="replace",
                    drive=drive, publisher=self.engine.ports.get("drive_memory"),
                    carrier_queue=self.engine.carrier_queue,
                    drive_root_label=drive.root.name if drive else "QUAD",
                    active_summary=replacement_memory_summary(view, aid),
                )
                self.engine.wake()
                return {"ok": True, "agent_id": aid, "transport": "chat", "quadreg": True,
                        "prompt": reg["onboarding_prompt"]}
            if action == "setup_quadron_handshake":
                if manager is None or self.engine.canary_until is not None:
                    raise RuntimeError("Bu profilde QUADREG taşıma testi açık değil.")
                reg = manager.find_by_agent(self.project, aid)
                if not reg or reg["state"] != "handshake" or view.get("control", {}).get("mode") != "paused":
                    raise ValueError("Drive doğrulaması sonrası projeyi duraklatıp taşıma testini başlatın.")
                if reg["purpose"] == "replace" and reg.get("memory_verified") != 1:
                    raise ValueError("Yeni Quadron'un mevcut çalışma bağlamını doğrulaması gerekiyor.")
                target = agent or {}
                if int(target.get("generation") or 0) != int(reg["generation"]):
                    target = target.get("replacement") or {}
                if (target.get("generation") != reg["generation"]
                        or not {"drive_read", "drive_write"}.issubset(target.get("capabilities") or [])):
                    raise ValueError("Drive okuma ve yazma kanıtları henüz tamamlanmadı.")
                marker = reg["onboard_marker"] + f"-HS-{view['control'].get('epoch', 0)}"
                nonce = reg["handshake_nonce"]
                job = self.engine.carrier_queue.enqueue_registration_handshake(
                    reg, epoch=view["control"].get("epoch", 0), marker=marker,
                    message=_prompts.render_handshake(nonce=nonce, marker=marker),
                )
                self.engine.wake()
                return {"ok": True, "job_id": job["job_id"], "state": job["state"]}
            if action == "setup_connect":
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", aid):
                    raise ValueError("Ajan adı harf, sayı, nokta, tire veya alt çizgi içermeli.")
                if agent is not None or aid == self.principal["id"]:
                    raise ValueError("Bu ajan adı zaten kullanılıyor. Mevcut ajanı doğrulayın veya başka ad seçin.")
                provider = self._text(values, "provider", limit=20)
                if provider == "chat" and manager is not None:
                    if values.get("endpoint_ref"):
                        raise ValueError("QUADREG için sohbet adresi veya thread kimliği girmeyin.")
                    if self.engine.canary_until is not None:
                        raise ValueError("QUADREG taşıma testi bu sınırlı profilde açık değil.")
                    if view.get("control", {}).get("mode") == "stopped":
                        raise ValueError("QUADREG kaydı için projeyi duraklatın.")
                    drive = self.engine.ports.get("drive")
                    reg = manager.start_quadron(
                        self.runtime, self.principal, self.project, agent_id=aid,
                        drive=drive, publisher=self.engine.ports.get("drive_memory"),
                        carrier_queue=self.engine.carrier_queue,
                        manual_mode="manual_quadron_read" in self.engine.ports,
                        drive_root_label=drive.root.name if drive else "QUAD",
                    )
                    self.engine.wake()
                    return {"ok": True, "agent_id": aid, "transport": "chat", "quadreg": True,
                            "prompt": reg["onboarding_prompt"]}
                if provider not in {"claude", "codex", "neon", "chat"}:
                    raise ValueError("Bilinmeyen sağlayıcı.")
                cli_options = (_agents.codex_cli_options(values.get("model_profile"), values.get("model"), values.get("effort"))
                               if provider == "codex" else {})
                role = {"claude": "claude", "codex": "local_luna", "neon": "neon", "chat": "quadron"}[provider]
                if cli_options and not re.search(r"(?:^|-)luna(?:-|$)", cli_options["model"], re.IGNORECASE):
                    role = "codex"
                transport = "chat" if provider == "chat" else "local"
                endpoint = self._text(values, "endpoint_ref", limit=500) if provider == "chat" else f"local:{provider}:{aid}"
                if any(_endpoint_key(str(a.get("endpoint_ref") or "")) == _endpoint_key(endpoint) for a in agents.values()):
                    raise ValueError("Bu bağlantı başka bir ajana kayıtlı.")
                if transport == "chat" and self.engine.carrier_queue is None:
                    raise RuntimeError("Bu profilde Carrier rotası açık değil.")
                if transport == "local":
                    local_agent = {"provider": provider, "transport": transport, "roles": [role], "endpoint_ref": endpoint}
                    if self.engine._local_port_for(aid, local_agent) is None:
                        raise RuntimeError("CLI bulunamadı veya bu profil rotasında etkin değil. Kurup giriş yaptıktan sonra QUAD'ı yeniden açın.")
                cid, code = "setup-" + secrets.token_hex(12), "QUAD-" + secrets.token_hex(8).upper()
                commands = []
                grant = {"role": role, "generation": 1}
                old_grant = view.get("control", {}).get("grants", {}).get(aid)
                if old_grant is not None and old_grant != grant:
                    raise ValueError("Bu ad farklı bir yetkiye kayıtlı.")
                if old_grant is None:
                    commands.append(self._make_command("control.grant", {"id": aid, **grant}))
                capabilities = ["research", "strategy", "review", "synthesis"]
                if cli_options:
                    capabilities = sorted(set(capabilities) | set(_agents.default_capabilities("codex")))
                commands.append(self._make_command("sessions.register", {
                    "agent_id": aid, "generation": 1, "transport": transport, "persistent": transport == "local",
                    "endpoint_ref": endpoint, "roles": [role], "capabilities": capabilities,
                    "pool": provider, "challenge_id": cid, "challenge": code,
                    **({"provider": provider, "cli_options": cli_options} if cli_options else {}),
                }))
                if provider == "codex" and values.get("enable_supervision") is True:
                    commands.append(self._make_command("sessions.grant_capability", {
                        "agent_id": aid, "generation": 1, "capability": "supervision",
                        "evidence": {"kind": "owner_attested", "ref": cid, "at": commands[-1]["at"]},
                    }))
                saved = self.runtime.submit_batch(commands, principal=self.principal)
                events = [e for batch in saved for e in batch]
                self._remember_events(events)
                return {"ok": True, "events": events, "agent_id": aid, "challenge_id": cid,
                        "prompt": self._connection_prompt(code), "generation": 1, "transport": transport,
                        "cli_options": cli_options}
            if agent is None or agent.get("state") != "challenging":
                raise ValueError("Doğrulama bekleyen ajan bulunamadı.")
            generation = agent["generation"]
            cli_options = dict(agent.get("cli_options") or {})
            model_profile = bool(_agents.provider_of(agent) == "codex" and cli_options.get("model") and cli_options.get("effort"))
            if manager is not None and agent.get("transport") == "chat":
                raise ValueError("Quadron doğrulaması QUADREG ve Carrier taşıma testi üzerinden yürütülür.")
            if action == "setup_prepare" or action == "setup_test_local":
                if action == "setup_test_local":
                    if agent.get("transport") != "local":
                        raise ValueError("Tarayıcı ajanı için kopyala/yapıştır doğrulamasını kullanın.")
                    # A direct onboarding turn is not an engine dispatch. Do not bypass a canary's budget.
                    if self.engine.canary_until is not None:
                        raise ValueError("Sınırlı profilde doğrudan test kapalı. CLI komutunu kendiniz çalıştırıp yanıtı doğrulayın; bu ayrı bir sağlayıcı çağrısıdır.")
                    port = self.engine._local_port_for(aid, agent)
                    if port is None:
                        raise RuntimeError("Yerel CLI şu anda kullanılamıyor.")
                    epoch = view.get("control", {}).get("epoch")
                    objective_revision = view.get("control", {}).get("objective_revision")
                    launch_intent_id = values.get("launch_intent_id")

                    def cancelled() -> bool:
                        current = self.runtime.snapshot(self.project)
                        current_control = current.get("control", {})
                        if current_control.get("epoch") != epoch or current_control.get("mode") != "paused":
                            return True
                        if not launch_intent_id:
                            return False
                        current_intent = current_control.get("launch_intent") or {}
                        expected = next((item for item in current_intent.get("participants", [])
                                         if item.get("agent_id") == aid), None)
                        current_agent = ((current.get("sessions") or {}).get("agents") or {}).get(aid) or {}
                        check = (current_intent.get("local_checks") or {}).get(aid) or {}
                        return (
                            current_intent.get("id") != launch_intent_id
                            or current_intent.get("status") != "pending"
                            or current_intent.get("participants_finalized") is not True
                            or current_control.get("objective_revision") != objective_revision
                            or current_intent.get("objective_revision") != objective_revision
                            or check.get("status") != "running"
                            or not isinstance(expected, dict)
                            or expected.get("generation") != current_agent.get("generation")
                            or expected.get("endpoint_ref") != current_agent.get("endpoint_ref")
                            or dict(expected.get("cli_options") or {}) != dict(current_agent.get("cli_options") or {})
                        )

                    if cancelled():
                        raise ValueError("Launch doğrulama yetkisi artık etkin değil; CLI çağrısı yapılmadı.")
                cid, code = "setup-" + secrets.token_hex(12), "QUAD-" + secrets.token_hex(8).upper()
                result = self._submit("sessions.rechallenge", {"agent_id": aid, "generation": generation,
                    "challenge_id": cid, "challenge": code})
                prompt = self._connection_prompt(code)
                if action == "setup_prepare":
                    return {**result, "agent_id": aid, "generation": generation, "challenge_id": cid,
                            "transport": agent["transport"], "prompt": prompt, "cli_options": cli_options}
                if cancelled():
                    raise ValueError("Doğrudan test için proje duraklatılmış olmalıdır.")
                probe_local_exec = model_profile and values.get("verify_local_exec") is True
                if probe_local_exec:
                    prompt = (
                        "QUAD connection and shell capability check. Use the local shell tool once to run "
                        "`python --version`. Do not edit files or use other tools. Then reply with exactly "
                        "this line, without quotes: " + code
                    )
                response = port.send_to_existing(agent_id=aid, generation=generation, endpoint_ref=agent["endpoint_ref"],
                    project=self.project, request_id=cid, payload=prompt, stop_check=cancelled,
                    **({"cli_options": cli_options} if cli_options else {}))
                if cancelled():
                    raise ValueError("Bağlantı testi iptal edildi; ajan doğrulanmadı.")
                if response.get("outcome") != "REPLY_READY" or str(response.get("reply_text", "")).strip() != code:
                    raise RuntimeError("CLI doğrulanamadı: " + str(response.get("error") or response.get("stderr") or response.get("outcome") or "Yanıt eşleşmedi")[:1000])
                proof = {"agent_id": aid, "generation": generation, "challenge_id": cid,
                    "response": code, "identity": aid, "understood": "Provider returned exact onboarding challenge; task comprehension untested.",
                    "memory": "continuity untested"}
                if model_profile:
                    return self._prove_codex_profile(proof, cli_options, _dict(response.get("meta")), probe_local_exec)
                return self._submit("sessions.prove", proof)
            if action == "setup_verify":
                if model_profile:
                    raise ValueError("Seçilen model ve eforu kanıtlamak için doğrudan CLI bağlantı testini kullanın.")
                return self._submit("sessions.prove", {"agent_id": aid, "generation": generation,
                    "challenge_id": self._text(values, "challenge_id", limit=120),
                    "response": self._text(values, "response", limit=500), "identity": aid,
                    "understood": "Owner observed onboarding response; delivery automation and task comprehension untested.",
                    "memory": "continuity untested"})
            raise ValueError("Unknown setup action")
        finally:
            if not _lock_already_held:
                self._setup_lock.release()

    @staticmethod
    def _connection_prompt(code: str) -> str:
        return "QUAD connection check. Do not use tools or modify anything. Reply with exactly this line, without quotes: " + code

    def _prove_codex_profile(self, proof: dict[str, Any], options: dict[str, Any], meta: dict[str, Any],
                             probe_local_exec: bool) -> dict[str, Any]:
        model, effort = options["model"], options["effort"]
        observed_model = meta.get("model_observed")
        if (meta.get("model_requested") != model or meta.get("effort_requested") != effort
                or (observed_model and observed_model != model)):
            raise RuntimeError("CLI çağrısının seçilen model ve eforla başlatıldığı doğrulanamadı.")
        request_id = proof["challenge_id"]
        evidence = {"transport": "codex_cli", "model_requested": model, "effort_requested": effort,
                    "reply_sha256": sha256(proof["response"].encode("utf-8")).hexdigest(), "request_id": request_id}
        if observed_model:
            evidence["model_observed"] = observed_model
        agent = {"agent_id": proof["agent_id"], "generation": proof["generation"]}
        commands = [
            self._make_command("sessions.mark_transport_verified", {**agent, "evidence": evidence}),
            self._make_command("sessions.prove", {**proof, "evidence": evidence}),
        ]
        local_exec_verified = probe_local_exec and meta.get("local_python_verified") is True
        if local_exec_verified:
            commands.append(self._make_command("sessions.grant_capability", {
                **agent, "capability": "local_exec",
                "evidence": {"kind": "local_command_probe", "ref": request_id,
                             "at": commands[0]["at"], "command": "python --version"},
            }))
        saved = self.runtime.submit_batch(commands, principal=self.principal)
        events = [event for batch in saved for event in batch]
        self._remember_events(events)
        self.engine.wake()
        return {"ok": True, "command": commands[1], "events": events,
                "local_exec_verified": local_exec_verified if probe_local_exec else None}

    def _carrier_action(self, action: str, values: dict[str, Any]) -> dict[str, Any]:
        self._authorize()
        queue = getattr(self.engine, "carrier_queue", None)
        if queue is None:
            raise RuntimeError("Carrier bu profilde etkin değil.")
        carrier_id = "Owner-Panel"
        if action == "manual_carrier_claim":
            if any(j.get("claimed_by") == carrier_id and str(j.get("state", "")).startswith("in_flight")
                   and str(j.get("lease_until") or "") > self._now().isoformat() for j in queue.list_jobs(self.project)):
                raise ValueError("Panelde açık Carrier işi var. Önce sonucu bildirin veya süresi dolduğunda yeniden alın.")
            job = queue.claim_next(self.project, carrier_id=carrier_id, claim_ttl_seconds=900, include_uncertain=True, kinds={"deliver"}, mode="manual")
            return {"ok": True, "events": [], "job": job}
        job_id = self._text(values, "job_id", limit=200)
        effect = self._text(values, "effect_id", limit=200)
        row = queue.get_job_by_effect(self.project, effect)
        if not row or row.get("job_id") != job_id:
            raise PermissionError("Carrier işi bu projeye ait değil.")
        reply = values.get("reply_text")
        if reply is not None and (not isinstance(reply, str) or len(reply) > 50000):
            raise ValueError("Yanıt çok uzun veya geçersiz.")
        outcome = self._text(values, "outcome", limit=40)
        if outcome == "REPLY_READY" and (not isinstance(reply, str) or not reply.strip()):
            raise ValueError("Modelin tam yanıtını yapıştırın.")
        result = queue.report_done(job_id, outcome=outcome, carrier_id=carrier_id,
            claim_token=self._text(values, "claim_token", limit=120), claim_generation=values.get("claim_generation"),
            reply_text=reply, reply_clipped=values.get("reply_clipped", False))
        wake = getattr(self.engine, "wake", None)
        if callable(wake):
            wake()
        return {"ok": True, "events": [], "state": result["state"]}

    def _launch_action(self, values: dict[str, Any]) -> dict[str, Any]:
        """Prepare a model cohort through the existing connection and QUADREG flows.

        Provider checks run only when the owner explicitly opts in for this launch.
        Readiness comes from the established local proof and QUADREG flows.
        New browser chats are returned as a concrete payload for an authorized UI worker.
        """
        self._authorize()
        if not self._setup_lock.acquire(blocking=False):
            raise RuntimeError("Başka bir ajan hazırlığı veya bağlantı işlemi sürüyor.")
        try:
            return self._launch_action_locked(values)
        finally:
            self._setup_lock.release()

    def _link_manual_quadron(self, values: dict[str, Any]) -> dict[str, Any]:
        from .manual_quadron import authorized_slot, chat_id, enrollment_intent

        self._authorize()
        if self.engine is None or "manual_quadron_read" not in self.engine.ports:
            raise ValueError("Bu panelde elle Quadron kaydı açık değil.")
        aid = self._text(values, "agent_id", limit=80)
        endpoint = chat_id(self._text(values, "url", limit=1000))
        manager = self.engine.ports["registration"]
        control = self.runtime.snapshot_domains(self.project, "control").get("control") or {}
        intent = enrollment_intent(control)
        reg = manager.find_by_agent(self.project, aid)
        if not authorized_slot(intent, aid, reg):
            raise ValueError("Bu ajanın etkin QUADREG kaydı yok.")
        if reg["thread_id"] and reg["thread_id"] != endpoint:
            raise ValueError("Bu ajana zaten farklı bir sohbet bağlanmış.")
        if reg["state"] in {"handshake", "verified"}:
            return {"ok": True, "agent_id": aid, "state": reg["state"]}
        if reg["state"] not in {"waiting", "bound"} or datetime.fromisoformat(reg["expires_at"]) <= self.engine._now():
            raise ValueError("Kayıt süresi dolmuş veya kayıt kapatılmış.")
        digest = self.engine.ports["manual_quadron_read"](endpoint, reg["token"])
        bound = manager.bind_discovered(
            self.runtime, self.principal, reg["token"], thread_id=endpoint, manual_intent_id=intent["id"],
            evidence={"kind": "desktop_first_user_quadreg", "first_message_sha256": digest},
            carrier_queue=self.engine.carrier_queue)
        self.engine.wake()
        return {"ok": True, "agent_id": aid, "state": bound["state"]}

    def _launch_action_locked(self, values: dict[str, Any]) -> dict[str, Any]:
        if self.engine is None or "sessions" not in self.available_domains:
            raise RuntimeError("Canlı profil olmadan ajan hazırlığı yapılamaz.")
        view = self.runtime.snapshot(self.project)
        objective = self._text(values, "objective")
        auto_verify_local = values.get("auto_verify_local", False)
        if not isinstance(auto_verify_local, bool):
            raise ValueError("auto_verify_local boolean olmalı.")
        counts = values.get("counts")
        if not isinstance(counts, dict):
            raise ValueError("counts bir model-adet nesnesi olmalı.")
        allowed = {"luna", "sol", "quadron"}
        if set(counts) - allowed:
            raise ValueError("Yalnızca Luna, Sol ve Quadron adetleri desteklenir.")
        desired: dict[str, int] = {}
        for key in allowed:
            amount = counts.get(key, 0)
            if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
                raise ValueError(f"{key} adedi negatif olmayan tam sayı olmalı.")
            desired[key] = amount
        if not any(desired.values()):
            raise ValueError("En az bir model için adet seçin.")

        initial_control = _dict(view.get("control"))
        if initial_control.get("mode") == "running":
            completed = initial_control.get("launch_intent")
            if (isinstance(completed, dict) and completed.get("status") == "completed"
                    and completed.get("objective") == objective and completed.get("counts") == desired):
                agents_now = _dict(_dict(view.get("sessions")).get("agents"))
                summary: dict[str, dict[str, int]] = {}
                for key in allowed:
                    selected = [item for item in completed.get("participants", []) if item.get("model_key") == key]
                    ready_count = sum(
                        1 for item in selected
                        if isinstance(agents_now.get(item.get("agent_id")), dict)
                        and _sessions.is_eligible(agents_now[item["agent_id"]], now=self.engine._now(), require_endpoint=True)[0]
                        and self.engine._route_for(str(item["agent_id"]), agents_now[item["agent_id"]]) != "unavailable"
                    )
                    summary[key] = {"requested": desired[key], "registered": len(selected), "verified": ready_count}
                return {"ok": True, "state": "started", "started": True, "objective_saved": True,
                        "counts": summary, "created": [], "errors": [], "launch_intent": completed,
                        "chat_provision_payload": None, "events": [],
                        "message": "Bu launch zaten doğrulanıp başlatıldı."}
            raise ValueError("Başlatma akışından önce çalışan projeyi duraklatın.")
        if initial_control.get("mode") not in {"paused", "stopped"}:
            raise ValueError("Projede başlatma hazırlığı için geçerli bir durum yok.")

        profiles = {
            "luna": {"provider": "codex", "profile": "luna", "role": "local_luna",
                     "options": dict(_agents.CODEX_PROFILES["luna"]), "prefix": "Luna-"},
            "sol": {"provider": "codex", "profile": "sol", "role": "codex",
                    "options": dict(_agents.CODEX_PROFILES["sol"]), "prefix": "Sol-"},
            "quadron": {"provider": "chatgpt", "profile": "chat", "role": "quadron", "prefix": "Q"},
        }

        def matches(key: str, agent: dict[str, Any]) -> bool:
            spec = profiles[key]
            if key == "quadron":
                return (agent.get("transport") == "chat" and _agents.provider_of(agent) == "chatgpt"
                        and not (_dict(agent.get("replacement")).get("registration")))
            return (_agents.provider_of(agent) == "codex"
                    and _dict(agent.get("cli_options")) == spec["options"])

        control_view = _dict(view.get("control"))
        current_objective = _first_text(control_view, "objective", "current_objective", "objective_text")
        objective_events: list[dict[str, Any]] = []
        agents = _dict(_dict(view.get("sessions")).get("agents"))
        manager = self.engine.ports.get("registration")
        manual_quadron = "manual_quadron_read" in self.engine.ports
        manual_states = manager.project_states(self.project) if manager and manual_quadron else {}

        existing_intent = control_view.get("launch_intent")
        same_intent = (isinstance(existing_intent, dict)
                       and existing_intent.get("status") in {"preparing", "pending"}
                       and existing_intent.get("objective") == objective
                       and existing_intent.get("objective_revision") == control_view.get("objective_revision")
                       and existing_intent.get("epoch") == control_view.get("epoch")
                       and existing_intent.get("counts") == desired
                       and existing_intent.get("auto_verify_local", False) == auto_verify_local)
        pending_quadron_states = {"waiting", "bound", "handshake", "verified"}
        if manual_quadron and isinstance(existing_intent, dict) and existing_intent.get("status") == "pending":
            stale = any(item.get("model_key") == "quadron"
                        and manual_states.get(item.get("agent_id")) not in pending_quadron_states
                        for item in existing_intent.get("participants", []))
            same_intent = same_intent and not stale
        reserved = set(agents) | set(_dict(control_view.get("grants"))) | {self.principal["id"]}

        def next_id(prefix: str) -> str:
            number = 1
            while True:
                candidate = f"{prefix}{number:02d}"
                if candidate not in reserved:
                    reserved.add(candidate)
                    return candidate
                number += 1

        if same_intent:
            planned = [dict(item) for item in existing_intent.get("planned_participants", [])]
            intent_id = str(existing_intent["id"])
            finalized = (existing_intent.get("status") == "pending"
                         and existing_intent.get("participants_finalized") is True)
        else:
            planned = []
            for key in ("luna", "sol", "quadron"):
                spec = profiles[key]
                candidates = sorted((dict(agent) for agent in agents.values()
                                     if isinstance(agent, dict) and matches(key, agent)),
                                    key=lambda item: str(item.get("agent_id") or item.get("id") or ""))
                if key == "quadron" and manual_quadron:
                    # Expired or abandoned registrations cannot enroll. Reserve a fresh ID
                    # without overwriting earlier Drive proofs or old conversation bindings.
                    candidates = [agent for agent in candidates if manual_states.get(agent.get("agent_id"))
                                  in pending_quadron_states]
                selected = candidates[:desired[key]]
                for agent in selected:
                    planned.append({"agent_id": str(agent.get("agent_id") or agent.get("id")),
                                    "generation": int(agent.get("generation") or 1),
                                    "provider": _agents.provider_of(agent),
                                    "transport": str(agent.get("transport") or "local"),
                                    "cli_options": _dict(agent.get("cli_options")),
                                    "model_key": key})
                for _ in range(max(0, desired[key] - len(selected))):
                    aid = next_id(spec["prefix"])
                    planned.append({"agent_id": aid, "generation": 1,
                                    "provider": spec["provider"],
                                    "transport": "chat" if key == "quadron" else "local",
                                    "cli_options": spec.get("options", {}), "model_key": key})
            intent_id = "launch-" + self._new_id()
            finalized = False

        planned_by_key = {key: [item for item in planned if item.get("model_key") == key]
                          for key in allowed}
        needs_new_quadron = any(item.get("agent_id") not in agents for item in planned_by_key["quadron"])
        if needs_new_quadron and (manager is None or self.engine.carrier_queue is None):
            raise RuntimeError("Quadron için QUADREG ve Carrier rotası bu profilde etkin değil.")
        if needs_new_quadron and self.engine.canary_until is not None:
            raise RuntimeError("Sınırlı deneme profilinde Quadron başlatma kapalı.")
        if needs_new_quadron and self.engine.ports.get("drive") is None:
            raise RuntimeError("Quadron QUADREG hazırlığı için Drive klasörü yapılandırılmalı.")
        # A route must exist before its durable reservation or session is written.
        for key in ("luna", "sol"):
            spec = profiles[key]
            for item in planned_by_key[key]:
                aid = str(item["agent_id"])
                if aid in agents:
                    continue
                probe = {"provider": "codex", "transport": "local", "roles": [spec["role"]],
                         "endpoint_ref": f"local:codex:QUAD-preflight", "cli_options": spec["options"]}
                if self.engine._local_port_for("QUAD-preflight", probe) is None:
                    raise RuntimeError(f"{spec['profile'].title()} Codex CLI rotası bu profilde kullanılamıyor.")

        if (manual_quadron and not same_intent and isinstance(existing_intent, dict)
                and existing_intent.get("status") == "pending"):
            cancelled = self.execute("launch_cancel", {"intent_id": existing_intent["id"]})
            if cancelled["launch_intent"]["status"] != "cancelled":
                raise ValueError("Önceki ekip bu sırada başlatıldı. Yeni ekip için projeyi durdurun.")
            objective_events.extend(cancelled["events"])

        if control_view.get("mode") == "stopped":
            stopped_epoch = control_view.get("epoch")

            def require_same_stop(db: Any) -> None:
                current = _dict(self.runtime.snapshot_tx(db, self.project).get("control"))
                if current.get("mode") != "stopped" or current.get("epoch") != stopped_epoch:
                    raise PermissionError("Proje durumu başlatma hazırlığından önce değişti.")

            [pause_events] = self.runtime.submit_batch([self._make_command("control.pause", {})],
                principal=dict(self.principal), precondition=require_same_stop)
            objective_events.extend(pause_events)
            view = self.runtime.snapshot(self.project)
            control_view = _dict(view.get("control"))
            if control_view.get("mode") != "paused" or control_view.get("epoch") != stopped_epoch + 1:
                raise ValueError("Proje durumu başlatma hazırlığı sırasında değişti.")

        # Save the objective only after route preflight. The intent itself is then
        # reserved against the resulting revision and current paused epoch.
        if current_objective != objective:
            epoch_before = control_view.get("epoch")
            objective_result = self._submit("control.set_objective", {"objective": objective})
            objective_events.extend(objective_result["events"])
            view = self.runtime.snapshot(self.project)
            control_view = _dict(view.get("control"))
            if control_view.get("mode") != "paused" or control_view.get("epoch") != epoch_before:
                raise ValueError("Proje durumu launch hazırlığı sırasında değişti; kayıtlar oluşturulmadı.")
            agents = _dict(_dict(view.get("sessions")).get("agents"))

        preparer_id = ""
        event_list = list(objective_events)
        if not finalized:
            preparer_id = uuid4().hex
            request = {"id": intent_id, "objective": objective,
                       "objective_revision": int(control_view.get("objective_revision", 0)),
                       "epoch": int(control_view.get("epoch", 0)), "counts": desired,
                       "planned_participants": planned,
                       "auto_verify_local": auto_verify_local}
            lease_until = self._now() + timedelta(seconds=120)
            reserved_intent = self._submit("control.launch_intent_set", {
                "intent": request, "preparer_id": preparer_id,
                "lease_until": lease_until.isoformat(timespec="microseconds"),
            })
            event_list.extend(reserved_intent["events"])

        created: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for item in planned:
            aid = str(item["agent_id"])
            key = str(item.get("model_key") or "")
            if aid in agents:
                if key not in profiles or not matches(key, dict(agents[aid])):
                    errors.append({"agent_id": aid, "reason": "Reserved route identity changed."})
                continue
            latest_control = _dict(_dict(self.runtime.snapshot(self.project).get("control")))
            current_intent = latest_control.get("launch_intent")
            if (not isinstance(current_intent, dict) or current_intent.get("id") != intent_id
                    or current_intent.get("status") != "preparing"
                    or current_intent.get("preparer_id") != preparer_id
                    or latest_control.get("mode") != "paused"
                    or latest_control.get("epoch") != current_intent.get("epoch")
                    or latest_control.get("objective_revision") != current_intent.get("objective_revision")):
                errors.append({"agent_id": aid, "reason": "Launch preparation was cancelled before this registration."})
                break
            spec = profiles.get(key)
            if spec is None:
                errors.append({"agent_id": aid, "reason": "Reserved model is unsupported."})
                continue
            setup_body: dict[str, Any] = {"provider": "chat" if key == "quadron" else "codex", "agent_id": aid}
            if key in {"luna", "sol"}:
                setup_body["model_profile"] = spec["profile"]
            try:
                result = self._setup_action("setup_connect", setup_body, _lock_already_held=True)
                created.append({
                    "agent_id": aid,
                    "model": spec["options"]["model"] if key in {"luna", "sol"} else "ChatGPT Quadron",
                    "state": "pending_verification" if key in {"luna", "sol"} else "pending_browser_chat",
                    "transport": "local" if key in {"luna", "sol"} else "chat",
                    "prompt": result.get("prompt"), "generation": result.get("generation", 1),
                })
            except (ValueError, RuntimeError, PermissionError) as exc:
                errors.append({"agent_id": aid, "reason": str(exc)[:500]})

        latest = self.runtime.snapshot(self.project)
        current = _dict(_dict(latest.get("sessions")).get("agents"))
        final_participants: list[dict[str, Any]] = []
        for item in planned:
            aid = str(item["agent_id"])
            actual = current.get(aid)
            key = str(item.get("model_key") or "")
            if not isinstance(actual, dict) or key not in profiles or not matches(key, actual):
                continue
            reg = manager.find_by_agent(self.project, aid) if key == "quadron" and manager else None
            token_sha = (sha256(str(reg["token"]).encode("utf-8")).hexdigest()
                         if reg and int(reg.get("generation") or 0) == int(actual.get("generation") or 0) else "")
            final_participants.append({
                "agent_id": aid, "generation": int(actual.get("generation") or 1),
                "provider": _agents.provider_of(actual), "transport": str(actual.get("transport") or "local"),
                "endpoint_ref": str(actual.get("endpoint_ref") or ""),
                "cli_options": _dict(actual.get("cli_options")),
                "registration_token_sha256": token_sha, "model_key": key,
            })
        if not finalized:
            if len(final_participants) == len(planned) and not errors:
                finalized_result = self._submit("control.launch_intent_finalize", {
                    "intent_id": intent_id, "preparer_id": preparer_id,
                    "participants": final_participants,
                })
                event_list.extend(finalized_result["events"])
                finalized = True
            else:
                errors.append({"agent_id": "launch", "reason": "Launch cohort is only partially prepared; retry after resolving the listed route errors."})

        # The durable claim is recorded before the provider call. A crash leaves a
        # visible running check that will not be blindly replayed by a launch retry.
        latest = self.runtime.snapshot(self.project)
        current = _dict(_dict(latest.get("sessions")).get("agents"))
        control_latest = _dict(latest.get("control"))
        intent = control_latest.get("launch_intent")
        if (finalized and auto_verify_local and isinstance(intent, dict)
                and intent.get("id") == intent_id and intent.get("status") == "pending"
                and intent.get("participants_finalized") is True):
            for participant in intent.get("participants", []):
                if participant.get("provider") != "codex" or participant.get("transport") != "local":
                    continue
                aid = str(participant.get("agent_id") or "")
                check = _dict(_dict(intent.get("local_checks")).get(aid))
                check_status = check.get("status")
                if check_status in {"running", "failed", "cancelled"}:
                    agent = current.get(aid)
                    eligible = bool(isinstance(agent, dict) and agent.get("generation") == participant.get("generation")
                                    and agent.get("endpoint_ref") == participant.get("endpoint_ref")
                                    and _dict(agent.get("cli_options")) == _dict(participant.get("cli_options"))
                                    and _sessions.is_eligible(
                                        agent, now=self.engine._now(), require_endpoint=True)[0]
                                    and self.engine._route_for(aid, agent) != "unavailable")
                    if eligible:
                        # A prior attempt may have ended before its outcome was
                        # recorded; an independently proven route needs no replay.
                        continue
                    errors.append({
                        "agent_id": aid,
                        "reason": ("Otomatik CLI doğrulaması " + str(check_status)
                                   + (": " + str(check.get("error")) if check.get("error") else "")
                                   + ". Yeni sağlayıcı çağrısı otomatik yinelenmedi."),
                    })
                    continue
                if check_status != "pending":
                    continue
                try:
                    claimed = self._submit("control.launch_local_check_start", {
                        "intent_id": intent_id, "agent_id": aid,
                    })
                except (ValueError, PermissionError) as exc:
                    errors.append({"agent_id": aid, "reason": "Otomatik doğrulama başlatılamadı: " + str(exc)[:400]})
                    break
                event_list.extend(claimed.get("events", []))
                latest = self.runtime.snapshot(self.project)
                current_intent = _dict(_dict(latest.get("control")).get("launch_intent"))
                current_check = _dict(_dict(current_intent.get("local_checks")).get(aid))
                if current_check.get("status") == "skipped_verified":
                    continue
                if current_check.get("status") != "running" or not current_check.get("attempt_id"):
                    errors.append({"agent_id": aid, "reason": "Otomatik doğrulama durumu güvenle uzlaştırılamadı; sağlayıcı çağrısı yapılmadı."})
                    break
                attempt_id = str(current_check["attempt_id"])
                outcome, error_text = "verified", ""
                try:
                    proof_result = self._setup_action("setup_test_local", {
                        "agent_id": aid, "launch_intent_id": intent_id,
                    }, _lock_already_held=True)
                    event_list.extend(proof_result.get("events", []))
                    after_proof = self.runtime.snapshot(self.project)
                    after_control = _dict(after_proof.get("control"))
                    after_agent = _dict(_dict(after_proof.get("sessions")).get("agents")).get(aid)
                    eligible = bool(isinstance(after_agent, dict) and _sessions.is_eligible(
                        after_agent, now=self.engine._now(), require_endpoint=True)[0]
                    )
                    if (after_control.get("mode") != "paused"
                            or after_control.get("epoch") != intent.get("epoch")
                            or after_control.get("objective_revision") != intent.get("objective_revision")
                            or _dict(after_control.get("launch_intent")).get("id") != intent_id
                            or _dict(after_control.get("launch_intent")).get("status") != "pending"
                            or not eligible):
                        raise ValueError("Launch doğrulaması bitmeden iptal edildi veya kanıt tamamlanmadı.")
                except Exception as exc:
                    latest = self.runtime.snapshot(self.project)
                    current_control = _dict(latest.get("control"))
                    current_intent = _dict(current_control.get("launch_intent"))
                    stale = (current_intent.get("id") != intent_id
                             or current_intent.get("status") != "pending"
                             or current_control.get("mode") != "paused"
                             or current_control.get("epoch") != intent.get("epoch")
                             or current_control.get("objective_revision") != intent.get("objective_revision"))
                    outcome = "cancelled" if stale else "failed"
                    error_text = str(exc)[:500]
                finished = self._submit("control.launch_local_check_finish", {
                    "intent_id": intent_id, "agent_id": aid, "attempt_id": attempt_id,
                    "outcome": outcome, "error": error_text,
                })
                event_list.extend(finished.get("events", []))
                if outcome != "verified":
                    errors.append({
                        "agent_id": aid,
                        "reason": ("Otomatik CLI doğrulaması "
                                   + ("iptal edildi: " if outcome == "cancelled" else "başarısız: ")
                                   + error_text + " Bu başlatma denemesi sağlayıcı çağrısını yinelemez."),
                    })
                    if outcome == "cancelled":
                        break

        latest = self.runtime.snapshot(self.project)
        current = _dict(_dict(latest.get("sessions")).get("agents"))
        control_latest = _dict(latest.get("control"))
        intent = control_latest.get("launch_intent")
        selected = (intent.get("participants", []) if isinstance(intent, dict) and intent.get("id") == intent_id
                    else final_participants)
        summary: dict[str, dict[str, int]] = {}
        all_ready = bool(finalized) and len(selected) == sum(desired.values()) and not errors
        for key in allowed:
            candidates = [agent for agent in current.values()
                          if isinstance(agent, dict) and matches(key, agent)]
            selected_rows = [item for item in selected if item.get("model_key") == key]
            ready_count = 0
            for participant in selected_rows:
                agent = current.get(str(participant.get("agent_id") or ""))
                if not isinstance(agent, dict):
                    continue
                eligible, _reason = _sessions.is_eligible(agent, now=self.engine._now(), require_endpoint=True)
                if (eligible and agent.get("endpoint_ref") == participant.get("endpoint_ref")
                        and int(agent.get("generation") or 0) == int(participant.get("generation") or 0)
                        and self.engine._route_for(str(participant["agent_id"]), agent) != "unavailable"):
                    ready_count += 1
            summary[key] = {"requested": desired[key], "registered": len(candidates), "verified": ready_count}
            if ready_count < desired[key]:
                all_ready = False

        started = False
        if all_ready:
            try:
                activated = self._submit("control.launch_intent_activate", {
                    "intent_id": intent_id, "epoch": control_latest.get("epoch"),
                    "objective_revision": control_latest.get("objective_revision"),
                })
                event_list.extend(activated["events"])
                started = self.runtime.snapshot(self.project).get("control", {}).get("mode") == "running"
            except (ValueError, PermissionError):
                after_activation = _dict(self.runtime.snapshot(self.project).get("control"))
                completed_after_race = after_activation.get("launch_intent")
                started = (after_activation.get("mode") == "running"
                           and isinstance(completed_after_race, dict)
                           and completed_after_race.get("id") == intent_id
                           and completed_after_race.get("status") == "completed")
        if finalized and desired["quadron"] and not manual_quadron and self.engine.carrier_queue is not None:
            self.engine.carrier_queue.restore_launch_discovery(self.project, intent_id)
        if finalized and self._start_engine_on_launch:
            starter = getattr(self.engine, "start", None)
            if callable(starter):
                starter()
            self.engine.wake()

        chat_items = [item for item in created if item["transport"] == "chat" and item.get("prompt")]
        chat_ids = {item["agent_id"] for item in chat_items}
        prompt_states = {"waiting"} if manual_quadron else {"waiting", "bound"}
        if manager is not None:
            for participant in selected:
                aid = str(participant.get("agent_id") or "")
                if participant.get("model_key") != "quadron" or not aid or aid in chat_ids:
                    continue
                reg = manager.find_by_agent(self.project, aid)
                if not reg or reg.get("state") not in prompt_states:
                    continue
                try:
                    expires = datetime.fromisoformat(str(reg["expires_at"]))
                    if expires.tzinfo is None or expires <= self.engine._now():
                        continue
                except (KeyError, ValueError, TypeError):
                    continue
                drive = self.engine.ports.get("drive")
                chat_items.append({
                    "agent_id": aid, "generation": int(reg.get("generation") or 1),
                    "prompt": _prompts.render_quadron_onboarding(
                        token=str(reg["token"]), agent_id=aid, project=self.project,
                        drive_root_label=drive.root.name if drive is not None else "QUAD",
                        hello_name=str(reg["hello_name"]), hello_code=str(reg["hello_code"]),
                        onboard_marker=str(reg["onboard_marker"]),
                        is_replacement=reg.get("purpose") == "replace",
                        generation=int(reg.get("generation") or 1),
                        active_summary=str(reg.get("notes") or ""),
                    ), "recovered": True,
                })
                chat_ids.add(aid)
        provision_payload = None
        manual_prompts_text = None
        if chat_items:
            from .manual_launch import format_prompt_sheet

            manual_prompts_text = format_prompt_sheet(self.project, chat_items)
        if chat_items and not manual_quadron:
            provision_payload = {
                "protocol": "quad-browser-provision/v1", "project": self.project, "mode": "Chat",
                "instruction": (
                    "Yetkili Desktop tarayıcı oturumunda önce sohbet listesini ve ilk iletileri inceleyip "
                    "her QUADREG token'ı için mevcut sohbeti uzlaştır. Eşleşme varsa yeniden gönderme; "
                    "yoksa o ajan için yeni bir ChatGPT sohbeti aç ve tam first_user_message metnini "
                    "ilk ileti olarak bir kez gönder. Sohbeti Chat modunda tut. Sağlayıcının sohbet "
                    "listesi aracından dönen gerçek thread ID'yi kullan; URL'den ID türetme. QUAD'a "
                    "yalnızca gözlenen oluşturma/gönderim sonucunu bildir."
                ),
                "chats": [{"agent_id": item["agent_id"], "generation": item["generation"],
                           "first_user_message": item["prompt"],
                           "state": "pending_browser_reconciliation" if item.get("recovered") else "pending_browser_provision"}
                          for item in chat_items],
            }
        return {
            "ok": not errors, "state": "started" if started else ("preparing" if not finalized else "awaiting_provisioning"),
            "started": started, "objective_saved": True, "counts": summary, "created": created,
            "errors": errors, "launch_intent": self.runtime.snapshot(self.project).get("control", {}).get("launch_intent"),
            "chat_provision_payload": provision_payload, "manual_prompts_text": manual_prompts_text, "events": event_list,
            "message": ("Hedef kaydedildi ve QUAD başlatıldı." if started else
                        "Launch niyeti kaydedildi. Seçilen rotalar doğrulanınca QUAD otomatik başlayacak."),
        }

    def execute(self, action: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Submit one supported owner action; arbitrary command names are refused."""
        values = {} if body is None else body
        if not isinstance(values, dict):
            raise ValueError("command body must be an object")
        if action == "launch_prepare":
            return self._launch_action(values)
        if action == "quadron_manual_link":
            return self._link_manual_quadron(values)
        if action == "launch_cancel":
            self._authorize()
            snapshot = self.runtime.snapshot(self.project)
            intent = _dict(_dict(snapshot.get("control")).get("launch_intent"))
            intent_id = self._text(values, "intent_id", limit=160)
            if intent.get("id") != intent_id:
                raise ValueError("Başlatma niyeti artık etkin değil.")
            result = self._submit("control.launch_intent_cancel", {
                "intent_id": intent_id, "reason": "cancelled_by_owner",
            })
            queue = getattr(self.engine, "carrier_queue", None)
            if queue is not None:
                queue.cancel_launch_intent(self.project, intent_id)
            return {**result, "ok": True, "launch_intent": self.runtime.snapshot(self.project).get("control", {}).get("launch_intent")}
        if action in {"setup_connect", "setup_prepare", "setup_verify", "setup_test_local",
                      "setup_quadron_handshake", "setup_quadron_replace", "setup_quadron_cancel"}:
            return self._setup_action(action, values)
        if action in {"manual_carrier_claim", "manual_carrier_report"}:
            return self._carrier_action(action, values)
        if action == "objective":
            return self._submit("control.set_objective", {"objective": self._text(values, "text")})
        if action == "role-preferences":
            return self._submit("control.set_org_role_preferences", values)
        if action in {"start", "pause", "stop"}:
            if action == "start" and self._setup_lock.locked():
                raise ValueError("Bağlantı testi sürerken projeyi başlatmayın.")
            if (action == "start" and self.engine is not None
                    and "manual_quadron_read" in self.engine.ports):
                control = _dict(self.runtime.snapshot_domains(self.project, "control").get("control"))
                intent = _dict(control.get("launch_intent"))
                if (control.get("mode") != "paused" or intent.get("status") != "completed"
                        or control.get("objective_revision") != intent.get("objective_revision")):
                    raise ValueError("Önce Masaüstü kısayolunda Quadron sayısını seç ve ekibin doğrulanmasını bekle.")
            command = {"start": "control.resume", "pause": "control.pause", "stop": "control.stop"}[action]
            return self._submit(command, {})
        if action == "message":
            # E1: Map owner message input once to the canonical signals.publish schema (recipients + content).
            raw_to = values.get("recipients", values.get("to"))
            recipients: list[str] = []
            if isinstance(raw_to, str):
                recipients = [part.strip() for part in raw_to.split(",") if part.strip()]
            elif isinstance(raw_to, list):
                recipients = [str(part).strip() for part in raw_to if isinstance(part, str) and part.strip()]
            if not recipients:
                raise ValueError("to is required and must contain at least one recipient")
            if any(len(r) > MAX_ADDRESS for r in recipients):
                raise ValueError(f"each recipient must be at most {MAX_ADDRESS} characters")
            if any(r.startswith(("cap:", "kind:", "team:")) or r == "all" for r in recipients):
                snapshot = self.runtime.snapshot(self.project)
                engine = self.engine

                def can_receive(agent_id: str, agent: dict[str, Any]) -> bool:
                    ready, _ = _sessions.is_eligible(agent, now=engine._now() if engine else None, require_endpoint=True)
                    return ready and (engine is None or engine._route_for(agent_id, agent) != "unavailable")

                concrete: list[str] = []
                for target in recipients:
                    if target.startswith(("cap:", "kind:", "team:")) or target == "all":
                        selected, reason = _router.resolve_recipients(
                            snapshot, target, sender=self.principal["id"], is_owner_sender=True,
                            rank_fn=getattr(engine, "_rank", None), can_receive=can_receive,
                            now=engine._now() if engine else None,
                        )
                        if not selected:
                            raise ValueError(f"{target}: {reason}")
                        concrete.extend(selected)
                    else:
                        concrete.append(target)
                recipients = concrete
            recipients = list(dict.fromkeys(recipients))
            text = self._text(values, "text")
            subject = values.get("subject", "")
            if not isinstance(subject, str) or len(subject) > 240:
                raise ValueError("subject must be text of at most 240 characters")
            priority = values.get("priority", 50)
            if isinstance(priority, bool) or not isinstance(priority, int) or not 0 <= priority <= 100:
                raise ValueError("priority must be an integer from 0 to 100")
            urgent = values.get("interrupt") is True
            refs = values.get("refs", [])
            if not isinstance(refs, list):
                raise ValueError("refs must be a list")
            result = self._submit("signals.publish", {
                "recipients": recipients,
                "subject": subject.strip() or "Owner message",
                "content": {"text": text, "refs": refs},
                "priority": max(priority, 95) if urgent else priority,
                "kind": "urgent" if urgent else "say",
                "origin": "owner_panel",
            })
            result["outbound"] = [
                {"source_delivery_id": (event.get("body") or {}).get("delivery_id"), "status": "queued"}
                for event in result["events"] if event.get("kind") == "signals.delivery_queued"
            ]
            return result
        if action == "approve_strategy":
            return self._submit("research.approve_strategy", {
                "strategy_id": self._text(values, "strategy_id", limit=160),
            })
        if action == "rule_appeal":
            return self._submit("research.rule_appeal", {
                "appeal_id": self._text(values, "appeal_id", limit=160),
                "ruling": self._text(values, "ruling", limit=40),
                "reasons": self._text(values, "reasons", limit=2000),
            })
        if action == "release_drive_job":
            self._authorize()
            if self.engine is None:
                raise RuntimeError("autonomous engine is not attached to this profile")
            res = self.engine.release_drive_job(self._text(values, "job", limit=200),
                                                reason=self._text(values, "reason", limit=400))
            return {"ok": True, "command": {"kind": "engine.release_drive_job"}, "events": [], "release": res}
        if action == "resolve_incident":
            inc_key = "incident_id" if "incident_id" in values else "incident"
            incident_id = self._text(values, inc_key, limit=200)
            reason = self._text(values, "reason", limit=2000)
            if len(reason) < 8:
                raise ValueError("reason must be at least 8 characters")
            refs = values.get("evidence_refs", [])
            if not isinstance(refs, list):
                raise ValueError("evidence_refs must be a list")
            return self._submit("control.incident_transition", {
                "incident_id": incident_id,
                "status": "resolved",
                "action": f"resolved by owner: {reason}",
                "evidence_refs": refs,
            })
        if action == "step":
            self._authorize()
            if self.engine is None:
                raise RuntimeError("autonomous engine is not attached to this profile")
            res = self.engine.step()
            return {"ok": True, "command": {"kind": "engine.step"}, "events": [], "step": res}
        if action == "register_agent":
            agent_id = self._text(values, "agent_id", limit=120)
            role = str(values.get("role", "quadron")).strip() or "quadron"
            transport = str(values.get("transport", "chat")).strip() or "chat"
            if transport == "chat" and "registration" in getattr(self.engine, "ports", {}):
                raise ValueError("Quadron ajanını QUADREG akışıyla ekleyin.")
            endpoint_ref = self._text(values, "endpoint_ref", limit=500)
            challenge_id = str(values.get("challenge_id") or f"ch-{agent_id}-1").strip()
            challenge = str(values.get("challenge") or f"OK-{agent_id}").strip()
            raw_caps = values.get("capabilities", "research")
            caps = [c.strip() for c in raw_caps.split(",") if c.strip()] if isinstance(raw_caps, str) else list(raw_caps or ["research"])
            self._submit("control.grant", {"id": agent_id, "role": role, "generation": 1})
            return self._submit("sessions.register", {
                "agent_id": agent_id, "generation": 1, "transport": transport,
                "persistent": transport == "local", "endpoint_ref": endpoint_ref,
                "roles": [role], "capabilities": caps, "pool": str(values.get("pool") or "default"),
                "challenge_id": challenge_id, "challenge": challenge,
            })
        if action == "prove_agent":
            agent_id = self._text(values, "agent_id", limit=120)
            body_out: dict[str, Any] = {
                "agent_id": agent_id,
                "generation": int(values.get("generation", 1)),
                "challenge_id": self._text(values, "challenge_id", limit=120),
                "response": self._text(values, "response", limit=500),
                "identity": agent_id,
                "understood": str(values.get("understood") or "Verified ready.").strip(),
                "memory": str(values.get("memory") or "fresh").strip(),
            }
            if values.get("workspace_proof"):
                body_out["workspace_proof"] = values["workspace_proof"]
            return self._submit("sessions.prove", body_out)
        if action == "quota_record":
            pool = self._text(values, "pool", limit=80)
            window = str(values.get("window") or "weekly").strip()
            if window not in {"5h", "weekly", "credits"}:
                raise ValueError("window must be 5h, weekly, or credits")
            weekly_only = values.get("weekly_only", False)
            if not isinstance(weekly_only, bool) or (weekly_only and window != "weekly"):
                raise ValueError("Only a verified weekly reading can replace the previous quota windows")
            pct = float(values.get("remaining_pct", 0.0))
            if not (0.0 <= pct <= 100.0):
                raise ValueError("remaining_pct must be between 0 and 100")
            reset_at = str(values.get("reset_at") or "").strip() or None
            return self._submit("scheduling.sample", {"pools": {pool: {
                "remaining_units": pct,
                "window": window, "reset_at": reset_at, "source": "owner", "ttl_seconds": 7200,
                "replace_windows": weekly_only,
            }}})
        if action == "agent_reset_session":
            self._authorize()
            agent_id = self._text(values, "agent_id", limit=120)
            if self.engine is None:
                raise RuntimeError("autonomous engine is not attached")
            snap = self.runtime.snapshot(self.project)
            ag = ((snap.get("sessions") or {}).get("agents") or {}).get(agent_id)
            if not isinstance(ag, dict):
                raise KeyError(f"unknown agent: {agent_id}")
            port = self.engine._local_port_for(agent_id, ag)
            if port is None or not callable(getattr(port, "reset_session", None)):
                raise RuntimeError(f"agent {agent_id} does not support local session reset")
            existed = port.reset_session(
                self.project, agent_id, str(ag.get("endpoint_ref") or ""), int(ag.get("generation") or 1),
            )
            return {"ok": True, "command": {"kind": "agent_reset_session"}, "events": [], "reset": bool(existed)}
        if action == "drive_transfer_to_local":
            self._authorize()
            if self.engine is None:
                raise RuntimeError("Drive aktarımı için kalıcı profil gerekir.")
            from .drive_runtime import execute_owner_transfer

            transfer = execute_owner_transfer(
                self.engine, owner_principal=self.principal, source=self._text(values, "source", limit=500),
                dest_key=self._text(values, "dest_key", limit=120),
            )
            return {"ok": transfer.get("state") == "delivered", "events": [], "transfer": transfer}
        if action == "drive_probe":
            self._authorize()
            drv = self.engine.ports.get("drive") if self.engine is not None else None
            if drv is None or not callable(getattr(drv, "local_write_probe", None)):
                raise RuntimeError("Drive folder is not configured")
            probe_res = drv.local_write_probe()
            return {"ok": bool(probe_res.get("local_write_ok")), "command": {"kind": "drive_probe"}, "events": [], "probe": probe_res}
        raise ValueError(f"unsupported owner action: {action}")

    def dashboard(self) -> dict[str, Any]:
        """Return a project-scoped view with missing and unmeasured data kept visible."""
        view = self.runtime.snapshot(self.project)
        if not isinstance(view, dict):
            raise TypeError("Runtime.snapshot(project) must return a dictionary")
        data_project = view.get("project")
        if data_project is not None and data_project != self.project:
            raise PermissionError("Runtime returned a snapshot for another project")
        control = _dict(view.get("control"))
        mode = control.get("mode") if control.get("mode") in {"paused", "running", "stopped"} else "unknown"
        objective = _first_text(control, "objective", "current_objective", "objective_text")
        setup: list[dict[str, str]] = []
        explicit_setup = _dict(view.get("setup"))
        for domain, label in DOMAIN_LABELS:
            domain_view = view.get(domain)
            record = _dict(explicit_setup.get(domain))
            has_evidence = _has_evidence(record.get("evidence"), self.project)
            if record.get("state") == "done" and has_evidence and domain in self.available_domains:
                state = "done"
                detail = str(record.get("detail") or "Kurulum kaydı kanıtla doğrulandı.")
            elif domain not in self.available_domains:
                state = "missing"
                detail = "Paket çalışma anında kullanılabilir değil; bu alan tamamlanmış sayılmaz."
            elif not isinstance(domain_view, dict):
                state = "incomplete"
                detail = "Paket var, ancak projeye ait görünüm veya kurulum kanıtı yok."
            else:
                state = "incomplete"
                detail = str(record.get("detail") or "Durum ve kurulum kanıtı henüz tamamlanmadı.")
            setup.append({"id": domain, "label": label, "state": state, "detail": detail})

        events, event_error = self._events()
        deliveries = _delivery_history(events)
        agents = _dict(_dict(view.get("sessions")).get("agents"))
        research = _dict(view.get("research"))
        knowledge = _dict(view.get("knowledge"))
        scheduling = _dict(view.get("scheduling"))
        supervision = _dict(view.get("supervision"))
        readiness = _dict(view.get("readiness"))
        readiness_evidence = readiness.get("evidence")
        fully_ready = (
            readiness.get("state") == "ready"
            and isinstance(readiness_evidence, (list, tuple))
            and bool(readiness_evidence)
            and all(item["state"] == "done" for item in setup)
        )
        resources = scheduling.get("resources") or scheduling.get("pools")
        shared_pools = self.runtime.shared_pool_snapshot() if callable(getattr(self.runtime, "shared_pool_snapshot", None)) else {}
        if shared_pools and not resources:
            resources = shared_pools
        resource_state = "measured" if isinstance(resources, dict) and resources else "unmeasured"
        progress = _research.compute_progress(research)
        results_list = _collection(research, "results")
        last_result = results_list[-1] if results_list else None
        appeals = _collection(research, "appeals")
        pending_owner_decisions = [a for a in appeals if a.get("status") == "open" and a.get("requires_owner")]
        open_audits = [a for a in _collection(supervision, "audits") if a.get("status") in {"open", "intervened"}]
        blockers: list[str] = []
        if not objective:
            blockers.append("Proje amacı henüz tanımlanmadı.")
        if self.port_status.get("drive", {}).get("configured") is False:
            blockers.append(str(self.port_status["drive"].get("blocked_reason", "Drive yapılandırılmadı.")))
        if mode == "stopped":
            blockers.append("STOP etkin; yeni görev dağıtımı durduruldu.")
        manager = getattr(self.engine, "ports", {}).get("registration")
        registration_states = manager.project_states(self.project) if manager else {}
        next_step = (
            progress["next_unmet_check"]["title"]
            if progress.get("next_unmet_check")
            else ("Amaç girin ve stratejiyi onaylayın." if not objective else "Aktif dalları ve teslim durumunu izleyin.")
        )
        return {
            "project": self.project,
            "objective": {"state": "recorded" if objective else "missing", "text": objective, "revision": control.get("objective_revision", 0)},
            "control": {"mode": mode, "epoch": control.get("epoch", "unknown")},
            "launch_intent": ({
                "id": str(control.get("launch_intent", {}).get("id") or ""),
                "status": str(control.get("launch_intent", {}).get("status") or ""),
                "objective": str(control.get("launch_intent", {}).get("objective") or ""),
                "counts": dict(control.get("launch_intent", {}).get("counts") or {}),
                "auto_verify_local": control.get("launch_intent", {}).get("auto_verify_local") is True,
                "local_checks": [
                    {"agent_id": str(item.get("agent_id") or aid),
                     "status": str(item.get("status") or ""),
                     "error": str(item.get("error") or "")[:500]}
                    for aid, item in (control.get("launch_intent", {}).get("local_checks") or {}).items()
                    if isinstance(item, dict)
                ],
                "participants": [
                    {"agent_id": str(item.get("agent_id") or ""),
                     "generation": item.get("generation"), "model_key": item.get("model_key"),
                     "ready": bool(
                         _sessions.is_eligible(agents.get(str(item.get("agent_id") or "")),
                                               now=self._now(), require_endpoint=True)[0]
                         and (self.engine is None or self.engine._route_for(
                             str(item.get("agent_id") or ""), agents.get(str(item.get("agent_id") or "")) or {}
                         ) != "unavailable")
                     )}
                    for item in control.get("launch_intent", {}).get("participants", [])
                    if isinstance(item, dict)
                ],
                "cancel_reason": str(control.get("launch_intent", {}).get("cancel_reason") or ""),
            } if isinstance(control.get("launch_intent"), dict) else None),
            "progress": progress,
            "summary": {
                "blockers": blockers,
                "last_meaningful_result": last_result,
                "next_step": next_step,
                "pending_owner_decisions": pending_owner_decisions,
            },
            "readiness": {
                "state": "ready" if fully_ready else "incomplete",
                "detail": str(readiness.get("detail") or "Sistem hazır sayılmıyor; eksik alanları ve kanıtları inceleyin."),
                "evidence": list(readiness_evidence) if isinstance(readiness_evidence, (list, tuple)) else [],
            },
            "setup": setup,
            "ports": self.port_status,
            "host_probe": self.host_probe,
            "engine": self.engine.status() if self.engine is not None else None,
            "saved_org_role_preferences": _dict(view.get("org_role_policy")),
            "harmony_release": self.harmony_dashboard,
            "expertise": _dict(view.get("expertise")).get("dossiers", {}),
            "carrier_worker_command": ("Set-Location -LiteralPath " + _powershell_quote(str(Path(__file__).resolve().parents[1]))
                + "; python -B -m quad_brain --profile-db " + _powershell_quote(str(self.runtime.db_path))
                + " --project " + _powershell_quote(self.project) + " --enable-live-actions --action carrier-next --carrier-id Luna-Carrier-1 --carrier-batch-size 4"
                if getattr(self.engine, "carrier_queue", None) is not None and hasattr(self.runtime, "db_path") else None),
            "connection_options": {"live": self.engine is not None,
                "claude": "claude" in getattr(self.engine, "local_ports", {}),
                "codex": bool({"codex", "local_luna"} & getattr(self.engine, "local_ports", {}).keys()),
                "codex_profiles": {key: dict(value) for key, value in _agents.CODEX_PROFILES.items()},
                "chat": getattr(self.engine, "carrier_queue", None) is not None,
                "quadreg": "registration" in getattr(self.engine, "ports", {}),
                "neon": "neon" in getattr(self.engine, "local_ports", {}),

                "canary": getattr(self.engine, "canary_until", None) is not None,
                "source_improvement": "source_improvement" in getattr(self.engine, "ports", {}),
            },
            "agents": [
                {**row, "registration_state": registration_states.get(row["agent_id"])}
                for row in _named_rows(agents)
            ],
            "strategies": [
                {k: row.get(k) for k in ("strategy_id", "bottleneck", "proposed_by", "status")}
                for row in _collection(research, "strategies")
                if row.get("objective_revision") == control.get("objective_revision")
                and row.get("status") == "proposed"
            ],
            "tasks": _collection(research, "tasks"),
            "results": [{k: r.get(k) for k in ("id", "result_id", "task_id", "author_id", "summary", "status", "source_evaluation")} for r in results_list[-30:]],
            "source_candidates": [{"id": r.get("result_id") or r.get("id"), "task_id": r.get("task_id"),
                "author_id": r.get("author_id"), "evaluation": r.get("source_evaluation")}
                for r in results_list if r.get("source_improvement")][-30:],
            "dispatches": [{k: r.get(k) for k in ("id", "dispatch_id", "agent_id", "dispatch_kind", "outcome", "status", "sent_at", "closed_at", "note")} for r in sorted(_collection(_dict(view.get("dispatch")), "dispatches"), key=lambda r: str(r.get("sent_at") or ""))[-60:]],
            "incidents": _collection(control, "incidents"),
            "teams": _collection(research, "teams"),
            "open_work": _first_collection(research, "open_work", "assignments", "tasks", "lines"),
            "claims": _collection(knowledge, "claims"),
            "evidence": _first_collection(knowledge, "evidence", "artifacts"),
            "deliveries": deliveries,
            "audits": open_audits,
            "appeals": appeals,
            "resources": {
                "state": resource_state,
                "items": resources if isinstance(resources, dict) else {},
            },
            "signals_state": "available" if "signals" in self.available_domains and isinstance(view.get("signals"), dict) else "incomplete",
            "event_state": "available" if event_error is None else f"incomplete: {event_error}",
            "recent_events": events[-50:],
        }

    def _events(self) -> tuple[list[dict[str, Any]], str | None]:
        error: str | None = None
        with self._event_lock:
            cursor = self._event_cursor
            for page_number in range(10):
                try:
                    page = self.runtime.events(self.project, after=cursor, limit=100)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    break
                if not isinstance(page, (list, tuple)):
                    error = "Runtime.events returned a non-list page"
                    break
                if not page:
                    break
                valid: list[dict[str, Any]] = []
                previous_seq = cursor
                for event in page:
                    if not isinstance(event, dict) or event.get("project") != self.project:
                        error = "Runtime.events returned an invalid or cross-project event"
                        break
                    seq = event.get("seq")
                    if not isinstance(seq, int) or seq <= previous_seq:
                        error = "Runtime.events returned unordered or non-advancing event sequences"
                        break
                    valid.append(event)
                    previous_seq = seq
                if error:
                    break
                valid.sort(key=lambda item: item["seq"])
                if valid and valid[-1]["seq"] <= cursor:
                    error = "Runtime.events page did not advance"
                    break
                for event in valid:
                    self._event_history[event["seq"]] = event
                cursor = valid[-1]["seq"]
                self._event_cursor = cursor
                if len(self._event_history) > 10_000:
                    oldest = sorted(self._event_history)[:-10_000]
                    for seq in oldest:
                        self._event_history.pop(seq, None)
                    self._event_history_truncated = True
                if len(page) < 100:
                    break
                if page_number == 9:
                    error = "event history continues beyond the current page limit; refresh to continue"
            if self._event_history_truncated and error is None:
                error = "older event history was trimmed; current events remain visible"
            return [self._event_history[seq] for seq in sorted(self._event_history)], error

    def _remember_events(self, events: list[dict[str, Any]]) -> None:
        with self._event_lock:
            for event in events:
                if not isinstance(event, dict) or event.get("project") != self.project:
                    continue
                seq = event.get("seq")
                if isinstance(seq, int) and seq > 0:
                    self._event_history[seq] = event


def _endpoint_key(value: str) -> str:
    # ChatGPT share/query fragments are not different physical conversations.
    from urllib.parse import urlsplit
    try:
        url = urlsplit(value)
        if url.scheme == "https" and url.hostname in {"chatgpt.com", "chat.openai.com"}:
            match = re.fullmatch(r"/c/([^/]+)/?", url.path)
            if match:
                return "chatgpt:" + match[1].casefold()
    except ValueError:
        pass
    if re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value):
        return "chatgpt:" + value.casefold()
    return value


def _powershell_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _first_text(source: dict[str, Any], *names: str) -> str | None:
    for name in names:
        value = source.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _collection(source: dict[str, Any], name: str) -> list[Any]:
    value = source.get(name)
    if isinstance(value, dict):
        return [{"id": key, **(_dict(item))} for key, item in value.items()]
    return list(value) if isinstance(value, (list, tuple)) else []


def _first_collection(source: dict[str, Any], *names: str) -> list[Any]:
    for name in names:
        if name in source:
            return _collection(source, name)
    return []


def _named_rows(source: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": key, **_dict(value)} for key, value in source.items()]


def _has_evidence(value: Any, project: str) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    for item in value:
        if not isinstance(item, dict) or item.get("project") != project:
            continue
        sha256 = item.get("sha256")
        if (isinstance(item.get("id"), str) and bool(item["id"]) and isinstance(sha256, str) and len(sha256) == 64
                and all(char in "0123456789abcdefABCDEF" for char in sha256)
                and isinstance(item.get("size"), int) and not isinstance(item["size"], bool) and item["size"] >= 0):
            return True
    return False


def _delivery_history(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive per-recipient delivery status keyed by delivery_id (E1).

    Receipt is shown only from saved ``signals.received`` facts, never from send success.
    """
    messages: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    by_message: dict[str, list[str]] = {}
    tracked = {
        "signals.published", "signals.delivery_queued", "signals.received",
        "signals.processing", "signals.completed", "signals.failed", "signals.retry_scheduled",
        "signals.outbound_recorded",
    }
    for event in events:
        kind = event.get("kind")
        if kind not in tracked:
            continue
        body = _dict(event.get("body"))
        ev_ref = {"kind": kind, "seq": event.get("seq"), "at": event.get("at")}
        if kind == "signals.published":
            msg_id = str(body.get("message_id") or body.get("signal_id") or body.get("id") or event.get("command_id") or event.get("seq"))
            content = body.get("content")
            text = content.get("text", "") if isinstance(content, dict) else str(body.get("text", ""))
            messages[msg_id] = {
                "message_id": msg_id,
                "subject": body.get("subject"),
                "sender": body.get("sender", event.get("actor")),
                "text": text,
                "to": body.get("to"),
                "published_event": ev_ref,
            }
            # Create per-recipient delivery rows if DemoRuntime emits only signals.published without delivery_queued.
            raw_recipients = body.get("recipients")
            if isinstance(raw_recipients, list) and raw_recipients:
                for recipient in raw_recipients:
                    did = f"{msg_id}:{recipient}" if len(raw_recipients) > 1 else msg_id
                    row = records.setdefault(did, {
                        "id": did, "delivery_id": did, "message_id": msg_id,
                        "state": "published", "subject": body.get("subject"), "to": recipient,
                        "text": text, "reply": None, "evidence": [],
                    })
                    row["evidence"].append(ev_ref)
                    by_message.setdefault(msg_id, []).append(did)
            elif body.get("to"):
                row = records.setdefault(msg_id, {
                    "id": msg_id, "delivery_id": msg_id, "message_id": msg_id,
                    "state": "published", "subject": body.get("subject"), "to": body.get("to"),
                    "text": text, "reply": None, "evidence": [],
                })
                row["evidence"].append(ev_ref)
                by_message.setdefault(msg_id, []).append(msg_id)
        elif kind == "signals.delivery_queued":
            msg_id = str(body.get("message_id") or event.get("command_id") or event.get("seq"))
            delivery_id = str(body.get("delivery_id") or f"{msg_id}:{body.get('recipient', 'unknown')}")
            msg = messages.get(msg_id, {})
            # Remove any message-level placeholder once per-recipient delivery rows exist.
            records.pop(msg_id, None)
            row = records.setdefault(delivery_id, {
                "id": delivery_id,
                "delivery_id": delivery_id,
                "message_id": msg_id,
                "state": "published",
                "subject": msg.get("subject"),
                "sender": msg.get("sender"),
                "to": body.get("recipient"),
                "text": msg.get("text", ""),
                "reply": None,
                "attempt": int(body.get("attempt", 0)),
                "evidence": [msg["published_event"]] if msg.get("published_event") else [],
            })
            row["state"] = "queued"
            row["evidence"].append(ev_ref)
            by_message.setdefault(msg_id, []).append(delivery_id)
        elif kind == "signals.outbound_recorded":
            source_id = str(body.get("source_delivery_id") or "")
            row = records.get(source_id)
            if row is not None:
                row["outbound_status"] = body.get("status")
                if row.get("state") in {"published", "pending", "queued", "waiting", "dispatching", "handoff", "uncertain", "route_missing", "invalid_recipient"}:
                    row["state"] = body.get("status")
                row["dispatch_id"] = body.get("dispatch_id")
                row["outbound_detail"] = body.get("detail", "")
                row["evidence"].append(ev_ref)
        else:
            delivery_id = body.get("delivery_id")
            if delivery_id and str(delivery_id) in records:
                targets = [str(delivery_id)]
            elif delivery_id:
                msg_id = str(body.get("message_id") or "")
                msg = messages.get(msg_id, {})
                records[str(delivery_id)] = {
                    "id": str(delivery_id), "delivery_id": str(delivery_id), "message_id": msg_id,
                    "state": "published", "subject": msg.get("subject"), "to": body.get("recipient"),
                    "text": msg.get("text", ""), "reply": None, "evidence": [],
                }
                targets = [str(delivery_id)]
            else:
                msg_id = str(body.get("signal_id") or body.get("message_id") or body.get("id") or event.get("command_id") or event.get("seq"))
                targets = by_message.get(msg_id) or ([msg_id] if msg_id in records else [])
                if not targets:
                    records[msg_id] = {
                        "id": msg_id, "delivery_id": msg_id, "message_id": msg_id,
                        "state": "published", "subject": None, "to": None, "text": "", "reply": None, "evidence": [],
                    }
                    targets = [msg_id]
            state_map = {
                "signals.received": "received",
                "signals.processing": "processing",
                "signals.completed": "completed",
                "signals.failed": "failed",
                "signals.retry_scheduled": "pending",
            }
            for key in targets:
                row = records[key]
                # ACK is recipient evidence and always supersedes the transport report.
                if not row.get("outbound_status") or kind in {"signals.received", "signals.processing", "signals.completed", "signals.failed"}:
                    row["state"] = state_map[kind]
                if kind == "signals.completed" and body.get("summary"):
                    row["reply"] = body.get("summary")
                if kind == "signals.failed" and body.get("reason"):
                    row["failure"] = body.get("reason")
                row["evidence"].append(ev_ref)
    return list(records.values())[-50:]
