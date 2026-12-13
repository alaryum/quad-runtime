"""Recover an abandoned assignment using the real engine and a scripted worker."""

from __future__ import annotations

import json
from math import ceil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .engine import QuadOrganizationEngine
from .ui.composition import compose_profile

PROJECT = "recovery-demo"
OWNER = {"id": "operator", "role": "owner", "generation": 1, "project": PROJECT}


class Clock:
    def __init__(self) -> None:
        self.value = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.value


def run() -> dict[str, Any]:
    """Use a disposable database. No existing profiles or external services are opened."""
    clock = Clock()
    with TemporaryDirectory(prefix="quad-demo-") as root:
        path = Path(root) / "runtime.sqlite3"

        def open_profile():
            # Explicit opt-in to persistent writes, scoped to this temporary directory.
            return compose_profile(path, enable_live_actions=True, clock=clock)

        profile = open_profile()
        runtime = profile.runtime

        def submit(key: str, kind: str, **body: Any) -> None:
            runtime.submit(
                {
                    "v": 1,
                    "project": PROJECT,
                    "id": key,
                    "actor": OWNER["id"],
                    "generation": 1,
                    "at": clock().isoformat(timespec="microseconds"),
                    "kind": kind,
                    "body": body,
                },
                principal=OWNER,
            )

        for name in ("worker-a", "worker-b"):
            submit(
                f"grant-{name}", "control.grant", id=name, role="quadron", generation=1
            )
            submit(
                f"register-{name}",
                "sessions.register",
                agent_id=name,
                generation=1,
                transport="chat",
                persistent=False,
                endpoint_ref=f"fixture:{name}",
                roles=["quadron"],
                capabilities=["research"],
                pool="demo",
                challenge_id=f"verify-{name}",
                challenge=f"ready-{name}",
            )
            submit(
                f"prove-{name}",
                "sessions.prove",
                agent_id=name,
                generation=1,
                challenge_id=f"verify-{name}",
                response=f"ready-{name}",
                identity=name,
                understood="ready",
                memory="clean",
            )

        submit("start", "control.resume")
        submit(
            "open",
            "research.open",
            task_id="sample",
            title="Check tail latency",
            objective="Calculate the nearest-rank p95 latency of the sample batch",
        )
        submit(
            "assign",
            "research.assign",
            task_id="sample",
            assignment_id="original",
            agent_id="worker-a",
            lease_until=(clock() + timedelta(seconds=60)).isoformat(
                timespec="microseconds"
            ),
        )

        # Reopen the SQLite profile after the original worker's lease has expired.
        clock.value += timedelta(seconds=90)
        profile = open_profile()
        runtime = profile.runtime
        submit(
            "disconnected",
            "sessions.observe",
            agent_id="worker-a",
            observation="disconnected",
        )

        results = []

        def calculate(request: dict[str, Any]) -> str:
            if request["dispatch_kind"] != "task":
                raise RuntimeError("The example only expects a task")
            values = [
                17,
                11,
                15,
                12,
                11,
                51,
                12,
                13,
                15,
                21,
                18,
                13,
                34,
                12,
                10,
                17,
                17,
                16,
                18,
                12,
            ]
            answer = sorted(values)[ceil(len(values) * 0.95) - 1]
            evidence = json.dumps({"latency_ms": values, "p95_ms": answer}).encode()
            ref = profile.ports["artifact_store"].put(PROJECT, evidence)
            submit("batch-result", "artifacts.record", ref=ref)
            results.append(answer)
            return json.dumps(
                {
                    "status": "complete",
                    "summary": f"p95 latency = {answer} ms",
                    "evidence": ["artifact:" + ref["sha256"]],
                }
            )

        engine = QuadOrganizationEngine(
            runtime,
            PROJECT,
            owner_principal=OWNER,
            clock=clock,
            ports=profile.ports,
            agent_responders={"worker-b": calculate},
        )
        step = engine.step()
        state = runtime.snapshot(PROJECT)
        expired = state["research"]["assignments"]["original"]["status"]
        rerouted = any(
            action.startswith("task_dispatched:sample->worker-b")
            for action in step["actions"]
        )
        if (
            expired != "expired"
            or not rerouted
            or results != [34]
            or step.get("errors")
        ):
            raise RuntimeError(
                f"Recovery failed: {step['actions']} {step.get('errors')}"
            )
        if runtime.rebuild(PROJECT) != state:
            raise RuntimeError("Replaying the event log changed the final state")
        return {
            "domains": len(profile.available_domains),
            "original": expired,
            "replacement": "worker-b",
            "result": results[0],
            "executions": len(results),
            "replay": "identical",
            "events": [event["kind"] for event in runtime.events(PROJECT, limit=1000)],
        }
