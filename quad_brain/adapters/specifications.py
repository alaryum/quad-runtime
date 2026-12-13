"""Prepared real-integration mapping, grounded in the inspected QUAD baseline.

These are implementation specifications, not live adapters. They intentionally
make no provider calls and create no local process.
"""
from __future__ import annotations

REAL_INTEGRATION_SPECS = (
    {
        "id": "chat-onboarding-proof",
        "baseline": "quad_v2/onboarding.py:quadron_onboarding",
        "contract": "Keep project and permanent agent identity in the onboarding text; send a one-time code and accept readiness only after the reply returns the exact identity/code plus non-empty understood and memory fields.",
        "mapping": "ChatPort.send addresses the stored thread_ref and generation; latest_reply is parsed into sessions.prove. The baseline's durable memory_block remains the source for resumed work.",
        "safety": "Challenge replies are observations, not signed provider identity. The caller must bind the thread to the registered endpoint before proving readiness.",
    },
    {
        "id": "carrier-thread-outcomes",
        "baseline": "quad_v2/carrier_loop.py:SEND_OUTCOMES, INTAKE_OUTCOMES, POLL_OUTCOMES",
        "contract": "Map THREAD_BUSY to reachable/busy and NO_ROLLOUT_FOUND to disconnected or unresolved according to a thread check. SEND_UNCERTAIN stays unresolved and must not be retried as a fresh send.",
        "mapping": "Only a verified challenge transitions a generation to ready; a busy thread stays registered and is excluded from new work without being treated as dead.",
        "safety": "Preserve the carrier's intake check after SENT; an attempted send alone is not delivery proof.",
    },
    {
        "id": "persistent-claude-neon-callback",
        "baseline": "quad_v2/session_launcher.py:find_session_status, SessionApexLauncher",
        "contract": "Prefer the existing persistent listener; distinguish listening, working, and none. A recently working persistent session must not be duplicated by a headless launch.",
        "mapping": "LocalSessionPort observes and sends to endpoint_ref for the current generation. Busy/working means reachable and occupied; disconnection schedules bounded recovery, never implicit process creation.",
        "safety": "Only an explicit owner-operated launch/setup flow may create the persistent Claude/Neon process.",
    },
    {
        "id": "provider-session-persistence",
        "baseline": "quad_v2/launchers.py:ClaudeLauncher, Neon launcher, SessionApexLauncher",
        "contract": "Preserve Claude session identity with --resume and the persistent Neon conversation endpoint. Do not route a session replacement through one-shot/headless launcher modes.",
        "mapping": "Register local endpoints with transport='local' and persistent=true. Replacement carries those values forward and remains unready until its challenge is verified.",
        "safety": "The fake local port exposes no launch method; replacement never silently starts a second process.",
    },
)
