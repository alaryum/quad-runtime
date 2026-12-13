from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from quad_brain.roles import PROTOCOL_VERSION, ROLE_REGISTRY_PATH, load_registry, render_role_prompt


EXPECTED_ROLES = {
    "quadron",
    "local_luna",
    "carrier",
    "claude",
    "neon",
    "independent_critic",
    "supervisor",
    "owner",
}


class RoleRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = load_registry()
        cls.examples = json.loads(ROLE_REGISTRY_PATH.with_name("examples.json").read_text(encoding="utf-8"))

    def render(self, role_id: str, tools: list[str] | None = None, **kwargs: object) -> str:
        identity = {"id": "agent-1", "generation": 1, "role": role_id}
        return render_role_prompt(
            role_id,
            identity=identity,
            project_id="demo-project",
            objective="Check the stated boundary case.",
            supported_tools=tools if tools is not None else self.registry["roles"][role_id]["allowed_tools"],
            **kwargs,
        )

    def test_role_registry_covers_required_roles_and_claude_neon_variants(self) -> None:
        self.assertEqual(set(self.registry["roles"]), EXPECTED_ROLES)
        self.assertEqual(self.registry["version"], PROTOCOL_VERSION)
        self.assertIn("Claude", self.render("claude"))
        self.assertIn("Neon", self.render("neon"))

    def test_prompt_preserves_protocol_identity_project_and_tool_limits(self) -> None:
        prompt = self.render("quadron", ["signals.publish", "research.request_help"])
        self.assertIn("Protocol version: `1`", prompt)
        self.assertIn("Identity: `agent-1` (generation `1`, role `quadron`)", prompt)
        self.assertIn("Project: `demo-project`", prompt)
        self.assertIn("`v`, `id`, `project`, `actor`, `generation`, `kind`, `at`, and `body`", prompt)
        self.assertIn("`signals.publish`", prompt)
        self.assertIn("`research.request_help`", prompt)
        self.assertNotIn("`knowledge.evidence`", prompt)

    def test_payload_text_is_appended_unchanged(self) -> None:
        payload = "Line one.\n  Exact spacing and units: 3 ms.\n"
        prompt = self.render("carrier", ["signals.receipt"], payload_text=payload)
        self.assertTrue(prompt.endswith(payload))
        self.assertIn("Preserve it verbatim", prompt)

    def test_all_role_tool_lists_match_registry_allowlists(self) -> None:
        for role_id, role in self.registry["roles"].items():
            with self.subTest(role=role_id):
                prompt = self.render(role_id, role["allowed_tools"])
                for tool in role["allowed_tools"]:
                    self.assertIn(f"- `{tool}`", prompt)
                self.assertIn("Use only the tools listed above", prompt)

    def test_roles_enforce_distinct_boundaries(self) -> None:
        carrier = self.render("carrier")
        critic = self.render("independent_critic")
        supervisor = self.render("supervisor")
        owner = self.render("owner")
        self.assertIn("mechanical transport only", carrier)
        self.assertIn("Do not review a claim you originated", critic)
        self.assertIn("Do not issue scientific conclusions", supervisor)
        self.assertIn("`control.stop`", owner)
        self.assertIn("`sessions.replace`", owner)

    def test_unsupported_tools_and_incomplete_identity_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "not allowed"):
            self.render("carrier", ["control.stop"])
        with self.assertRaisesRegex(ValueError, "identity.id"):
            render_role_prompt(
                "quadron",
                identity={"generation": 1, "role": "quadron"},
                project_id="demo-project",
                objective="Check the case.",
                supported_tools=[],
            )
        with self.assertRaisesRegex(ValueError, "identity.role"):
            render_role_prompt(
                "quadron",
                identity={"id": "Q01", "generation": 1, "role": "local_luna"},
                project_id="demo-project",
                objective="Check the case.",
                supported_tools=[],
            )
        with self.assertRaisesRegex(ValueError, "unsupported protocol version"):
            self.render("quadron", version=2)

    def test_example_commands_use_versioned_project_scoped_envelopes(self) -> None:
        examples = self.examples
        self.assertEqual(examples["version"], 1)
        self.assertEqual(examples["project"], "demo-project")
        required = {"v", "id", "project", "actor", "generation", "kind", "at", "body"}
        for name, command in examples["commands"].items():
            with self.subTest(command=name):
                self.assertEqual(set(command), required)
                self.assertEqual(command["v"], PROTOCOL_VERSION)
                self.assertEqual(command["project"], examples["project"])
                self.assertIsInstance(command["actor"], str)
                self.assertGreaterEqual(command["generation"], 1)
                self.assertTrue(command["kind"])
                self.assertTrue(command["at"].endswith("+00:00"))
                self.assertIsInstance(command["body"], dict)

    def test_example_events_use_versioned_project_scoped_envelopes(self) -> None:
        required = {"v", "seq", "project", "command_id", "actor", "generation", "at", "kind", "body"}
        commands = {command["id"]: command for command in self.examples["commands"].values()}
        seen_sequences: set[int] = set()
        for name, event in self.examples["events"].items():
            with self.subTest(event=name):
                self.assertEqual(set(event), required)
                self.assertEqual(event["v"], PROTOCOL_VERSION)
                self.assertEqual(event["project"], self.examples["project"])
                self.assertIn(event["command_id"], commands)
                source = commands[event["command_id"]]
                self.assertEqual(event["actor"], source["actor"])
                self.assertEqual(event["generation"], source["generation"])
                self.assertIsInstance(event["actor"], str)
                self.assertGreaterEqual(event["generation"], 1)
                self.assertGreater(event["seq"], 0)
                self.assertNotIn(event["seq"], seen_sequences)
                seen_sequences.add(event["seq"])
                self.assertTrue(event["at"].endswith("+00:00"))
                self.assertIsInstance(event["body"], dict)

    def test_request_ack_result_checkpoint_and_replacement_facts_are_distinct(self) -> None:
        events = self.examples["events"]
        self.assertEqual(events["request"]["kind"], "signals.published")
        self.assertEqual(events["ack"]["kind"], "signals.received")
        self.assertEqual(events["result"]["kind"], "research.result_recorded")
        self.assertEqual(events["checkpoint"]["kind"], "knowledge.checkpoint_saved")
        self.assertEqual(events["replacement"]["kind"], "sessions.replaced")
        self.assertEqual(
            self.examples["lifecycle"],
            {"request_state": "requested", "ack_state": "received", "result_state": "recorded", "checkpoint_state": "saved"},
        )
        self.assertEqual(self.examples["commands"]["request"]["body"]["payload_text"], self.examples["payload_text"])

    def test_custom_registry_fixture_is_read_without_mutating_repository_data(self) -> None:
        custom = {"version": 1, "roles": {"owner": {"id": "owner", "title": "Test Owner", "allowed_tools": [], "instructions": ["Fixture only."]}}}
        fixture = Path("temporary-test-fixture.json")
        with patch.object(Path, "read_text", return_value=json.dumps(custom)):
            loaded = load_registry(fixture)
        self.assertEqual(loaded, custom)
        prompt = render_role_prompt(
            "owner",
            identity={"id": "Owner-1", "generation": 1, "role": "owner"},
            project_id="demo-project",
            objective="Check the fixture.",
            supported_tools=[],
            registry=loaded,
        )
        self.assertIn("Test Owner", prompt)
        self.assertIn("Fixture only", prompt)


if __name__ == "__main__":
    unittest.main()
