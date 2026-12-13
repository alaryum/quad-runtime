"""Drive reply contract for a task sent by the project-scoped Luna Carrier."""
from __future__ import annotations

import hmac
import secrets
from typing import Any, Mapping

from . import protocol
from .drive import _relative_parts

MAX_RESULT_BYTES = 256 * 1024


def make_contract(project: str, agent_id: str, generation: int, assignment_id: str | None,
                  *, plain_text: bool = False) -> dict[str, Any]:
    nonce = secrets.token_hex(16)
    path = f"agents/{agent_id}/RESULT-{nonce[:16]}.txt"
    if len(_relative_parts(path)) != 3:
        raise ValueError("invalid Quadron result path")
    return {"path": path, "challenge": nonce, "project": project, "agent_id": agent_id,
            "generation": generation, "assignment_id": assignment_id, **({"plain_text": True} if plain_text else {})}


def _header(contract: Mapping[str, Any]) -> str:
    return (f"QUAD-DRIVE-RESULT v1 {contract['challenge']}\n"
            f"PROJECT {contract['project']}\nAGENT {contract['agent_id']}\n"
            f"GENERATION {contract['generation']}\nASSIGNMENT {contract['assignment_id'] or '-'}")


def instruction(contract: Mapping[str, Any]) -> str:
    if contract.get("plain_text"):
        return (f"\n\nSonucunu bu projenin Drive klasöründeki `{contract['path']}` dosyasına UTF-8 düz metin olarak yaz. "
                "Metni hazırla, tamamlanınca dosyayı bir kez kaydet. Dosyaya yalnızca bitmiş çıktıyı koy.")
    return (f"\n\nSave your result as UTF-8 text at `{contract['path']}` relative to this project's Drive folder. "
            "Start with the five lines below. Then leave a blank line and put your complete reply, "
            "including the final QUAD-END line, in the same file. QUAD verifies the file and adds your reply to Luna's collected results.\n"
            + _header(contract))


def parse(raw: bytes, project: str, record: Mapping[str, Any]) -> str:
    contract = (record.get("parameters") or {}).get("quadron_drive_result") or {}
    context = record.get("context") or {}
    expected = (project, record.get("agent_id"), record.get("generation"), context.get("assignment_id"))
    if (contract.get("project"), contract.get("agent_id"), contract.get("generation"), contract.get("assignment_id")) != expected:
        raise ValueError("Drive result contract no longer matches this project assignment")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    if contract.get("plain_text"):
        if not text.strip():
            raise ValueError("Drive result is empty")
        return text
    header, separator, body = text.partition("\n\n")
    if not separator or not hmac.compare_digest(header.encode("utf-8"), _header(contract).encode("utf-8")):
        raise ValueError("Drive result did not match the dispatch challenge")
    parsed = protocol.parse_reply(body, expected_project=project, expected_generation=record["generation"],
                                  expected_delivery_id=record["dispatch_id"], expected_marker=record["marker"])
    if not parsed["valid"]:
        raise ValueError("Drive result does not use this dispatch's complete reply envelope")
    return body
