"""Format the selected team's prompts for display."""

from collections.abc import Iterable, Mapping


def format_prompt_sheet(project: str, chats: Iterable[Mapping[str, str]]) -> str:
    blocks = [
        f"QUADRON BAŞLAT · {project}",
        "Her ajan için ayrı bir normal ChatGPT sohbeti aç. O ajanın promptunu ilk mesaj olarak gönder.\n"
        "QUAD’ın bağlı olduğu ChatGPT hesabını kullan. Panelde doğrulama durumunu takip et.",
    ]
    for chat in sorted(chats, key=lambda item: item["agent_id"]):
        blocks.append(f"=== {chat['agent_id']} ===\nPROMPT BAŞLANGICI\n{chat['prompt'].rstrip()}\nPROMPT SONU")
    return "\n\n".join(blocks) + "\n"
