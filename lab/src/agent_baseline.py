from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _answer_from_facts(message: str, facts: dict[str, str], empty_reply: str) -> str:
    """Build a deterministic answer from a fact dictionary for recall questions."""

    lower = normalize_text(message).casefold()
    requested: list[str] = []

    if any(k in lower for k in ("tên", "là ai", "tóm tắt")):
        if facts.get("name"):
            requested.append(f"Tên: {facts['name']}")
    if any(k in lower for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình")):
        if facts.get("location"):
            requested.append(f"Nơi ở hiện tại: {facts['location']}")
    if any(k in lower for k in ("nghề", "làm gì", "công việc", "tóm tắt")):
        if facts.get("profession"):
            requested.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
    if any(k in lower for k in ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào")):
        if facts.get("response_style"):
            requested.append(f"Style trả lời: {facts['response_style']}")
    if any(k in lower for k in ("quan tâm", "kỹ thuật", "tóm tắt", "là ai")):
        if facts.get("interests"):
            requested.append(f"Mối quan tâm: {facts['interests']}")
    if any(k in lower for k in ("đồ uống", "uống")):
        if facts.get("favorite_drink"):
            requested.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
    if any(k in lower for k in ("món ăn", "món ruột")):
        if facts.get("favorite_food"):
            requested.append(f"Món ăn yêu thích: {facts['favorite_food']}")
    if any(k in lower for k in ("nuôi con gì", "thú cưng", "corgi")):
        if facts.get("pet"):
            requested.append(f"Thú cưng: {facts['pet']}")

    if requested:
        return " | ".join(requested)

    is_question = "?" in lower or any(
        k in lower for k in ("nhắc lại", "là gì", "ở đâu", "tên gì", "làm nghề gì", "nuôi con gì", "tóm tắt")
    )
    if is_question:
        return empty_reply
    return "Mình đã ghi nhận trong phiên hiện tại."


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return deterministic offline response and update per-thread token counters."""

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Full uncompacted thread history + current user message (once).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # Gather facts strictly from this thread's messages.
        thread_facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] == "user":
                thread_facts.update(extract_profile_updates(msg["content"]))

        response_text = _answer_from_facts(
            message,
            thread_facts,
            empty_reply="Mình không có thông tin đó trong phiên hội thoại hiện tại.",
        )

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
