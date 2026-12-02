from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_baseline import _answer_from_facts
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with 3 memory layers:
    1. within-session recent messages
    2. persistent per-user `User.md` profile on disk
    3. compact memory summary for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}
        self.langchain_agent = None

    def _scoped_thread(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path (live mode is optional bonus)."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(s) for s in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Extract stable profile facts respecting confidence_threshold.
        updates = extract_profile_updates(message, min_confidence=self.config.confidence_threshold)

        # 2. Persist extracted facts to disk (`User.md`).
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append incoming user message to scoped compact memory.
        scoped = self._scoped_thread(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        # 4. Measure prompt context tokens: User.md + compact summary + recent messages.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        # 5. Generate deterministic response using persisted profile + compact context.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update cumulative turn token counter.
        self.compact_memory.append(scoped, "assistant", response_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        scoped = self._scoped_thread(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)
        summary_text = str(ctx["summary"])
        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]

        recent_tokens = sum(estimate_tokens(m["content"]) for m in recent_messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        # Read persisted facts from User.md on disk (survives instance restarts).
        persisted_facts = self.profile_store.facts(user_id)
        return _answer_from_facts(
            message,
            persisted_facts,
            empty_reply="Mình chưa có thông tin đó trong hồ sơ lưu trữ.",
        )

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
