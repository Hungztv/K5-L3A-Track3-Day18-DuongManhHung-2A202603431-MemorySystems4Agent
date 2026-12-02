from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_UNSAFE_USER_RE = re.compile(r"(?:\.\.|[/\\:]|\x00)")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_QUESTION_CUES = (
    "phải không",
    "có biết",
    "tên gì",
    "là gì",
    "ở đâu",
    "làm nghề gì",
    "nuôi con gì",
    "như thế nào",
    "được không",
    "không nhỉ",
    "thử nhớ lại",
    "nhắc lại giúp mình",
    "nhắc lại style",
    "nhắc lại tên",
    "có sống ở",
    "còn ở huế không",
)

_HEDGE_CUES = (
    "có lẽ",
    "chắc là",
    "có thể mình sẽ",
    "đang cân nhắc",
    "hay là",
    "biết đâu",
    "không chắc",
    "tính chuyện",
)

_LOCATION_NEG_BEFORE = (
    "không còn ở",
    "không sống ở",
    "không ở",
    "trước đó có nhắc",
    "lúc đầu mình nói",
    "nhắc lại",
    "như ví dụ",
    "đừng lấy",
)

_LOCATION_NEG_AFTER = (
    "chỉ là nơi",
    "chỉ là chỗ",
    "như ví dụ",
)

_LOCATION_POS_BEFORE = (
    "chuyển sang sống ở",
    "chuyển về sống ở",
    "chuyển sang ở",
    "chuyển về",
    "đang sống ở",
    "đang làm việc ở",
    "nơi ở hiện tại là",
    "nơi ở mới là",
    "đang ở",
    "hiện ở",
    "sống ở",
    "vẫn ở",
    "mình ở",
    "tôi ở",
    "sang ",
)

_PROFESSION_NOISE = (
    "chỉ là câu đùa",
    "câu đùa",
    "đùa với",
    "không còn làm",
    "không còn là",
    "đừng nói",
    "thông tin cũ",
)

_NON_PROFESSION_STARTS = (
    "việc",
    "sạch",
    "gì",
    "bài",
    "thêm",
    "được",
    "cho",
    "nơi ở",
    "người",
    "thế nào",
    "lại",
    "đúng",
    "sai",
    "nó",
    "benchmark",
    "test",
    "lab",
)

_TECH_INTEREST_KEYWORDS = (
    ("Python", ("python", "async python")),
    ("AI ứng dụng", ("ai ứng dụng",)),
    ("AI agent", ("ai agent", "agent nhớ", "memory architecture")),
    ("AI", ("ai",)),
    ("MLOps", ("mlops",)),
    ("RAG", ("rag",)),
    ("benchmark memory", ("benchmark memory", "memory compaction")),
    ("evaluation", ("evaluation",)),
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character count."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent markdown storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw or raw in {".", ".."} or _UNSAFE_USER_RE.search(raw):
            raise ValueError(f"Unsafe or empty user_id: {user_id!r}")
        if _SAFE_SEGMENT_RE.match(raw):
            safe_dir = raw
        else:
            # Encode non-ASCII / special characters deterministically without collisions.
            safe_dir = re.sub(r"[^A-Za-z0-9._-]", "_", raw) + "_" + raw.encode("utf-8").hex()[:12]
        root = self.root_dir.resolve()
        target = (root / safe_dir / "User.md").resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Resolved path escapes root_dir for user_id: {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key-value facts from `User.md`."""

        text = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                parsed[match.group(1).strip()] = normalize_text(match.group(2))
        return parsed

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge updated facts into `User.md`, replacing stale values on correction."""

        existing = self.facts(user_id)
        merged = dict(existing)
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if key == "interests" and existing.get("interests"):
                merged[key] = _merge_csv_items(existing["interests"], clean_val)
            elif key == "response_style" and existing.get("response_style"):
                merged[key] = _merge_csv_items(existing["response_style"], clean_val)
            else:
                merged[key] = clean_val

        lines = [f"# User Profile: {user_id}", ""]
        ordered_keys = list(PROFILE_FIELDS.keys()) + [k for k in merged if k not in PROFILE_FIELDS]
        for key in ordered_keys:
            if key in merged:
                lines.append(f"- **{key}**: {merged[key]}")
        content = "\n".join(lines) + "\n"
        return self.write_text(user_id, content)


def _merge_csv_items(existing: str, incoming: str) -> str:
    seen: dict[str, str] = {}
    for chunk in [existing, incoming]:
        for part in re.split(r"[,;]+", chunk):
            item = normalize_text(part)
            if not item:
                continue
            key = item.casefold()
            if key not in seen:
                seen[key] = item
    return ", ".join(seen.values())


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    lower = s.casefold()
    if any(cue in lower for cue in _QUESTION_CUES):
        return True
    return False


def _confidence_for_sentence(sentence: str) -> float:
    lower = sentence.casefold()
    if any(cue in lower for cue in _HEDGE_CUES):
        return 0.45
    return 0.9


def _clean_entity(value: str) -> str:
    val = normalize_text(value)
    val = re.sub(r"[\.\!\?;:,]+$", "", val).strip()
    return val


def _extract_name(sentence: str) -> str | None:
    patterns = [
        r"(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?([A-ZÀ-Ỹa-zà-ỹ0-9][^\.,;!?\n]{0,40})",
        r"tên\s+(?:mình|tôi)\s+là\s+([A-ZÀ-Ỹa-zà-ỹ0-9][^\.,;!?\n]{0,40})",
        r"(?:nhắc lại[^:]*:\s*)tên\s+([A-ZÀ-Ỹ][^\.,;!?\n]{0,40})",
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1)
        # Cut off trailing clauses
        candidate = re.split(
            r"(?:,|;|\bvà\b|\bhiện\b|\bđang\b|\bở\b|\bnghề\b|\blàm\b|\bnhé\b|\bạ\b)",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_entity(candidate)
        if candidate and candidate.casefold() not in {"gì", "ai", "là gì", "nào"}:
            return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    lower = sentence.casefold()
    if "ví dụ cũ" in lower or "đừng lấy nó làm nơi ở" in lower:
        return None
    if ("chỉ là nơi" in lower or "bay ra họp" in lower) and not any(
        k in lower for k in ("chuyển sang", "đang ở", "sống ở", "hiện ở", "vẫn ở")
    ):
        return None

    # Explicit "từ X sang Y" location update
    locs = find_known_locations(sentence)
    if locs:
        update_match = re.search(r"(?:cập nhật|chuyển)\s+từ\s+([^\.,;]+?)\s+sang\s+([^\.,;]+)", sentence, re.IGNORECASE)
        if update_match:
            after_locs = find_known_locations(update_match.group(2))
            if after_locs:
                return after_locs[0][0]

        positive_locs: list[str] = []
        for loc, pos in locs:
            before = sentence[max(0, pos - 48) : pos].casefold()
            # Restrict `before` to the current clause if a comma/semicolon separates clauses
            last_sep = max(before.rfind(","), before.rfind(";"), before.rfind(":"))
            clause_before = before[last_sep + 1 :] if last_sep != -1 else before
            after = sentence[pos + len(loc) : pos + len(loc) + 40].casefold()

            if any(neg in clause_before for neg in _LOCATION_NEG_BEFORE):
                continue
            if any(neg in after for neg in _LOCATION_NEG_AFTER):
                continue
            if "chỉ là nơi" in after or "không sống ở" in after:
                continue
            if any(pos_cue in clause_before for pos_cue in _LOCATION_POS_BEFORE):
                positive_locs.append(loc)

        if positive_locs:
            return positive_locs[-1]

    # Fallback for unseen locations not in KNOWN_LOCATIONS
    fallback = re.search(
        r"(?:đang\s+sống\s+ở|chuyển\s+sang\s+sống\s+ở|sống\s+ở|nơi\s+ở\s+hiện\s+tại\s+là)\s+([A-ZÀ-Ỹ][^\.,;!?\n]{1,30})",
        sentence,
    )
    if fallback:
        candidate = _clean_entity(
            re.split(r"(?:\bvà\b|\bchứ\b|\bnhưng\b|\bđể\b|\btrong\b)", fallback.group(1), maxsplit=1)[0]
        )
        if candidate and candidate.casefold() not in {"đó", "đây", "đâu", "nhà"}:
            return candidate
    return None


def _extract_profession(sentence: str) -> str | None:
    # Split into clauses so a joke/negation in one clause doesn't block a real fact in the next clause.
    clauses = re.split(r"[,;]+|\b(?:nhưng|chứ)\b", sentence, flags=re.IGNORECASE)
    found: str | None = None
    for raw_clause in clauses:
        clause = normalize_text(raw_clause)
        lower = clause.casefold()
        if not clause:
            continue
        if any(noise in lower for noise in _PROFESSION_NOISE):
            continue

        # Handle "từ X sang Y" profession transitions (e.g. "case nghề nghiệp ... từ backend sang MLOps")
        patterns = [
            r"(?:nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+thì)?\s+(?:vẫn\s+)?là)\s+([A-Za-zÀ-ỹ0-9][^\.,;!?\n]{1,45})",
            r"(?:chuyển\s+sang(?:\s+làm)?)\s+([A-Za-zÀ-ỹ0-9][^\.,;!?\n]{1,45})",
            r"(?:đang\s+làm|mình\s+làm|tôi\s+làm|và\s+làm|nghề(?!\s+nghiệp\b))\s+([A-Za-zÀ-ỹ0-9][^\.,;!?\n]{1,45})",
        ]
        for pattern in patterns:
            match = re.search(pattern, clause, re.IGNORECASE)
            if not match:
                continue
            cand = match.group(1)
            cand = re.split(
                r"(?:\bcho\b|\btại\b|\bở\b|\bnữa\b|\bnhé\b|\bkhông\s+đổi\b|\bvì\b|\bnên\b|\bvới\b|\bđể\b)",
                cand,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            cand = _clean_entity(cand)
            cand_lower = cand.casefold()
            if not cand or any(cand_lower.startswith(bad) for bad in _NON_PROFESSION_STARTS):
                continue
            if cand_lower in {"sống", "ở", "người", "nơi ở"}:
                continue
            found = cand
            break
    return found


def _extract_response_style(sentence: str) -> str | None:
    lower = sentence.casefold()
    if not any(k in lower for k in ("trả lời", "style", "giải thích", "bullet", "lan man", "trình bày")):
        return None
    if not any(k in lower for k in ("muốn", "thích", "hãy", "ưu tiên", "giữ", "đừng", "theo dạng", "nên", "trình bày")):
        return None

    traits: list[str] = []
    if "ngắn gọn" in lower or "ngắn" in lower or "gọn" in lower:
        traits.append("ngắn gọn")
    if "3 bullet" in lower:
        traits.append("3 bullet")
    elif "bullet" in lower:
        traits.append("có bullet")
    if "rõ ý" in lower:
        traits.append("rõ ý")
    if "có cấu trúc" in lower:
        traits.append("có cấu trúc")
    if "ví dụ thực chiến" in lower:
        traits.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in lower:
        traits.append("có ví dụ thực tế")
    if "trade-off" in lower:
        traits.append("ưu tiên so sánh trade-off")

    if not traits:
        return None
    return ", ".join(traits)


def _extract_interests(sentence: str) -> str | None:
    lower = sentence.casefold()
    if not any(k in lower for k in ("thích", "quan tâm", "đang học", "dài hạn", "ưu tiên")):
        return None
    found: list[str] = []
    for canonical, aliases in _TECH_INTEREST_KEYWORDS:
        for alias in aliases:
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lower):
                if canonical == "AI" and any(x in found for x in ("AI ứng dụng", "AI agent")):
                    break
                found.append(canonical)
                break
    return ", ".join(found) if found else None


def _extract_favorite_drink(sentence: str) -> str | None:
    match = re.search(
        r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^\.,;!?\n]{2,40})",
        sentence,
        re.IGNORECASE,
    )
    if match:
        return _clean_entity(match.group(1))
    match = re.search(
        r"(?:vẫn\s+)?uống\s+(cà phê[^\.,;!?\n]{0,25}|trà[^\.,;!?\n]{0,25}|matcha[^\.,;!?\n]{0,25})",
        sentence,
        re.IGNORECASE,
    )
    if match:
        cand = re.split(r"(?:\bnhư\s+cũ\b|\bnhưng\b|\bđể\b|\brồi\b)", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        return _clean_entity(cand)
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    match = re.search(
        r"món\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^\.,;!?\n]{2,40})",
        sentence,
        re.IGNORECASE,
    )
    if match:
        return _clean_entity(match.group(1))
    match = re.search(
        r"ăn\s+([^\.,;!?\n]{2,30})\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
        sentence,
        re.IGNORECASE,
    )
    if match:
        return _clean_entity(match.group(1))
    return None


def _extract_pet(sentence: str) -> str | None:
    match = re.search(
        r"(?:mình|tôi)\s+nuôi\s+(?:một\s+)?([^\.,;!?\n]{2,45})",
        sentence,
        re.IGNORECASE,
    )
    if match:
        return _clean_entity(match.group(1))
    return None


def extract_profile_updates_with_confidence(
    message: str,
    min_confidence: float = 0.0,
) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with a heuristic confidence score in [0, 1]."""

    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        conf = _confidence_for_sentence(sentence)
        if conf < min_confidence:
            continue

        extractors = (
            ("name", _extract_name),
            ("location", _extract_location),
            ("profession", _extract_profession),
            ("response_style", _extract_response_style),
            ("interests", _extract_interests),
            ("favorite_drink", _extract_favorite_drink),
            ("favorite_food", _extract_favorite_food),
            ("pet", _extract_pet),
        )
        for key, fn in extractors:
            val = fn(sentence)
            if val:
                if key in {"interests", "response_style"} and key in updates:
                    merged_val = _merge_csv_items(updates[key][0], val)
                    updates[key] = (merged_val, max(updates[key][1], conf))
                else:
                    updates[key] = (val, conf)
    return updates


def extract_profile_updates(message: str, min_confidence: float = 0.7) -> dict[str, str]:
    """Convert raw user text into stable profile facts, filtering questions, noise, and low-confidence hedges."""

    scored = extract_profile_updates_with_confidence(message, min_confidence=min_confidence)
    return {key: val for key, (val, _conf) in scored.items()}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving earlier stable facts."""

    preserved_facts: list[str] = []
    seen_facts: set[str] = set()
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            for line in content.splitlines():
                clean_line = normalize_text(line)
                if not clean_line:
                    continue
                if clean_line.startswith("[Fact]"):
                    key = clean_line.casefold()
                    if key not in seen_facts:
                        seen_facts.add(key)
                        preserved_facts.append(clean_line)
                else:
                    key = clean_line[:60].casefold()
                    if key not in seen_snippets:
                        seen_snippets.add(key)
                        snippets.append(clean_line[:140])
            continue

        if role == "user":
            facts = extract_profile_updates(content)
            for k, v in facts.items():
                fact_line = f"[Fact] {k}: {v}"
                key = fact_line.casefold()
                if key not in seen_facts:
                    seen_facts.add(key)
                    preserved_facts.append(fact_line)

        first_sentence = split_sentences(content)[0] if split_sentences(content) else content
        snippet = f"{role}: {first_sentence[:110]}"
        if len(first_sentence) > 110:
            snippet += "..."
        dedup_key = snippet[:60].casefold()
        if dedup_key not in seen_snippets:
            seen_snippets.add(dedup_key)
            snippets.append(snippet)

    # Keep all preserved facts (capped to avoid unbounded growth) plus recent distinct snippets.
    fact_lines = preserved_facts[-8:]
    remaining_slots = max(1, max_items - len(fact_lines))
    note_lines = snippets[-remaining_slots:]
    combined = fact_lines + note_lines
    return "\n".join(combined)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads: keeps recent messages full and summarizes older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry["summary"])
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        if self._context_tokens(entry) > self.threshold_tokens and len(messages) > keep:
            if keep > 0:
                older = messages[:-keep]
                recent = messages[-keep:]
            else:
                older = list(messages)
                recent = []

            if older:
                to_summarize: list[dict[str, str]] = []
                prev_summary = str(entry["summary"]).strip()
                if prev_summary:
                    to_summarize.append({"role": "summary", "content": prev_summary})
                to_summarize.extend(older)

                entry["summary"] = summarize_messages(to_summarize)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if entry is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": list(entry["messages"]),  # type: ignore[arg-type]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if entry is None:
            return 0
        return int(entry["compactions"])
