from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear in answer."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0, 5] for offline mode.

    Formula:
    - 3.5 * recall_points(answer, expected)
    - +0.75 if non-evasive answer, else +0.25 if non-empty
    - +0.75 if concise length (10..300 chars), else +0.25 if non-empty
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    recall = recall_points(cleaned, expected)
    lower = _norm(cleaned)
    evasive_cues = ("không biết", "không có thông tin", "chưa có thông tin")
    clarity = 0.25 if any(cue in lower for cue in evasive_cues) else 0.75
    conciseness = 0.75 if 10 <= len(cleaned) <= 300 else 0.25
    score = min(5.0, max(0.0, 3.5 * recall + clarity + conciseness))
    return round(score, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations under the unified protocol."""

    unique_users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    before_bytes = {u: int(agent.memory_file_size(u)) for u in unique_users}

    threads_used: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}-train"
        threads_used.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{q_idx}"
            threads_used.append(recall_thread)
            question = str(item["question"])
            expected = [str(x) for x in item.get("expected_contains", [])]
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_bytes = {u: int(agent.memory_file_size(u)) for u in unique_users}
    memory_growth_bytes = sum(after_bytes[u] - before_bytes[u] for u in unique_users)

    agent_tokens_only = sum(int(agent.token_usage(t)) for t in threads_used)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(t)) for t in threads_used)
    compactions = sum(int(agent.compaction_count(t)) for t in threads_used)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table with all 6 required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.2f} | {row.response_quality:.2f} | "
            f"{row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmpdir:
        suite_config = replace(base_config, state_dir=Path(tmpdir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        baseline_row = run_agent_benchmark("Baseline", baseline, conversations, suite_config)
        advanced_row = run_agent_benchmark("Advanced", advanced, conversations, suite_config)
        return f"## {title}\n\n{format_rows([baseline_row, advanced_row])}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites with isolated clean state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config))


if __name__ == "__main__":
    main()
