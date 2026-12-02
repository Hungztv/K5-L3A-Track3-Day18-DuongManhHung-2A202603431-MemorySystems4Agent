from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path, **overrides):
    """Build an isolated LabConfig pointing state_dir into tmp_path with a low compact threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    defaults = {
        "state_dir": tmp_path / "state",
        "compact_threshold_tokens": 120,
        "compact_keep_messages": 2,
    }
    defaults.update(overrides)
    return replace(base, **defaults)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read back, updated, and edited once."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("sv_hung") == ""
    assert store.file_size("sv_hung") == 0

    written = store.write_text("sv_hung", "# Profile\n- location: Hải Phòng\n- note: Hải Phòng\n")
    assert written.exists()
    assert store.file_size("sv_hung") > 0

    # edit_text must replace only the first occurrence
    assert store.edit_text("sv_hung", "Hải Phòng", "Cần Thơ") is True
    content = store.read_text("sv_hung")
    assert "- location: Cần Thơ" in content
    assert "- note: Hải Phòng" in content

    # Missing target returns False without corrupting content
    assert store.edit_text("sv_hung", "không tồn tại", "X") is False
    assert store.read_text("sv_hung") == content


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and summary."""

    cfg = make_config(tmp_path, compact_threshold_tokens=90, compact_keep_messages=2)
    agent = AdvancedAgent(cfg, force_offline=True)

    for idx in range(8):
        msg = f"Lượt {idx}: " + ("Ghi chú kiến trúc hệ thống agent phân tán dài. " * 8)
        agent.reply("sv_compact", "thread_long", msg)

    assert agent.compaction_count("thread_long") > 0
    scoped = "sv_compact::thread_long"
    ctx = agent.compact_memory.context(scoped)
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert len(ctx["messages"]) <= cfg.compact_keep_messages + 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls facts across a fresh thread & instance restart while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Chào bạn, mình tên là Minh Trí. Mình đang sống ở Cần Thơ và làm data engineer."
    baseline.reply("user_mt", "sess_1", intro)
    advanced.reply("user_mt", "sess_1", intro)

    # Fresh thread on Baseline must forget
    base_ans = baseline.reply("user_mt", "sess_2", "Mình tên gì, ở đâu và làm nghề gì?")["response"].casefold()
    assert "minh trí" not in base_ans
    assert "cần thơ" not in base_ans
    assert baseline.memory_file_size("user_mt") == 0

    # Restarted Advanced instance on a fresh thread must recall from disk User.md
    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_ans = restarted.reply("user_mt", "sess_2", "Mình tên gì, ở đâu và làm nghề gì?")["response"].casefold()
    assert "minh trí" in adv_ans
    assert "cần thơ" in adv_ans
    assert "data engineer" in adv_ans
    assert restarted.memory_file_size("user_mt") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens processed by Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path, compact_threshold_tokens=140, compact_keep_messages=2)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = f"Bối cảnh lượt {idx}: " + ("Phân tích chi phí ngữ cảnh khi hội thoại kéo dài. " * 10)
        baseline.reply("user_long", "long_t", turn)
        advanced.reply("user_long", "long_t", turn)

    assert advanced.compaction_count("long_t") > 0
    assert baseline.compaction_count("long_t") == 0
    assert 0 < advanced.prompt_token_usage("long_t") < baseline.prompt_token_usage("long_t")


def test_correction_and_noise_out_of_dataset(tmp_path: Path) -> None:
    """Out-of-dataset test: correction replaces stale facts and ignores jokes/trips."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_custom", "t1", "Mình tên là Hải Nam. Mình đang sống ở Vinh và làm mobile developer.")
    agent.reply("user_custom", "t1", "Mình không còn ở Vinh, giờ mình chuyển sang sống ở Quy Nhơn.")
    agent.reply("user_custom", "t1", "Mình không còn làm mobile developer nữa, giờ chuyển sang AI researcher.")
    agent.reply("user_custom", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("user_custom", "t1", "Sales manager chỉ là câu đùa, nghề của mình vẫn là AI researcher.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = restarted.reply("user_custom", "t_fresh", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "quy nhơn" in ans
    assert "ai researcher" in ans
    assert "vinh" not in ans
    assert "tokyo" not in ans
    assert "mobile developer" not in ans
    assert "sales manager" not in ans


def test_same_thread_id_isolation_between_users(tmp_path: Path) -> None:
    """Two different users sharing the exact same thread_id must not leak facts or context."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_one", "shared_thread", "Mình tên là Thu Hà. Mình đang sống ở Đà Lạt.")
    agent.reply("user_two", "shared_thread", "Mình tên là Quốc Bảo. Mình đang sống ở Vũng Tàu.")

    ans_one = agent.reply("user_one", "new_t", "Mình tên gì và ở đâu?")["response"].casefold()
    ans_two = agent.reply("user_two", "new_t", "Mình tên gì và ở đâu?")["response"].casefold()

    assert "thu hà" in ans_one and "đà lạt" in ans_one
    assert "quốc bảo" not in ans_one and "vũng tàu" not in ans_one
    assert "quốc bảo" in ans_two and "vũng tàu" in ans_two
    assert "thu hà" not in ans_two and "đà lạt" not in ans_two


def test_confidence_threshold_blocks_hedged_updates(tmp_path: Path) -> None:
    """Bonus B1: low-confidence hedged statements are blocked at threshold 0.7 but allowed at 0.4."""

    strict_cfg = make_config(tmp_path / "strict", confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u_conf", "t1", "Mình đang sống ở Cần Thơ.")
    strict_agent.reply("u_conf", "t1", "Có lẽ mình sẽ chuyển sang sống ở Đà Lạt.")
    strict_ans = strict_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "cần thơ" in strict_ans
    assert "đà lạt" not in strict_ans

    relaxed_cfg = make_config(tmp_path / "relaxed", confidence_threshold=0.4)
    relaxed_agent = AdvancedAgent(relaxed_cfg, force_offline=True)
    relaxed_agent.reply("u_conf", "t1", "Mình đang sống ở Cần Thơ.")
    relaxed_agent.reply("u_conf", "t1", "Có lẽ mình sẽ chuyển sang sống ở Đà Lạt.")
    relaxed_ans = relaxed_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "đà lạt" in relaxed_ans
