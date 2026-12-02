# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Dương Mạnh Hùng
- **MSSV:** 2A202603431
- **Link repo:** https://github.com/Hungztv/K5-L3A-Track3-Day18-DuongManhHung-2A202603431-MemorySystems4Agent
- **Commit gốc đề bài:** `fab9df1` (code hoàn thiện và log đính kèm trong commit nộp bài của nhánh `main`)
- **Môi trường chạy thực tế:** Python 3.12.10, pytest 9.2.0, Windows (PowerShell)
- **Lệnh cài đặt và kiểm tra lại từ root repo:**

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc ba lớp memory và phân tách Baseline vs Advanced

- **Baseline (`lab/src/agent_baseline.py` — `BaselineAgent`)**:
  - Chỉ giữ **within-session memory** trong RAM qua `self.sessions: dict[str, SessionState]` ánh xạ theo `thread_id`.
  - Không tạo `User.md`, không ghi file xuống đĩa (`memory_file_size` luôn trả `0`, `compaction_count` luôn trả `0`).
  - `_reply_offline(thread_id, message)` trích fact cục bộ chỉ trong `session.messages` của thread hiện tại; khi sang `thread_id` mới, agent không dùng `user_id` để mang lịch sử sang nên tự động quên thông tin phiên trước.
- **Advanced (`lab/src/agent_advanced.py` — `AdvancedAgent`)**:
  - Kết hợp đủ **3 lớp memory**:
    1. **Within-session recent messages**: giữ nguyên các tin nhắn gần nhất theo `compact_keep_messages` trong `CompactMemoryManager`.
    2. **Persistent `User.md` trên đĩa**: lưu qua `UserProfileStore` tại `<state_dir>/profiles/<user_id>/User.md`, đọc lại được ngay cả khi khởi tạo instance `AdvancedAgent` mới và hỏi trên thread mới.
    3. **Compact memory cho thread dài**: khi tổng token của `summary + messages` vượt `compact_threshold_tokens` và số lượng message lớn hơn `keep_messages`, `CompactMemoryManager.append()` nén phần tin nhắn cũ vào `summary` qua `summarize_messages()` và chỉ giữ lại `keep_messages` tin nhắn gần nhất.

### 2. Estimator và định dạng hồ sơ (`lab/src/memory_store.py`)

- **Token estimator (`estimate_tokens`)**: Chuẩn hóa bỏ khoảng trắng thừa; trả `0` nếu chuỗi rỗng/toàn khoảng trắng, ngược lại trả `max(1, (len(cleaned) + 3) // 4)` (kiểu `int`, xác định, dùng chung cho cả Baseline, Advanced và `CompactMemoryManager`).
- **Định dạng `User.md` (`UserProfileStore`)**:
  - Lưu dạng Markdown có cấu trúc theo các trường trong `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`):
    ```markdown
    # User Profile: <user_id>

    - **name**: ...
    - **location**: ...
    ```
  - Hỗ trợ đủ CRUD: `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện đầu tiên và trả `bool`), `file_size`, cùng helper `facts()` và `upsert_facts()`.
- **Bảo vệ đường dẫn (`UserProfileStore.path_for`)**:
  - Từ chối ngay bằng `ValueError` mọi `user_id` rỗng hoặc chứa ký tự duyệt thư mục (`..`, `/`, `\`, `:`, `\x00`).
  - Với `user_id` chứa ký tự đặc biệt/Unicode, sinh tên thư mục an toàn kèm hậu tố hex UTF-8 để tránh đụng độ giữa hai user hợp lệ khác nhau, đồng thời kiểm tra lại `target.resolve().is_relative_to(root_dir.resolve())`.

### 3. Xử lý correction, nhiễu và tách user/thread

- **Trích xuất fact (`extract_profile_updates`, `extract_profile_updates_with_confidence`)**:
  - Dùng `normalize_text`, `split_sentences`, `find_known_locations` từ `vi_text.py`.
  - Bỏ qua toàn bộ câu hỏi (`_is_question`: kết thúc bằng `?` hoặc chứa từ khóa hỏi như `phải không`, `là gì`, `ở đâu`, `tên gì`, `có sống ở`, ...).
  - **Correction**: với `location`, xét ngữ cảnh trước/sau mỗi địa danh trong từng mệnh đề để bỏ qua địa danh phủ định/cũ (`không còn ở`, `lúc đầu mình nói`, `trước đó có nhắc`, `ví dụ cũ`) và nhận địa danh hiện tại (`chuyển sang sống ở`, `đang ở`, `cập nhật từ X sang Y`); với `profession`, tách mệnh đề theo `,`, `;`, `nhưng`, `chứ` để bỏ mệnh đề phủ định/đùa và giữ nghề mới. Khi `upsert_facts` ghi vào `User.md`, giá trị mới ghi đè trực tiếp giá trị cũ nên không còn lẫn fact cũ khi trả lời.
  - **Lọc nhiễu**: bỏ các mệnh đề chứa `chỉ là nơi đi họp`, `bay ra họp`, `chỉ là câu đùa`, `đừng nói`, `ví dụ cũ`.
- **Tách biệt user/thread**: `AdvancedAgent._scoped_thread(user_id, thread_id)` gắn namespace `f"{user_id}::{thread_id}"` trong `CompactMemoryManager` để hai user dùng trùng `thread_id` không chia sẻ ngữ cảnh nén, đồng thời `UserProfileStore` tách riêng từng thư mục theo `user_id`.
- **Bảo toàn fact cũ qua nhiều lần compact (`summarize_messages`)**: trích các dòng `[Fact] <key>: <value>` lên đầu summary và kế thừa chúng khi gộp summary cũ với tin nhắn bị nén mới, trong khi các đoạn filler dài lặp lại bị rút gọn và khử trùng lặp theo prefix.

---

## Hai bảng benchmark CP4

Kết quả chạy thật từ `python lab/src/benchmark.py` (lưu tại [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt)):

### Standard Benchmark (`lab/raw-data/conversations.json` — 10 conversations, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2923 | 12976 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3101 | 23366 | 1.00 | 5.00 | 461 | 0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json` — 1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2681 | 22096 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2742 | 10787 | 1.00 | 5.00 | 307 | 19 |

### Định nghĩa phép đo và giao thức (`lab/src/benchmark.py`)

- **Chuẩn hóa recall (`recall_points`)**: chuẩn hóa Unicode NFC và `casefold()` cho cả câu trả lời lẫn từng chuỗi trong `expected_contains`. Đủ tất cả chuỗi kỳ vọng = `1.0`, có ít nhất một chuỗi = `0.5`, không có chuỗi nào hoặc `expected` rỗng = `0.0`.
- **Công thức `heuristic_quality(answer, expected)` (thang 0–5)**:
  - Nếu câu trả lời rỗng: `0.0`.
  - Ngược lại:
    $$\text{quality} = \min\big(5.0,\; 3.5 \times \text{recall\_points} + \text{clarity} + \text{conciseness}\big)$$
    trong đó `clarity = 0.25` nếu câu trả lời là dạng né tránh/không biết (`không biết`, `không có thông tin`, `chưa có thông tin`), ngược lại `0.75`; `conciseness = 0.75` nếu độ dài nằm trong `[10, 300]` ký tự, ngược lại `0.25`.
  - **Giới hạn**: đây là heuristic so khớp chuỗi offline, không phải đánh giá ngữ nghĩa của LLM thật; không phát hiện được câu trả lời dài dòng chứa cả fact cũ lẫn fact mới (do đó cần test correction kiểm tra khẳng định phủ định `old not in answer`).
- **Phạm vi cộng chỉ số & state sạch (`run_agent_benchmark`, `_run_suite`)**:
  - Mỗi suite tạo thư mục tạm mới bằng `tempfile.TemporaryDirectory` + `dataclasses.replace(config, state_dir=...)` và tự dọn sau khi xong.
  - Sau từng conversation trên `train_thread`, hỏi ngay các câu recall, mỗi câu trên một `recall_thread` mới hoàn toàn.
  - `Agent tokens only`, `Prompt tokens processed`, `Compactions` cộng trên **tất cả** training threads và recall threads. `Memory growth (bytes)` lấy tổng kích thước file profile của mọi user trong suite sau trừ trước.
- **Đối chiếu 2 lần chạy**: chạy `python lab/src/benchmark.py` hai lần liên tiếp cho đầu ra khớp byte-for-byte (`BENCHMARK REPEATABILITY: EXACT MATCH`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả thực nghiệm

- **Recall qua instance mới**: Baseline chỉ lưu lịch sử theo `thread_id` trên RAM nên khi sang thread recall mới nhận điểm `0.00` ở cả hai suite. Advanced ghi fact đã chuẩn hóa ra `User.md` trên đĩa nên đạt `1.00` cross-session recall ở cả Standard và Stress, kể cả sau khi khởi tạo lại instance mới.
- **Tại sao Advanced tốn prompt tokens hơn ở hội thoại ngắn (Standard: `23366` vs `12976`)**:
  - Mỗi conversation trong `conversations.json` chỉ dài 10–11 lượt ngắn, tổng ngữ cảnh mỗi thread chưa chạm ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`).
  - Trong khi đó, Advanced nạp thêm nội dung `User.md` (~461 bytes, tăng dần qua 10 phiên) vào prompt ở mọi lượt (cả training lẫn recall). Đây là chi phí cố định (overhead) đổi lấy khả năng nhớ chéo phiên.
- **Compact memory giảm mạnh prompt load ở thread dài (Stress: `10787` vs `22096`)**:
  - Ở `advanced_long_context.json`, mỗi lượt rất dài khiến ngữ cảnh vượt ngưỡng `600` tokens sớm; `CompactMemoryManager` kích hoạt **19 lần**, thay phần lịch sử cũ bằng summary ngắn gọn + 4 message gần nhất.
  - Kết quả là tổng `Prompt tokens processed` của Advanced giảm **51.2%** so với Baseline (`10787` so với `22096`) trong khi vẫn giữ `1.00` cross-session recall.
- **Memory growth và rủi ro thực tế**:
  - Kích thước `User.md` tăng lên `461` bytes (Standard) và `307` bytes (Stress). Với danh sách tích lũy như `interests` hoặc `response_style`, file sẽ tiếp tục phình to nếu không có cơ chế gộp/dọn định kỳ (memory decay).
  - Rủi ro lớn nhất của heuristic offline là trích nhầm fact sai từ cấu trúc câu lạ (khi đó fact sai sẽ nằm bền vững trong `User.md`), hoặc summary mất chi tiết phụ không nằm trong schema `PROFILE_FIELDS`.

### 2. Bộ test cá nhân và bằng chứng chạy thật

- **Log kiểm chứng**:
  - `python lab/tools/check_frozen.py`: `FROZEN OK: 39/39 protected files match.`
  - Autograder ([`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt)): `27 passed`
  - Student tests ([`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt)): `7 passed`
  - Toàn bộ suite (`python lab/tools/test_lab.py -q`): `54 passed`
- **Các test trong `lab/tests/student/test_agents.py`**:
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo, đọc, `edit_text` chỉ thay 1 lần xuất hiện, trả `False` khi chuỗi không tồn tại và giữ nguyên nội dung.
  2. `test_compact_trigger`: kiểm tra thread dài kích hoạt compact (`compaction_count > 0`), sinh summary không rỗng và giới hạn số message recent.
  3. `test_cross_session_recall`: dùng nhân vật ngoài dataset (`Minh Trí`, `Cần Thơ`, `data engineer`), xác nhận Baseline quên ở thread mới còn Advanced nhớ sau khi tạo lại instance.
  4. `test_compact_reduces_prompt_load_on_long_thread`: so sánh trực tiếp `prompt_token_usage` giữa Baseline và Advanced trên thread 24 lượt dài.
  5. `test_correction_and_noise_out_of_dataset`: kiểm tra đính chính nơi ở (`Vinh` → `Quy Nhơn`), nghề nghiệp (`mobile developer` → `AI researcher`), bỏ qua đi họp (`Tokyo`) và câu đùa (`Sales manager`).
  6. `test_same_thread_id_isolation_between_users`: kiểm tra hai user dùng trùng `thread_id="shared_thread"` không rò rỉ dữ liệu sang nhau.
  7. `test_confidence_threshold_blocks_hedged_updates`: đối chứng Bonus B1 ở ngưỡng `0.7` so với `0.4`.

### 3. Lỗi thực tế đã phát hiện, cách sửa và kiểm chứng lại

1. **Lỗi regex nghề nghiệp bắt nhầm từ `"nghề nghiệp"`**: khi chạy benchmark lần đầu trên `conversations.json`, Standard recall chỉ đạt `0.82` vì pattern `nghề\s+...` trong `_extract_profession` khớp vào cụm `"thông tin nghề nghiệp mới"` và ghi đè `profession` thành `"nghiệp mới"`. **Cách sửa**: dùng negative lookahead `nghề(?!\s+nghiệp\b)` và chỉ nhận các mẫu khai báo nghề rõ ràng. **Kiểm chứng**: recall Standard tăng từ `0.82` lên `1.00`.
2. **Lỗi bỏ sót mẫu câu ngoài dataset**:
   - Câu hỏi `"Tên mình và nơi mình đang sống là gì?"` trong CP3 test không khớp từ khóa `"nơi ở"` → bổ sung `"đang sống"`, `"nơi mình"` trong `_answer_from_facts`.
   - Câu khẳng định `"Mình đang sống ở Cần Thơ và làm data engineer."` trong test cá nhân không khớp `đang làm`/`mình làm` → bổ sung `và\s+làm` trong `_extract_profession`.
   - **Kiểm chứng**: toàn bộ `54 passed` sau khi sửa.

---

## Bonus và tự đánh giá

### Bonus thực hiện: **B1 — Confidence threshold có tác dụng (+3 điểm)**

- **Triển khai**: `extract_profile_updates_with_confidence()` trong `lab/src/memory_store.py` chấm điểm tin cậy heuristic (`0.9` cho câu khẳng định trực tiếp, `0.45` cho câu suy đoán/lưỡng lự chứa `có lẽ`, `chắc là`, `có thể mình sẽ`, `đang cân nhắc`, `hay là`, `không chắc`). `AdvancedAgent._reply_offline()` truyền `min_confidence=self.config.confidence_threshold` (mặc định `0.7`).
- **Đối chứng (`test_confidence_threshold_blocks_hedged_updates` trong `lab/results/pytest-student.txt`)**:
  - Với `confidence_threshold=0.7`: sau khi biết user ở `Cần Thơ`, câu `"Có lẽ mình sẽ chuyển sang sống ở Đà Lạt."` (conf `0.45 < 0.7`) bị chặn, `User.md` vẫn giữ `Cần Thơ`.
  - Với `confidence_threshold=0.4`: cùng câu trên (`0.45 >= 0.4`) được ghi nhận thành `Đà Lạt`.
- **Lợi ích / rủi ro**: giảm nguy cơ ghi đè fact bền vững bởi câu nói lưỡng lự; tuy nhiên nếu đặt ngưỡng quá cao hoặc từ khóa hedge xuất hiện trong câu đính chính thật, agent có thể bỏ lỡ cập nhật hợp lệ.
- **B2 (Memory decay) và B3 (Live mode)**: không thực hiện trong bản nộp offline này.

### Tự đánh giá theo Rubric

- **Phần bắt buộc:** **100 / 100** (C1: 5/5, C2: 10/10, C3: 15/15, C4: 10/10, C5: 15/15, C6: 10/10, C7: 10/10, C8: 10/10, C9: 5/5, C10: 10/10).
- **Bonus:** **+3 / 10** (B1: +3/3, B2: 0/3, B3: 0/4).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phạm vi hỗ trợ**: Sử dụng trợ lý AI để gợi ý cấu trúc hàm trích xuất tiếng Việt, rà soát các edge case correction/noise và kiểm tra tính nhất quán giữa code với `docs/contracts.md`. Toàn bộ code, test cá nhân và số liệu benchmark đều được tự chạy kiểm chứng cục bộ bằng `pytest`, `check_frozen.py` và `benchmark.py`.
- **Tài liệu tham khảo**: Tài liệu đề bài trong `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `docs/student_guide.md` và helper `lab/src/vi_text.py`.
- **Khó khăn và quyết định thiết kế**: Khó nhất là cân bằng giữa việc giữ tổng quát (không hardcode theo dataset) và tránh bắt nhầm nhiễu/câu đùa/cụm từ phủ định trong tiếng Việt. Quyết định tách câu → tách mệnh đề → đánh giá ngữ cảnh cục bộ quanh địa danh/nghề nghiệp giúp xử lý sạch cả dataset lẫn các ca test ngoài dataset mà vẫn giữ logic đơn giản, dễ giải thích.
