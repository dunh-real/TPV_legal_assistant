# Tổng hợp các Rule trong chức năng Soát văn bản (Workflow 2)


## 1. Rule Cấu trúc & Trình bày (`RuleEngine`)

Cấu hình tại [chung.yaml](file:///g:/fix/backend/config/rules/chung.yaml) và thực thi bởi `RuleEngine` trong [rules.py](file:///g:/fix/backend/app/documents/rules.py). Áp dụng chung cho mọi loại tài liệu dựa trên nguyên tắc **nhất quán với chính nó** (không ép cứng mẫu văn bản hành chính).

### 1.1. Tổ chức nội dung (`structure`)
Chạy được với mọi định dạng có text (`.docx`, `.pdf` digital, `.pdf` OCR, `.txt`, `.md`).
- Ngưỡng nhận diện tiêu đề mục: `heading_max_chars: 100` (dòng dài hơn coi là đoạn văn có đánh số, không phải tiêu đề mục).

| Mã rule | Mặc định | Mức độ (`severity`) | Mô tả & Điều kiện kiểm tra |
|---|---|---|---|
| `structure.title` | Bật | `warning` | Tài liệu phải mở đầu bằng một tiêu đề (tối đa `max_chars: 150`). |
| `structure.heading_levels` | Bật | `warning` | Không nhảy cấp tiêu đề (ví dụ từ cấp 1 xuống thẳng cấp 3 mà thiếu cấp 2). *Chỉ chạy khi tài liệu khai báo cấp mục bằng style/Markdown; bỏ qua nếu đánh số tay.* |
| `structure.empty_section` | Bật | `warning` | Mục không có nội dung bên dưới (loại trừ trường hợp mục cha đứng ngay trên mục con). |
| `structure.duplicate_heading` | Bật | `info` | Hai mục trùng tên nhau (sau khi bỏ phần số thứ tự ở đầu, không phân biệt hoa/thường). |
| `structure.paragraph_length` | Bật | `info` | Đoạn văn bản (`paragraph`, không phải tiêu đề) dài vượt quá `max_chars: 1500` ký tự. |
| `structure.numbering` | **Đang tắt** | `info` | Kiểm tra tính liên tục của dãy đánh số (`1.`, `a)`...). Hiện tắt trong `chung.yaml` để tránh báo oan các dãy đặc thù tiếng Việt (`d, đ, e, g` hoặc `I.`, `L.` trùng số La Mã). |

### 1.2. Tính nhất quán trình bày (`consistency`)
Chỉ chạy khi tệp có thông tin định dạng (`has_format_info=True`, tức `.docx` hoặc `.pdf` digital). Tự động **loại trừ tiêu đề và bảng** (`_body_blocks`: bỏ heading, bảng, và dòng in đậm `<= 80` ký tự).

Tham số chung:
- `min_chars: 40`: bỏ qua các dòng ngắn hơn 40 ký tự (trừ `font` và `size_pt` xét `min_chars: 0`).
- `min_blocks: 4`: cần tối thiểu 4 đoạn đủ dữ liệu mới đánh giá nhất quán.
- `min_dominance: 0.6`: kiểu phổ biến nhất phải chiếm >= 60% mới làm chuẩn; nếu thấp hơn thì báo không thống nhất chung.
- `max_findings: 5`: nếu số đoạn lệch > 5 thì gộp thành 1 cảnh báo tổng hợp.

| Mã rule | `min_chars` | Dung sai | Mức độ | Mô tả |
|---|---:|---|---|---|
| `consistency.font` | 0 | Chuẩn hóa tên font | `warning` | Phông chữ không nhất quán với phần còn lại. |
| `consistency.size_pt` | 0 | `tolerance_pt: 0.5` | `warning` | Cỡ chữ không nhất quán với phần còn lại. |
| `consistency.alignment` | 40 | Không | `info` | Canh lề đoạn không nhất quán. |
| `consistency.line_spacing` | 40 | `tolerance: 0.05` | `info` | Giãn dòng không nhất quán. |
| `consistency.paragraph_spacing_pt` | 40 | `tolerance_pt: 0.5` | `info` | Khoảng cách sau mỗi đoạn (`space_after_pt`) không nhất quán. |

### 1.3. Trang & Lề (`page`)
| Mã rule | Mức độ | Thông số & Điều kiện |
|---|---|---|
| `page.size_mm` | `info` | Khổ giấy khớp một trong các khổ chuẩn (`tolerance_mm: 3`, xét cả dọc và ngang): **A4** (`210×297`), **A5** (`148×210`), **Letter** (`216×279`), **Legal** (`216×356`). |
| `page.margin_mm` | `warning` | Lề trang nằm trong khoảng `min: 10mm` đến `max: 50mm` (`tolerance_mm: 0.5`). Với PDF (`measured=True`), chỉ kiểm tra `measured_only: [top, left]`. |

> **Lưu ý khi thiếu thông tin định dạng**: Với `.txt`/`.md`, `pdf_scan`, `pdf_ocr`, toàn bộ nhóm `FORMAT_RULES` (`consistency.*`, `page.*`) được đánh dấu là `skipped` kèm lý do cụ thể (không báo là đạt).

---

## 2. Rule Cơ học mặt chữ (`soat_chinh_ta`)

Cấu hình tại mục `co_hoc` trong [chinh_ta.yaml](file:///g:/fix/backend/config/chinh_ta.yaml) và thực thi bằng regex/stack trong [chinh_ta.py](file:///g:/fix/backend/app/documents/chinh_ta.py). Trả về vị trí chính xác (`start`, `end`) để khoanh vùng trực tiếp trên văn bản.

- **Phạm vi bỏ qua**: Bỏ qua toàn bộ khối bảng (`block.kind == "table"`) vì bảng thường căn chỉnh bằng khoảng trắng hoặc lặp nội dung ô.

| Mã rule | Loại (`type`) | Mức độ | Quy tắc phát hiện | Gợi ý sửa (`suggest`) |
|---|---|---|---|---|
| `thua_dau_cach` | `spacing` | `warning` | Có từ 2 dấu cách hoặc tab trở lên nằm giữa 2 ký tự không phải khoảng trắng (`(?<=\S)[ \t]{2,}(?=\S)`). | `" "` (1 dấu cách) |
| `cach_truoc_dau_cau` | `punctuation` | `warning` | Có dấu cách/tab đứng ngay trước `, ; : ! ?` hoặc `.` (loại trừ dấu ba chấm `...`). | `""` (xóa khoảng trắng) |
| `thieu_cach_sau_dau_cau` | `punctuation` | `warning` | Thiếu dấu cách sau dấu `,` hoặc `;` khi ký tự ngay sau đó là chữ cái (giữ nguyên số thập phân như `1,5`). | `"{dau} "` |
| `lap_tu` | `duplicate` | `warning` | Một từ lặp lại 2 lần liên tiếp (kể cả xuống dòng ở giữa), trừ danh sách `cho_phep`: `luôn, dần, thường, ngày, đêm, đều, mãi, rất, nhanh, khe, nhè, xa`. | Giữ lại 1 từ |
| `ngoac_khong_dong` | `punctuation` | `warning` | Ngoặc đơn `(` mở nhưng không đóng, hoặc `)` đóng khi chưa mở (loại trừ ký hiệu đánh số thứ tự cuối dòng/mục như `a)`, `b)`, `12)`). | Chỉ rõ vị trí ngoặc lẻ |

> **Lưu ý về `tu_sai` và `chuan_hoa` trong `chinh_ta.yaml`**: Hai mục bảng cặp sai/đúng này **không còn được code đọc trực tiếp** nữa (đã chuyển trách nhiệm soát chính tả theo ngữ cảnh sang nhánh `chinh_ta_llm` để tránh báo oan các cụm 2 từ tiếng Việt đứng cạnh nhau).

---

## 3. Rule LLM Soát Chính tả (`DOC_SPELL_SYSTEM`)

Định nghĩa tại `DOC_SPELL_SYSTEM` trong [prompts.py](file:///g:/fix/backend/app/agents/prompts.py):
- **Phạm vi**: Chỉ bắt từ viết sai chính tả. **Không** nhận xét ngữ pháp, diễn đạt, bố cục, phông chữ, dấu cách hay dấu câu (tránh trùng với nhánh 1 và 2).
- **Quy tắc phép thử tách rời (chống báo oan)**: Trước khi báo lỗi một cụm giống lỗi chính tả quen thuộc (như *cũng cố / củng cố*, *xuất khẩu / sơ suất*, *chia sẽ / chia sẻ*, *tựu chung / tựu trung*, *giám sát nhập khẩu / sáp nhập*, *chung thực / trung thực*, *chu kỳ / chỉn chu*, *nỗ lực / nổ lực*), model phải thử đọc theo nghĩa 2 âm tiết tách rời nhau; nếu đúng ngữ pháp và xuôi nghĩa thì **bỏ qua**.

---

## 4. Rule LLM Soát Chữ nghĩa (`DOC_REVIEW_SYSTEM`)

Định nghĩa tại `DOC_REVIEW_SYSTEM` trong [prompts.py](file:///g:/fix/backend/app/agents/prompts.py) và hậu kiểm bởi `verify_findings()` trong [document.py](file:///g:/fix/backend/app/agents/nodes/document.py):

- **4 nhóm lỗi soát**:
  - `grammar`: câu sai ngữ pháp, thiếu chủ ngữ/vị ngữ, câu cụt.
  - `wording`: diễn đạt lủng củng, dùng từ không phù hợp văn phong tài liệu.
  - `logic`: mâu thuẫn, số liệu hoặc mốc thời gian không khớp nhau trong cùng đoạn.
  - `missing`: thiếu thông tin mà câu văn vừa hứa sẽ nêu (ví dụ viết *"bao gồm các nội dung sau"* nhưng bỏ trống).
  - *(Ghi chú: `VALID_TYPES` vẫn chấp nhận thêm `spelling` nếu LLM bắt được lỗi ngoài từ điển.)*
- **Ràng buộc phạm vi**:
  - **Tuyệt đối không** nhận xét phông chữ, cỡ chữ, lề, căn chỉnh, bố cục, thứ bậc mục, đánh số, dấu cách hay dấu câu.
- **Quy tắc trích dẫn & Hậu kiểm chống bịa (`verify_findings`)**:
  - `quote`: sao chép nguyên văn, ngắn nhất có thể (prompt yêu cầu tối đa 20 từ; code chặn cứng `MAX_QUOTE_CHARS = 240`), chỉ rõ chỗ sai để UI khoanh vùng.
  - `suggest`: chỉ viết lại đúng phần đã trích trong `quote`, không viết lại cả đoạn.
  - Mọi phát hiện không tìm thấy chuỗi trích dẫn nguyên văn trong tài liệu (sau khi chuẩn hóa khoảng trắng qua `_tim_span`) đều bị loại bỏ.
