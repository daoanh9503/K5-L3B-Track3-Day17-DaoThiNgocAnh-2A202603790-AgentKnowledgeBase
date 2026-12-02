# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Đào Thị Ngọc Ánh · **MSSV:** 2A202603790 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-5-mini`, `MODEL_FAST=gpt-5-nano`

## 0. Đọc repo (mục 0.1)

1. Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?
-> Mọi hệ thống gọi chung `llm.chat`, cùng generator `MODEL_STRONG`, cùng judge và cùng bảng giá. Cache hit vẫn ghi lại latency gốc (latency = max(wall time, LLM time ghi lại)), nên hệ thống chạy sau không được lợi nhờ cache. `llm.usage()` đếm token riêng cho từng thread (`threading.local`, mỗi câu hỏi một thread); khi một câu mở thêm thread con chạy song song, `_merge` cộng token của thread con vào bộ đếm của thread câu hỏi, nên token được tính đúng cho câu đó.
2. Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?
-> Header mỗi trang có 7 trường: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. `prev/next` và `links` được dùng ở Part 5 (lớp deterministic: `NEXT`, `LINKS_TO`) và Part 3 (`follow_links`); `symbols` dùng ở Part 5 cho `MENTIONS` (trang → symbol) và `MEMBER_OF` (symbol → object).
3. Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?
-> 25 câu gồm 6 loại: `single_hop` 13, `multi_hop` 4, `cross_component` 3, `aggregation` 2, `unanswerable` 2, `conflict` 1. GraphRAG có lợi thế rõ nhất ở multi_hop, aggregation và cross_component. Đây là ba nhóm mình ưu tiên theo dõi khi so sánh kết quả thực nghiệm ở mục 7.

## 1. Khám phá corpus

a) Số trang theo section (tổng 110 trang)

| Section        | Số trang |
|----------------|---------:|
| timeline-js    |       24 |
| timeline-react |       21 |
| examples       |       13 |
| features       |       12 |
| installing     |       10 |
| basics         |        8 |
| best-practices |        7 |
| integrations   |        6 |
| about          |        5 |
| graph-nexus    |        3 |
| site           |        1 |

- b) Độ dài trang: dài nhất `graph-nexus-timeline-js-api` (41 246 ký tự), ngắn nhất `examples-teammessages` (105 ký tự).
- c) Trang gần trùng: 16 cặp, đều là bản `timeline-react-*` trùng với bản `timeline-js-*`, ví dụ `timeline-react-accessibility` → `timeline-js-accessibility`, `timeline-react-api` → `timeline-js-api`, `timeline-react-architecture` → `timeline-js-architecture`.
- d) Top symbol theo số trang xuất hiện: Chart.load (12), Chart.layout (10), Chart.foreground (8), Chart.options, Chart.setProperties, Chart.expand, Chart.merge, Graph.neighbours (mỗi symbol 6), Chart.serialize, Chart.filter (mỗi symbol 5).

Nhận xét: thông tin bị **trùng lặp** (16 cặp `timeline-react-*` gần như chép `timeline-js-*`) và **rải trên nhiều trang**. Ví dụ PDF export được nhắc ở `features-pdf-export`, `about-security`, `integrations-third-party-libraries` và `installing-upgrading`, và các trang này còn mâu thuẫn nhau (q11). Vì vậy một chunk đơn lẻ dễ thiếu ý, còn trang trùng lặp thì chiếm chỗ trong top-k.

## 2. Chunking, BM25, flat RAG

| ID  | Type            | Gold pages                                                                | fixed top-6 | heading top-6 |
|-----|-----------------|---------------------------------------------------------------------------|----------|----------|
| q04 | single_hop      | basics-combos, basics-layout-basics                                       | 2/2      | 2/2      |
| q06 | multi_hop       | features-self-links, features-graph-centrality                            | 2/2      | 2/2      |
| q09 | cross_component | basics-map-mode, basics-combos                                             | 1/2      | 1/2      |
| q10 | cross_component | features-3d-view, basics-map-mode                                          | 1/2      | 1/2      |
| q11 | conflict        | features-pdf-export, about-security, integrations-third-party-libraries  | 2/3      | 3/3      |
| q18 | multi_hop       | about-deprecation-process, installing-upgrading                           | 1/2      | 1/2      |
| q23 | multi_hop       | about-performance, basics-combos, basics-layout-basics                    | 3/3      | 3/3      |

### Kết luận

Trên toàn bộ 23 câu có gold page, gold recall@6 trung bình của chunk theo heading là **0.93**,
của chunk cố định là **0.92**. Heading đưa đúng trang vào top-6 nhiều hơn, nhưng chênh lệch rất nhỏ
(0.01). Chênh lệch này đến từ đúng một câu là q11 (2/3 → 3/3); mọi câu còn lại cho kết quả như nhau.
Vì vậy có thể nói heading nhỉnh hơn ở câu cần ghép nhiều trang, nhưng với 23 câu thì chưa đủ để khẳng định
đây là khác biệt có ý nghĩa. Các câu cross_component (q09, q10) bị thiếu trang ở cả hai chiến lược,
nên cách chia chunk không phải nguyên nhân chính của lỗi ở nhóm này.

### Vì sao breadcrumb và tách camelCase giúp BM25

BM25 chỉ chấm điểm dựa trên từ trùng nhau giữa câu hỏi và chunk, nên có hai điểm yếu khác nhau:

- **Breadcrumb:** một chunk ở giữa trang thường không nhắc lại tên chủ đề. Khi gắn breadcrumb vào đầu,
  chunk có thêm các từ của tiêu đề, vốn là những từ người dùng hay dùng khi hỏi. Với q11 ("Does PDF export
  in Nexus require any third-party library?"), top-6 của `heading` lấy được `features-pdf-export` với
  breadcrumb `PDF Export`, khớp đúng hai từ "pdf" và "export" của câu hỏi. `fixed` bỏ sót trang này,
  và còn tốn một chỗ trong top-6 cho chunk thứ hai của `about-security` — đúng hiện tượng trùng lặp chiếm chỗ đã nêu ở mục 1.
- **Tách camelCase:** người dùng hỏi "map mode" còn tài liệu viết `setMapMode`. Tokenizer thường biến
  `setMapMode` thành một token `setmapmode`, không trùng với `map` hay `mode`, nên BM25 cho điểm 0.
  Khi tách thành `set`, `map`, `mode` (và giữ cả token gốc), câu hỏi bằng từ ngữ thông thường
  khớp được với tên API trong tài liệu.

## 3. Agentic loop

Vòng lặp (`kb/agentic_rag.py`, `max_steps=4`) dừng theo 3 điều kiện: (1) controller trả `sufficient=true`; (2) hết ngân sách 4 bước; (3) bị kẹt: hành động mới không thêm evidence nào (`added == 0`) hoặc controller đòi `answer` khi chưa đủ. Judge parse JSON an toàn: lỗi parse hoặc action lạ thì mặc định `sufficient=false` chứ không tự cho là đủ.

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (single_hop) | 1 | `answer` | đủ ngay từ evidence ban đầu (`GraphNexus.webGLSupport()`) |
| q07 (aggregation) | 3 | `search` → `search` → `search` (đổi query: thêm degree/closeness/betweenness…) | kẹt: lần search thứ 3 không thêm evidence mới |
| q24 (unanswerable) | 4 | `search` ×4 (pricing / license / per seat) | hết ngân sách 4 bước, trả lời "The documentation does not cover this." (đúng) |
| q25 (unanswerable) | 3 | `search` ×3, query thứ 3 trùng query thứ 1 | kẹt: không có evidence mới, abstain đúng |

Không câu nào trong 25 câu dùng `follow_links` (đã kiểm tra trong `out/bench_results.jsonl` và cả `out/cache/llm_cache.jsonl`). 22/25 câu dừng ngay ở bước 1 (chỉ q07, q24, q25 đi quá 1 bước), vì top-6 của BM25 đã đủ (recall flat 93%). Khi thiếu thông tin, controller luôn chọn `search` lại thay vì đi theo link, nên vòng lặp hiếm khi tìm được trang mới: q07 search 3 lần vẫn thiếu betweenness, score vẫn 0.5 như flat.

**Chi phí so với flat** (trung bình/câu): 2.3 lời gọi so với 1.0; 2084 / 1869 token vào/ra so với 1004 / 657 (gấp 2.1× đầu vào, 2.8× đầu ra); latency 22.1 s so với 15.0 s; chi phí 0.00194 so với 0.00156 USD (+24%). Đổi lại accuracy **giảm** từ 94% xuống 90%: agentic mất điểm ở q12 và q13, cả hai đều đã đủ trang (recall 1.0).

## 4. Compiled wiki

Wiki gom 110 trang thành 22 topic; 16 trang near-duplicate (`timeline-react-*` trùng `timeline-js-*`) được gộp về trang gốc. Lint tìm ra 11 dòng `CONFLICT:`.

- **Mâu thuẫn PDF** (trích nguyên văn từ lint, topic `export`):
  `CONFLICT: "The PDF writer is built into Nexus, so there are no dependencies to install." [graph-nexus-features-pdf-export] vs "PDF export uses PDFKit and can also use SVG-to-PDFKit." [graph-nexus-integrations-third-party-libraries]`
  **Kiểm tra trên trang gốc** (`data/raw/`): đúng là mâu thuẫn thật.
  - `features-pdf-export.md` dòng 20: *"None. The PDF writer is built into Nexus, so there is nothing extra to install…"*
  - `about-security.md` dòng 27: *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit…"*
  - `integrations-third-party-libraries.md` dòng 25: *"PDF export uses PDFKit…"*
  - `installing-upgrading.md` dòng 74: `pdfkit.standalone.cjs` … *"Required for PDF export"*

  Như vậy 3 trang nói cần PDFKit, 1 trang nói không cần gì.
- Lint còn bắt được các mâu thuẫn cài sẵn khác: obfuscation (`best-practices-obfuscation-requirements` so với `timeline-js-obfuscation-requirements`), alpha features "fully tested" so với "shouldn't use in production", renderer mặc định `auto` so với WebGL.
- **Chi phí index wiki** (`out/index_costs.json`): 122 lời gọi, 210 265 token vào / 505 294 token ra, 3 769.5 s thời gian LLM, 0.3427 USD.
- **Điểm yếu:** khi nén trang thành bài wiki, chi tiết bị mất. Wiki trả lời "does not cover" ở 10 câu có đáp án (q04, q06, q08, q09, q10, q12, q15, q16, q17, q22). Ví dụ q15: giá trị `1500` có trong `features-3d-view.md` nhưng không có trong bất kỳ file `data/wiki/*.md` nào.

## 5. Knowledge graph

Graph có 1 305 node và 5 138 cạnh.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node `Page` / `Section` / `Symbol` | 110 / 11 / 266 | deterministic (metadata crawl) |
| Node Value, Option, Feature, Component, Method, Library, Event, Mode, Object | 341, 137, 131, 96, 80, 48, 43, 31, 11 | llm |
| `IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS`, `MEMBER_OF` | 110, 95, 347, 434, 415 (tổng 1 401) | deterministic |
| `PART_OF`, `CONFIGURED_BY`, `DEFAULT_IS`, `REQUIRES`, `IGNORES`, `INCOMPATIBLE_WITH`, `ALTERNATIVE_TO`, `REPLACED_BY` | 303, 295, 271, 176, 50, 48, 35, 9 (tổng 1 187) | llm |
| `MENTIONED_IN` (entity → trang nguồn), `RELATED` (trang ↔ trang chung ≥ 2 khái niệm) | 1 522, 1 028 (tổng 2 550) | derived |

- **Tỉ lệ triple bị loại:** tôi chạy lại bộ lọc của `extract_triples` trên 110 phản hồi LLM trong cache. Kết quả: 1 193 triple thô; sai ontology 0 (**0%**); sai evidence 4 (**0.3%**); 2 bị cắt do giới hạn 12 triple/trang; giữ lại 1 187, khớp đúng `out/triples.jsonl`. Tỉ lệ loại thấp vì prompt đã liệt kê sẵn relation hợp lệ và bắt trích nguyên văn. Entity type lạ không bị loại mà được đổi thành `Feature`.
- **3 triple hữu ích nhất:**
  1. `view3d -[IGNORES]-> map mode`, evidence *"Map mode is always 2D: `view3d` is ignored while a map is shown."* (`features-3d-view`). Đây chính là đáp án q10.
  2. `pageRank -[IGNORES]-> Self Links` và `degrees -[IGNORES]-> Self Links` (`features-self-links`). Đây là đáp án q06.
  3. `PDF export -[REQUIRES]-> PDFKit` (`about-security`, `integrations-third-party-libraries`). Triple này nằm cạnh `PDF export -[REQUIRES]-> chart.export` từ trang `features-pdf-export`, nên mâu thuẫn q11 hiện ra ngay trong subgraph.
- **1 triple sai lọt bộ lọc:** `GraphNexus -[REQUIRES]-> PDF export`, evidence *"Nexus also includes extra dependencies for map mode and PDF export."* (`installing-using-graph-nexus-with-rollup`). Câu gốc nói PDF export cần thêm dependency, còn triple lại nói Nexus cần PDF export, tức là ngược chiều. Triple này lọt vì `evidence_ok` chỉ kiểm tra câu trích **có tồn tại** trong trang (khớp ≥ 70% từ), chứ không kiểm tra câu đó có **hỗ trợ đúng chiều quan hệ** hay không. Lỗi tương tự: `Advanced node styles -[REQUIRES]-> chart.getItem` từ câu *"Key functions: …"*, ở đây REQUIRES bị suy diễn quá mức từ một danh sách hàm.

## 6. GraphRAG

Seed gồm symbol/entity có tên xuất hiện trong câu hỏi, cộng với các trang của top-3 chunk BM25. Expand đi tối đa 2 hop, bỏ qua `IN_SECTION`/`NEXT`/`MEMBER_OF`, và không đi tiếp qua node có degree > 40 (`HUB_DEGREE`), trừ khi node đó là seed. Có 58/1 305 node là hub, ví dụ "API Signatures" (degree 208), "Chart" (171), "Map Mode" (127). Textualize ghi mỗi fact theo dạng `head -[REL]-> tail (source; evidence)`, kèm chunk tốt nhất của tối đa 6 trang.

- **q11:** seed là `integrations-third-party-libraries`, `about-security`, `basics-architecture`. Subgraph có 136 node / 290 cạnh. Các trang đưa vào ngữ cảnh: about-security, features-pdf-export, basics-architecture, integrations-third-party-libraries, graph-nexus, tức là **đủ 3/3 trang gold**, giống flat (flat lấy thêm features-chart-export). Dù vậy cả graph, hybrid và flat đều chỉ được 0.5: generator thấy cả hai phía nhưng vẫn chọn "cần PDFKit" mà không nêu mâu thuẫn. Chỉ wiki được 1.0, vì dòng `CONFLICT:` đã nằm sẵn trong bài wiki. Như vậy với câu conflict, việc mâu thuẫn được **nói rõ trong ngữ cảnh** quan trọng hơn việc lấy đủ trang.
- **Bỏ hub cut-off** (chạy offline `expand` với `HUB_DEGREE = ∞`, cùng seed):

  | câu | node (có cut-off → không) | cạnh | trang trong ngữ cảnh |
  |---|---|---|---|
  | q11 | 136 → 326 | 290 → 850 | **mất `integrations-third-party-libraries`**, thay bằng `best-practices-obfuscation-requirements` (gold 3/3 → 2/3) |
  | q10 | 80 → 340 | 128 → 883 | không đổi |
  | q09 | 342 → 809 | 802 → 2 218 | không đổi |

  Subgraph phình 2.4–4.3 lần. Vì textualize chỉ giữ 40 fact và 6 trang, fact nhiễu từ hub chen ra một trang gold của q11. Tôi chưa chạy lại generator cho cấu hình này, nên chất lượng câu trả lời chưa đo được. Chỉ có thể nói recall ngữ cảnh của q11 giảm.

## 7. Benchmark

25 câu · generator `gpt-5-mini` · judge cùng model · giá 0.25 / 2 USD (strong) và 0.05 / 0.4 USD (fast) cho mỗi 1M token.

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 56% | 0% | 17.29 | 1.0 | 51 / 681 | 0.0014 | 0 |
| flat | 94% | 93% | 15.04 | 1.0 | 1004 / 657 | 0.0016 | 0 |
| agentic | 90% | 92% | 22.11 | 2.3 | 2084 / 1869 | 0.0019 | 0 |
| wiki | 52% | 89% | 13.65 | 1.0 | 3069 / 547 | 0.0019 | 0 |
| graph | 84% | 91% | 14.59 | 1.0 | 1940 / 593 | 0.0017 | 0 |
| hybrid | 92% | 93% | 14.44 | 1.0 | 2036 / 567 | 0.0016 | 0 |

1. **Hệ thống thắng theo loại câu:**
   - **single_hop (n=13):** flat thắng với 100%. Một chunk đúng là đủ, nên thêm bước (agentic 92%) hay thêm fact graph (graph 85%) chỉ thêm nhiễu.
   - **aggregation (n=2):** graph và hybrid thắng với 100% so với flat 75%. Dẫn chứng q07: flat liệt kê PageRank và eigencentrality nhưng bỏ sót betweenness, còn graph tìm được nhờ các cạnh `IGNORES`/`CONFIGURED_BY` gom từ nhiều trang centrality.
   - **cross_component (n=3) và multi_hop (n=4):** flat, agentic và hybrid hoà nhau (100% và 88%). Graph thua ở q09 (0.5) và q17 (0.5). Ở q17, graph thêm câu "Beta features have been fully tested" và bị judge trừ điểm, xem mục 4 bên dưới.
   - **conflict (n=1):** chỉ wiki đúng (q11), nhờ lint `CONFLICT:`.
   - **unanswerable:** mọi hệ thống có retrieval đều abstain đúng, còn closed_book bịa câu trả lời ở q25.
   - **Bonus:** trên nhóm multi_hop + cross_component + conflict (n=8), flat 87.5%, hybrid 87.5%, graph 75%. Graph không hơn flat ≥ 15 điểm, nên **không đủ điều kiện bonus**.
2. **Recall giải thích được một phần accuracy.** Closed_book có recall 0% và accuracy 56%; các hệ thống có retrieval đều có recall 89–93%. Nhưng wiki có recall 89% mà accuracy chỉ 52%: trang gold có trong danh sách nguồn, nhưng chi tiết đã bị mất khi nén (q15 thiếu `1500`, q04 thiếu default `lens`/`grid`). **Recall cao mà vẫn sai** gặp ở 21 cặp (hệ thống, câu), ví dụ:
   - flat q07: đủ trang nhưng model kết luận sai rằng tài liệu không nói về betweenness.
   - q11 ở flat, graph và hybrid: đủ 3 trang nhưng chọn một phía.
   - agentic q12/q13: đủ trang nhưng câu trả lời bị chấm thiếu hoặc thừa ý.

   Recall đo việc **lấy đúng trang**, không đo việc model **dùng đúng** nội dung trang.
3. **Điểm hoà vốn:** số câu hỏi N mà tại đó chi phí index một lần được bù lại bằng phần tiết kiệm mỗi câu, tức N = chi phí index / (cost/q hệ thống so sánh − cost/q hệ thống có index). Tính với cost/q chính xác (không làm tròn):
   - **Graph và hybrid so với flat:** đắt hơn mỗi câu (0.001672 và 0.001643 so với 0.001564), nên **không bao giờ hoà vốn**. Theo chi phí trên mỗi câu đúng, flat cũng rẻ nhất (0.00166 USD), so với hybrid 0.00179 và graph 0.00199.
   - **So với agentic:** hybrid tiết kiệm 0.000298 USD/câu, hoà vốn index graph (0.8822 USD) sau khoảng **2 960 câu**; graph hoà vốn sau khoảng 3 277 câu; wiki (0.3427 USD, tiết kiệm 0.00008/câu) sau khoảng 4 284 câu, nhưng accuracy wiki chỉ 52%.
4. **Kiểm tra tay 5 câu:** tôi đồng ý với judge **2/5**.

   | câu | judge | tôi chấm | lý do |
   |---|---|---|---|
   | flat q07 | 0.5 | 0.5 | thiếu betweenness |
   | flat q11 | 0.5 | 0.5 | không nêu mâu thuẫn |
   | agentic q13 | 0.5 | 1.0 | ý "`priority` của `entityType` không còn tác dụng" mà judge cho là không kiểm chứng được thực ra có trong `timeline-js-migration.md` dòng 55 |
   | graph q17 | 0.5 | 1.0 | câu "Beta features have been fully tested" có thật trong `about-alpha-beta-features.md` dòng 24 |
   | hybrid q19 | 0.0 | 1.0 | câu trả lời nêu đúng nguyên nhân (UMD → UMD+ESM từ 6.10) và cách sửa (import kiểu từ package, hoặc import namespace `import GraphNexus, * as kl from 'graph-nexus'`); reason là "No reason provided." cho thấy JSON của judge thiếu trường `score`, nên rơi vào mặc định 0 |

   **Thiên lệch có thể có:**
   - Judge chỉ so với đáp án chuẩn chứ không xem trang gốc, nên phạt cả chi tiết đúng nằm ngoài đáp án (q13, q17).
   - Judge và generator cùng là `gpt-5-mini`, nên dễ ưu ái cách diễn đạt giống mình. Lỗi chung của model (ví dụ bỏ qua mâu thuẫn ở q11) cũng không bị judge phát hiện.
   - Lỗi parse bị tính thành điểm 0. Chỉ riêng q19 sửa lại thì hybrid lên 96%, cao hơn flat (94%). Thứ hạng giữa các hệ thống tốt nhất vì vậy nằm trong sai số của judge.

**Giới hạn của kết quả:**
- Chỉ có 25 câu, mỗi loại chỉ 1–4 câu (conflict n=1). Một câu đổi điểm làm accuracy đổi 2–4 điểm %, riêng theo loại có thể đổi 25–50 điểm %.
- Chỉ chạy một lần, cache giữ cố định kết quả nên không đo được phương sai.
- Judge cùng model và chưa kiểm chứng (2/5 đồng ý), chi phí judge không được tính.
- Giá token lấy theo `PRICE_*` trong `.env` (0.25/2 và 0.05/0.4 USD cho mỗi 1M token, khớp bảng giá gpt-5-mini/nano tại thời điểm chạy). Latency của cache hit là latency gốc được phát lại.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (heading chunks + BM25 có breadcrumb và tách camelCase)** làm mặc định, kèm **bước lint mâu thuẫn của wiki chạy offline** để sửa tài liệu."*

Flat đạt accuracy cao nhất (94%), rẻ nhất trên mỗi câu đúng (0.00166 USD), không tốn chi phí index, và thắng tuyệt đối ở single_hop, nhóm chiếm 13/25 câu. Graph chỉ có lợi rõ ở aggregation (q07: 1.0 so với 0.5), nhưng index tốn 0.88 USD và hơn 2.5 giờ LLM, và không bao giờ hoà vốn so với flat. Hybrid là lựa chọn thứ hai hợp lý nếu câu hỏi tổng hợp chiếm nhiều trong thực tế. Không nên dùng wiki để trả lời trực tiếp (52%, mất chi tiết), nhưng lint của nó là cách duy nhất bắt được mâu thuẫn q11 và 10 mâu thuẫn khác. Vì vậy nên dùng lint để sửa tài liệu gốc, hoặc chèn cảnh báo vào ngữ cảnh của flat. Agentic tốn thêm 24% chi phí và 47% latency mà không tăng accuracy trên corpus này.
