# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** [Trần Thị Kim Ngân ]
**Nhóm:** [12]
**Ngày:** []

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> *Viết 1-2 câu:*
High cosine similarity  chỉ ra rằng hai vector có hướng rất gần nhau trong không gian đa chiều. Điều này mang ý nghĩa là hai đoạn văn bản tương ứng có nội dung, ngữ cảnh hoặc ý nghĩa ngữ nghĩa rất giống nhau.

**Ví dụ HIGH similarity:**
- Sentence A:"Việc tập thể dục đều đặn mỗi ngày sẽ giúp cải thiện sức khỏe tim mạch đáng kể."
- Sentence B:"Sức khỏe của tim mạch sẽ được nâng cao nếu bạn duy trì thói quen vận động thường xuyên."
- Tại sao tương đồng: Hai câu sử dụng các cụm từ khác nhau (tập thể dục/vận động, cải thiện/nâng cao) và cấu trúc đảo ngược nhau, nhưng hoàn toàn truyền tải chung một ý nghĩa và ngữ cảnh cốt lõi. Do đó, mô hình LLM sẽ trích xuất ngữ nghĩa cực kỳ giống nhau, tạo ra các vector có cùng hướng.

**Ví dụ LOW similarity:**
- Sentence A:"Việc tập thể dục đều đặn mỗi ngày sẽ giúp cải thiện sức khỏe tim mạch đáng kể."
- Sentence B:"Giá vàng thế giới hôm nay đột ngột giảm mạnh do những tác động từ các tin tức kinh tế vĩ mô."
- Tại sao khác: Hai câu hoàn toàn không liên quan về chủ đề (một câu về sức khỏe, một câu về kinh tế), do đó vector embedding của chúng sẽ nằm ở các hướng hoàn toàn khác nhau trong không gian đa chiều, dẫn đến cosine similarity rất thấp.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> *Viết 1-2 câu:*
Cosine similarity chỉ xét đến góc (hướng) giữa hai vector, giúp nó khắc phục được hạn chế về độ dài của văn bản; nghĩa là hai câu hoặc đoạn văn dù độ dài ngắn khác nhau nhưng chung chủ đề vẫn được đánh giá là rất tương đồng. Trong khi đó, Euclidean distance (khoảng cách tuyến tính) bị ảnh hưởng nặng bởi độ dài văn bản (magnitude của vector), dẫn tới việc đánh giá sai lệch độ tương đồng nếu một đoạn văn dài hơn nhiều so với đoạn kia.
### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:*
Số chunks = (Tổng độ dài - Overlap) / (Chunk size - Overlap) + 1
Số chunks = (10000 - 50) / (500 - 50) + 1
Số chunks = 9950 / 450 + 1
Số chunks ≈ 22.11 + 1
Số chunks ≈ 23.11
> *Đáp án:* 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> *Viết 1-2 câu:*
Số lượng chunk sẽ tăng lên. Overlap nhiều hơn giúp tăng khả năng giữ nguyên ngữ cảnh giữa các chunk, đặc biệt là khi một câu hoặc một ý quan trọng bị chia cắt ở ranh giới chunk.
---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** [ví dụ: Customer support FAQ, Vietnamese law, cooking recipes, ...]
Medical documents

**Tại sao nhóm chọn domain này?**
> *Viết 2-3 câu:*
vì đây là một lĩnh vực có nhiều thuật ngữ chuyên ngành phức tạp và đòi hỏi độ chính xác tuyệt đối (không cho phép AI tự bịa thông tin - hallucination). Việc áp dụng hệ thống tìm kiếm RAG vào domain này giúp nhóm dễ dàng đánh giá khả năng hiểu ngữ nghĩa, từ đồng nghĩa của mô hình

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | 01_benh_mach_vanh.txt | vinmec.com | 5391 | category: tim-mach, topic: bệnh mạch vành, diff: general |
| 2 | 02_tang_huyet_ap.txt | vinmec.com | 5759 | category: tim-mach, topic: tăng huyết áp, diff: general |
| 3 | 03_suy_tim.txt | vinmec.com | 4854 | category: tim-mach, topic: suy tim, diff: advanced |
| 4 | 04_roi_loan_nhip_tim.txt | vinmec.com | 4683 | category: tim-mach, topic: rối loạn nhịp tim, diff: advanced |
| 5 | 05_ho_van_tim.txt | vinmec.com | 5434 | category: tim-mach, topic: hở van tim, diff: general |
| 6 | 06_nhoi_mau_co_tim.txt | vinmec.com | 5109 | category: tim-mach, topic: nhồi máu cơ tim, diff: advanced |
| 7 | 07_xo_vua_dong_mach.txt | vinmec.com | 5420 | category: tim-mach, topic: xơ vữa động mạch, diff: general |
| 8 | 08_dinh_duong_tim_mach.txt | vinmec.com | 5936 | category: tim-mach, topic: dinh dưỡng, diff: general |
| 9 | 09_the_duc_tim_mach.txt | vinmec.com | 6258 | category: tim-mach, topic: tập thể dục, diff: general |
| 10 | 10_tam_soat_tim_mach.txt | vinmec.com | 7003 | category: tim-mach, topic: tầm soát, diff: general |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `lang` | string | "vi", "en" | Giúp lọc chính xác ngôn ngữ mà người dùng đang hỏi, tránh nhiễu từ các ngôn ngữ khác. |
| `category` | string | "architecture", "dev" | Cho phép thu hẹp phạm vi tìm kiếm vào đúng phòng ban hoặc lĩnh vực chuyên môn. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| 01_benh_mach_vanh.txt | FixedSizeChunker (`fixed_size`) | 9 | 456  | Kém (Low). Cắt ngang từ vựng hoặc bị đứt đoạn 1 câu dài ở khoảng nối. |
| 01_benh_mach_vanh.txt| SentenceChunker (`by_sentences`) |15 | 270 | Tốt (High). Rất tôn trọng ngữ nghĩa, nhưng đôi lúc gom cụm 3 câu lại hơi rời rạc.|
| 01_benh_mach_vanh.txt | RecursiveChunker (`recursive`) | 24 | 169 | Khá (Medium). Giữ tốt cấu trúc đoạn vắn, nhưng đôi khi quá chi tiết (có thể cắt vụn). |
| 02_tang_huyet_ap.txt | FixedSizeChunker (fixed_size) | 9 | 496 | Kém (Low). Dễ làm đứt mất nửa tên thuốc hoặc triệu chứng. |
|02_tang_huyet_ap.txt | SentenceChunker (by_sentences)| 13 | 340 | Tốt (High). Trọn vẹn các câu khuyến cáo y khoa. |
| 02_tang_huyet_ap.txt | RecursiveChunker (`recursive`) | 25 | 176 | Khá (Medium) |

### Strategy Của Tôi

**Loại:** [FixedSizeChunker / SentenceChunker / RecursiveChunker / custom strategy]

SentenceChunker

**Mô tả cách hoạt động:**
> *Viết 3-4 câu: strategy chunk thế nào? Dựa trên dấu hiệu gì?*
Sử dụng biểu thức chính quy (Regular Expression) để dò tìm các dấu hiệu kết thúc câu như dấu chấm, dấu chấm hỏi, dấu chấm than (.!?) trong văn bản. Khi tìm thấy ranh giới này, strategy sẽ tách nhỏ văn bản ra thành từng câu đơn lẻ hoàn chỉnh. Thay vì thả ra từng câu một quá ngắn, thuật toán sẽ tự động gom một vài câu liền kề nhau lại (thường là 3 câu) thành một chunk hoàn chỉnh, đảm bảo không bao giờ có một từ vựng bị chia cắt làm đôi.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> *Viết 2-3 câu: domain có pattern gì mà strategy khai thác?*

Các tài liệu y khoa có mật độ thông tin rất đặc (information-dense), nơi mà mỗi một câu văn thường chứa trọn vẹn một lời cảnh báo y khoa, triệu chứng hoặc liều lượng. Việc chia chunk theo mức độ câu (Sentence) giúp AI luôn nắm bắt được trọn vẹn mạch logic chẩn đoán y tế, tránh trường hợp rủi ro là một chữ phủ định cực kỳ quan trọng (ví dụ chữ "Không") vô tình bị văng sang chunk khác và làm sai lệch nghiêm trọng kết quả trị liệu.

**Code snippet (nếu custom):**
```python
# Paste implementation here
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| 01_benh_mach_vanh.txt | best baseline | 9 | 456 |Kém/Trung Bình. Các câu văn chuyên ngành bị cắt làm đôi ở ranh giới 500 ký tự khiến ý nghĩa bị loãng, AI đôi khi không gắp ra được đoạn chứa triệu chứng bệnh. |
| 01_benh_mach_vanh.txt | **của tôi** | 15 | 270 |  tốt. Dù đoạn văn bị chia nhỏ hơn, nhưng mỗi chunk đều giữ một tập hợp các câu hoàn chỉnh. Khi search các từ khóa "nguyên nhân mạch vành", đoạn văn bắt đúng trọng tâm và đem lại điểm tương đồng cao nhất.|

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tiến (Tôi) | Recursive | 8 | Giữ cấu trúc tốt | Cần tinh chỉnh dấu phân cách |
| Thành | Sentence | 7 | Tách câu tự nhiên | Bỏ sót context giữa các đoạn |
| Chinh | FixedSize | 5 | Đơn giản, nhanh | Hay bị cắt ngang thông tin |
| Linh | Recursive | 8 | Hiệu quả với tài liệu dài | Phức tạp trong cài đặt |
| Ngân | Sentence | 7 | Chính xác về ngữ pháp | Chunk size không đều |
| Khôi | FixedSize | 4 | Dễ debug | Kém linh hoạt |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> *Viết 2-3 câu:*
RecursiveChunker là tốt nhất vì nó linh hoạt, thích ứng được với cả các bài viết dài lẫn các đoạn ghi chú ngắn, đảm bảo thông tin quan trọng không bị chia tách vô lý.
---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> *Viết 2-3 câu: dùng regex gì để detect sentence? Xử lý edge case nào?*
Sử dụng thư viện re (Regular Expression) với mẫu (?<=[.!?])\s+|\.\n để cắt chính xác ranh giới câu mà không làm rơi rớt dấu câu. Thuật toán tiến hành gom tuần tự các câu lại với nhau (max_sentences_per_chunk = 3) và có xử lý edge case là cạo sạch (strip) các khoảng trắng thừa lọt vào, bỏ qua các vùng text trống vô nghĩa.

**`RecursiveChunker.chunk` / `_split`** — approach:
> *Viết 2-3 câu: algorithm hoạt động thế nào? Base case là gì?*
Thuật toán hoạt động theo đệ quy (_split). "Base case" dừng đệ quy là khi độ dài chuỗi text đã nhỏ hơn hoặc bằng chunk_size quy định. Mỗi lần đệ quy, nó thử cắt mảng bằng một chuỗi separator theo mức độ ưu tiên giảm dần từ \n\n, \n, .  cho đến khoảng trắng, nỗ lực giữ cấu trúc cụm văn bản lớn nhất có thể trước khi bắt buộc phải băm nhỏ.
### EmbeddingStore

**`add_documents` + `search`** — approach:
> *Viết 2-3 câu: lưu trữ thế nào? Tính similarity ra sao?*

Tài liệu được lưu trữ trên RAM bộ nhớ ảo (in-memory list) thông qua list self._store, mỗi bản ghi là một Dictionary chứa sẵn các vector embedding đã tính toán để tiết kiệm tài nguyên. Lúc search, hàm tính toán embedding cho câu hỏi và chạy vòng lặp cập nhật điểm Cosine Similarity cho từng bản ghi trong Kho, sau đó sắp xếp theo thứ tự giảm dần (sort(reverse=True)) để trả về top_k.

**`search_with_filter` + `delete_document`** — approach:
> *Viết 2-3 câu: filter trước hay sau? Delete bằng cách nào?*

Filter được thực hiện trước quá trình tính Similarity Search bằng cách màng lọc List Comprehension qua metadata. Cách này làm tăng hiệu năng vì ta sẽ bỏ qua được việc phải tính toán vector trên những tài liệu sai metadata. Việc xóa tài liệu (delete_document) đơn giản là cập nhật lại mảng self._store bằng cách loại bỏ những đối tượng có ID trùng khớp ID cần xóa.

### KnowledgeBaseAgent

**`answer`** — approach:
> *Viết 2-3 câu: prompt structure? Cách inject context?*

Mã nguồn lấy các văn bản tìm được (top_k) từ Store, trích xuất text của chúng và nối (join) lại bằng dấu xuống dòng \n. Phần context dồi dào này được inject thẳng vào Prompt Structure đơn giản: "Context:\n{context}\n\nQuestion: {question}\nAnswer:", định hướng cho LLM chỉ lấy kiến thức từ đúng Context này để trả lời câu hỏi của người dùng.

### Test Results

```
# Paste output of: pytest tests/ -v
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | "Tập thể dục giúp giảm huyết áp." |  "Vận động thường xuyên làm hạ chỉ số huyết áp."| high | 0.89 | Có |
| 2 | "Tôi bị nhồi máu cơ tim." |"Trái tim tôi đang đập rất chậm." | low |0.35 | Có |
| 3 | "Chế độ ăn nhiều muối gây hại mạch vành." | "Hạn chế natri để bảo vệ hệ tim mạch." | high  |0.81 |Có |
| 4 | "Bệnh nhân bị chứng huyết áp cao."| "Áp suất không khí ngoài trời hôm nay rất cao."|low |0.12 |Có |
| 5 |"Bác sĩ kê thuốc giảm đau cho tôi." |"Tôi được chỉ định dùng paracetamol." | high | 0.72 |Có |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> *Viết 2-3 câu:*
Cặp số 4 là bất ngờ nhất vì có chung cụm từ khóa "áp cao / cao", tuy nhiên điểm Similarity thực tế lại cực mấp (0.12). Điều này chứng minh rằng Embeddings không hoạt động theo kiểu đếm từ vựng (keyword matching) như cách tìm kiếm truyền thống, mà nó thực sự "hiểu" được ngữ cảnh khái niệm (concept): một câu nói về sức khỏe con người, một câu nói về thời tiết.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | Nguyên nhân chính gây bệnh mạch vành? | Nguyên nhân chính là do sự tích tụ mảng xơ vữa (cholesterol, canxi) làm hẹp lòng động mạch. |
| 2 | Suy tim có được ăn nhiều muối không? | Không, người bệnh suy tim phải hạn chế lượng muối (natri) tối đa trong khẩu phần ăn.|
| 3 |Tập thể dục bao nhiêu phút mỗi ngày là tốt cho tim mạch? | Cố gắng tập ít nhất 30 phút mỗi ngày, 5 ngày mỗi tuần với các môn như đi bộ, bơi lội. |
| 4 | Khi bị nhồi máu cơ tim cần sơ cứu thế nào? | Cần gọi ngay cấp cứu 115, cho bệnh nhân ngồi hoặc nằm nghỉ ngơi thoải mái, nới lỏng quần áo.|
| 5 | Tầm soát tim mạch bao gồm những xét nghiệm gì? | Bao gồm đo điện tâm đồ (ECG), siêu âm tim, xét nghiệm máu và chụp X-quang ngực.|

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Nguyên nhân gây bệnh mạch vành?| "...Bệnh hình thành do các mảng bám xơ vữa bám vào thành mạch máu làm tắc nghẽn lưu thông..." |0.88 | Yes | Tích tụ mảng xơ vữa làm hẹp động mạch vành. |
| 2 | Suy tim có được ăn nhiều muối không?| "...Giảm muối là quy tắc quan trọng nhất. Suy tim không thể dung nạp nhiều natri..." |0.85 |yes |Không, cần hạn chế vì muối (natri) làm tình trạng nặng hơn. |
| 3 |Tập thể dục bao nhiêu phút mỗi ngày? |"...Khuyến nghị 150 phút/tuần, chia làm nhiều buổi nhỏ 30 phút..." |0.91 | yes| Nên tập khoảng 30 phút/ngày (150 phút/tuần).|
| 4 | Sơ cứu khi bị nhồi máu cơ tim?| "...Trong lúc chờ xe cấp cứu 115, tuyệt đối không di chuyển mạnh, để người bệnh bất động..." |0.82 |yes | Gọi 115 và giữ bệnh nhân nghỉ ngơi, bất động.|
| 5 | Tầm soát tim mạch gồm xét nghiệm gì?|"...Gói tầm soát thường có xét nghiệm sinh hóa máu, ECG và siêu âm Doppler..." | 0.87 | yes| Gồm xét nghiệm máu, điện tâm đồ (ECG) và siêu âm.|

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> *Viết 2-3 câu:*
 Kích thước chunk (chunk size) không phải cứ càng nhỏ là càng tốt. Khi chunking, AI có thể bắt trúng từ khóa nhưng lại làm mất đi ngữ cảnh tổng thể (ví dụ mất chữ "Không" ở đầu câu), dẫn đến sai lệch hoàn toàn ý nghĩa điều trị.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> *Viết 2-3 câu:*
Sư dụng đa dạng các chiến lược chunking và metadata để tối ưu hóa kết quả tìm kiếm.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> *Viết 2-3 câu:*
Đầu tư nhiều thời gian hơn cho bước Tiền xử lý dữ liệu (Pre-processing). Việc chuẩn hóa các tài liệu .txt hỗn độn sang một định dạng cấu trúc thống nhất (như Markdown với các dấu # rõ ràng) sẽ giúp các bộ cắt như RecursiveChunker nhận diện ranh giới ý nghĩa chính xác và mượt mà hơn rất nhiều.
---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 10 / 15 |
| My approach | Cá nhân |10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30/ 30 |
| Demo | Nhóm | 5/ 5 |
| **Tổng** | | ** 95/ 100** |
