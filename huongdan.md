# TÀI LIỆU GIẢI MÃ TƯ DUY DEEP LEARNING & KIẾN TRÚC THỰC NGHIỆM
**Đề tài:** Phân loại văn bản tiếng Việt với PhoBERT, Supervised Contrastive Learning (SCL) và BPB-SCL (Prototypes, Balanced SCL, Background-Aware SCL)

---

## PHẦN 1: BỨC TRANH TỔNG THỂ & TƯ DUY DEEP LEARNING

### 1.1. Câu chuyện tiến hóa của bài toán: Tại sao phải đi qua từng bước?

Một đồ án Deep Learning thuyết phục không phải là đồ án "đập ngay mô hình phức tạp nhất vào rồi báo điểm", mà là một chuỗi thí nghiệm có kiểm soát — mỗi bước ra đời để giải quyết chính xác một **"nỗi đau" hình học (geometric bottleneck)** của bước trước đó trên không gian vector biểu diễn (embedding space).

Hãy tưởng tượng mỗi câu văn sau khi mã hóa là một điểm trong không gian nhiều chiều. Mục tiêu tối thượng của bài toán phân loại là: **các câu cùng nhãn nằm gần nhau thành cụm gọn gàng, còn các cụm khác nhãn cách xa nhau rõ rệt** để bộ phân loại dễ dàng vẽ ranh giới quyết định (decision boundary).

#### Bước 1: `TF-IDF + SVM` (`src/baseline_ml.py`) — Mốc chuẩn học máy cổ điển
* **Cách hoạt động:** Biểu diễn văn bản bằng tần suất n-gram ký tự (`char_wb`, độ dài 2–5) và tìm siêu phẳng lề cực đại bằng `LinearSVC(class_weight="balanced")`.
* **Giá trị:** Nhanh, nhẹ, miễn nhiễm tương đối với lỗi chính tả tiếng Việt nhờ n-gram ký tự; đóng vai trò "vạch xuất phát" để chứng minh Deep Learning thực sự mang lại giá trị vượt trội.
* **Nỗi đau:** Không gian biểu diễn cực kỳ thưa (sparse) và chỉ nắm bắt khớp từ bề mặt. Nó không hiểu ngữ cảnh, cấu trúc phủ định (*"tưởng không hay mà hay không tưởng"*), từ đồng nghĩa hay sắc thái mỉa mai.

#### Bước 2: `PhoBERT + CE` (Preset `ce`) — Sức mạnh của Pretrained Transformer
* **Cách hoạt động:** Dùng `vinai/phobert-base` đọc toàn bộ câu bằng cơ chế Self-Attention để rút trích vector ngữ nghĩa đặc (dense embedding) $h \in \mathbb{R}^{768}$, sau đó đưa qua một lớp tuyến tính `classifier` và tối ưu bằng hàm mất mát Cross-Entropy (CE) có trọng số lớp (`class_weight=True`).
* **Nỗi đau của CE thuần:**
  * CE chỉ quan tâm đến việc đẩy xác suất lớp đúng tiến tới 1 — tức là chỉ cần điểm dữ liệu nằm **đúng phía của siêu phẳng phân cách**, bất kể nó nằm sát mép ranh giới hay cách xa ranh giới.
  * Hệ quả hình học: các cụm lớp thường bị loãng, biên an toàn (margin) hẹp. Khi gặp dữ liệu ít mẫu, nhiều nhiễu (như ViOCD chỉ có khoảng 548 câu dev/test) hoặc mất cân bằng nặng (lớp `neutral` rất ít trong UIT-VSFC), ranh giới quyết định dễ bị lệch và dễ quá khớp (overfitting).

#### Bước 3: `CE Multi-view` (Preset `ce_multiview`) — Thí nghiệm đối chứng khoa học (Control Experiment)
* **Cách hoạt động:** Vẫn chỉ dùng hàm CE (`alpha = 0.0`), nhưng mỗi câu trong batch được đưa qua mô hình **2 lần** (`num_views = 2`) với 2 mặt nạ Dropout ngẫu nhiên khác nhau.
* **Tại sao bước này cực kỳ quan trọng?** Khi bật SupCon ở Bước 4, ta bắt buộc phải tăng `num_views = 2` để mỗi câu có ít nhất một góc nhìn tương đồng (positive view) kiểu SimCSE. Nếu ta so thẳng `ce` (1 view) với `ce_scl` (2 view) và thấy điểm tăng, giảng viên chắc chắn sẽ chất vấn: *"Điểm tăng là nhờ SupCon hay chỉ nhờ hiệu ứng điều chuẩn (regularization) khi nhân đôi batch qua Dropout?"*
* **Nỗi đau được giải quyết:** `ce_multiview` tách bạch hoàn toàn tác dụng của Dropout regularization ra khỏi tác dụng thật sự của Contrastive Learning.

#### Bước 4: `CE + SupCon` (Preset `ce_scl`) — Định hình không gian biểu diễn trên mặt cầu
* **Cách hoạt động:** Tối ưu đồng thời hai mục tiêu:
  $$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{SupCon}}(z) + (1 - \alpha) \cdot \mathcal{L}_{\text{CE}}(\text{logits})$$
  Trong đó $z$ là vector đã đi qua mạng chiếu MLP (`projector`) và được chuẩn hóa L2 lên mặt cầu đơn vị. SupCon chủ động **kéo** mọi cặp câu cùng nhãn lại sát nhau và **đẩy** mọi cặp câu khác nhãn ra xa nhau.
* **3 "nỗi đau" mới của SupCon thuần trên dữ liệu tiếng Việt mất cân bằng:**
  1. **Lớp hiếm thiếu cặp positive trong mini-batch:** Với `batch_size = 32`, một lớp chiếm tỷ lệ nhỏ (như `neutral` trong UIT-VSFC) thường chỉ xuất hiện **0 hoặc 1 câu** trong một batch. Khi chỉ có 1 câu, nó chỉ kéo được với chính bản sao Dropout của nó (không có tương tác chéo câu — cross-sentence positive), nên cụm của lớp hiếm không thể gom lại tốt.
  2. **Mất cân bằng ở mẫu số tương phản (Imbalanced Denominator):** Trong công thức softmax của SupCon, mẫu số cộng dồn độ tương đồng của tất cả các mẫu khác trong batch. Nếu lớp đa số có 20 câu còn lớp hiếm có 2 câu, lực đẩy (gradient) ở mẫu số sẽ bị lớp đa số thống trị áp đảo, bóp nghẹt không gian của lớp hiếm.
  3. **Hội chứng "ép co cụm" lớp nền/hỗn tạp (Background / Neutral / Other):** Các lớp như `neutral` (VSFC), `other` (VSMEC) hay `clean` (ViHSD) thực chất là "túi gom rác ngữ nghĩa" chứa hàng trăm chủ đề rời rạc không mang sắc thái đồng nhất. Nếu SupCon ép mọi câu `neutral` co chặt về cùng một điểm trên mặt cầu, mô hình sẽ phải vứt bỏ thông tin ngữ nghĩa đa dạng của chúng (feature collapse), kéo theo giảm chất lượng biểu diễn toàn cục.

#### Bước 5: `BPB-SCL` (Preset `ce_scl_full`) — Ba mảnh ghép giải quyết triệt để 3 nỗi đau
* **P — Learnable Class Prototypes (`use_prototypes=True`):** Khởi tạo $K$ vector "tâm cụm" học được trên mặt cầu đơn vị (khởi tạo trực giao) và ghép trực tiếp vào tập ứng viên (candidates) của SupCon. Dù lớp hiếm chỉ có duy nhất 1 câu trong mini-batch, câu đó **luôn có tâm cụm của lớp mình** làm positive để kéo về, đồng thời các lớp khác luôn có tâm cụm này làm điểm tựa để đẩy ra.
* **B — Balanced SCL (`scl_balanced=True`):** Chia trọng số từng nhóm trong mẫu số cho kích thước của nhóm đó (nhóm positive chia cho $|P(i)|$, mỗi lớp negative $c$ chia cho $|N_c(i)|$). Nhờ vậy, mỗi lớp chỉ đóng góp trọng số ngang nhau ở mẫu số, bất kể tần suất xuất hiện trong batch nhiều hay ít.
* **B — Background-Aware SCL (`bg_aware=True`):** Với lớp nền (`bg_label`, ví dụ `neutral` ở VSFC), ta nới lỏng ràng buộc: mẫu lớp nền **chỉ kéo gần với chính view Dropout của nó** (như học tự giám sát SimCSE), tuyệt đối không ép các câu nền khác nhau phải dính vào nhau và loại bỏ prototype của lớp nền. Tuy nhiên, các câu lớp nền **vẫn đóng vai trò negative** để đẩy các lớp mục tiêu (`negative`, `positive`) ra xa khỏi vùng trung tính.

> 💡 **Bản chất Deep Learning:** Chuỗi thí nghiệm đi từ *học phân tách bề mặt* (SVM) $\rightarrow$ *học ranh giới sâu* (CE) $\rightarrow$ *kiểm chứng nhiễu Dropout* (CE Multi-view) $\rightarrow$ *học hình học cụm* (SupCon) $\rightarrow$ *học hình học cụm có ý thức về phân bố đuôi dài và cấu trúc ngữ nghĩa của lớp nền* (BPB-SCL).

---

### 1.2. Sơ đồ đường đi của 1 batch dữ liệu (End-to-End Tensor Flow)

Giả sử ta có một batch gốc gồm $B$ câu (ví dụ $B = 32$), trong đó có câu mẫu: *"Giảng viên dạy rất dễ hiểu!"* (nhãn `2` — `positive`), chạy cấu hình `ce_scl_full` trên PhoBERT (`V = 2`, $d = 768$, $D = 128$, $C = 3$ lớp với `bg_label = 1`).

```text
[1] DỮ LIỆU THÔ (data/raw/vsfc/*.parquet)
    Câu mẫu: "Giảng viên dạy rất dễ hiểu!!!"   | label = 2 ("positive")
         │
         ▼  src/preprocess.py :: clean_text() + segment(underthesea)
[2] CSV CHUẨN (data/processed/vsfc/{train,dev,test}.csv + meta.json)
    text     = "Giảng viên dạy rất dễ hiểu!"
    text_seg = "Giảng_viên dạy rất dễ_hiểu !"  (nối âm tiết từ ghép cho PhoBERT)
         │
         ▼  src/data.py :: build_dataloaders() + make_collate_fn()
            (Dynamic padding theo câu dài nhất T trong batch, T <= max_length)
[3] BATCH GỐC TỪ DATALOADER
    input_ids      : [B, T]      (int64)
    attention_mask : [B, T]      (int64: 1 là token thật, 0 là [PAD])
    labels         : [B]         (int64)
    idx            : [B]         (int64: chỉ số dòng của câu gốc)
         │
         ▼  src/train.py :: make_views(batch, num_views=V)
            (Nhân bản bố cục view-major: ghép toàn bộ View 1 rồi tới View 2)
[4] BATCH ĐA GÓC NHÌN (Đặt N = V * B)
    input_ids      : [V*B, T]
    attention_mask : [V*B, T]
    labels         : [V*B]
    sample_ids     : [V*B]       (vẫn giữ nguyên idx câu gốc cho cả 2 view)
         │
         ▼  src/model.py :: SCLClassifier.forward()  [chế độ model.train(), autocast fp16]
            ├─ PhoBERT Encoder (add_pooling_layer=False)
            │      └─> last_hidden_state : [V*B, T, d]   (d = 768)
            ├─ pool() ("cls" lấy token <s>, hoặc "mean" có che attention_mask)
            │      └─> h : [V*B, d]
            │
            ├───► Nhánh Phân Loại (Classifier Head):
            │     dropout(h) -> Linear(d, C)
            │      └─> logits : [V*B, C]
            │
            ├───► Nhánh Tương Phản (Projection Head):
            │     MLP(Linear(d,d) -> ReLU -> Linear(d,D)) -> F.normalize(fp32)
            │      └─> z : [V*B, D]      (D = 128, ||z_i||_2 = 1)
            │
            └───► Tâm Cụm Học Được (Learnable Prototypes):
                  get_prototypes() -> F.normalize(fp32)
                   └─> proto : [K, D]    (K = C = 3, ||p_k||_2 = 1)
         │
         ▼  src/losses.py
            ├─ (Trong autocast fp16, ép fp32 trong hàm) ce_loss(logits, labels, class_weights)
            │      └─> ce : scalar []
            │
            └─ (NGOÀI autocast, thuần fp32) supcon_loss(z, labels, prototypes, bg_label, balanced)
                   ├─ Lọc bỏ prototype của bg_label -> còn K_keep = 2 tâm cụm
                   ├─ Ghép ứng viên: cand_z = cat([z, proto_keep]) -> [M, D]  (M = N + K_keep)
                   ├─ Ma trận tương đồng: sim = (z @ cand_z.T) / tau -> [N, M]
                   ├─ Trừ max ổn định số & áp mặt nạ (self_mask, pos_mask, neg_mask) [N, M]
                   ├─ Chuẩn hóa mẫu số Balanced: sim_den = sim - log(cand_counts) -> log_den [N]
                   ├─ log_prob = sim - log_den[:, None] -> [N, M]
                   └─ Gộp theo positive & trung bình trên neo hợp lệ -> scl : scalar []
         │
         ▼  src/train.py :: train_one_epoch()
[5] TỔNG HỢP LOSS & CẬP NHẬT TRỌNG SỐ
    loss = alpha * scl + (1 - alpha) * ce  -> scalar []
    scaler.scale(loss).backward() -> scaler.unscale_(optimizer)
    -> clip_grad_norm_(1.0) -> scaler.step(optimizer) -> scaler.update() -> scheduler.step()
         │
         ▼  src/train.py :: evaluate() / evaluate_final()  [model.eval(), không nhân view]
[6] SUY LUẬN & GHI KẾT QUẢ (src/results.py)
    dev/test batch [2*B, T] -> model() -> logits [N_eval, C], h [N_eval, d], z [N_eval, D]
    ├─ compute_metrics()  -> macro_f1, accuracy, per_class_f1, confusion_matrix
    ├─ embedding_stats()  -> cos_same, cos_diff, cos_gap trên cả h và z
    └─ Lưu đĩa: results/summary.csv, history.csv, runs/<run_id>/{preds_*.csv, embeddings_*.npz}
```

---

### 1.3. Bản đồ 12 file & Cổng mở rộng cho các cải tiến sau

#### Bảng phân vai 12 file mã nguồn

| Nhóm | File | Trách nhiệm chính | Mức ưu tiên ôn môn DL |
| :--- | :--- | :--- | :---: |
| **`src/`** | `src/model.py` | Định nghĩa kiến trúc `SCLClassifier`: Encoder, Pooling (`cls`/`mean`), Classifier head, Projector MLP, Learnable Prototypes. | **Rất cao (Cốt lõi)** |
| **`src/`** | `src/losses.py` | Cài đặt `ce_loss`, `supcon_loss` (tích hợp đủ 3 cơ chế BPB-SCL + 3 dạng `out`/`in`/`neg_only`) và bộ kiểm thử toán học `self_test`. | **Rất cao (Cốt lõi)** |
| **`src/`** | `src/train.py` | Vòng lặp huấn luyện, tạo đa góc nhìn (`make_views`), Mixed Precision (`autocast`/`GradScaler`), AdamW + Warmup, Early Stopping và đánh giá cuối. | **Rất cao (Cốt lõi)** |
| **`src/`** | `src/data.py` | Đọc CSV, tự chọn cột tách từ theo backbone, Dynamic Padding (`make_collate_fn`), tính `class_weights`, `BalancedBatchSampler` và thống kê độ dài token. | **Cao** |
| **`src/`** | `src/config.py` | Quản lý tập trung mọi siêu tham số (`Config`), 12 `PRESETS` thực nghiệm, kiểm tra ràng buộc (`validate`) và sinh `run_id` tự động. | **Cao** |
| **`src/`** | `src/results.py` | Tính metric phân loại (`macro_f1`, `confusion_matrix`), đo chất lượng hình học không gian vector (`cos_same`, `cos_diff`, `cos_gap`), ghi file nguyên tử. | **Trung bình - Cao** |
| **`src/`** | `src/preprocess.py` | Chuẩn hóa text tiếng Việt, tách từ (`underthesea`/`vncorenlp`), báo cáo trùng lặp giữa các split (`leakage_report`), xuất CSV chuẩn + `meta.json`. | **Trung bình** |
| **`src/`** | `src/baseline_ml.py` | Chạy mốc đối chứng TF-IDF ký tự + Linear SVM, chọn tham số `C` trên tập dev và lưu kết quả theo đúng schema của DL. | **Trung bình** |
| **`tools/`** | `tools/run_experiments.py` | Tự động hóa toàn bộ danh sách thí nghiệm chính thức theo 3 nhóm (`main`, `batch`, `ablation`) và nhiều seed. | **Thấp - Trung bình** |
| **`tools/`** | `tools/tune.py` | Dò lưới (`alpha`, `tau`) cho `ce_scl` chỉ trên tập `dev` (`eval_test=false`), gom trung bình theo seed ra `tuning.csv`. | **Thấp - Trung bình** |
| **`tools/`** | `tools/smoke_test.py` | Tạo dữ liệu giả và mô hình RoBERTa tí hon (1 layer, `hidden_size=32`) chạy offline toàn bộ ống dẫn để bắt lỗi trước khi lên GPU. | **Thấp** |
| **`tools/`** | `tools/download_data.py` | Tải dữ liệu thô dạng `.parquet` từ HuggingFace Hub (`uitnlp/vietnamese_students_feedback`, `tarudesu/ViOCD`). | **Thấp** |

#### Các "điểm cắm mở rộng" (Extension Hooks) đã thiết kế sẵn

Khung thực nghiệm này được viết rất gọn theo hướng mô-đun hóa để bạn dễ dàng nâng cấp trong các giai đoạn tiếp theo mà không phải đập đi xây lại:

1. **Thay chiến lược tạo góc nhìn (Data Augmentation) tại `make_views()` (`src/train.py`):** Hiện tại đang dùng Dropout view kiểu SimCSE (`repeat(num_views, 1)`). Chỉ cần sửa đúng hàm này để truyền vào câu đã tăng cường văn bản (back-translation, synonym replacement, token cutoff/masking) là toàn bộ ống dẫn phía sau giữ nguyên.
2. **Đổi backbone không cần tách từ tại `SEGMENTED_BACKBONE_HINTS` (`src/data.py`):** Mảng hằng `("phobert",)` điều khiển `needs_word_segmentation()`. Khi bạn đổi sang `--backbone uitnlp/visobert` hay `xlm-roberta-base`, `resolve_text_col()` tự động chuyển từ `text_seg` sang `text` thô.
3. **Mở rộng bộ dữ liệu mới tại `DATASET_SPECS` & `LOADERS` (`src/preprocess.py`):** Đã cài sẵn cấu hình và loader cho **UIT-VSMEC** (7 cảm xúc, `bg_label="other"`) và **ViHSD** (3 mức thù ghét, `bg_label="clean"`), ngoài VSFC và ViOCD. Cũng đã đăng ký sẵn `SEGMENTERS` gồm `underthesea`, `vncorenlp` và `whitespace`.
4. **Thử nghiệm lấy mẫu cân bằng batch tại `BalancedBatchSampler` (`src/data.py`):** Chỉ cần truyền `--sampler balanced --classes_per_batch K --samples_per_class M` (với điều kiện $B = K \times M$) để ép mọi mini-batch đều có đủ các lớp hiếm.
5. **Đóng băng encoder (Linear Probing / Feature Extraction) tại `freeze_encoder` (`src/config.py`, `src/model.py`):** Bật `--freeze_encoder true` để giữ nguyên trọng số PhoBERT, chỉ huấn luyện `classifier`, `projector` và `prototypes` (`build_optimizer` đã tự lọc `p.requires_grad`).
6. **Thêm thí nghiệm mới tại `PRESETS` (`src/config.py`):** Chỉ cần thêm một dòng dictionary vào `PRESETS`; hệ thống `parse_args`, `tag` và `run_id` sẽ tự động quản lý tên run, chống ghi đè kết quả cũ.
7. **Thử nghiệm hình học đầu ra qua các cờ kiến trúc:** Có sẵn các công tắc `--pooling {cls,mean}`, `--feature_mode {proj_head,pooled,logits}`, `--scl_form {out,in,neg_only}` và `--l2_logits_ce true`.

---

## PHẦN 2: GIẢI PHẪU SÂU 3 FILE CỐT LÕI DEEP LEARNING

### 2.1. `src/model.py` — Kiến trúc mạng hai nhánh & Tâm cụm trên mặt cầu

#### (a) Tư duy thiết kế & Vai trò trong mạng học sâu
Hãy hình dung `SCLClassifier` như một thân cây (backbone PhoBERT) chia thành hai cành:
* **Thân cây (`encoder` + `pool`):** Đọc câu văn và chưng cất toàn bộ thông tin ngữ nghĩa vào một vector đại diện duy nhất $h \in \mathbb{R}^d$.
* **Cành phân loại (`dropout` + `classifier`):** Dùng $h$ để dự đoán nhãn trực tiếp qua `logits`. Đây là cành duy nhất quyết định nhãn dự đoán khi triển khai thực tế.
* **Cành tương phản (`projector` + chuẩn hóa L2):** Chiếu $h$ sang một không gian cầu đơn vị (unit hypersphere) $D$ chiều (vector $z$) để tối ưu hàm mất mát tương phản SupCon. Đi kèm trên mặt cầu này là các **tâm cụm học được (`prototypes`)** đóng vai trò như những "ngọn hải đăng" cố định hướng gom cụm cho từng lớp.

#### (b) Bảng tóm tắt toàn bộ Class / Hàm trong `src/model.py`

| Tên | Input (kèm shape) | Output (kèm shape) | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `SCLClassifier.__init__` | `cfg: Config`, `num_labels: int` ($C$) | Instance của `nn.Module` | Khởi tạo PhoBERT encoder (tắt pooler), đóng băng encoder nếu `freeze_encoder=True`, khởi tạo `dropout`, `classifier`, `projector` (nếu cần) và `prototypes` (nếu bật). |
| `SCLClassifier.get_prototypes` | *(không có)* | `(proto [K, D], labels [K])` hoặc `(None, None)` | Trả về các vector tâm cụm đã chuẩn hóa L2 ở `float32` cùng mảng nhãn `[0, 1, ..., K-1]` trên đúng thiết bị GPU/CPU. |
| `SCLClassifier.pool` | `hidden [B, T, d]`, `attention_mask [B, T]` | `h [B, d]` | Gộp chuỗi vector theo chiều thời gian $T$ thành 1 vector câu duy nhất theo chế độ `cls` hoặc `mean` (có che padding). |
| `SCLClassifier.forward` | `input_ids [B, T]`, `attention_mask [B, T]` | `dict`: `{"h": [B, d], "logits": [B, C], "z": [B, D]}` | Lan truyền xuôi tạo biểu diễn câu $h$, điểm số phân loại `logits`, và biểu diễn tương phản $z$ đã chuẩn hóa L2 ở `float32`. |
| `count_params` | `model: nn.Module` | `int` | Đếm tổng số tham số của mô hình để ghi nhận vào `summary.csv`. |

*(Lưu ý: Trong lúc huấn luyện có nhân view, kích thước batch đi vào `forward` thực tế là $N = V \times B$).*

#### (c) Giải mã các kỹ thuật Deep Learning / PyTorch tinh tế

**1. Tại sao phải đặt `add_pooling_layer=False` cho RoBERTa / PhoBERT?**
* Ở BERT gốc, HuggingFace gắn thêm một lớp `pooler` gồm `Linear(d, d) + Tanh` lên trên token `[CLS]` vì BERT được tiền huấn luyện với tác vụ Next Sentence Prediction (NSP).
* RoBERTa và PhoBERT **đã bỏ hoàn toàn tác vụ NSP** khi tiền huấn luyện. Do đó, nếu không đặt `add_pooling_layer=False`, lớp `pooler` đi kèm sẽ chứa trọng số khởi tạo ngẫu nhiên (chưa được học), lại ép thêm hàm phi tuyến `Tanh` làm méo phân bố đặc trưng, đồng thời tạo ra các tham số dư thừa không bao giờ nhận gradient nếu ta chỉ lấy `last_hidden_state`.
* Việc tắt `add_pooling_layer=False` giúp loại bỏ tham số thừa, tiết kiệm bộ nhớ và đảm bảo mọi tham số khai báo trong encoder đều thực sự tham gia học.

**2. So sánh `cls` pooling vs `mean` pooling có che `attention_mask`**
* **`cls` pooling (`hidden[:, 0]`):** Lấy trực tiếp vector của token mở đầu câu `<s>` (vị trí 0). Ưu điểm là cực kỳ đơn giản, khớp với thiết kế phân loại chuẩn của BERT/RoBERTa. Nhược điểm là toàn bộ ngữ nghĩa câu dài phải nén vào một token duy nhất.
* **`mean` pooling có che `attention_mask`:**
  ```python
  mask = attention_mask.unsqueeze(-1).to(hidden.dtype)      # [B, T, 1]
  return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
  ```
  * *Tại sao không dùng `hidden.mean(dim=1)`?* Vì các câu trong cùng một batch có độ dài khác nhau nên câu ngắn bị chèn thêm các token `[PAD]` ở cuối. Nếu lấy trung bình cả chuỗi, các vector `[PAD]` sẽ pha loãng ngữ nghĩa của câu ngắn.
  * *Chi tiết tinh tế:* `mask` được mở rộng thành `[B, T, 1]` để nhân phát sóng (broadcast) với `[B, T, d]`, ép kiểu `.to(hidden.dtype)` để khớp hoàn toàn khi chạy Mixed Precision (`fp16`), và dùng `.clamp(min=1e-9)` ở mẫu số để bảo vệ an toàn tuyệt đối khỏi lỗi chia cho 0 nếu gặp chuỗi lỗi toàn padding.

**3. Vai trò nhánh `projector` (MLP 2 tầng), lý do chỉ dùng khi train SCL & So sánh 3 `feature_mode`**
* **Cấu trúc:** `Linear(d, d) -> ReLU -> Linear(d, proj_dim)` (mặc định `768 -> 768 -> 128`).
* **Tại sao cần `projector` mà không tính SupCon thẳng lên $h$?** (Kế thừa trực giác kinh điển từ SimCLR và SupCon):
  * Hàm mất mát tương phản ép mô hình trở nên **bất biến mạnh** (strong invariance) với các biến đổi/nhiễu (như Dropout) và dồn mạnh các mẫu cùng nhãn về sát một hướng. Quá trình này có thể vô tình xóa bỏ một số thông tin tinh vi hữu ích cho phân loại ranh giới.
  * Nhánh `projector` đóng vai trò như một **"tầng đệm hấp thụ xung đột" (buffer)** giữa hai mục tiêu CE và SupCon: các áp lực hình học gắt nhất diễn ra trên $z$, còn biểu diễn $h$ ở phía trên vẫn giữ được độ giàu thông tin tổng quát cho `classifier`.
  * Khi suy luận thực tế (`evaluate`), quyết định dự đoán nhãn chỉ đi qua `classifier(h)`; nhánh `projector` không tham gia suy luận (trong `evaluate_final`, $z$ chỉ được xuất ra thêm khi `alpha > 0` để vẽ hình/đo độ gom cụm `cos_gap_z`). Lưu ý: nếu `alpha == 0`, code không khởi tạo `self.projector` (`self.projector = None`).
* **So sánh 3 chế độ `feature_mode`:**

| `feature_mode` | Không gian tính SupCon (`z`) | Chiều $D$ (`z_dim`) | Đặc điểm & Hệ quả Deep Learning |
| :--- | :--- | :---: | :--- |
| **`proj_head`** *(mặc định)* | `F.normalize(MLP(h))` | `128` (`proj_dim`) | Tách biệt tốt nhất giữa mục tiêu tương phản và mục tiêu phân loại; không gian 128 chiều gọn hơn để học cụm trên mặt cầu. |
| **`pooled`** | `F.normalize(h)` | `768` (`hidden_size`) | Ép trực tiếp cấu trúc cụm lên vector $h$ mà `classifier` dùng. Giảm số tham số nhưng dễ xảy ra xung đột gradient giữa CE và SupCon. |
| **`logits`** | `F.normalize(logits)` | $C$ (`num_labels`) | Tính SupCon ngay trên vector điểm phân loại đầu ra. Không gian cực thấp (chỉ 2 chiều ở ViOCD hoặc 3 chiều ở VSFC!) — dùng làm thí nghiệm ablation (`scl_logits`) để kiểm chứng liệu tách cụm trực tiếp ở tầng logits có bị "chật chội" so với `proj_head` hay không. |

**4. Khởi tạo trực giao `nn.init.orthogonal_` cho `self.prototypes` và chuẩn hóa L2 `F.normalize`**
* **Khởi tạo trực giao (`nn.init.orthogonal_(self.prototypes)`):**
  * `self.prototypes` là một `nn.Parameter` kích thước `[num_labels, z_dim]` (lưu ý `z_dim` tự co giãn theo `feature_mode`).
  * Thay vì khởi tạo ngẫu nhiên Gaussian (có thể khiến 2 tâm cụm ban đầu vô tình đứng rất gần nhau gây nhiễu lúc đầu huấn luyện), khởi tạo trực giao đảm bảo các vector tâm cụm ban đầu vuông góc từng đôi một ($\cos\theta = 0$): **cách đều nhau tuyệt đối và không thiên vị lớp nào** trước khi gradient bắt đầu dịch chuyển chúng.
* **Chuẩn hóa L2 lên mặt cầu đơn vị (`F.normalize(..., dim=1)`):**
  * Cả `z` trong `forward()` lẫn `proto` trong `get_prototypes()` đều được ép về `float32` rồi chia cho chuẩn Euclid $\|v\|_2$: $\hat{v} = \frac{v}{\|v\|_2}$.
  * **Lý do toán học:** Khi mọi vector có độ dài bằng 1, tích vô hướng $\hat{u}^\top \hat{v}$ chính xác bằng độ tương đồng cô-sin $\cos(\theta) \in [-1, 1]$. Nếu không chuẩn hóa L2, mô hình có thể "gian lận" bằng cách phóng to vô hạn độ dài vector $\|z\|_2 \to \infty$ để làm giảm loss thay vì thực sự xoay góc vector các lớp lại gần/ra xa nhau.

> 💡 **Bản chất Deep Learning:** Mọi phép toán trong SupCon là bài toán **hình học góc trên mặt cầu đơn vị $\mathbb{S}^{D-1}$**; độ dài vector bị triệt tiêu hoàn toàn bởi `F.normalize` để gradient tập trung 100% vào việc xoay hướng các cụm dữ liệu.

---

### 2.2. `src/losses.py` — Trái tim toán học của SupCon & BPB-SCL

#### (a) Tư duy thiết kế & Vai trò trong mạng học sâu
`src/losses.py` chứa toàn bộ toán học cốt lõi của đồ án. Thay vì viết 4 hàm loss rời rạc dễ trùng lặp code và sinh bug ngầm, tác giả hợp nhất toàn bộ **SupCon chuẩn** + **3 dạng công thức (`out`, `in`, `neg_only`)** + **trọng số lớp** + **3 cải tiến BPB-SCL (`prototypes`, `balanced`, `bg_label`)** vào duy nhất một hàm `supcon_loss` có cấu trúc tuyến tính 7 bước cực kỳ chặt chẽ. Đặc biệt, file đi kèm hàm `self_test()` tự kiểm chứng 8 tính chất toán học bất biến để đảm bảo công thức không bao giờ sai ngầm.

#### (b) Bảng tóm tắt toàn bộ Hàm trong `src/losses.py`

| Tên | Input (kèm shape) | Output (kèm shape) | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `ce_loss` | `logits [N, C]`, `labels [N]`, `class_weights [C] \| None` | `loss`: scalar `[]` | Tính Cross-Entropy chuẩn ở độ chính xác `float32`, có hỗ trợ trọng số lớp để chống mất cân bằng. |
| `supcon_loss` | `z [N, D]`, `labels [N]`, `tau: float`, `form: str`, `sample_ids [N]`, `class_weights [C]`, `prototypes [K, D]`, `proto_labels [K]`, `bg_label: int \| None`, `balanced: bool` | `(loss: scalar [], stats: dict)` | Tính hàm mất mát Supervised Contrastive mở rộng (BPB-SCL) ở `float32` và trả về 3 chỉ số giám sát: `avg_pos`, `frac_cross_pos`, `n_valid`. |
| `self_test` | *(không có)* | `None` (in `"losses.self_test: ĐẠT"` hoặc báo `AssertionError`) | Bộ kiểm thử đơn vị (unit test) kiểm tra 8 tính chất toán học và luồng gradient của `supcon_loss`. |

#### (c) Giải mã toán học & các kỹ thuật tinh tế trong `src/losses.py`

##### 1. Ánh xạ 1-1 giữa công thức toán học và từng bước trong `supcon_loss`

Gọi $N = V \cdot B$ là số mẫu neo (anchors) trong batch đã nhân view, với vector đã chuẩn hóa L2 là $z_i \in \mathbb{R}^D$, nhãn $y_i$, chỉ số câu gốc $s_i$.

* **Bước 0 — Xây dựng tập ứng viên $\mathcal{M}$ (kích thước $M$):**
  Nếu có `prototypes`, ta loại bỏ tâm cụm của `bg_label` (nếu có), còn lại $K_{\text{keep}}$ tâm cụm $p_k$ với nhãn $y_k^{(p)}$ và id giả $s_k^{(p)} = -(y_k^{(p)} + 1) < 0$. Ghép lại thành tập ứng viên `cand_z` gồm $M = N + K_{\text{keep}}$ vector:
  $$\{c_1, \dots, c_M\} = \{z_1, \dots, z_N\} \cup \{p_1, \dots, p_{K_{\text{keep}}}\}$$

* **Bước 1 & 2 — Ma trận độ tương đồng chia nhiệt độ & Ổn định số học:**
  $$s_{i,j} = \frac{z_i^\top c_j}{\tau}, \qquad \tilde{s}_{i,j} = s_{i,j} - \operatorname{stopgrad}\!\left(\max_{1 \le k \le M} s_{i,k}\right) \qquad (i \in \{1,\dots,N\},\; j \in \{1,\dots,M\})$$

* **Bước 3 — Xây dựng các tập mặt nạ (`self_mask`, `pos_mask`, `neg_mask`):**
  * Bản thân neo: $I(i) = \{i\}$ (vị trí đường chéo chính trong khối $N \times N$ bên trái).
  * Tập **Positive** $P(i)$:
    $$P(i) = \begin{cases} \{j \in \mathcal{M} \setminus \{i\} : s_j = s_i\} & \text{nếu } y_i = y_{\text{bg}} \text{ (chỉ lấy view cùng câu)} \\ \{j \in \mathcal{M} \setminus \{i\} : y_j = y_i\} & \text{ngược lại (lấy mọi mẫu cùng lớp + prototype cùng lớp)} \end{cases}$$
  * Tập **Negative** $N(i) = \{j \in \mathcal{M} : y_j \neq y_i\}$.

* **Bước 4 & 5 — Log mẫu số ($\log D_i$) và Log-xác suất ($\log p_{i,j}$):**
  Đặt tập mẫu số $\text{Den}(i) = N(i)$ nếu `form == "neg_only"`, ngược lại $\text{Den}(i) = \mathcal{M} \setminus \{i\}$.
  * *Chế độ thường (`balanced=False`):*
    $$\log D_i = \log \sum_{a \in \text{Den}(i)} \exp(\tilde{s}_{i,a})$$
  * *Chế độ cân bằng (`balanced=True`):* Đặt $c_{i,a} = |P(i)|$ nếu $a \in P(i)$, và $c_{i,a} = |\{m \in \text{Den}(i) \setminus P(i) : y_m = y_a\}|$ nếu ngược lại (chặn dưới bằng 1). Khi đó:
    $$\log D_i = \log \sum_{a \in \text{Den}(i)} \frac{1}{c_{i,a}} \exp(\tilde{s}_{i,a}) = \operatorname{logsumexp}_{a \in \text{Den}(i)} \bigl(\tilde{s}_{i,a} - \log c_{i,a}\bigr)$$
  * *Log-xác suất tương đối:*
    $$\log p_{i,j} = \tilde{s}_{i,j} - \log D_i$$

* **Bước 6 — Gộp loss trên tập Positive của từng neo $i$:**
  * Dạng `out` (mặc định) và `neg_only`:
    $$\ell_i = -\frac{1}{|P(i)|} \sum_{p \in P(i)} \log p_{i,p}$$
  * Dạng `in`:
    $$\ell_i = -\log \left(\frac{1}{|P(i)|} \sum_{p \in P(i)} p_{i,p}\right) = -\Bigl(\operatorname{logsumexp}_{p \in P(i)}(\log p_{i,p}) - \log |P(i)|\Bigr)$$

* **Bước 7 — Trung bình trên tập neo hợp lệ $\mathcal{V}$** (neo có $|P(i)| \ge 1$; riêng `neg_only` cần thêm $|N(i)| \ge 1$):
  $$\mathcal{L}_{\text{SupCon}} = \begin{cases} \dfrac{1}{|\mathcal{V}|}\displaystyle\sum_{i \in \mathcal{V}} \ell_i & \text{nếu } \text{class\_weights} = \text{None} \\[10pt] \dfrac{\sum_{i \in \mathcal{V}} w_{y_i}\,\ell_i}{\sum_{i \in \mathcal{V}} w_{y_i}} & \text{nếu có } \text{class\_weights} \end{cases}$$

---

##### 2. Chạy tay bằng ví dụ siêu nhỏ ($B=2, V=2 \Rightarrow N=4$, 3 lớp, `bg_label=1`, có `prototypes`)

Giả sử batch gốc có $B = 2$ câu:
* **Câu 0** (`idx = 0`): nhãn `0` (*negative*)
* **Câu 1** (`idx = 1`): nhãn `1` (*neutral*, là `bg_label = 1`)
* *(Lớp `2` — positive — không xuất hiện trong batch nhỏ này, nhưng vẫn có prototype!)*

Sau `make_views(batch, num_views=2)` theo bố cục **view-major**, ta có $N = 4$ neo:
* `i = 0`: Câu 0, View 1 (`label=0, sid=0`)
* `i = 1`: Câu 1, View 1 (`label=1, sid=1`)
* `i = 2`: Câu 0, View 2 (`label=0, sid=0`)
* `i = 3`: Câu 1, View 2 (`label=1, sid=1`)

Tiếp theo ở **Bước 0**, `prototypes` ban đầu có 3 tâm cụm (`p_labels = [0, 1, 2]`). Vì `bg_label = 1`, dòng `keep = p_labels != bg_label` **loại bỏ tâm cụm lớp 1**, chỉ giữ lại tâm cụm lớp 0 và lớp 2:
* `proto_keep` có $K_{\text{keep}} = 2$ tâm: lớp `0` (gán `proto_id = -(0+1) = -1`) và lớp `2` (gán `proto_id = -(2+1) = -3`).

Ghép `z` và `proto_keep`, ta thu được tập ứng viên `cand` gồm $M = 4 + 2 = 6$ cột:

| Chỉ số cột $j$ | 0 (`z0`) | 1 (`z1`) | 2 (`z2`) | 3 (`z3`) | 4 (`proto_0`) | 5 (`proto_2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cand_labels`** | `0` | `1` | `0` | `1` | `0` | `2` |
| **`cand_sample_ids`** | `0` | `1` | `0` | `1` | `-1` | `-3` |

Bây giờ hãy nhìn tận mắt 3 ma trận mặt nạ kích thước **$4 \times 6$** (`1` = True, `0` = False):

| Neo $i$ (Hàng) | `self_mask` `[4, 6]` | `pos_mask` `[4, 6]` | `neg_mask` `[4, 6]` | Giải thích hình học trực quan |
| :--- | :---: | :---: | :---: | :--- |
| **`i=0`** (Câu 0 v1, `y=0`) | `[1, 0, 0, 0, 0, 0]` | `[0, 0, 1, 0, 1, 0]` | `[0, 1, 0, 1, 0, 1]` | Kéo gần **View 2 của nó** (`j=2`) VÀ **tâm lớp 0** (`j=4`). Đẩy xa 2 view lớp `neutral` (`j=1,3`) và **tâm lớp 2** (`j=5`). |
| **`i=1`** (Câu 1 v1, `y=1` = **bg**) | `[0, 1, 0, 0, 0, 0]` | `[0, 0, 0, 1, 0, 0]` | `[1, 0, 1, 0, 1, 1]` | **CHỈ kéo gần View 2 của chính Câu 1** (`j=3`). Đẩy xa mọi mẫu nhãn 0 và cả 2 tâm cụm lớp 0, 2. |
| **`i=2`** (Câu 0 v2, `y=0`) | `[0, 0, 1, 0, 0, 0]` | `[1, 0, 0, 0, 1, 0]` | `[0, 1, 0, 1, 0, 1]` | Đối xứng với `i=0`: kéo gần `j=0` và `proto_0` (`j=4`). |
| **`i=3`** (Câu 1 v2, `y=1` = **bg**) | `[0, 0, 0, 1, 0, 0]` | `[0, 1, 0, 0, 0, 0]` | `[1, 0, 1, 0, 1, 1]` | Đối xứng với `i=1`: chỉ kéo gần `j=1`. |

*(Điểm đáng lưu ý: Nếu batch có thêm Câu 2 cũng thuộc lớp `bg_label=1`, thì ở hàng `i=1`, các view của Câu 2 sẽ có `pos_mask = 0` — không bị ép kéo lại — nhưng vẫn nằm trong `den_mask = ~self_mask` của chế độ `out`/`in`, giúp các câu lớp nền khác nhau vẫn tự nhiên tách nhẹ nhau ra giống nguyên lý uniformity của SimCSE!)*

---

##### 3. Giải thích ý nghĩa kỹ thuật của từng chi tiết tinh tế trong `src/losses.py`

* **Tại sao dùng `BIG_NEG = -1e9` thay vì `-inf` (`float("-inf")`)?**
  * Ở lượt xuôi (forward), $e^{-10^9} = 0$ trong `float32`, cho kết quả giống hệt $e^{-\infty} = 0$.
  * Tuy nhiên ở lượt ngược (backward), nếu tồn tại một hàng không có phần tử hợp lệ nào (toàn bộ bị điền `-inf`), `torch.logsumexp` trả về `-inf`, và đạo hàm của softmax tại vị trí `(-inf) - (-inf)` sẽ sinh ra **`NaN`**. Ngay cả khi ở bước 7 ta chỉ lấy `per_anchor[valid]`, cơ chế autograd của PyTorch vẫn nhân gradient của phần tử bị bỏ đi với `0`, mà `0 * NaN = NaN` làm sụp toàn bộ quá trình huấn luyện. Dùng `-1e9` loại bỏ hoàn toàn nguy cơ `NaN` ở backward.

* **Ổn định số học `sim = sim - sim.max(dim=1, keepdim=True).values.detach()`:**
  * Khi $\tau$ nhỏ (ví dụ `0.05` hay `0.1`), $s_{i,j} = \cos\theta / \tau$ có thể đạt tới $10$–$20$ (hoặc lớn hơn nếu nhiệt độ rất nhỏ), làm $\exp(s_{i,j})$ dễ tràn số (overflow). Trừ đi giá trị lớn nhất của từng hàng đưa mọi phần tử về miền $\le 0$, đảm bảo $\exp(\tilde{s}_{i,j}) \in (0, 1]$.
  * Vì $\frac{e^{s_j - M}}{\sum_k e^{s_k - M}} = \frac{e^{-M} e^{s_j}}{e^{-M} \sum_k e^{s_k}} = \frac{e^{s_j}}{\sum_k e^{s_k}}$, giá trị softmax hoàn toàn bất biến.
  * `.detach()` cắt hằng số dịch chuyển $M_i$ ra khỏi đồ thị tính toán để tránh truyền gradient dư thừa qua phép `max`.

* **Tại sao gán `proto_ids = -(p_labels + 1)`?**
  * Mọi câu thật từ DataLoader đều có `sample_ids >= 0` (`0, 1, 2, ...`). Phép cộng `+ 1` rồi đổi dấu biến nhãn lớp `0, 1, 2` thành `-1, -2, -3` (luôn âm tuyệt đối — nếu không cộng 1 thì lớp `0` vẫn là `0`, trùng với câu đầu tiên `idx = 0`!).
  * Nhờ vậy, prototype không bao giờ bị nhận nhầm là cùng câu trong phép so sánh `same_sample` (cho `bg_aware`), và luôn được tính chính xác là `other_sentence = True` khi thống kê chỉ số `frac_cross_pos`.

* **Tại sao tự động loại bỏ prototype của `bg_label`?**
  * Mục đích của Background-Aware SCL là **không ép** các câu lớp nền (`neutral`/`other`/`clean`) co cụm về một tâm chung. Nếu giữ prototype cho lớp nền, bản thân các câu lớp nền không dùng nó làm positive (vì chỉ lấy `same_sample`), trong khi giữ nó làm negative cho các lớp khác sẽ tạo một tâm giả hỗn tạp vô nghĩa. Loại bỏ nó ngay từ Bước 0 đảm bảo độ sạch hình học (và `proto.grad[bg_label]` bằng đúng `0.0`).

* **Cơ chế `sim_den = sim - cand_counts.log()` khi `balanced=True`:**
  * Ta muốn mẫu số tính trung bình trong từng nhóm thay vì cộng dồn thô: $\frac{1}{|P(i)|}\sum_{p \in P(i)} e^{\tilde{s}_{i,p}} + \sum_{c} \frac{1}{|N_c(i)|}\sum_{a \in N_c(i)} e^{\tilde{s}_{i,a}}$.
  * Dùng đồng nhất thức $\frac{1}{C} e^{s} = e^{s - \log C}$, phép chia trọng số được đưa thẳng vào số mũ bằng phép trừ `sim - cand_counts.log()`, sau đó chỉ cần gọi một phép `torch.logsumexp` duy nhất — vừa nhanh (vector hóa hoàn toàn trên GPU bằng nhân ma trận `den_neg.float() @ one_hot`), vừa cực kỳ ổn định số học.

* **Sự khác nhau giữa 3 dạng `scl_form` (`out`, `in`, `neg_only`):**
  * **`out` (mặc định — log nằm TRONG trung bình):** $-\frac{1}{|P(i)|}\sum_{p \in P(i)} \log p_{i,p}$. Theo bất đẳng thức Jensen, đây là dạng chặt hơn và tạo gradient đẩy mạnh hơn vào các **hard positives** (các câu cùng lớp đang nằm xa nhau). Bài báo gốc Khosla et al. (2020) chứng minh `out` vượt trội hơn `in`.
  * **`in` (log nằm NGOÀI trung bình):** $-\log\left(\frac{1}{|P(i)|}\sum_{p \in P(i)} p_{i,p}\right)$. Dễ bị "ăn gian" bởi positive dễ: chỉ cần view Dropout của chính nó rất gần ($p \approx 1$) là tổng trung bình đã lớn và loss lập tức nhỏ, khiến mô hình lười kéo các câu khác cùng lớp lại gần.
  * **`neg_only`:** Mẫu số **chỉ chứa các mẫu negative** (`den_mask = neg_mask`), loại bỏ hoàn toàn positive ra khỏi mẫu số. Do đó `log_prob` không còn là log-xác suất (có thể dương, dẫn tới loss có thể âm), đồng thời mất đi lực hãm tự nhiên khi positive đã rất gần. Phải thêm ràng buộc `valid = valid & neg_mask.any(dim=1)` để xử lý tình huống cả batch rơi vào cùng 1 lớp.

* **Tại sao trả về `z.sum() * 0.0` khi `stats["n_valid"] == 0`?**
  * Nếu một batch đặc biệt không có bất kỳ neo hợp lệ nào (ví dụ chạy `num_views=1`, không prototype, và mọi câu trong batch đều khác lớp nhau) mà ta trả về `torch.tensor(0.0)`, tensor này không có `grad_fn` gắn với tham số mạng. Khi chạy `loss.backward()` (đặc biệt nếu `alpha = 1.0`), PyTorch sẽ báo lỗi `RuntimeError`.
  * Trả về `z.sum() * 0.0` vẫn cho giá trị số bằng `0.0` nhưng **giữ nguyên kết nối vào đồ thị tính toán (computation graph)** của `z`, giúp `backward()` đi qua êm mượt với gradient bằng 0.

##### 4. Vai trò của `self_test()` — Kiểm chứng 8 tính chất toán học bất biến
Hàm `self_test()` (chạy độc lập bằng `python src/losses.py` và được gọi đầu tiên trong `smoke_test.py`) kiểm định 8 bất biến cốt lõi:
1. **(i) Đối chiếu nghiệm giải tích trên đường tròn 2D:** Đặt 4 điểm theo góc `[0°, 20°, 90°, 110°]` (cụm tốt) vs `[0°, 90°, 20°, 110°]` (cụm xấu) ở $\tau \in \{0.1, 0.5, 0.9\}$, khẳng định loss khớp chính xác tới sai số $< 10^{-3}$ với giá trị tính tay.
2. **(ii) An toàn số học ở các ca biên (edge cases):** Kiểm tra batch lệch cực đoan `[0,0,0,0,0,1]`, toàn lớp đơn lẻ `[0,1,2,3,4,5]` và toàn một lớp `[0,0,0,0,0,0]` trên cả 3 dạng `out`/`in`/`neg_only` — đảm bảo cả loss lẫn gradient đều hữu hạn (không `NaN`/`Inf`).
3. **(iii) Kiểm tra luồng gradient:** Xác nhận `z.grad` tồn tại và khác 0 sau `backward()`.
4. **(iv) Bất biến hoán vị (Permutation invariance):** Xáo trộn ngẫu nhiên thứ tự mẫu trong batch (`z[perm], y[perm]`) phải cho ra giá trị loss giống hệt nhau.
5. **(v) Nhất quán trọng số lớp:** Truyền `class_weights = [1, 1, 1]` phải ra kết quả trùng khớp với `class_weights = None`.
6. **(vi) Hiệu lực của Prototypes với lớp hiếm:** Với `y_rare = [0, 0, 0, 1]` (lớp 1 chỉ có 1 mẫu duy nhất), xác nhận `n_valid == 4` (nhờ có prototype làm positive) và `proto.grad` nhận gradient khác 0.
7. **(vii) Hiệu lực của Background-Aware:** Với 2 câu thuộc lớp nền `bg_label=2` (tổng 4 view lớp nền), xác nhận `avg_pos == 1.0` (chứng minh tuyệt đối các câu lớp nền không ghép cặp chéo với nhau).
8. **(viii) Tổ hợp đầy đủ BPB-SCL:** Bật cùng lúc cả 3 cải tiến, kiểm tra loss hữu hạn, không âm, và đặc biệt xác nhận **`proto_all.grad[2] == 0.0`** (prototype lớp nền bị loại hoàn toàn) trong khi **`proto_all.grad[:2] > 0`** (prototype các lớp còn lại vẫn học bình thường).

---

### 2.3. `src/train.py` — Bộ điều phối huấn luyện chuẩn Transformer

#### (a) Tư duy thiết kế & Vai trò trong mạng học sâu
Nếu `model.py` là "bộ não" và `losses.py` là "thước đo lỗi", thì `train.py` là **hệ điều hành thực nghiệm** lo toàn bộ kỷ luật huấn luyện hiện đại của PyTorch: tạo đa góc nhìn không tốn thêm dữ liệu, tối ưu ổn định trên Transformer lớn bằng `AdamW` + Warmup + Gradient Clipping, tăng tốc GPU bằng Mixed Precision đúng chuẩn kỹ thuật, chọn mô hình tốt nhất không rò rỉ dữ liệu test (chỉ chạm tập `test` duy nhất 1 lần ở cuối run), và ghi nhận đầy đủ hiện trạng môi trường để tái lập.

#### (b) Bảng tóm tắt toàn bộ Hàm trong `src/train.py`

| Tên | Input chính | Output | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `set_seed` | `seed: int` | `None` | Cố định bộ sinh số ngẫu nhiên cho `random`, `numpy` và `torch` (CPU + GPU). |
| `build_optimizer` | `model`, `cfg`, `steps_per_epoch: int` | `(optimizer, scheduler)` | Khởi tạo `AdamW` (chỉ cho tham số `requires_grad=True`) và lịch học tuyến tính có khởi động (linear warmup & decay). |
| `make_views` | `batch: dict`, `num_views: int`, `device` | `(input_ids [V*B, T], mask [V*B, T], labels [V*B], sample_ids [V*B])` | Nhân bản batch $V$ lần theo bố cục view-major để tạo đa góc nhìn Dropout kiểu SimCSE. |
| `resolve_bg_label` | `cfg`, `meta: dict`, `label_names` | `int \| None` | Phân giải `bg_label` từ `"auto"` (đọc `meta.json` / `DATASET_SPECS`), số nguyên hoặc tên nhãn thành chỉ số lớp. Tự tắt nếu dataset không có lớp nền (như ViOCD). |
| `train_one_epoch` | `model`, `loader`, `optimizer`, `scheduler`, `scaler`, `class_weights`, `cfg`, `device`, `bg_label_id` | `dict` (trung bình `loss`, `ce`, `scl`, `avg_pos`, `frac_cross_pos`, `grad_norm`) | Thực hiện 1 epoch huấn luyện đầy đủ 8 bước (nhân view $\rightarrow$ forward fp16 $\rightarrow$ SCL fp32 $\rightarrow$ scale backward $\rightarrow$ unscale & clip $\rightarrow$ step). |
| `evaluate` | `model`, `loader`, `device`, `with_embeddings`, `l2_logits_ce` | `dict` (`y_true`, `y_pred`, `probs`, `idx`, `loss`, tùy chọn `h`, `z`) | Suy luận ở chế độ `model.eval()` + `@torch.no_grad()`, không nhân view; tính loss CE thuần. |
| `fit` | `model`, `data`, `cfg`, `device` | `(history, best_epoch, best_state)` | Vòng lặp qua các epoch, gọi `train_one_epoch` + `evaluate(dev)`, thực hiện Early Stopping theo `dev_macro_f1` và lưu bản sao trọng số tốt nhất trên CPU RAM. |
| `evaluate_final` | `model`, `data`, `split`, `cfg`, `device`, `run_dir` | `(metrics: dict, extra: dict)` | Đánh giá split bằng checkpoint tốt nhất, đo thời gian suy luận, tính `embedding_stats` trên `h` (và `z` nếu `alpha > 0`), lưu `preds_*.csv` và `embeddings_*.npz`. |
| `environment_info` | `device` | `dict` | Thu thập tên GPU, phiên bản Python/PyTorch/Transformers và thời điểm kết thúc run. |
| `run_one` | `cfg: Config` | `None` | Điều phối trọn vẹn 1 run từ kiểm tra `run_is_done` đến lưu `summary.csv` ở bước cuối cùng. |
| `main` | *(từ CLI)* | `None` | Parse tham số từ dòng lệnh qua `config.parse_args()` và chạy tuần tự qua danh sách `seeds`. |

#### (c) Giải mã các kỹ thuật Deep Learning / PyTorch tinh tế

**1. Cách `make_views` tạo 2 góc nhìn kiểu SimCSE chỉ bằng Dropout**
```python
input_ids = batch["input_ids"].to(device).repeat(num_views, 1)  # [B, T] -> [V*B, T]
sample_ids = batch["idx"].to(device).repeat(num_views)          # [B] -> [V*B]
```
* **Cơ chế:** Không hề chỉnh sửa từ ngữ nào trong câu. Ta chỉ nhân đôi batch theo bố cục **view-major** (nửa đầu là $B$ câu góc nhìn 1, nửa sau là đúng $B$ câu đó góc nhìn 2).
* **Nguồn tạo sự khác biệt:** Ở đầu `train_one_epoch()`, ta bật **`model.train()`**. Khi đưa ma trận `[2*B, T]` đi qua 12 tầng PhoBERT, mỗi hàng trong $2B$ hàng sẽ được cấp một mặt nạ Dropout ngẫu nhiên **độc lập**. Do đó, cùng một câu văn đi qua hai hàng khác nhau sẽ rơi ra hai vector $h^{(1)} \neq h^{(2)}$ và $z^{(1)} \neq z^{(2)}$ — chính là hai "góc nhìn ngữ nghĩa tối thiểu" theo đúng ý tưởng bài báo **SimCSE (Gao et al., 2021)**, bảo toàn 100% nhãn cảm xúc tiếng Việt mà không sợ các phép xóa/thay từ làm đảo ngược nghĩa câu (ví dụ vô tình xóa chữ *"không"* trong *"không hay"*).
* **Vai trò của `sample_ids`:** Do `idx` được lặp lại y hệt nhau giữa hai view, `supcon_loss` luôn biết chính xác hàng `i` và hàng `i + B` là 2 góc nhìn của cùng một câu gốc.

**2. Chu trình tối ưu chuẩn Transformer: `AdamW` + Linear Warmup/Decay + Gradient Clipping**
* **`AdamW` (`lr = 2e-5`, `weight_decay = 0.01`):** Khác với Adam truyền thống gộp L2 regularization vào gradient (bị méo bởi hệ số chia phương sai thích nghi), `AdamW` tách riêng bước phân rã trọng số (decoupled weight decay), giúp mô hình Transformer tổng quát hóa tốt hơn nhiều. Việc lọc `[p for p in model.parameters() if p.requires_grad]` đảm bảo tương thích sạch khi bật `freeze_encoder=True`.
* **Linear Warmup (`warmup_ratio = 0.1`) + Linear Decay:** Ở 10% bước đầu tiên, learning rate tăng tuyến tính từ $0 \to 2\times 10^{-5}$. Tại sao cần warmup? Vì ở bước 0, đầu `classifier`, `projector` và `prototypes` mới khởi tạo ngẫu nhiên nên tạo ra gradient rất lớn và hỗn loạn; nếu dùng ngay `lr` lớn sẽ phá hỏng các trọng số ngữ nghĩa quý giá mà PhoBERT đã tiền huấn luyện. Sau warmup, `lr` giảm tuyến tính về $0$ để hạ cánh mịn xuống cực tiểu.
* **Gradient Clipping (`clip_grad_norm_(..., 1.0)`):** Nếu tổng chuẩn L2 của vector gradient vượt quá `1.0`, toàn bộ gradient được co tỷ lệ lại giữ nguyên hướng nhưng độ dài bằng `1.0`. Điều này cực kỳ thiết yếu khi huấn luyện Contrastive Loss với nhiệt độ $\tau$ nhỏ (dễ gây gai gradient đột biến ở một vài batch khó).

**3. Mixed Precision (`torch.autocast` + `GradScaler`) — 3 chi tiết sống còn của kỹ sư PyTorch**
* **Tại sao forward + CE chạy trong `fp16`, nhưng `supcon_loss` kéo ra ngoài chạy `float32`?**
  * Các lớp tuyến tính và Self-Attention trong PhoBERT chiếm hơn 95% khối lượng tính toán và VRAM; chạy trong `fp16` tận dụng được Tensor Cores trên GPU T4, tăng tốc huấn luyện và cắt giảm gần một nửa bộ nhớ (rất quan trọng vì nhân view làm batch hiệu dụng lên `2 * B`).
  * Ngược lại, `supcon_loss` rất nhẹ về tính toán nhưng cực nhạy về dải động số học: giá trị lớn nhất mà `fp16` biểu diễn được chỉ là **65,504**. Trong `supcon_loss` lại có hằng số `BIG_NEG = -1e9` (lập tức thành `-inf` trong `fp16`!), phép chia `tau`, hàm mũ `exp` và `logsumexp`. Vì vậy, kéo `supcon_loss` ra ngoài khối `with torch.autocast(...)` để tính ở `float32` là **tối ưu hoàn hảo giữa tốc độ và độ ổn định số học**.
* **Tại sao phải gọi `scaler.unscale_(optimizer)` trước `clip_grad_norm_`?**
  * Vì `fp16` dễ bị làm tròn gradient nhỏ về `0` (underflow), `GradScaler` phải nhân loss lên một hệ số rất lớn `scale` (ví dụ $65536$) trước khi `backward()`. Hệ quả là mọi gradient sau `backward()` đang bị phóng đại gấp `scale` lần.
  * Nếu ta gọi `clip_grad_norm_` ngay lúc đó, chuẩn gradient đo được sẽ bị phóng đại sai gấp hàng chục nghìn lần và cắt cụt toàn bộ tín hiệu học! Do đó bắt buộc phải `scaler.unscale_(optimizer)` để chia gradient về đúng thang đo thực rồi mới đo `grad_norm` và cắt ngưỡng `1.0`. (Đồng thời code kiểm tra `if np.isfinite(grad_norm)` để không ghi `inf`/`NaN` vào log `history.csv` ở những bước bị tràn số).
* **Tại sao kiểm tra `if not scaler.is_enabled() or scaler.get_scale() >= old_scale:` trước khi gọi `scheduler.step()`?**
  * Khi một bước `fp16` bị tràn số (`inf`/`NaN` trong gradient), `scaler.step(optimizer)` sẽ **bỏ qua bước cập nhật trọng số** và `scaler.update()` sẽ tự động **giảm hệ số `scale`** xuống (ví dụ giảm một nửa $\Rightarrow \text{new\_scale} < \text{old\_scale}$).
  * Trong tình huống optimizer bị bỏ qua, ta không được gọi `scheduler.step()` để tránh đẩy lịch trình learning rate chạy trước số bước cập nhật thực tế (và tránh cảnh báo sai thứ tự của PyTorch).

> 💡 **Bản chất Deep Learning:** 8 dòng code của `GradScaler` trong `train_one_epoch` chính là "bài kiểm tra thực chiến" phân biệt code PyTorch copy-paste với code được viết bởi kỹ sư hiểu sâu về số dấu phẩy động `fp16` và vòng đời tối ưu hóa.

**4. Early Stopping theo `dev_macro_f1` & Lưu `best_state` trên CPU RAM**
* **Chọn theo `dev_macro_f1`:** Vì UIT-VSFC mất cân bằng lớp rõ rệt (lớp `neutral` rất ít), nếu chọn checkpoint theo `dev_accuracy` hoặc `dev_loss`, mô hình sẽ có xu hướng ưu ái lớp đa số. `dev_macro_f1` tính trung bình đều F1 của tất cả các lớp nên ép mô hình phải làm tốt trên cả lớp hiếm. Nếu `patience = 3` epoch liên tiếp không phá kỷ lục `best_f1`, vòng lặp dừng sớm để tránh overfitting.
* **Lưu `best_state` trên CPU RAM (`{k: v.cpu().clone() for k, v in model.state_dict().items()}`):**
  * **Tại sao `.cpu()`?** Giữ thêm một bản sao trọng số PhoBERT (~135 triệu tham số $\approx 540\text{ MB}$) trên VRAM GPU là rất lãng phí và dễ gây tràn bộ nhớ CUDA OOM. Đẩy sang CPU RAM hoàn toàn dư dả.
  * **Tại sao phải `.clone()`?** Khi chạy trên CPU (không có GPU), `.cpu()` trả về chính tensor gốc (chỉ là tham chiếu/view) chứ không tạo bản sao mới! Nếu quên `.clone()`, ở các epoch sau trọng số cập nhật sẽ ghi đè luôn vào `best_state` làm hỏng hoàn toàn cơ chế khôi phục checkpoint tốt nhất.
  * **Tại sao không lưu file `.pt` ra đĩa?** Môi trường chạy chính là Kaggle (có giới hạn dung lượng ổ đĩa), chạy hàng chục run/seed sẽ nhanh chóng đầy đĩa. Sau khi `evaluate_final()` xong trên `dev` và `test`, `summary.csv` được ghi **ở dòng cuối cùng** của `run_one()` — biến sự tồn tại của dòng `run_id` trong `summary.csv` thành một cơ chế đánh dấu nguyên tử (atomic checkpointing) cho việc chạy tiếp (resume).




---

## PHẦN 3: GIẢI MÃ DỮ LIỆU, CẤU HÌNH & ĐÁNH GIÁ

Nếu 3 file cốt lõi ở Phần 2 quyết định **mô hình học gì**, thì nhóm file dữ liệu, cấu hình, đánh giá và công cụ thực nghiệm dưới đây quyết định **kết quả thực nghiệm có đáng tin cậy về mặt khoa học hay không**. Trong môn Deep Learning, rất nhiều đồ án mất điểm không phải vì mạng nơ-ron kém, mà vì mắc lỗi rò rỉ dữ liệu (data leakage), đánh giá sai thước đo, hoặc không thể tái lập thí nghiệm.

### 3.1. `src/preprocess.py` & `src/data.py` — Kỷ luật dữ liệu & Đường ống nạp tensor

#### 1. Tại sao PhoBERT bắt buộc cần tách từ (`text_seg`) còn ViSoBERT / XLM-R thì không?
* **Bản chất tiền huấn luyện:** PhoBERT được huấn luyện trên văn bản tiếng Việt **đã tách từ ghép bằng dấu gạch dưới** (ví dụ: `"Giảng_viên dạy rất dễ_hiểu"`). Bộ từ điển BPE của PhoBERT học các đơn vị ở cấp độ **từ (word-level)** như `Giảng_viên`, `dễ_hiểu`. Nếu đưa văn bản chưa tách từ vào, PhoBERT sẽ đọc `"Giảng"` và `"viên"` như hai thực thể rời rạc, làm sai lệch hoàn toàn phân bố biểu diễn đã học lúc pretrain.
* **Cơ chế tự động hóa trong code:**
  * Ở `src/preprocess.py`, hàm `segment()` dùng `underthesea` (mặc định, không cần cài Java như `vncorenlp`) tạo thêm cột `text_seg` và vá lỗi nhỏ `.replace("@ user", "@user")` để không phá vỡ token ẩn danh `@user` đã chuẩn hóa ở `clean_text()`. Đáng chú ý, hàm `load_viocd()` **cố tình bỏ qua** cột `review_tokenize` có sẵn trong tập gốc để bảo đảm mọi bộ dữ liệu đều đi qua cùng một bộ tách từ đồng nhất.
  * Ở `src/data.py`, hằng số `SEGMENTED_BACKBONE_HINTS = ("phobert",)` điều khiển hàm `needs_word_segmentation()` và `resolve_text_col()`. Khi `text_col="auto"`, PhoBERT tự chọn `text_seg`, còn các mô hình đa ngữ hoặc tiền huấn luyện ở cấp âm tiết/subword như **ViSoBERT, XLM-R** sẽ tự lấy cột `text` thô.

#### 2. Ý nghĩa khoa học của `leakage_report()` — Phát hiện trùng lặp nhưng KHÔNG xóa
* Trong `src/preprocess.py`, hàm `leakage_report(splits)` đếm số câu trùng khớp chính xác (`text` giống hệt nhau) giữa 3 cặp `train_test`, `train_dev`, `dev_test` rồi ghi vào trường `leakage_exact_dupes` trong `meta.json`.
* **Tại sao phát hiện mà không tự ý xóa khỏi tập test?**
  * Các bộ dữ liệu benchmark công khai như UIT-VSFC hay ViOCD vốn có sẵn một tỷ lệ nhỏ câu ngắn trùng lặp (ví dụ: *"giảng viên dạy tốt"*, *"không có ý kiến"*).
  * Nếu ta tự ý xóa mẫu trong tập `test`, tập đánh giá của ta sẽ **khác với chuẩn benchmark công bố**, khiến điểm số không còn so sánh công bằng được với các nghiên cứu trước. Ngược lại, ghi nhận minh bạch số lượng trùng lặp trong `meta.json` thể hiện tư duy nghiên cứu trung thực để phân tích sai số và bình luận trong báo cáo.

#### 3. Chi tiết phòng ngừa lỗi ngầm: `keep_default_na=False` & Làm sạch không phá sắc thái
* **`read_split()` dùng `pd.read_csv(..., keep_default_na=False)`:** Theo mặc định, `pandas` tự động biến các chuỗi như `"null"`, `"nan"`, `"NA"`, `"None"` thành giá trị thiếu `float(NaN)`. Trong dữ liệu bình luận tiếng Việt (hoặc tên biến/nhãn ngắn), nếu một câu rơi vào dạng này, `tokenizer` sẽ văng lỗi kiểu dữ liệu hoặc biến thành chữ `"nan"` vô nghĩa. Tắt `keep_default_na` đảm bảo mọi chuỗi đọc lên giữ nguyên kiểu `str`.
* **`clean_text(text, keep_emoji=True)`:** Chuẩn hóa bảng mã Unicode về `NFC` (cực quan trọng cho tiếng Việt để dấu thanh không bị tách rời gây hỏng tokenizer), gom URL thành `http`, gom mention thành `@user`, rút gọn ký tự lặp quá 2 lần (`"hayyyyy"` $\rightarrow$ `"hay"`), và **mặc định giữ nguyên emoji** vì emoji mang tín hiệu cảm xúc cực mạnh trong bình luận mạng xã hội. Ngoài ra, `standardize()` từ chối xóa hàng rỗng ở tập `test` (ném `ValueError` ngay nếu có) để bảo toàn kích thước tập test gốc.

#### 4. Dynamic Padding trong `make_collate_fn()`
* Thay vì đệm cứng (static padding) mọi câu về `max_length = 128` ngay từ lúc đọc dataset, `make_collate_fn()` gọi `tokenizer(..., padding=True, truncation=True, max_length=max_length)` **bên trong mỗi mini-batch**.
* Mỗi batch chỉ bị đệm đến độ dài $T$ của **câu dài nhất trong chính batch đó** ($T \le \text{max\_length}$). Vì độ phức tạp của Self-Attention trong Transformer là $O(T^2)$, Dynamic Padding giúp cắt giảm mạnh thời gian huấn luyện và VRAM (đặc biệt trên tập câu ngắn như UIT-VSFC), đồng thời vẫn giữ kết quả toán học giống hệt nhờ `attention_mask`.
* Đi kèm là hàm `token_length_stats()` ghi lại phân vị `p95`, `p99`, `max` và tỷ lệ câu bị cắt `truncated_frac` vào `summary.csv` để người làm thực nghiệm có căn cứ định lượng chọn `max_length`.

#### 5. Trọng số lớp $w_c$ & Bộ lấy mẫu cân bằng `BalancedBatchSampler` ($K \times M$)
* **Công thức trọng số lớp (`compute_class_weights`):**
  $$w_c = \frac{N}{C \cdot N_c}$$
  Trong đó $N$ là tổng số mẫu tập `train`, $C$ là số lớp, $N_c$ là số mẫu lớp $c$ trong tập `train`. Lớp càng hiếm ($N_c$ nhỏ) thì trọng số $w_c$ càng lớn; nếu dữ liệu cân bằng tuyệt đối ($N_c = N/C$) thì $w_c = 1$.
  * *Kỷ luật bắt buộc:* Chỉ tính duy nhất trên nhãn tập `train` (tuyệt đối không đếm trên `dev`/`test`), và kiểm tra `(counts == 0).any()` để phát hiện sớm lớp bị thiếu.
* **Cơ chế `BalancedBatchSampler` ($K \times M$):**
  * Trong lấy mẫu ngẫu nhiên thông thường (`sampler="random"`), lớp rất hiếm có thể vắng mặt hoặc chỉ có 1 câu trong nhiều mini-batch liên tiếp.
  * `BalancedBatchSampler` chia chỉ số mẫu theo từng lớp (`self.by_class`), duy trì hàng đợi chưa dùng `queues[c]` cho mỗi lớp. Ở mỗi batch, nó bốc ngẫu nhiên không lặp `K` lớp (`replace=False`), và lấy đúng `M` mẫu từ hàng đợi của mỗi lớp (hàng đợi lớp nào cạn thì xáo trộn lại toàn bộ lớp đó và nạp tiếp — cơ chế oversampling có kiểm soát).
  * Tổng số batch mỗi epoch giữ ở mức $N // (K \cdot M)$ nên thời lượng 1 epoch tương đương random sampling, nhưng đảm bảo mọi batch luôn có cấu trúc cân bằng $B = K \times M$ (và được ràng buộc chặt trong `config.validate()`).

> 💡 **Bản chất Deep Learning:** `class_weights` xử lý mất cân bằng ở **tầng hàm loss** (nhân hệ số phạt), còn `BalancedBatchSampler` xử lý mất cân bằng ở **tầng phân bố mini-batch** (đảm bảo mật độ cặp positive cho lớp hiếm trong Contrastive Learning).

---

### 3.2. `src/config.py` — Hệ thống cấu hình & Triết lý tái lập (Reproducibility)

* **Thứ tự ưu tiên ghi đè 3 tầng:**
  $$\text{Mặc định trong } \texttt{Config} \;\longrightarrow\; \text{Preset (\texttt{--exp})} \;\longrightarrow\; \text{Tham số dòng lệnh (CLI)}$$
  Nhờ đặt `default=argparse.SUPPRESS` cho mọi cờ trong `parse_args()`, dictionary `given` chỉ chứa đúng những tham số người dùng thực sự gõ trên dòng lệnh. Hàm `str2bool()` được viết riêng để xử lý bẫy kinh điển của Python `argparse` (vì `bool("false")` trong Python trả về `True`!).
* **Cơ chế tự sinh `tag` và `run_id` chống ghi đè kết quả:**
  * `run_id` có dạng: `{dataset}__{backbone_name}__{exp}[{tag}]__seed{seed}` (ví dụ: `vsfc__phobert-base__ce_scl[batch_size=64,eval_test=False,tau=0.3]__seed42`).
  * Hệ thống tự so sánh tham số người dùng truyền vào (`given`) với giá trị gốc của preset (`base_values`). Bất kỳ tham số nào bị ghi đè khác với preset (trừ các trường định danh/đường dẫn trong `NOT_IN_TAG`) đều tự động được sắp xếp theo bảng chữ cái và gắn vào `[tag]`.
  * **Ý nghĩa thực nghiệm:** Bạn có thể thay `--tau`, `--batch_size`, `--lr` thoải mái mà không bao giờ bị trùng `run_id` hay ghi đè mất kết quả run chuẩn trước đó; đồng thời kết hợp với `results.run_is_done()` cho phép chạy lại lệnh (resume) sau khi Kaggle bị ngắt phiên mà tự động bỏ qua các run đã hoàn tất.
* **Kiểm lỗi sớm (`validate()`):** Chặn đứng các cấu hình vô lý ngay trước khi tải mô hình hay tốn thời gian GPU — ví dụ: `scl_class_weight=True` nhưng `class_weight=False`; `bg_aware=True` nhưng `num_views < 2` (vì khi đó lớp nền sẽ không có bất kỳ positive nào!); hay `sampler="balanced"` nhưng `batch_size != K * M` hoặc `K > num_labels`.

---

### 3.3. `src/results.py` & `src/baseline_ml.py` — Thước đo khoa học & Đối chứng chuẩn mực

#### 1. Tại sao đánh giá bằng `macro_f1` thay vì chỉ `accuracy`?
* Trên dữ liệu mất cân bằng (như UIT-VSFC có rất ít câu `neutral`), một mô hình "lười biếng" chỉ cần đoán tốt 2 lớp lớn (`negative`, `positive`) và bỏ mặc hoàn toàn lớp `neutral` vẫn có thể đạt `accuracy` rất cao (~88–90%).
* `macro_f1` tính trung bình cộng **đồng đều** điểm F1 của tất cả các lớp: $\text{Macro-F1} = \frac{1}{C}\sum_{c=1}^{C} \text{F1}_c$. Lớp hiếm đóng góp trọng số ngang bằng lớp đa số, nên muốn tăng `macro_f1`, mô hình buộc phải cải thiện thực chất trên lớp hiếm.
* **Chi tiết sắc sảo trong `compute_metrics()`:** Luôn truyền đủ `labels=list(range(len(label_names)))` và `zero_division=0`. Nếu mô hình không dự đoán bất kỳ mẫu nào vào lớp hiếm, lớp đó vẫn bị tính $\text{F1} = 0$ vào trung bình thay vì bị `sklearn` bỏ qua làm đẹp số liệu giả tạo.

#### 2. Ý nghĩa hình học của bộ 3 chỉ số `cos_same`, `cos_diff`, `cos_gap`
Điểm sáng rất thuyết phục của đồ án này là không chỉ báo cáo điểm phân loại cuối cùng, mà còn đo trực tiếp **cấu trúc hình học không gian vector** qua hàm `embedding_stats(emb, labels, suffix)`:
* Chuẩn hóa L2 toàn bộ vector đánh giá và tính ma trận tương đồng cô-sin $S = E E^\top \in \mathbb{R}^{N \times N}$.
* **`cos_same` (Độ chặt nội cụm — Intra-class alignment):** Trung bình $\cos(e_i, e_j)$ trên mọi cặp $i \neq j$ (loại đường chéo bằng `not_self`) có **cùng nhãn**. Giá trị càng gần `1` nghĩa là các câu cùng lớp gom cụm càng chặt.
* **`cos_diff` (Độ tách biệt liên cụm — Inter-class separation):** Trung bình $\cos(e_i, e_j)$ trên mọi cặp **khác nhãn**. Giá trị càng thấp (gần `0` hoặc âm) nghĩa là các cụm lớp càng đẩy xa nhau.
* **`cos_gap = cos_same - cos_diff` (Khoảng trống phân tách):** Thước đo tổng hợp cho biên hình học giữa các cụm. `cos_gap` càng lớn chứng tỏ không gian biểu diễn càng dễ phân tách tuyến tính.
* **Tại sao đo trên cả `h` và `z`?**
  * Đo trên **`z`** (chỉ ghi khi `alpha > 0`) xác nhận hàm `supcon_loss` thực sự hoạt động đúng trên không gian đích của nó.
  * Đo trên **`h`** mới là bằng chứng quyết định: chứng minh tín hiệu tương phản từ `z` đã **lan truyền ngược thành công qua `projector` về tinh chỉnh biểu diễn `h` của PhoBERT** — thứ mà đầu `classifier` thực sự sử dụng để dự đoán!

*(Ngoài ra, `results.py` áp dụng ghi file nguyên tử bằng file tạm `.tmp` rồi `tmp.replace(path)` trong `_append()` để không bao giờ làm hỏng `summary.csv`/`history.csv` nếu máy chủ bị ngắt đột ngột; và nén `embeddings_*.npz` ở `float16` để tiết kiệm dung lượng đĩa Kaggle).*

#### 3. Kỷ luật chống rò rỉ trong `src/baseline_ml.py`
* Dùng `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))` (n-gram ký tự có biên từ, rất khỏe với từ lóng/lỗi chính tả tiếng Việt) kết hợp `LinearSVC(class_weight="balanced")`.
* **2 nguyên tắc chống rò rỉ chuẩn mực:**
  1. Chỉ gọi `vectorizer.fit_transform(texts["train"])` trên tập `train`, còn `dev` và `test` chỉ gọi `vectorizer.transform(...)`. Nếu `fit` trên toàn bộ dữ liệu, từ điển và trọng số IDF của tập `test` sẽ bị rò rỉ vào quá trình huấn luyện.
  2. Chọn siêu tham số điều chuẩn `C` trong lưới `C_GRID = (0.1, 0.3, 1, 3, 10)` hoàn toàn dựa trên `dev_macro_f1`, sau đó chỉ đem mô hình thắng cuộc dự đoán trên tập `test` **đúng 1 lần duy nhất**, rồi xuất ra đúng cùng định dạng `summary.csv` và `preds_*.csv` như các run Deep Learning.

---

### 3.4. Nhóm `tools/` — Tự động hóa quy trình & Bảo vệ tập Test

| Script | Vai trò trong quy trình thực nghiệm | Cơ chế kỷ luật khoa học / chống lỗi |
| :--- | :--- | :--- |
| **`tools/download_data.py`** | Tải dữ liệu thô (`vsfc`, `viocd`) vào `data/raw/<ds>/`. | Tải bản `revision="refs/convert/parquet"` chuẩn hóa từ HuggingFace Hub, tránh lỗi script loader cũ. |
| **`tools/tune.py`** | Dò lưới siêu tham số `(alpha, tau)` cho `ce_scl` trên tập `dev`, tổng hợp bảng xếp hạng `tuning.csv` (mean ± std theo seed). | **Khóa chết chống rò rỉ test:** luôn truyền `--eval_test false --save_embeddings false`; cấm ghi đè các cờ trong `FIXED`; dùng `os.fsync` + `replace` ghi `tuning.csv`. Pipeline chính không gọi file này (phải chạy tay và nhóm tự quyết định `alpha, tau`). |
| **`tools/run_experiments.py`** | Điều phối hàng loạt 3 nhóm thực nghiệm: `main` (ML + 5 preset chính × 3 seed có test), `batch` ($B \in \{16, 64\}$, không test), và `ablation` (chuỗi 6 preset tách từng đóng góp). | Chỉ truyền `--alpha`/`--tau` cho các exp thuộc `SCL_EXPS` (không làm bẩn `tag` của `ce`, `ce_multiview`); hỗ trợ `--dry_run` để soi lệnh trước khi đốt GPU; chuyển tiếp tự do cờ phụ (`--epochs`, `--max_length`) xuống `train.py`. |
| **`tools/smoke_test.py`** | Chạy kiểm thử thông tuyến (end-to-end) toàn bộ dự án **hoàn toàn offline** trước khi đưa lên GPU Kaggle. | Tự sinh file `.parquet` giả đúng cấu trúc và dựng một mô hình `RobertaModel` tí hon (`hidden_size=32, num_hidden_layers=1, num_attention_heads=2, add_pooling_layer=False`). Chạy xuyên suốt `losses.self_test` $\rightarrow$ `preprocess` $\rightarrow$ `run_experiments` (cả 3 nhóm) $\rightarrow$ `tune`, rồi `assert` chặt chẽ: đúng 32 dòng `summary.csv`, đúng 2 dòng `tuning.csv`, **tuyệt đối không tồn tại `preds_test.csv` trong thư mục `tune`**, đủ 6 file artifact trong `runs/` và không sinh file `.png`. |

> 🎯 **Câu thầy dễ hỏi về Phần 3:** *Làm sao em chứng minh được quá trình chọn siêu tham số (`alpha`, `tau`) của nhóm hoàn toàn không "nhìn trộm" tập test?*
* **Gợi ý trả lời:**
  * Toàn bộ việc chọn `alpha, tau` thực hiện qua `tools/tune.py`, file này khóa cứng cờ `--eval_test false` và báo lỗi ngay nếu ai đó cố truyền `--eval_test` vào dòng lệnh phụ.
  * Trong `tools/smoke_test.py`, thậm chí có hẳn dòng kiểm tra tự động `assert not list(tune.rglob("preds_test.csv"))` để bảo đảm về mặt kỹ thuật rằng quy trình tune không bao giờ chạm vào tập `test`.

---

## PHẦN 4: MA TRẬN "GIẢ THUYẾT DEEP LEARNING ↔ PRESET ↔ DÒNG CODE"

Bảng dưới đây đối chiếu đầy đủ toàn bộ **12 cấu hình thực nghiệm** được khai báo trong `PRESETS` của `src/config.py`. Mọi preset đều kế thừa các giá trị mặc định của `Config` (`class_weight=True`, `pooling="cls"`, `feature_mode="proj_head"`, `scl_form="out"`, `tau=0.1`, `batch_size=32`) trừ các cờ được ghi đè ở Cột 2.

| Tên Preset | Các cờ Config bị thay đổi so với mặc định | Hành vi thực tế thay đổi ở đúng File / Hàm | Giả thuyết Deep Learning dùng để kiểm chứng |
| :--- | :--- | :--- | :--- |
| **`ce`** | `alpha=0.0`, `num_views=1` | `model.py`: `self.projector = None`, `self.prototypes = None`.<br>`train.py`: `make_views` giữ nguyên `[B, T]`; chỉ tối ưu `ce_loss` (có `class_weights`); `evaluate_final` không lưu/đo `z`. | **Mốc chuẩn Deep Learning cơ sở (Baseline):** Đo năng lực tối đa của PhoBERT fine-tune bằng Cross-Entropy có trọng số lớp; làm chuẩn so sánh cho mọi cải tiến phía sau. |
| **`ce_multiview`** | `alpha=0.0`, `num_views=2` | `train.py`: `make_views` nhân đôi batch `[B, T] -> [2*B, T]` qua Dropout; chỉ tính `ce_loss` trên cả `2*B` mẫu (không tính SupCon). | **Thí nghiệm đối chứng Dropout Regularization:** Tách bạch hiệu quả thật sự của SupCon ra khỏi hiệu ứng điều chuẩn do nhân đôi góc nhìn Dropout. Nếu `ce_scl` thắng `ce_multiview`, phần chênh lệch là công sức thực chất của Contrastive Learning. |
| **`ce_l2logits`** | `alpha=0.0`, `num_views=1`, `l2_logits_ce=True` | `train.py` (`train_one_epoch` & `evaluate`): áp `logits = F.normalize(logits.float(), dim=1)` trước khi đưa vào `ce_loss`, `argmax`, `softmax`. | **Kiểm chứng chuẩn hóa biên cầu ở tầng logits:** Kiểm tra xem chỉ cần ép vector logits lên mặt cầu đơn vị (chống phóng to độ dài logits gây quá tự tin) mà không dùng SupCon thì có cải thiện tổng quát hóa không. |
| **`ce_scl`** | `alpha=0.5`, `num_views=2` | `model.py`: khởi tạo `self.projector` (MLP 2 tầng `d->d->128`).<br>`train.py`: chạy `supcon_loss(out["z"], ...)` ở `fp32` ngoài `autocast`, cộng loss `alpha*scl + (1-alpha)*ce`. | **Giả thuyết trung tâm về SupCon chuẩn:** Bổ sung hàm mất mát tương phản có giám sát trên không gian chiếu `z` giúp gom cụm nội lớp (`cos_same` tăng) và đẩy xa liên lớp (`cos_diff` giảm), từ đó nâng `macro_f1` so với `ce` và `ce_multiview`. |
| **`scl_pooled`** | `alpha=0.5`, `num_views=2`, `feature_mode="pooled"` | `model.py`: không tạo `projector`; lấy trực tiếp `z = F.normalize(h.float(), dim=1)` ($D=768$). | **Ablation vai trò của Projection Head:** Kiểm chứng trực giác SimCLR/SupCon — tính SupCon trực tiếp trên `h` có gây xung đột gradient với `classifier` làm giảm điểm so với có tầng đệm `projector` (`ce_scl`) hay không. |
| **`scl_logits`** | `alpha=0.5`, `num_views=2`, `feature_mode="logits"` | `model.py`: không tạo `projector`; lấy `z = F.normalize(logits.float(), dim=1)` ($D=C$, tức 2D hoặc 3D). | **Ablation không gian tương phản thấp chiều:** Kiểm tra xem áp SupCon ngay trên vector logits có bị "chật chội" về hình học (đặc biệt khi $C=2$ ở ViOCD) so với không gian 128D của `ce_scl` hay không. |
| **`scl_negonly`** | `alpha=0.5`, `num_views=2`, `scl_form="neg_only"` | `losses.py` (`supcon_loss`): đổi `den_mask = neg_mask` (bỏ toàn bộ positive khỏi mẫu số); thêm điều kiện hợp lệ `neg_mask.any(dim=1)`. | **Ablation dạng mẫu số tương phản:** Kiểm chứng xem việc bỏ các cặp positive khỏi mẫu số có làm gradient kém ổn định (mất lực hãm tự nhiên khi positive đã gần) so với công thức chuẩn `form="out"` hay không. |
| **`ce_scl_w`** | `alpha=0.5`, `num_views=2`, `scl_class_weight=True` | `train.py`: truyền `class_weights` vào `supcon_loss`.<br>`losses.py` (Bước 7): tính trung bình có trọng số `(per_anchor[valid] * weights).sum() / weights.sum()`. | **Giả thuyết cân bằng SupCon bằng trọng số neo (Naive Reweighting):** Kiểm tra xem chỉ tăng trọng số phạt cho các neo thuộc lớp hiếm ở tầng tổng hợp loss đã đủ khắc phục mất cân bằng chưa, hay vẫn thua cơ chế hình học BPB-SCL. |
| **`ce_scl_proto`** | `alpha=0.5`, `num_views=2`, `use_prototypes=True` | `model.py`: khởi tạo trực giao `self.prototypes [C, D]`, gọi `get_prototypes()`.<br>`losses.py` (Bước 0): ghép tâm cụm chuẩn hóa L2 vào `cand_z` với `proto_ids = -(p_labels + 1)`. | **Ablation mảnh ghép P (Prototypes):** Kiểm chứng giả thuyết rằng tâm cụm học được giúp lớp hiếm (dù chỉ có 1 câu trong mini-batch) luôn có điểm neo dương để kéo về (tăng `frac_cross_pos`) và tạo mốc đẩy ổn định cho các lớp khác. |
| **`ce_scl_bal`** | `alpha=0.5`, `num_views=2`, `use_prototypes=True`, `scl_balanced=True` | Kế thừa `ce_scl_proto`, đồng thời bật nhánh `if balanced:` ở Bước 4 của `losses.py`: tính `cand_counts` theo từng lớp rồi trừ `sim - cand_counts.log()` trước `logsumexp`. | **Ablation mảnh ghép P + B (Balanced Contrastive Loss):** Kiểm chứng rằng kết hợp Prototypes với chuẩn hóa mẫu số theo kích thước từng lớp sẽ ngăn lớp đa số lấn át lực đẩy ở mẫu số, giúp lớp hiếm có không gian biểu diễn công bằng hơn. |
| **`ce_scl_bg`** | `alpha=0.5`, `num_views=2`, `bg_aware=True` | `train.py`: `resolve_bg_label()` tìm chỉ số lớp nền (vd `neutral=1` ở VSFC).<br>`losses.py` (Bước 3): với neo lớp nền, `pos_mask` chỉ lấy `same_sample` (view Dropout của chính câu đó), không ghép chéo các câu nền khác. | **Ablation mảnh ghép B (Background-Aware):** Kiểm chứng giả thuyết rằng ngừng ép các câu lớp nền/hỗn tạp (`neutral`, `other`, `clean`) co cụm về cùng một điểm giúp tránh sụp đổ đặc trưng (feature collapse) và nâng chất lượng tách lớp mục tiêu. |
| **`ce_scl_full`** | `alpha=0.5`, `num_views=2`, `use_prototypes=True`, `scl_balanced=True`, `bg_aware=True` | Kích hoạt đồng thời cả 3 nhánh trong `model.py`, `train.py`, `losses.py`: ghép Prototypes (tự động loại prototype của `bg_label`), chuẩn hóa mẫu số `balanced`, và thả lỏng `pos_mask` cho lớp nền. | **Giả thuyết tổng hợp BPB-SCL:** Cả 3 mảnh ghép bổ trợ cộng hưởng (Prototypes cứu lớp hiếm, Balanced cân bằng lực đẩy, Background-Aware bảo vệ cấu trúc đa dạng của lớp nền) cho kết quả `macro_f1` và hình học cụm tốt nhất trên dữ liệu tiếng Việt mất cân bằng có lớp nền. |

---

## PHẦN 5: NGÂN HÀNG CÂU HỎI VẤN ĐÁP & HƯỚNG CẢI TIẾN

### 5.1. 15 câu hỏi phản biện "What-if" (Điều gì xảy ra nếu bỏ/sửa 1 chi tiết?)

Đây là những câu hỏi "xoáy sâu bản chất" giảng viên rất thích dùng để kiểm tra xem bạn có thực sự hiểu từng dòng code hay chỉ đọc thuộc lòng:

**1. Điều gì xảy ra nếu bỏ `F.normalize` trên `z` và `prototypes` trước khi nhân `z @ cand_z.T`?**
* Tích vô hướng $z_i^\top c_j = \|z_i\|\|c_j\|\cos\theta$ không còn nằm trong $[-1, 1]$. Mô hình có thể "gian lận" bằng cách phóng to chuẩn $\|z_i\| \to \infty$ để làm giảm loss cực nhanh (gây tràn số `exp` thành `Inf`/`NaN`), thay vì thực sự học góc phân tách giữa các lớp. Nhiệt độ `tau` lúc này cũng mất hoàn toàn ý nghĩa vật lý.

**2. Điều gì xảy ra nếu thay `BIG_NEG = -1e9` bằng `float("-inf")` trong `src/losses.py`?**
* Khi xuất hiện một hàng mà mọi phần tử sau mặt nạ đều là `-inf` (ví dụ một neo không có positive trong dạng `in`, hoặc cả batch cùng 1 lớp trong `neg_only`), `logsumexp` trả về `-inf`. Khi `backward()`, đạo hàm của softmax tính `exp((-inf) - (-inf))` sinh ra `NaN`. Dù ở Bước 7 ta đã lọc `per_anchor[valid]`, PyTorch autograd vẫn nhân `0 * NaN = NaN`, làm hỏng toàn bộ trọng số mô hình ngay ở bước cập nhật đó.

**3. Điều gì xảy ra nếu quên loại đường chéo chính bằng `self_mask` trong `supcon_loss`?**
* Độ tương đồng của neo với chính nó là $z_i^\top z_i / \tau = 1 / \tau$ (giá trị cực đại tuyệt đối, bằng `10.0` khi $\tau=0.1$).
  * Nếu quên loại khỏi `pos_mask`: mô hình tự kéo mình về chính mình — một tín hiệu vô nghĩa lấn át các cặp positive thật.
  * Nếu quên loại khỏi `den_mask`: mẫu số bị thống trị bởi hạng tử khổng lồ $e^{1/\tau}$, bóp nghẹt xác suất của các cặp positive thực sự và làm sai lệch nghiệm toán học (trượt ngay test `(i)` trong `self_test()`).

**4. Điều gì xảy ra nếu vô tình để `model.eval()` lúc chạy `make_views` (Dropout view) trong `train_one_epoch`?**
* Toàn bộ các lớp Dropout trong PhoBERT bị tắt. Hai bản sao của cùng một câu trong `repeat(2, 1)` đi qua mạng sẽ cho ra hai vector **giống hệt nhau từng bit** ($z_i^{(1)} = z_i^{(2)}$). Mục tiêu tự tương phản giữa 2 góc nhìn trở nên tầm thường ($\cos\theta \equiv 1$ với mọi trọng số), làm mất hoàn toàn hiệu ứng điều chuẩn SimCSE; đặc biệt với lớp nền `bg_aware` (vốn chỉ có duy nhất view cùng câu làm positive), tín hiệu kéo positive trở thành vô ích.

**5. Điều gì xảy ra nếu bỏ `.detach()` ở dòng `sim = sim - sim.max(dim=1, keepdim=True).values.detach()`?**
* Về mặt giá trị toán học thuần túy, đạo hàm của hằng số trừ chung ở cả tử và mẫu softmax tự triệt tiêu bằng 0. Tuy nhiên, bỏ `.detach()` sẽ giữ lại nhánh `max` trong đồ thị tính toán ngược (computation graph), tốn thêm bộ nhớ/tính toán vô ích và có thể sinh nhiễu số học nhỏ ở vị trí phần tử cực đại khi dùng số dấu phẩy động.

**6. Điều gì xảy ra nếu đưa `supcon_loss` vào bên trong khối `with torch.autocast(..., fp16)`?**
* Trong `float16`, giá trị lớn nhất biểu diễn được chỉ là **65,504**. Lập tức hằng số `BIG_NEG = -1e9` tràn xuống thành **`-inf`**, đưa ta quay lại đúng thảm họa `NaN` của Câu 2! Chưa kể sai số làm tròn của `float16` ở phép `logsumexp`, chia `tau` và `cand_counts.log()` sẽ khiến gradient của SupCon cực kỳ nhiễu và dễ sụp loss.

**7. Điều gì xảy ra nếu đặt nhiệt độ `tau` quá nhỏ (ví dụ `0.005`) hoặc quá lớn (ví dụ `2.0`)?**
* **`tau` quá nhỏ (`0.005`):** $1/\tau = 200$, hàm softmax trở nên cực kỳ nhọn (gần như `argmax`), gradient tập trung toàn bộ vào duy nhất vài mẫu negative gần nhất (hardest negatives). Nếu bộ dữ liệu có nhiễu nhãn (label noise — rất phổ biến ở review tiếng Việt), mô hình sẽ bị kéo sai mạnh và bùng nổ gradient.
* **`tau` quá lớn (`2.0`):** Mọi độ tương đồng bị nén phẳng về gần 0, softmax gần như phân bố đều. Mô hình đối xử với hard negative và easy negative gần như nhau, lực đẩy rất yếu khiến các cụm không tách rõ ràng.

**8. Điều gì xảy ra nếu bật `bg_aware=True` trên tập ViOCD (không có lớp nền) hoặc bật `bg_aware=True` với `num_views=1`?**
* **Trên ViOCD (`bg_label="auto"`):** `resolve_bg_label()` trong `src/train.py` đọc ra `None` từ `meta.json` / `DATASET_SPECS`, in cảnh báo và tự động tắt `bg_aware` (trả về `None`) — không gây crash.
* **Với `num_views=1`:** Ngay từ khâu khởi chạy, `config.validate()` sẽ ném `ValueError` vì nếu chỉ có 1 góc nhìn, mọi mẫu thuộc lớp nền sẽ không có bất kỳ mẫu nào thỏa `same_sample & ~self_mask` $\Rightarrow$ mất hoàn toàn cặp positive.

**9. Điều gì xảy ra nếu quên gọi `scaler.unscale_(optimizer)` trước `clip_grad_norm_`?**
* Vì `GradScaler` đã nhân loss lên một hệ số `scale` khổng lồ (mặc định bắt đầu ở $2^{16} = 65536$), mọi gradient sau `backward()` đang lớn gấp $65536$ lần thực tế. Gọi `clip_grad_norm_(..., 1.0)` lúc này sẽ cắt cụt gradient xuống nhỏ hơn $65536$ lần so với bình thường, khiến mô hình gần như **đóng băng, không học được gì**.

**10. Điều gì xảy ra nếu bỏ kiểm tra `scaler.get_scale() >= old_scale` và luôn gọi `scheduler.step()` sau mỗi batch?**
* Khi một batch `fp16` bị tràn số (`inf`/`NaN`), `scaler.step(optimizer)` bỏ qua việc cập nhật trọng số và giảm `scale` đi một nửa. Nếu vẫn gọi `scheduler.step()`, lịch trình learning rate (warmup/decay) sẽ bị đẩy lệch sớm hơn số bước cập nhật thật, đồng thời PyTorch sẽ phát cảnh báo gọi `lr_scheduler.step()` trước `optimizer.step()`.

**11. Điều gì xảy ra nếu quên `.clone()` khi viết `best_state = {k: v.cpu() for k, v in model.state_dict().items()}`?**
* Khi chạy trên GPU, `.cpu()` tạo tensor mới trên RAM nên tình cờ vẫn ổn. Nhưng **khi chạy trên CPU** (như lúc debug hoặc chạy `smoke_test.py`), `.cpu()` chỉ trả về **tham chiếu tới đúng vùng nhớ hiện tại của tham số mô hình**! Các epoch tiếp theo cập nhật trọng số sẽ ghi đè luôn `best_state`, khiến sau khi Early Stopping kích hoạt, ta lại load nhầm trọng số của epoch cuối cùng (đang overfit) thay vì epoch tốt nhất.

**12. Điều gì xảy ra nếu gán `proto_ids = -p_labels` (quên cộng `+ 1`) trong `src/losses.py`?**
* Prototype của lớp `0` sẽ có `proto_id = -0 = 0`, **trùng khớp với `sample_id = 0`** (câu đầu tiên của tập `train`). Điều này gây ra 2 lỗi ngầm nguy hiểm: (1) Nếu lớp `0` là `bg_label`, phép so sánh `same_sample` sẽ nhận nhầm prototype là view cùng câu; (2) Chỉ số `frac_cross_pos` sẽ đếm sai câu đầu tiên vì `other_sentence` tưởng prototype là chính câu đó.

**13. Điều gì xảy ra nếu để mặc định `add_pooling_layer=True` và dùng `outputs.pooler_output` trên PhoBERT?**
* PhoBERT (kiến trúc RoBERTa) không tiền huấn luyện tác vụ Next Sentence Prediction nên lớp `pooler` (`Linear + Tanh`) được khởi tạo ngẫu nhiên hoàn toàn. Dùng `pooler_output` sẽ đặt một lớp phi tuyến ngẫu nhiên chưa học chắn ngay đầu ra encoder, làm chậm hội tụ, dễ bão hòa gradient ở vùng phẳng của hàm `Tanh`, và tốn thêm $768 \times 768 \approx 590\text{K}$ tham số không cần thiết.

**14. Điều gì xảy ra nếu thay `mean` pooling có che `attention_mask` bằng `hidden.mean(dim=1)`?**
* Trong một mini-batch có câu dài 100 token và câu ngắn 5 token, câu ngắn bị đệm 95 token `[PAD]`. Nếu lấy trung bình trực tiếp trên toàn chiều $T$, tới **95% giá trị vector câu ngắn** đến từ các vector padding vô nghĩa, phá hủy hoàn toàn biểu diễn ngữ nghĩa của câu ngắn.

**15. Điều gì xảy ra nếu `fit_transform` TF-IDF trên gộp `train + dev + test` trong `baseline_ml.py` (hoặc tính `class_weights` trên toàn bộ dataset)?**
* Đây là lỗi **rò rỉ phân bố dữ liệu (data leakage)**: thông tin về tần suất xuất hiện từ (IDF) và tỷ lệ nhãn của tập `test` bị lộ vào mô hình lúc huấn luyện. Kết quả đánh giá trên `test` sẽ bị lạc quan giả tạo và không còn phản ánh khả năng tổng quát hóa trên dữ liệu mới ngoài thực tế.

---

### 5.2. Hạn chế hiện tại & 5 hướng cải tiến hợp lý cho giai đoạn tiếp theo

Vì repo hiện tại là **khung thực nghiệm đang phát triển**, việc bạn chủ động chỉ rõ các giới hạn hiện có và đề xuất hướng nâng cấp đúng vị trí file sẽ ghi điểm rất mạnh về tư duy kỹ sư Deep Learning với giảng viên:

| # | Hạn chế hiện tại của khung thực nghiệm | Hướng cải tiến đề xuất | Điểm cắm chính xác trong mã nguồn |
| :-: | :--- | :--- | :--- |
| **1** | **Đa dạng góc nhìn còn hẹp:** `make_views` hiện chỉ dựa vào Dropout mask kiểu SimCSE — giữ nguyên 100% chuỗi token nên độ đa dạng ngữ nghĩa chưa sâu. | Bổ sung các phép tăng cường bảo toàn nhãn (label-preserving text augmentation) như **Token Cutoff / Random Span Masking** (che nhẹ 10–15% token ngẫu nhiên trên view 2), **Back-Translation**, hoặc **EDA có chọn lọc** (tránh xóa từ phủ định tiếng Việt như *"không"*, *"chẳng"*, *"chưa"*). | Hàm `make_views()` trong **`src/train.py`** (đã đánh dấu sẵn chú thích làm extension hook) và `make_collate_fn()` trong **`src/data.py`**. |
| **2** | **Phụ thuộc mini-batch size khi số lớp nhiều / lớp cực hiếm:** Hiện tại các mẫu âm/dương ngoài prototype chỉ đến từ batch hiện tại ($B=32$); bộ `BalancedBatchSampler` đã viết nhưng chưa đưa vào kịch bản chạy chính thức. | (a) Chạy thực nghiệm so sánh `--sampler balanced` trên các tập nhiều lớp mất cân bằng mạnh.<br>(b) Bổ sung **Memory Bank / Momentum Queue** (kiểu MoCo) lưu giữ các vector $z$ và nhãn của các batch gần nhất để mở rộng tập `cand_z` mà không tốn thêm VRAM backward. | (a) Kích hoạt cờ trong **`tools/run_experiments.py`** / **`src/config.py`**.<br>(b) Bổ sung hàng đợi trong **`src/train.py`** và nối trực tiếp vào `cand_z` ở Bước 0 của **`src/losses.py`**. |
| **3** | **Dùng chung 1 learning rate & weight decay cho toàn mạng:** Cả PhoBERT (đã pretrain) lẫn `classifier`, `projector`, `prototypes` (khởi tạo ngẫu nhiên) đều học cùng `lr = 2e-5`; các tham số `bias` và `LayerNorm` cũng đang chịu `weight_decay = 0.01`. | **Tách nhóm tham số (Differential Learning Rates):** Giữ `lr = 2e-5` cho `self.encoder`, tăng `lr = 1e-4` đến `5e-4` cho `classifier`, `projector`, `prototypes` để các tâm cụm hội tụ kịp với backbone; đồng thời đặt `weight_decay = 0.0` cho mọi tham số `bias` và `LayerNorm` theo chuẩn HuggingFace. | Hàm `build_optimizer()` trong **`src/train.py`**. |
| **4** | **Chưa phân biệt mức độ khó của cặp âm/dương (Hard-Negative Mining) & Chưa khai thác prototype lúc suy luận:** Mọi negative khác lớp hiện nhận cùng nhiệt độ `tau`, và `prototypes` bị vứt bỏ hoàn toàn khi suy luận. | (a) Bổ sung **biên góc (additive angular margin)** cho cặp với prototype hoặc trọng số hóa các mẫu negative gần ranh giới.<br>(b) Thử nghiệm **Hybrid Inference** kết hợp điểm `logits` của `classifier` với độ tương đồng cô-sin tới `prototypes` (cho các lớp phi nền) để kiểm chứng liệu có cải thiện biên quyết định trên lớp hiếm hay không. | (a) `supcon_loss()` trong **`src/losses.py`**.<br>(b) `evaluate()` trong **`src/train.py`** và `SCLClassifier` trong **`src/model.py`**. |
| **5** | **Phạm vi kiểm chứng hiện mới chạy chính trên 2 bộ dữ liệu (`vsfc`, `viocd`) và 1 backbone (`phobert-base`):** ViOCD là bài toán nhị phân không có lớp nền (`bg_label=None`), nên chưa phô diễn hết sức mạnh của mảnh ghép Background-Aware. | Mở rộng thí nghiệm sang **UIT-VSMEC** (7 cảm xúc, mất cân bằng nặng, `bg_label="other"`) và **ViHSD** (3 mức thù ghét, lớp nền `bg_label="clean"` chiếm đa số áp đảo) — vốn **đã viết sẵn loader trong `preprocess.py`**; đồng thời đối chiếu đa backbone với **ViSoBERT** (`uitnlp/visobert`) và **XLM-R** để chứng minh tính tổng quát không phụ thuộc vào PhoBERT. | Thêm repo tải trong `HF_REPOS` của **`tools/download_data.py`**; tái sử dụng trực tiếp `DATASET_SPECS` trong **`src/preprocess.py`**, `SEGMENTED_BACKBONE_HINTS` trong **`src/data.py`** và cờ `--backbone` trong **`tools/run_experiments.py`**. |

> 💡 **Bản chất Deep Learning:** Một đồ án xuất sắc không phải là đồ án khẳng định mô hình của mình "hoàn hảo", mà là đồ án **hiểu rõ từng đánh đổi toán học trong mã nguồn hiện tại** (tại sao viết dòng đó, hỏng ở đâu nếu sửa nó) và **vạch ra được lộ trình cải tiến có cơ sở khoa học** ngay trên chính kiến trúc mình đang nắm trong tay.