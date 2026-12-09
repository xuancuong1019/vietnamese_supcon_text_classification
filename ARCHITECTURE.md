# ARCHITECTURE

## 1. Phân công file
| File | Chỉ làm việc này |
|---|---|
| tools/download_data.py | tải file thô vào data/raw/<ds>/ |
| src/preprocess.py | raw -> data/processed/<ds>/{train,dev,test}.csv + meta.json |
| src/config.py | mọi tham số, preset, run_id |
| src/data.py | đọc CSV, thống kê token, collate, sampler, DataLoader |
| src/model.py | encoder, pooling, đầu phân loại, projection head |
| src/losses.py | CE, SupCon, self_test |
| src/train.py | điều phối một run |
| src/baseline_ml.py | TF-IDF ký tự + Linear SVM |
| src/results.py | tính metric, ghi file |
| tools/run_experiments.py | danh sách run chính thức (main, batch) |
| tools/tune.py | chọn alpha, tau trên dev; chạy tay |
| tools/smoke_test.py | kiểm tra pipeline bằng dữ liệu giả |

Project KHÔNG vẽ hình, không lập bảng báo cáo. Việc đó thuộc notebook riêng, chỉ đọc results/.

## 2. Dữ liệu chuẩn
CSV: id, text, text_seg (khi --segment), label.
vsfc: 0 negative, 1 neutral, 2 positive. viocd: 0 non_complaint, 1 complaint.
meta.json: kích thước, phân bố nhãn từng split, độ dài, câu trùng giữa split.

## 3. Mô hình và loss
h = pooling(encoder); logits = Linear(dropout(h)); z = normalize(MLP(h)).
L = alpha * SupCon(z) + (1 - alpha) * CE(logits).
Preset chính: ce, ce_multiview, ce_scl. Các preset và sampler balanced khác vẫn còn trong
code nhưng không thuộc kế hoạch chạy.
Chọn epoch theo dev macro-F1, tối đa 15 epoch, patience 3. Test chỉ khi eval_test=True.

## 4. Kết quả
results/
  summary.csv   mỗi run một dòng (DL và ML)
  history.csv   mỗi (run, epoch) một dòng
  runs/<run_id>/

summary.csv:
- Mọi trường của Config; run_id, family, method.
- dev_* và test_*: accuracy, macro_f1, weighted_f1, per_class_precision/recall/f1,
  support, confusion_matrix (dict/list là chuỗi JSON). test_* trống nếu eval_test=False.
- cos_{same,diff,gap}_{h,z}_{dev,test}; z chỉ có khi alpha > 0.
- best_epoch, epochs_run, steps_per_epoch, scl_avg_pos, scl_frac_cross_pos.
- n_params, n_trainable_params, train_time_sec, {dev,test}_infer_time_sec, peak_vram_mb.
  (infer_time gồm cả việc lấy embedding.)
- token_stats, gpu, phiên bản, finished_at.
- ML: extra (best_C, dev F1 theo C), vocab_size.

history.csv: epoch, train_loss, train_ce, train_scl, scl_avg_pos, scl_frac_cross_pos,
dev_loss, dev_accuracy, dev_macro_f1, dev_weighted_f1, dev_per_class_f1, grad_norm
(trước khi cắt), lr, epoch_time_sec.

runs/<run_id>/:
- config.json (chỉ DL), metrics.json (metric đầy đủ, tên nhãn, meta dữ liệu)
- preds_dev.csv, preds_test.csv: id, text, y_true, y_pred, prob_* (SVM không có prob)
- embeddings_dev.npz, embeddings_test.npz: h, z, y, id (chỉ DL, float16)

Không lưu checkpoint và embedding của train.
