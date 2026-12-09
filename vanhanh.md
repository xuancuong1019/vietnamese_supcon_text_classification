## **2. Luồng vận hành & liên kết dữ liệu (End-to-End Pipeline)**

Chuỗi thực thi thực tế từ lúc dựng môi trường đến khi xuất báo cáo diễn ra như sau:

`Tải dữ liệu thô` $\rightarrow$ `Tiền xử lý` $\rightarrow$ `Kiểm thử (Smoke Test)` $\rightarrow$ `Tuning (& chạy thử 1 epoch chọn max_length)` $\rightarrow$ `Thực nghiệm chính & Batch` $\rightarrow$ `Lưu trữ kết quả` $\rightarrow$ `Notebook báo cáo`

*(Lưu ý thực tế trong `README.md`: `tools/smoke_test.py` dùng dữ liệu giả tự sinh trong `smoke_tmp/` nên có thể chạy ngay sau `pip install -r requirements.txt` để xác nhận code không lỗi trước cả khi tải dữ liệu thật).*

1. **Tải dữ liệu thô (`tools/download_data.py`):** Kéo các file `.parquet` từ nhánh `refs/convert/parquet` của HuggingFace Hub về `data/raw/vsfc/` và `data/raw/viocd/`.

2. **Tiền xử lý (`src/preprocess.py --segment`):** Đọc `data/raw/<ds>/`, chuẩn hóa văn bản, tách từ bằng `underthesea`, kiểm tra rò rỉ và sinh ra thư mục `data/processed/<ds>/` gồm:
   - `{train,dev,test}.csv` (cột: `id`, `text`, `text_seg`, `label`): nguồn dữ liệu chuẩn cấp cho cả `src/data.py` (DL dùng `text_seg`) và `src/baseline_ml.py` (ML dùng `text`).
   - **`meta.json`**: tệp siêu dữ liệu cầu nối chứa `num_labels`, `label_names` (quy định thứ tự nhãn `0..C-1`), kích thước từng tập (`sizes`), phân bố nhãn (`train_label_counts`, `label_counts`), `imbalance_ratio`, thống kê độ dài từ, số câu trùng giữa các tập (`leakage_exact_dupes`) và thông tin bộ tách từ. Cả `src/data.py` lẫn `src/baseline_ml.py` đều gọi `load_meta()` đọc tệp này để khởi tạo số lớp đầu ra, kiểm tra cấu hình và đính kèm vào báo cáo kết quả.

3. **Kiểm thử (`tools/smoke_test.py`):** Chạy `src/losses.py` (`self_test`) rồi dựng dữ liệu Parquet giả + mô hình RoBERTa tí hon trong `smoke_tmp/`, gọi xuyên suốt `preprocess.py` $\rightarrow$ `run_experiments.py` (`main`, `batch`) $\rightarrow$ `tune.py` và kiểm tra (`assert`) toàn bộ cấu trúc tệp đầu ra.

4. **Chạy nháp chọn `max_length` & Tuning (`src/train.py` & `tools/tune.py`):**
   - Chạy thử 1 epoch với `--eval_test false --output_dir results_try` để đọc cột `token_stats` trong `results_try/summary.csv`, từ đó chọn `--max_length` phù hợp (tối đa 256).
   - Chạy tay `tools/tune.py` (luôn ép `--eval_test false --save_embeddings false`) quét lưới `alpha` $\times$ `tau` cho `ce_scl`, ghi từng lượt chạy vào `results_tune/summary.csv` rồi gộp theo cấu hình xuất ra **`results_tune/tuning.csv`** (bảng xếp hạng `mean`, `std`, `count` của `dev_macro_f1`). Nhóm đọc `tuning.csv` để chốt cặp `--alpha` và `--tau` tốt nhất cho từng bộ dữ liệu.

5. **Thực nghiệm chính & khảo sát Batch (`tools/run_experiments.py`):**
   - Nhóm `--groups main`: Gọi `src/baseline_ml.py` (1 lần, `seed=0`) và `src/train.py` cho 3 cấu hình `ce`, `ce_multiview`, `ce_scl` qua 3 seed (`42, 43, 44`) với `eval_test=True`.
   - Nhóm `--groups batch`: Gọi `src/train.py` cho `ce` và `ce_scl` ở `--batch_size 16` và `64` với `--eval_test false` (mốc `batch_size=32` tận dụng từ `main`).

6. **Lưu trữ kết quả (`src/results.py` ghi vào `results/`):**
   - **`results/summary.csv`**: Bảng tổng hợp trung tâm (mỗi `run_id` một dòng cho cả ML và DL), lưu toàn bộ tham số `Config`, các độ đo `dev_*` và `test_*`, thống kê hình học cosine (`cos_same_*`, `cos_diff_*`, `cos_gap_*`), `best_epoch`, thống kê positive của SupCon, thời gian, `peak_vram_mb`, `token_stats`. Đồng thời đóng vai trò **sổ cái kiểm tra hoàn thành** (`run_is_done`) để bỏ qua các run đã xong khi chạy lại.
   - **`results/history.csv`**: Nhật ký theo từng `(run_id, epoch)` của các mô hình DL (`train_loss`, `train_ce`, `train_scl`, `dev_loss`, `dev_macro_f1`, `grad_norm`, `lr`, `epoch_time_sec`...).
   - **`results/runs/<run_id>/`**: Lưu chi tiết cấp độ mẫu của từng run, gồm `config.json` (chỉ DL), `metrics.json` (độ đo đầy đủ kèm `data_meta`), `preds_dev.csv` & `preds_test.csv` (`id`, `text`, `y_true`, `y_pred`, và `prob_*` cho DL), cùng `embeddings_dev.npz` & `embeddings_test.npz` (nén `float16` chứa vector `h`, `z` [khi `alpha > 0`], `y`, `id`).

7. **Notebook báo cáo (`rp_nb.ipynb`):** Chỉ đọc `results/summary.csv`, `results/history.csv` (nối qua khóa `run_id`) và `results/runs/<run_id>/{preds_test.csv, embeddings_test.npz}` để tính thống kê, vẽ biểu đồ, chạy t-SNE, trích xuất ca lỗi và xuất toàn bộ bảng `.csv` + hình `.png` sang thư mục `report/`.