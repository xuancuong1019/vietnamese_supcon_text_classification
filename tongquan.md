Đồng đội của bạn đã thiết kế và hiện thực hóa một **khung thực nghiệm (experimental framework)** hoàn chỉnh, chuẩn mực và có tính tái lập cao để khảo sát hiệu quả của **Supervised Contrastive Learning (SupCon)** kết hợp mô hình ngôn ngữ tiền huấn luyện `vinai/phobert-base` cho bài toán phân loại văn bản tiếng Việt trên hai bộ dữ liệu có bản chất và số lớp khác nhau:

- **UIT-VSFC:** Phân loại cảm xúc phản hồi sinh viên gồm 3 lớp (`negative`, `neutral`, `positive`).
- **ViOCD:** Phát hiện bình luận phàn nàn thương mại điện tử gồm 2 lớp (`non_complaint`, `complaint`).

Để đánh giá khách quan xem SupCon có thực sự mang lại giá trị vượt trội hay không, hệ thống xây dựng một chuỗi đối sánh có kiểm soát chặt chẽ, bao gồm:

1. **Baseline học máy truyền thống:** Sử dụng đặc trưng n-gram ký tự kết hợp SVM tuyến tính (`tfidf_char_svm`).
2. **PhoBERT + Cross-Entropy:** Mô hình PhoBERT huấn luyện bằng hàm mất mát Cross-Entropy tiêu chuẩn (`ce`).
3. **PhoBERT + Multi-view Cross-Entropy:** Biến thể đối chứng nhân đôi view bằng mặt nạ dropout kiểu SimCSE nhưng không sử dụng loss tương phản (`ce_multiview`), nhằm bóc tách riêng lợi ích của việc tăng cường dữ liệu bằng dropout.
4. **PhoBERT + Cross-Entropy + SupCon:** Mô hình kết hợp đầy đủ Cross-Entropy và Supervised Contrastive Learning (`ce_scl`), cùng các biến thể mở rộng phục vụ khảo sát và ablation đã được cài đặt trong mã nguồn.

Toàn bộ quy trình được mô-đun hóa theo nguyên tắc đơn nhiệm, bao gồm:

- **Tải dữ liệu:** Tự động tải dữ liệu Parquet gốc từ HuggingFace (`tools/download_data.py`).
- **Tiền xử lý:** Làm sạch văn bản mạng xã hội, kiểm toán trùng lặp và tách từ tiếng Việt đồng nhất bằng `underthesea` (`src/preprocess.py`).
- **Kiểm thử:** Tự kiểm thử toán học hàm mất mát và kiểm thử tích hợp toàn luồng không cần Internet bằng mô hình tí hon (`src/losses.py`, `tools/smoke_test.py`).
- **Tối ưu siêu tham số:** Chạy nháp đo phân phối độ dài token để lựa chọn `max_length`, tìm kiếm lưới siêu tham số `alpha` và `tau` độc lập trên tập dev (`tools/tune.py`).
- **Điều phối thực nghiệm:** Huấn luyện đa seed (`42`, `43`, `44`) ở nhóm thực nghiệm chính (`main`) và nhóm khảo sát kích thước lô (`batch`) thông qua `tools/run_experiments.py`.
- **Báo cáo kết quả:** Tách biệt hoàn toàn khâu huấn luyện khỏi khâu lập bảng và vẽ biểu đồ báo cáo trong notebook chỉ đọc `rp_nb.ipynb`.

Xuyên suốt dự án, tính khoa học và khả năng tái lập được đảm bảo nghiêm ngặt thông qua các cơ chế:

- Cố định seed toàn cục.
- Chỉ khớp TF-IDF và tính trọng số lớp (`class_weights`) trên tập train.
- Lưu best checkpoint ngay trên RAM dựa trên `dev_macro_f1`, kết hợp cơ chế dừng sớm (early stopping).
- Khóa cứng tập test (`eval_test=False`) trong mọi bước thử nghiệm, tuning và khảo sát batch size nhằm chống rò rỉ dữ liệu (data leakage).
- Quản lý trạng thái bằng định danh `run_id` duy nhất, giúp nối tiếp phiên chạy an toàn trên các môi trường giới hạn tài nguyên như Kaggle.