"""Baseline ML duy nhất: TF-IDF ký tự + Linear SVM, cùng CSV và metric với DL."""
from __future__ import annotations  # cho phép trì hoãn đánh giá type hint (chuỗi hóa chú thích kiểu)

import argparse  # phân tích tham số dòng lệnh (CLI)
import json  # tuần tự hóa dict siêu tham số thành chuỗi JSON để lưu vào CSV
import time  # đo tổng thời gian trích xuất đặc trưng và huấn luyện
from pathlib import Path  # thao tác đường dẫn tệp/thư mục độc lập hệ điều hành

from sklearn.feature_extraction.text import TfidfVectorizer  # chuyển văn bản thành ma trận thưa TF-IDF
from sklearn.svm import LinearSVC  # bộ phân loại SVM tuyến tính, chạy nhanh trên đặc trưng thưa nhiều chiều

import results  # module nội bộ src/results.py: tính metric, lưu dự đoán/JSON và ghi summary.csv
from config import Config  # dataclass cấu hình từ src/config.py (dùng để truyền dataset và data_dir)
from data import load_meta, read_split  # hàm từ src/data.py: đọc meta.json và CSV từng split

METHOD = "tfidf_char_svm"  # tên phương pháp cố định dùng làm định danh trong run_id và summary.csv
C_GRID = (0.1, 0.3, 1, 3, 10)  # lưới siêu tham số điều chuẩn C của SVM (C nhỏ: phạt nhẹ/dễ underfit, C lớn: phạt nặng)


def run_baseline(dataset: str, data_dir: str, output_dir: str) -> None:  # chạy trọn vẹn 1 thực nghiệm baseline ML cho 1 dataset
    run_id = f"{dataset}__ml__{METHOD}__seed0"  # mã định danh duy nhất; baseline ML tất định nên cố định seed0
    summary_path = Path(output_dir) / "summary.csv"  # đường dẫn file tổng hợp kết quả chung với pipeline DL
    if results.run_is_done(run_id, summary_path):  # kiểm tra summary.csv: đã chạy xong trước đó thì bỏ qua
        print(f"[bỏ qua] {run_id}")  # thông báo bỏ qua run đã tồn tại
        return  # thoát sớm, không huấn luyện lại
    cfg = Config(dataset=dataset, data_dir=data_dir)  # tạo đối tượng Config tối thiểu để các hàm bên data.py xác định thư mục
    meta = load_meta(cfg)  # đọc data/processed/<dataset>/meta.json chứa danh sách nhãn và thống kê
    label_names = meta["label_names"]  # danh sách tên các lớp theo đúng thứ tự chỉ số nhãn 0..C-1
    frames = {s: read_split(cfg, s) for s in ("train", "dev", "test")}  # đọc 3 file CSV thành dict DataFrame (giữ nguyên chuỗi rỗng)
    texts = {s: df["text"].astype(str).tolist() for s, df in frames.items()}  # lấy cột text thô (không cần text_seg như PhoBERT) thành list[str]
    y = {s: df["label"].to_numpy() for s, df in frames.items()}  # chuyển nhãn từng split thành mảng 1D NumPy [N_split]

    start = time.time()  # mốc thời gian bắt đầu tính train_time_sec (gồm cả TF-IDF và grid search)
    vectorizer = TfidfVectorizer(  # khởi tạo bộ trích xuất TF-IDF mức ký tự
        analyzer="char_wb",  # tách n-gram ký tự trong ranh giới từ (chịu nhiễu teencode/lỗi chính tả tiếng Việt tốt)
        ngram_range=(2, 5)  # lấy các cụm liên tiếp từ 2 đến 5 ký tự
    )
    x = {"train": vectorizer.fit_transform(texts["train"])}  # CHỈ fit từ điển & IDF trên train để tránh data leakage -> ma trận thưa [N_train, V_tfidf]
    x.update({s: vectorizer.transform(texts[s]) for s in ("dev", "test")})  # chiếu dev/test sang cùng không gian đặc trưng [N_split, V_tfidf]
    best_f1, dev_by_c = -1.0, {}  # khởi tạo điểm macro_f1 cao nhất trên dev và dict ghi lại kết quả từng giá trị C
    for c in C_GRID:  # duyệt từng hệ số C để chọn mô hình tốt nhất trên tập dev
        candidate = LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=0)  # tự cân bằng trọng số lớp hiếm, tăng max_iter để hội tụ, cố định seed
        candidate.fit(x["train"], y["train"])  # huấn luyện SVM tuyến tính trên ma trận thưa train
        f1 = results.compute_metrics(y["dev"], candidate.predict(x["dev"]),  # dự đoán trên dev và tính toàn bộ metric phân loại
                                     label_names)["macro_f1"]  # trích riêng macro_f1 làm tiêu chí chọn C tốt nhất
        dev_by_c[str(c)] = f1  # lưu lịch sử dev macro_f1 ứng với từng giá trị C (key chuỗi để dump JSON)
        if f1 > best_f1:  # nếu cấu hình C hiện tại cải thiện kết quả trên dev
            best_f1, best_c, model = f1, c, candidate  # cập nhật điểm tốt nhất, C tối ưu và giữ lại mô hình tốt nhất
    train_time = time.time() - start  # tổng thời gian vector hóa + dò lưới C (tính bằng giây)

    run_dir = Path(output_dir) / "runs" / run_id  # thư mục lưu chi tiết (metrics.json, preds_*.csv) của riêng run này
    metrics = {}  # dict chứa kết quả đánh giá đầy đủ cho dev và test
    for split in ("dev", "test"):  # đánh giá mô hình tối ưu trên dev và chạm tập test đúng 1 lần duy nhất
        y_pred = model.predict(x[split])  # dự đoán nhãn [N_split] trên split hiện tại
        metrics[split] = results.compute_metrics(y[split], y_pred, label_names)  # tính accuracy, macro/weighted F1, P/R/F1 từng lớp, confusion matrix
        results.save_predictions(run_dir / f"preds_{split}.csv", frames[split]["id"],  # lưu bảng dự đoán từng mẫu ra CSV để phân tích lỗi sau này
                                 texts[split], y[split], y_pred)  # truyền kèm văn bản gốc, nhãn thật và nhãn dự đoán
    extra = {"extra": json.dumps({"best_C": best_c, "dev_macro_f1_by_C": dev_by_c}),  # đóng gói kết quả dò lưới C thành chuỗi JSON cho cột extra
             "n_params": model.coef_.size + model.intercept_.size,  # tổng số tham số tuyến tính (trọng số + bias) để so sánh quy mô với DL
             "vocab_size": len(vectorizer.vocabulary_),  # số lượng đặc trưng char n-gram học được trên tập train
             "train_time_sec": round(train_time, 1)}  # thời gian chạy làm tròn 1 chữ số thập phân
    results.save_json(run_dir / "metrics.json",  # lưu toàn bộ báo cáo chi tiết của run ra file JSON
                      {"label_names": label_names, **metrics, "extra": extra,  # gộp danh sách nhãn, metric dev/test và thông tin bổ sung
                       "data_meta": meta})  # đính kèm metadata bộ dữ liệu để đảm bảo khả năng truy vết
    info = {"run_id": run_id, "dataset": dataset, "family": "ml", "method": METHOD,  # thông tin định danh hàng kết quả theo chuẩn chung với DL
            "backbone": "", "seed": 0}  # baseline ML không dùng Transformer backbone nên để chuỗi rỗng
    results.append_row(summary_path, results.build_summary_row(  # ghi nối 1 dòng vào summary.csv sau cùng để đánh dấu run hoàn tất an toàn
        info, metrics["dev"], metrics["test"], extra))  # chuẩn hóa thành đúng schema cột của summary.csv
    print(f"[xong] {run_id}: test_macro_f1={metrics['test']['macro_f1']:.4f}")  # in nhanh kết quả test macro_f1 ra terminal


def main() -> None:  # điểm vào khi chạy file trực tiếp từ CLI
    parser = argparse.ArgumentParser()  # khởi tạo bộ đọc tham số dòng lệnh
    parser.add_argument("--dataset", required=True)  # bắt buộc truyền tên bộ dữ liệu (vsfc, viocd, vsmec, vihsd)
    parser.add_argument("--data_dir", default="data/processed")  # thư mục chứa dữ liệu đã tiền xử lý
    parser.add_argument("--output_dir", default="results")  # thư mục gốc lưu runs/ và summary.csv
    args = parser.parse_args()  # phân tích tham số truyền từ dòng lệnh
    run_baseline(args.dataset, args.data_dir, args.output_dir)  # gọi hàm chạy baseline với các tham số đã đọc


if __name__ == "__main__":  # chỉ thực thi khi chạy trực tiếp (không chạy nếu bị import làm module)
    main()  # khởi chạy chương trình