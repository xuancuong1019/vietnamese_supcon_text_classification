"""Đo và ghi kết quả; DL và ML dùng chung (ARCHITECTURE.md mục 4.6, 5)."""
from __future__ import annotations  # trì hoãn đánh giá type hint (hỗ trợ cú pháp dict | None)

import json  # tuần tự hóa dict/list thành chuỗi JSON để lưu vào CSV và metrics.json
from pathlib import Path  # thao tác đường dẫn tệp/thư mục độc lập hệ điều hành

import numpy as np  # tính toán ma trận cosine embedding và xuất file nén .npz
import pandas as pd  # đọc/ghi nối an toàn summary.csv, history và preds_*.csv
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score  # các thước đo phân loại chuẩn dùng chung cho cả ML và DL


def compute_metrics(y_true, y_pred, label_names) -> dict:  # tính trọn bộ metric phân loại từ nhãn thật [N_split] và nhãn dự đoán [N_split]
    """Truyền đủ danh sách nhãn: lớp không được dự đoán vẫn tính F1 = 0."""
    ids = list(range(len(label_names)))  # danh sách cố định 0..C-1 ép sklearn tính đủ mọi lớp kể cả lớp không xuất hiện trong dự đoán
    precision, recall, f1, support = precision_recall_fscore_support(  # tính P, R, F1 và số mẫu thực tế cho từng lớp -> 4 mảng [C]
        y_true, y_pred, labels=ids, zero_division=0)  # zero_division=0 gán 0 thay vì cảnh báo/NaN khi một lớp hiếm không được dự đoán lần nào
    by_class = lambda values: {n: float(v) for n, v in zip(label_names, values)}  # hàm phụ ánh xạ mảng [C] thành dict {tên_lớp: giá_trị} dễ đọc
    return {  # trả dict metric chuẩn dùng cho early stopping (dev_macro_f1), metrics.json và summary.csv
        "accuracy": float(accuracy_score(y_true, y_pred)),  # độ chính xác tổng thể (tỷ lệ dự đoán đúng trên toàn split)
        "macro_f1": float(f1.mean()),  # trung bình cộng F1 không trọng số qua C lớp — thước đo chính cho dữ liệu mất cân bằng
        "weighted_f1": float(f1_score(y_true, y_pred, labels=ids, average="weighted",  # trung bình F1 có trọng số theo support từng lớp
                                      zero_division=0)),  # đồng bộ xử lý lớp chưa được dự đoán về 0
        "per_class_precision": by_class(precision),  # độ chính xác (Precision) chi tiết từng lớp
        "per_class_recall": by_class(recall),  # độ phủ (Recall) chi tiết từng lớp
        "per_class_f1": by_class(f1),  # điểm F1 từng lớp để đánh giá riêng cải thiện trên lớp hiếm và lớp nền
        "support": {n: int(v) for n, v in zip(label_names, support)},  # số lượng mẫu thật của mỗi lớp trong split
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),  # ma trận nhầm lẫn [C, C] chuyển sang list để dump JSON
    }


def embedding_stats(emb, labels, suffix: str) -> dict:  # đo độ gom cụm (alignment/uniformity) của không gian biểu diễn h hoặc z
    """Cosine trung bình của cặp cùng nhãn, khác nhãn và hiệu của chúng."""
    emb = np.asarray(emb, dtype=np.float32)  # ép mảng embedding về float32 để tính tích vô hướng chính xác, chiều [N, d] hoặc [N, D]
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)  # chuẩn hóa L2 từng hàng [N, 1], chặn mẫu số >= 1e-12 tránh chia 0
    labels = np.asarray(labels)  # mảng nhãn 1D tương ứng từng vector, chiều [N]
    sim = emb @ emb.T  # ma trận cosine tương đồng giữa mọi cặp mẫu trong split, chiều [N, N]
    same = labels[:, None] == labels[None, :]  # mặt nạ True tại cặp (i, j) cùng nhãn ([N, 1] == [1, N]), chiều [N, N]
    not_self = ~np.eye(len(labels), dtype=bool)  # loại bỏ đường chéo chính (cosine của mẫu với chính nó luôn = 1), chiều [N, N]
    cos_same = float(sim[same & not_self].mean()) if (same & not_self).any() else np.nan  # cosine trung bình các cặp cùng lớp khác mẫu (trả NaN nếu không có cặp nào)
    cos_diff = float(sim[~same].mean()) if (~same).any() else np.nan  # cosine trung bình các cặp khác lớp (càng nhỏ càng tách biệt tốt)
    return {f"cos_same_{suffix}": cos_same, f"cos_diff_{suffix}": cos_diff,  # gắn hậu tố (vd: "h", "z") để phân biệt các không gian đặc trưng
            f"cos_gap_{suffix}": cos_same - cos_diff}  # độ chênh lệch cụm (gap càng lớn nghĩa là cùng lớp càng gần, khác lớp càng xa)


def build_summary_row(info: dict, dev: dict, test: dict | None, extra: dict) -> dict:  # đóng gói 1 dòng hoàn chỉnh theo schema chung của summary.csv
    """Một dòng summary. Giá trị dạng dict/list được ghi thành chuỗi JSON."""
    row = dict(info)  # sao chép thông tin định danh run (run_id, dataset, family, method/exp, backbone, seed, ...)
    for split, metrics in (("dev", dev), ("test", test)):  # trải phẳng toàn bộ metric của dev và test thành các cột dev_* và test_*
        for key in dev:  # duyệt theo khóa của dev để bảo đảm tên cột luôn đồng nhất kể cả khi test=None (lúc tune.py tắt eval_test)
            value = metrics[key] if metrics else ""  # để chuỗi rỗng nếu không đánh giá tập test
            if isinstance(value, (dict, list)):  # các trường phức hợp (per_class_f1, confusion_matrix, ...) không thể lưu trực tiếp dạng ô CSV thường
                value = json.dumps(value, ensure_ascii=False)  # chuyển thành chuỗi JSON hợp lệ trong 1 ô CSV, giữ nguyên UTF-8
            row[f"{split}_{key}"] = value  # gán vào cột có tiền tố dev_ hoặc test_
    row.update(extra)  # bổ sung các cột phụ (n_params, train_time_sec, embedding_stats, siêu tham số extra, ...)
    return row  # trả dict 1 hàng sẵn sàng truyền vào append_row()


def _append(path, new: pd.DataFrame) -> None:  # hàm lõi ghi nối CSV an toàn (atomic write) và chống trùng lặp theo run_id
    """Nối vào CSV; dòng cũ cùng run_id bị thay (tránh trùng khi chạy lại)."""
    path = Path(path)  # chuẩn hóa đường dẫn đích thành đối tượng Path
    path.parent.mkdir(parents=True, exist_ok=True)  # tạo sẵn thư mục cha nếu chưa tồn tại
    if path.exists() and path.stat().st_size > 0:  # chỉ đọc file cũ khi file tồn tại và không rỗng (tránh lỗi EmptyDataError)
        old = pd.read_csv(path)  # nạp dữ liệu lịch sử hiện có trong CSV
        old = old[~old["run_id"].isin(new["run_id"])]  # xóa các dòng cũ trùng run_id để bản ghi mới ghi đè sạch sẽ
        frames = [df for df in (old, new) if not df.empty]  # lọc bỏ DataFrame rỗng trước khi concat để tránh cảnh báo/sai dtype
        new = pd.concat(frames, ignore_index=True) if frames else new  # nối dữ liệu cũ đã lọc với dữ liệu mới
    tmp = path.with_suffix(path.suffix + ".tmp")  # tạo đường dẫn file tạm (vd: summary.csv.tmp) cùng thư mục
    new.to_csv(tmp, index=False)  # ghi toàn bộ bảng ra file tạm trước để tránh làm hỏng file gốc nếu bị ngắt giữa chừng
    tmp.replace(path)  # đổi tên file tạm đè lên file đích một cách nguyên tử (atomic) trên hệ điều hành


def append_row(path, row: dict) -> None:  # ghi nối 1 dòng kết quả (thường gọi cuối cùng để chốt run vào summary.csv)
    _append(path, pd.DataFrame([row]))  # bọc dict thành DataFrame 1 dòng rồi gọi cơ chế ghi an toàn _append()


def append_history(rows: list[dict], path) -> None:  # ghi nối lịch sử huấn luyện theo từng epoch của 1 run vào history.csv
    _append(path, pd.DataFrame(rows))  # chuyển danh sách dict từng epoch thành DataFrame và ghi đè theo run_id qua _append()


def run_is_done(run_id: str, summary_path) -> bool:  # kiểm tra run đã hoàn tất chưa để baseline_ml.py và train.py bỏ qua khi chạy lại
    path = Path(summary_path)  # chuyển đường dẫn summary.csv sang Path
    return (  # chỉ coi là hoàn tất khi file tồn tại, có nội dung và chứa đúng run_id (vì summary.csv luôn được ghi sau cùng)
        path.exists()  # file summary.csv đã được tạo
        and path.stat().st_size > 0  # file không rỗng
        and run_id in set(pd.read_csv(path)["run_id"])  # run_id đã xuất hiện trong cột run_id của summary.csv
    )


def save_json(path, content: dict) -> None:  # lưu báo cáo chi tiết (metrics.json) dạng JSON dễ đọc
    path = Path(path)  # chuẩn hóa đường dẫn tệp đích
    path.parent.mkdir(parents=True, exist_ok=True)  # tự động tạo thư mục runs/<run_id>/ nếu chưa có
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")  # ghi JSON thụt lề 2 dấu cách, giữ nguyên tiếng Việt có dấu


def save_predictions(path, ids, texts, y_true, y_pred, probs=None) -> None:  # lưu kết quả dự đoán từng mẫu ra preds_{split}.csv để phân tích lỗi
    """id, text, y_true, y_pred, (prob_0..prob_C-1)."""
    preds = pd.DataFrame({"id": ids, "text": texts, "y_true": y_true, "y_pred": y_pred})  # tạo bảng 4 cột cơ bản dùng chung cho cả ML và DL
    if probs is not None:  # với mô hình DL có phân phối softmax probs [N_split, C] (LinearSVC không có xác suất nên truyền None)
        for c in range(probs.shape[1]):  # duyệt từng lớp 0..C-1
            preds[f"prob_{c}"] = probs[:, c]  # thêm cột xác suất dự đoán cho lớp c
    Path(path).parent.mkdir(parents=True, exist_ok=True)  # đảm bảo thư mục lưu run đã tồn tại
    preds.to_csv(path, index=False)  # xuất bảng dự đoán ra CSV không kèm chỉ số dòng


def save_embeddings(path, ids, y_true, arrays: dict) -> None:  # lưu các mảng đặc trưng (h, z) ra file nén .npz để trực quan hóa (t-SNE/UMAP)
    """arrays: {"h": [N,d], "z": [N,D]} lưu float16 để tiết kiệm đĩa."""
    small = {k: np.asarray(v, dtype=np.float16) for k, v in arrays.items()}  # nén từng ma trận embedding về float16 giảm một nửa dung lượng lưu trữ
    np.savez_compressed(path, **small, y=np.asarray(y_true), id=np.asarray(ids, dtype=str))  # lưu nén cùng nhãn thật y [N] và mã mẫu id [N]