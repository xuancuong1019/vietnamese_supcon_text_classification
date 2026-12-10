"""Từ CSV chuẩn đến DataLoader (ARCHITECTURE.md mục 4.3)."""
from __future__ import annotations  # trì hoãn đánh giá type hint (hỗ trợ chú thích kiểu hiện đại)

import json  # đọc file meta.json chứa metadata và danh sách nhãn của dataset
from pathlib import Path  # ghép đường dẫn tệp dữ liệu độc lập hệ điều hành

import numpy as np  # đếm tần suất lớp, tính phân vị độ dài token và lấy mẫu ngẫu nhiên
import pandas as pd  # đọc các file split train/dev/test dạng CSV thành DataFrame
import torch  # tạo tensor nhãn/chỉ số và generator cố định seed cho DataLoader
from torch.utils.data import DataLoader, Sampler  # nạp dữ liệu theo batch và định nghĩa sampler tùy chỉnh


def load_meta(cfg) -> dict:  # đọc metadata của bộ dữ liệu (num_labels, label_names, bg_label, ...)
    path = Path(cfg.data_dir) / cfg.dataset / "meta.json"  # đường dẫn tới data/processed/<dataset>/meta.json do preprocess.py tạo
    return json.loads(path.read_text(encoding="utf-8"))  # đọc chuỗi UTF-8 và giải mã thành dict Python


def read_split(cfg, split: str) -> pd.DataFrame:  # đọc 1 split ("train", "dev", hoặc "test") thành DataFrame
    """Đọc một split. keep_default_na=False: câu "null"/"nan" vẫn là chuỗi."""
    path = Path(cfg.data_dir) / cfg.dataset / f"{split}.csv"  # trỏ tới file CSV của split tương ứng
    return pd.read_csv(path, keep_default_na=False)  # ngăn pandas biến chuỗi rỗng hoặc từ "nan"/"null" thành float NaN gây lỗi tokenizer


# Các họ backbone yêu cầu văn bản đã tách từ (âm tiết nối bằng '_')
SEGMENTED_BACKBONE_HINTS = ("phobert",)  # từ khóa nhận diện backbone được tiền huấn luyện trên tiếng Việt đã tách từ


def needs_word_segmentation(backbone: str) -> bool:  # kiểm tra backbone hiện tại có cần văn bản tách từ (text_seg) không
    """Trả True nếu backbone (như PhoBERT) cần cột text_seg; ViSoBERT/XLM-R thì không."""
    name = backbone.lower()  # chuẩn hóa về chữ thường để so khớp không phân biệt hoa/thường
    return any(hint in name for hint in SEGMENTED_BACKBONE_HINTS)  # trả True nếu tên backbone chứa từ khóa (vd: "vinai/phobert-base")


def resolve_text_col(cfg, df: pd.DataFrame) -> str:  # xác định cột văn bản đầu vào cho tokenizer dựa trên cfg.text_col và backbone
    """auto: PhoBERT dùng văn bản đã tách từ, backbone khác dùng văn bản thường."""
    col = cfg.text_col  # lấy cấu hình người dùng chọn ("auto", "text", hoặc "text_seg")
    if col == "auto":  # chế độ tự động chọn theo loại backbone
        col = "text_seg" if needs_word_segmentation(cfg.backbone) else "text"  # PhoBERT dùng text_seg, backbone khác dùng text gốc
    if col not in df.columns:  # kiểm tra cột đã chọn có thực sự tồn tại trong CSV không
        raise ValueError(f"Thiếu cột {col}. Chạy lại preprocess.py với --segment.")  # báo lỗi rõ cách khắc phục nếu thiếu text_seg
    return col  # trả tên cột hợp lệ để trích xuất mẫu huấn luyện


def make_collate_fn(tokenizer, max_length: int):  # hàm bậc cao tạo collate_fn gắn sẵn tokenizer và ngưỡng cắt max_length
    """Trả về hàm gom list[(text, label, idx)] thành một batch tensor."""
    def collate(samples):  # nhận list gồm B bộ (text, label, idx) từ DataLoader
        texts, labels, idx = zip(*samples)  # tách danh sách B tuple thành 3 tuple riêng biệt, mỗi tuple dài B
        encoded = tokenizer(  # mã hóa đồng thời cả B câu trong batch
            list(texts),  # chuyển tuple chuỗi sang list[str] theo yêu cầu HuggingFace tokenizer
            padding=True,  # padding động theo câu dài nhất trong batch hiện tại (T <= max_length) để tiết kiệm VRAM/tính toán
            truncation=True,  # cắt bớt token vượt quá max_length
            max_length=max_length,  # giới hạn chiều dài chuỗi T tối đa theo cfg.max_length
            return_tensors="pt",  # trả về PyTorch tensor sẵn sàng đưa vào model
        )
        return {  # trả dict tensor đầu vào chuẩn cho vòng lặp train/eval trong train.py
            "input_ids": encoded["input_ids"],  # mã token đã padding, chiều [B, T]
            "attention_mask": encoded["attention_mask"],  # mặt nạ 1 (token thật) / 0 (padding), chiều [B, T]
            "labels": torch.tensor(labels, dtype=torch.long),  # nhãn lớp dạng số nguyên 64-bit cho CrossEntropy, chiều [B]
            "idx": torch.tensor(idx, dtype=torch.long),  # chỉ số dòng gốc trong split để khớp lại thứ tự khi lưu preds/embeddings, chiều [B]
        }
    return collate  # trả về closure collate cho tham số collate_fn của DataLoader


def compute_class_weights(labels, num_labels: int) -> torch.Tensor:  # tính trọng số nghịch đảo tần suất lớp cho dữ liệu mất cân bằng
    """w_c = N / (C * N_c), chỉ tính trên train. Trả tensor [C]."""
    counts = np.bincount(labels, minlength=num_labels)  # đếm số mẫu N_c của từng lớp 0..C-1 -> mảng [C]
    if (counts == 0).any():  # kiểm tra tránh phép chia cho 0 nếu tập train bị khuyết hẳn một lớp
        raise ValueError(f"Có lớp không xuất hiện trong train: {counts}")  # dừng sớm vì không thể tính trọng số hợp lệ
    return torch.tensor(len(labels) / (num_labels * counts), dtype=torch.float32)  # công thức w_c = N_train / (C * N_c) -> tensor float32 [C]


class BalancedBatchSampler(Sampler):  # sampler tùy chỉnh đảm bảo mỗi batch có phân bố lớp cân bằng (K lớp × M mẫu)
    """Mỗi batch gồm K lớp, mỗi lớp M mẫu. Lớp hiếm sẽ bị lấy lặp."""

    def __init__(self, labels, k: int, m: int, seed: int):  # khởi tạo với mảng nhãn train, số lớp K, số mẫu/lớp M và seed
        labels = np.asarray(labels)  # chuyển list nhãn sang mảng NumPy 1D để tìm chỉ số nhanh
        self.by_class = {int(c): np.where(labels == c)[0] for c in np.unique(labels)}  # gom danh sách chỉ số mẫu theo từng lớp c
        self.k, self.m = k, m  # lưu K (classes_per_batch) và M (samples_per_class); tổng 1 batch = K * M = B
        self.num_batches = max(1, len(labels) // (k * m))  # giữ tổng số bước/epoch xấp xỉ random sampler (tối thiểu 1 batch)
        self.rng = np.random.default_rng(seed)  # bộ sinh số ngẫu nhiên riêng giúp tái lập thứ tự lấy mẫu giữa các lần chạy

    def __len__(self) -> int:  # trả số batch trong 1 epoch để DataLoader/scheduler tính tổng số bước huấn luyện
        return self.num_batches  # số lượng batch đã tính cố định ở __init__

    def __iter__(self):  # generator sinh lần lượt danh sách K*M chỉ số mẫu cho mỗi batch trong epoch
        queues = {c: [] for c in self.by_class}  # hàng đợi chỉ số chưa dùng của từng lớp để tránh lặp mẫu quá sớm
        classes = list(self.by_class)  # danh sách các lớp hiện có trong tập train
        for _ in range(self.num_batches):  # lặp đủ số batch của 1 epoch
            batch = []  # khởi tạo danh sách chỉ số cho batch hiện tại
            for c in self.rng.choice(classes, size=self.k, replace=False):  # chọn ngẫu nhiên K lớp khác nhau (không lặp lớp)
                c = int(c)  # ép về int Python để tra khóa trong dict queues
                while len(queues[c]) < self.m:  # nếu hàng đợi của lớp c không đủ M mẫu
                    queues[c].extend(self.rng.permutation(self.by_class[c]).tolist())  # xáo trộn lại toàn bộ mẫu lớp c rồi nối vào hàng đợi (oversampling lớp hiếm)
                batch.extend(queues[c][: self.m])  # lấy đúng M chỉ số đầu hàng đợi đưa vào batch
                queues[c] = queues[c][self.m:]  # loại M chỉ số vừa dùng khỏi hàng đợi
            yield batch  # trả danh sách K*M chỉ số mẫu cho DataLoader gom thành 1 batch


def token_length_stats(texts: list[str], tokenizer, max_length: int) -> dict:  # thống kê phân bố độ dài token để đánh giá mức độ mất thông tin do cắt chuỗi
    """Độ dài token (gồm token đặc biệt, chưa cắt) và tỷ lệ câu sẽ bị cắt."""
    lengths = np.array([len(tokenizer(t, truncation=False, verbose=False)["input_ids"])  # đếm độ dài thực tế từng câu (tắt cắt và tắt cảnh báo vượt max_length)
                        for t in texts])  # gom thành mảng 1D [N_split]
    return {"p95": float(np.percentile(lengths, 95)),  # phân vị thứ 95 của độ dài token
            "p99": float(np.percentile(lengths, 99)),  # phân vị thứ 99 của độ dài token
            "max": int(lengths.max()),  # độ dài token lớn nhất trong split
            "truncated_frac": float((lengths > max_length).mean())}  # tỷ lệ câu bị cắt bớt khi áp dụng cfg.max_length


def build_dataloaders(cfg, tokenizer) -> dict:  # hàm tổng hợp tạo đủ DataLoader và thông tin phụ trợ cho train.py
    """Trả: train, dev, test (DataLoader), meta, label_names, class_weights, ids."""
    meta = load_meta(cfg)  # nạp meta.json chứa num_labels, label_names và bg_label (nếu có)
    collate = make_collate_fn(tokenizer, cfg.max_length)  # tạo hàm padding động dùng chung cho cả 3 split
    out = {"meta": meta, "label_names": meta["label_names"], "ids": {}, "texts": {},  # khởi tạo dict kết quả trả về cho train.py
           "token_stats": {}}  # lưu thêm thống kê độ dài token từng split để ghi vào metrics.json

    for split in ("train", "dev", "test"):  # duyệt lần lượt 3 tập dữ liệu
        df = read_split(cfg, split)  # đọc CSV của split hiện tại (giữ nguyên chuỗi "null"/"nan")
        col = resolve_text_col(cfg, df)  # chọn cột text_seg (PhoBERT) hoặc text (backbone khác)
        labels = df["label"].astype(int).tolist()  # chuyển cột nhãn sang list[int]
        # Dataset đơn giản nhất: một list các bộ (text, label, chỉ số dòng)
        samples = list(zip(df[col].astype(str), labels, range(len(df))))  # đóng gói từng mẫu kèm chỉ số dòng 0..N_split-1
        out["ids"][split] = df["id"].tolist()  # lưu danh sách id gốc để ghi vào preds_*.csv
        out["texts"][split] = df["text"].astype(str).tolist()  # luôn lưu cột text thô (dễ đọc, không có '_') để xuất file dự đoán
        out["token_stats"][split] = token_length_stats(  # tính thống kê độ dài token trên đúng cột văn bản đưa vào model
            df[col].astype(str).tolist(), tokenizer, cfg.max_length)  # truyền danh sách chuỗi đã chọn cùng ngưỡng max_length

        if split != "train":  # xử lý riêng cho dev và test: đánh giá tất định, không cần gradient và không nhân view
            out[split] = DataLoader(samples, batch_size=cfg.batch_size * 2,  # tăng gấp đôi batch_size để inference nhanh hơn mà vẫn dư VRAM
                                    shuffle=False, collate_fn=collate)  # giữ nguyên thứ tự gốc và áp dụng padding động
            continue  # sang split tiếp theo, bỏ qua phần tính class_weights và sampler của tập train

        out["class_weights"] = (  # chỉ tính trọng số lớp trên tập train để tránh data leakage
            compute_class_weights(labels, meta["num_labels"]) if cfg.class_weight else None  # trả tensor [C] hoặc None nếu tắt class_weight
        )
        if cfg.sampler == "balanced":  # trường hợp dùng lấy mẫu cân bằng K lớp × M mẫu
            sampler = BalancedBatchSampler(  # khởi tạo batch sampler cân bằng
                labels, cfg.classes_per_batch, cfg.samples_per_class, cfg.seed)  # truyền nhãn train, K, M và seed cố định
            out[split] = DataLoader(samples, batch_sampler=sampler, collate_fn=collate)  # dùng batch_sampler (không truyền batch_size/shuffle đi kèm)
        else:  # trường hợp mặc định: lấy mẫu ngẫu nhiên toàn bộ tập train
            generator = torch.Generator().manual_seed(cfg.seed)  # cố định seed cho thứ tự xáo trộn mỗi epoch
            out[split] = DataLoader(samples, batch_size=cfg.batch_size, shuffle=True,  # tạo DataLoader train với batch gốc B câu
                                    generator=generator, collate_fn=collate)  # gắn generator tái lập và hàm padding động
    return out  # trả toàn bộ DataLoader, metadata, trọng số lớp và thống kê cho train.py