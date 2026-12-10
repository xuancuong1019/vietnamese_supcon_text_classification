"""Raw -> CSV chuẩn cho các task: vsfc, viocd, vsmec, vihsd.

    python src/preprocess.py --dataset vsfc  --segment
    python src/preprocess.py --dataset viocd --segment

Kết quả: data/processed/<ds>/{train,dev,test}.csv và meta.json
"""
from __future__ import annotations  # trì hoãn đánh giá type hint (hỗ trợ cú pháp str | None)

import argparse  # phân tích tham số dòng lệnh CLI
import json  # ghi file meta.json lưu thống kê và cấu hình tiền xử lý
import re  # biểu thức chính quy làm sạch văn bản mạng xã hội và tách tên file split
import unicodedata  # chuẩn hóa mã Unicode NFC tiếng Việt và lọc ký tự emoji
from pathlib import Path  # thao tác đường dẫn thư mục raw/processed độc lập hệ điều hành
from typing import Any, Callable  # chú thích kiểu dữ liệu cho dict metadata và hàm loader/segmenter

import numpy as np  # tính thống kê độ dài câu (mean, p95, p99) theo số từ
import pandas as pd  # đọc CSV/Parquet thô, biến đổi bảng và xuất CSV chuẩn
from sklearn.model_selection import train_test_split  # chia tập dev phân tầng (stratified) nếu dataset khuyết dev

_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)  # nhận diện đường dẫn http/https/www (không phân biệt hoa/thường)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]+")  # nhận diện @username; (?<!\w) tránh cắt nhầm địa chỉ email
_REPEAT_LETTER_RE = re.compile(r"([^\W\d_])\1{2,}")  # bắt chữ cái Unicode lặp >= 3 lần liên tiếp (vd: "đẹpppp"), bỏ qua chữ số và dấu câu
_WHITESPACE_RE = re.compile(r"\s+")  # gom nhiều khoảng trắng, tab, xuống dòng liên tiếp thành 1 dấu cách

# Thứ tự nhãn quyết định id 0, 1, 2...; bg_label là nhãn nền/hỗn tạp (nếu có)
DATASET_SPECS = {  # đặc tả cố định cho 4 bộ dữ liệu, ghi vào meta.json để data.py và train.py dùng lại
    "vsfc": {  # bộ phản hồi sinh viên UIT-VSFC (3 lớp cảm xúc)
        "task": "sentiment_3",  # mã tác vụ lưu vào metadata
        "label_names": ["negative", "neutral", "positive"],  # ánh xạ cố định: 0=negative, 1=neutral, 2=positive
        "bg_label": "neutral",  # lớp nền cho Background-Aware SCL (khi cfg.bg_label="auto")
    },
    "viocd": {  # bộ phát hiện khiếu nại ViOCD (nhị phân)
        "task": "complaint_2",  # mã tác vụ phân loại 2 lớp
        "label_names": ["non_complaint", "complaint"],  # ánh xạ: 0=non_complaint, 1=complaint
        "bg_label": None,  # bài toán nhị phân không có lớp nền hỗn tạp riêng
    },
    "vsmec": {  # bộ cảm xúc mạng xã hội UIT-VSMEC (7 lớp)
        "task": "emotion_7",  # mã tác vụ 7 cảm xúc
        "label_names": ["enjoyment", "disgust", "sadness", "anger", "surprise", "fear", "other"],  # thứ tự nhãn 0..6
        "bg_label": "other",  # lớp "other" chứa nhiều trạng thái hỗn tạp -> dùng làm bg_label
    },
    "vihsd": {  # bộ phát hiện ngôn từ thù ghét ViHSD (3 lớp)
        "task": "hate_3",  # mã tác vụ 3 mức thù ghét
        "label_names": ["clean", "offensive", "hate"],  # ánh xạ: 0=clean, 1=offensive, 2=hate
        "bg_label": "clean",  # lớp "clean" là lớp nền đa dạng nội dung -> dùng làm bg_label
    },
}


def clean_text(text: str, keep_emoji: bool = True) -> str:  # làm sạch văn bản mạng xã hội mà vẫn giữ tín hiệu cảm xúc
    """Clean social-media Vietnamese text without destroying sentiment cues."""
    if not isinstance(text, str):  # xử lý ô dữ liệu không phải chuỗi (vd: NaN, None, số)
        # NaN/None (ô trống) phải thành chuỗi rỗng, không phải chữ "nan"
        text = "" if pd.isna(text) else str(text)  # ép NaN thành "" để bước sau phát hiện và lọc dòng rỗng

    out = unicodedata.normalize("NFC", text)  # chuẩn hóa Unicode dựng sẵn (NFC) để đồng nhất dấu thanh tiếng Việt
    out = _URL_RE.sub("http", out)  # ẩn danh mọi URL thành token cố định "http" giảm nhiễu từ vựng
    out = _MENTION_RE.sub("@user", out)  # ẩn danh mọi tài khoản được gắn thẻ thành "@user"
    out = _REPEAT_LETTER_RE.sub(r"\1", out)  # rút gọn chữ kéo dài ("hayyyy" -> "hay") về 1 ký tự
    if not keep_emoji:  # tùy chọn loại bỏ biểu tượng cảm xúc khi chạy cờ --drop_emoji
        out = "".join(  # ghép lại các ký tự không thuộc nhóm emoji/surrogate
            ch for ch in out if unicodedata.category(ch) not in {"So", "Cs"}  # So: Symbol other (emoji), Cs: Surrogate
        )
    return _WHITESPACE_RE.sub(" ", out).strip()  # chuẩn hóa khoảng trắng thành 1 dấu cách và cắt khoảng trắng hai đầu


def _normalize_split(value: Any) -> str:  # chuẩn hóa tên split đa dạng về 3 tên chuẩn train/dev/test
    """Map raw split names to ``train``, ``dev``, or ``test``."""
    raw = str(value).strip().lower()  # chuyển sang chuỗi chữ thường không khoảng trắng thừa
    if raw in {"train", "training"}:  # các biến thể tên tập huấn luyện
        return "train"  # chuẩn hóa thành "train"
    if raw in {"dev", "val", "valid", "validation"}:  # các biến thể tên tập thẩm định
        return "dev"  # chuẩn hóa thành "dev"
    if raw in {"test", "testing"}:  # các biến thể tên tập kiểm thử
        return "test"  # chuẩn hóa thành "test"
    raise ValueError(f"Unrecognized split: {value!r}")  # báo lỗi nếu gặp tên split lạ


def _read_split_files(raw_dir: Path) -> dict[str, pd.DataFrame]:  # quét thư mục raw, tự nhận diện split và gộp các file shard CSV/Parquet
    """Tìm file parquet/csv của từng split theo tên thư mục hoặc tên file."""
    aliases = {  # bảng ánh xạ tên file/tiền tố/thư mục sang 3 split chuẩn
        "train": "train", "training": "train",  # nhận diện tập train
        "dev": "dev", "val": "dev", "valid": "dev", "validation": "dev",  # nhận diện tập dev
        "test": "test", "testing": "test",  # nhận diện tập test
    }
    parts: dict[str, list[pd.DataFrame]] = {}  # gom nhiều mảnh file (shard) thuộc cùng 1 split
    for path in sorted(raw_dir.rglob("*")):  # duyệt đệ quy mọi tệp theo thứ tự tên cố định để tái lập thứ tự dòng
        if path.suffix.lower() not in (".csv", ".parquet") or ".cache" in path.parts:  # chỉ đọc CSV/Parquet và bỏ qua thư mục .cache của HuggingFace
            continue  # sang tệp tiếp theo
        # Ưu tiên tên file (Train.csv), tiếp đến tiền tố (train-00000.parquet), rồi thư mục cha
        stem = path.stem.lower()  # lấy tên file bỏ phần mở rộng, chuyển chữ thường
        prefix = re.split(r"[-_.]", stem)[0]  # tách tiền tố trước dấu '-', '_', '.' (phục vụ shard parquet từ HF)
        split = aliases.get(stem) or aliases.get(prefix) or aliases.get(path.parent.name.lower())  # dò split theo thứ tự ưu tiên từ cụ thể đến tổng quát
        if split is None:  # không suy ra được split từ tên file hay thư mục cha
            raise ValueError(f"Không biết file thuộc split nào: {path}")  # dừng sớm tránh đọc nhầm file rác
        read = pd.read_csv if path.suffix.lower() == ".csv" else pd.read_parquet  # chọn hàm đọc tương ứng định dạng tệp
        parts.setdefault(split, []).append(read(path))  # đọc bảng và nối vào danh sách mảnh của split tương ứng
    if set(parts) != {"train", "dev", "test"}:  # đảm bảo thư mục raw chứa đủ cả 3 split
        raise FileNotFoundError(f"Cần đủ train/dev/test trong {raw_dir}, thấy {list(parts)}")  # báo thiếu split nào
    return {split: pd.concat(frames, ignore_index=True) for split, frames in parts.items()}  # gộp các mảnh cùng split thành 1 DataFrame liền mạch


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...], kind: str) -> str:  # dò tên cột văn bản/nhãn linh hoạt vì các nguồn raw đặt tên khác nhau
    """Tìm tên cột đầu tiên khớp (không phân biệt hoa/thường)."""
    lower_map = {col.lower(): col for col in df.columns}  # ánh xạ tên cột chữ thường -> tên cột gốc trong DataFrame
    for name in candidates:  # duyệt danh sách tên ứng viên theo thứ tự ưu tiên
        if name.lower() in lower_map:  # nếu tìm thấy cột khớp
            return lower_map[name.lower()]  # trả về tên cột gốc chính xác để truy xuất df[col]
    raise KeyError(f"Không thấy cột {kind} trong {list(df.columns)} (cần một trong {candidates})")  # báo lỗi kèm danh sách cột thực tế


def load_vsfc(raw_dir: Path) -> pd.DataFrame:  # nạp UIT-VSFC về định dạng trung gian [text, label_name, split]
    """UIT-VSFC, task sentiment: cột sentence, sentiment (0/1/2). Bỏ qua topic."""
    frames = []  # chứa DataFrame chuẩn hóa từng split
    for split, df in _read_split_files(raw_dir).items():  # duyệt 3 split train/dev/test từ thư mục raw
        ids = df["sentiment"].astype(int)  # ép cột nhãn cảm xúc sang số nguyên
        if not ids.isin([0, 1, 2]).all():  # kiểm tra toàn bộ nhãn nằm đúng tập {0, 1, 2}
            raise ValueError("Nhãn sentiment phải là 0, 1, 2")  # chặn dữ liệu lỗi/trống nhãn
        frames.append(pd.DataFrame({  # tạo bảng thống nhất 3 cột để đưa vào standardize()
            "text": df["sentence"],  # giữ nguyên cột câu gốc
            "label_name": [DATASET_SPECS["vsfc"]["label_names"][i] for i in ids],  # đổi số 0/1/2 sang tên nhãn chuẩn
            "split": split,  # gắn tên split gốc
        }))
    return pd.concat(frames, ignore_index=True)  # gộp 3 split thành 1 DataFrame chung


def load_viocd(raw_dir: Path) -> pd.DataFrame:  # nạp ViOCD về định dạng trung gian [text, label_name, split]
    """ViOCD: cột review, label (0.0 / 1.0).

    Cột review_tokenize có sẵn KHÔNG dùng: hai dataset đi qua cùng một bộ tách từ.
    """
    names = DATASET_SPECS["viocd"]["label_names"]  # ["non_complaint", "complaint"]
    frames = []  # chứa DataFrame từng split
    for split, df in _read_split_files(raw_dir).items():  # duyệt train/dev/test
        if not df["label"].isin([0, 1]).all():  # kiểm tra nhãn chỉ gồm 0/1 (bắt luôn ô NaN vì NaN không nằm trong [0, 1])
            raise ValueError(f"Nhãn ViOCD phải là 0 hoặc 1 (split {split})")  # dừng nếu phát hiện nhãn lỗi
        frames.append(pd.DataFrame({  # chuẩn hóa về 3 cột chung
            "text": df["review"],  # lấy văn bản thô để dùng chung 1 bộ tách từ với các dataset khác
            "label_name": [names[int(i)] for i in df["label"]],  # chuyển 0.0/1.0 thành tên nhãn chuỗi
            "split": split,  # lưu tên split
        }))
    return pd.concat(frames, ignore_index=True)  # gộp 3 split thành 1 DataFrame


def load_vsmec(raw_dir: Path) -> pd.DataFrame:  # nạp UIT-VSMEC (7 cảm xúc), hỗ trợ cả nhãn dạng số lẫn dạng chuỗi
    """UIT-VSMEC (7 cảm xúc): cột Sentence/sentence/text và Emotion/emotion/label."""
    names = DATASET_SPECS["vsmec"]["label_names"]  # danh sách 7 tên cảm xúc chuẩn
    valid = set(names)  # tập hợp tra cứu nhanh tính hợp lệ của nhãn
    frames = []  # chứa DataFrame từng split
    for split, df in _read_split_files(raw_dir).items():  # duyệt train/dev/test
        text_col = _pick_col(df, ("Sentence", "sentence", "text"), "văn bản")  # dò linh hoạt tên cột văn bản
        label_col = _pick_col(df, ("Emotion", "emotion", "label"), "nhãn")  # dò linh hoạt tên cột nhãn cảm xúc
        raw_labels = df[label_col]  # lấy cột nhãn thô
        if pd.api.types.is_numeric_dtype(raw_labels):  # trường hợp file raw lưu nhãn dạng chỉ số 0..6
            mapped = [names[int(i)] for i in raw_labels]  # ánh xạ chỉ số sang tên cảm xúc
        else:  # trường hợp file raw lưu trực tiếp tên cảm xúc dạng chuỗi (vd: "Enjoyment")
            mapped = [str(v).strip().lower() for v in raw_labels]  # chuẩn hóa chữ thường và bỏ khoảng trắng thừa
        bad = set(mapped) - valid  # tìm các nhãn không thuộc 7 cảm xúc hợp lệ
        if bad:  # phát hiện nhãn sai chính tả hoặc nhãn lạ
            raise ValueError(f"Nhãn UIT-VSMEC không hợp lệ ở split {split}: {sorted(bad)}")  # báo rõ các nhãn lỗi
        frames.append(pd.DataFrame({  # đóng gói về 3 cột trung gian
            "text": df[text_col],  # cột văn bản thô
            "label_name": mapped,  # cột tên nhãn đã chuẩn hóa
            "split": split,  # cột tên split
        }))
    return pd.concat(frames, ignore_index=True)  # gộp 3 split thành 1 bảng


def load_vihsd(raw_dir: Path) -> pd.DataFrame:  # nạp ViHSD (3 mức thù ghét), hỗ trợ cả nhãn số và chuỗi
    """ViHSD (3 mức thù ghét): cột free_text/text và label_id/label (0=clean, 1=offensive, 2=hate)."""
    names = DATASET_SPECS["vihsd"]["label_names"]  # ["clean", "offensive", "hate"]
    valid = set(names)  # tập tên nhãn hợp lệ
    frames = []  # chứa DataFrame từng split
    for split, df in _read_split_files(raw_dir).items():  # duyệt train/dev/test
        text_col = _pick_col(df, ("free_text", "text", "comment"), "văn bản")  # dò tên cột bình luận
        label_col = _pick_col(df, ("label_id", "label"), "nhãn")  # dò tên cột nhãn
        raw_labels = df[label_col]  # lấy chuỗi nhãn thô
        if pd.api.types.is_numeric_dtype(raw_labels):  # nếu nhãn lưu dạng số 0/1/2
            if not raw_labels.isin([0, 1, 2]).all():  # kiểm tra không có giá trị ngoài {0, 1, 2} hay NaN
                raise ValueError(f"Nhãn ViHSD phải là 0, 1, 2 (split {split})")  # dừng sớm nếu lỗi
            mapped = [names[int(i)] for i in raw_labels]  # ánh xạ sang clean/offensive/hate
        else:  # nếu nhãn lưu dạng chuỗi
            mapped = [str(v).strip().lower() for v in raw_labels]  # chuẩn hóa chữ thường
        bad = set(mapped) - valid  # kiểm tra nhãn nằm ngoài tập hợp lệ
        if bad:  # nếu có nhãn không khớp
            raise ValueError(f"Nhãn ViHSD không hợp lệ ở split {split}: {sorted(bad)}")  # báo lỗi cụ thể
        frames.append(pd.DataFrame({  # đưa về 3 cột chuẩn
            "text": df[text_col],  # văn bản bình luận gốc
            "label_name": mapped,  # tên nhãn chuẩn
            "split": split,  # tên split
        }))
    return pd.concat(frames, ignore_index=True)  # gộp 3 split thành 1 DataFrame


LOADERS: dict[str, Callable[[Path], pd.DataFrame]] = {  # bảng đăng ký hàm nạp raw theo tên dataset cho CLI
    "vsfc": load_vsfc,  # loader cho UIT-VSFC
    "viocd": load_viocd,  # loader cho ViOCD
    "vsmec": load_vsmec,  # loader cho UIT-VSMEC
    "vihsd": load_vihsd,  # loader cho ViHSD
}


def standardize(  # làm sạch văn bản, mã hóa nhãn thành 0..C-1, lọc dòng rỗng, chia dev dự phòng và cấp id
    df: pd.DataFrame,  # bảng thô 3 cột [text, label_name, split] từ LOADERS
    label_names: list[str],  # danh sách tên nhãn theo đúng thứ tự id 0..C-1
    seed: int = 42,  # seed cố định nếu phải tự tách tập dev từ train
    dev_ratio: float = 0.1,  # tỷ lệ tách dev dự phòng khi dataset không có tập dev
    keep_emoji: bool = True,  # giữ lại emoji để bảo toàn sắc thái cảm xúc
) -> dict[str, pd.DataFrame]:
    """Clean text, validate non-empty rows, encode labels, split dev if absent."""
    label2id = {name: idx for idx, name in enumerate(label_names)}  # bảng ánh xạ tên nhãn -> số nguyên 0..C-1
    work = df[["text", "label_name", "split"]].copy()  # sao chép 3 cột cần thiết để tránh sửa trực tiếp DataFrame đầu vào
    work["split"] = work["split"].map(_normalize_split)  # chuẩn hóa cột split về train/dev/test

    work["text"] = work["text"].map(lambda t: clean_text(t, keep_emoji=keep_emoji))  # áp dụng clean_text lên từng câu
    work["label"] = work["label_name"].map(label2id)  # mã hóa tên nhãn sang id số nguyên
    if work["label"].isna().any():  # kiểm tra xem có nhãn nào không nằm trong label2id không
        bad = sorted(set(work.loc[work["label"].isna(), "label_name"]))  # liệt kê các tên nhãn bị sót
        raise ValueError(f"Unmapped label names: {bad}")  # dừng ngay nếu lỗi ánh xạ nhãn
    work["label"] = work["label"].astype(int)  # ép kiểu nhãn sang int chuẩn (tránh float do pandas map)

    splits: dict[str, pd.DataFrame] = {}  # dict kết quả tách riêng 3 bảng train/dev/test
    for split_name in ("train", "dev", "test"):  # duyệt từng split
        sub = work[work["split"] == split_name].copy()  # lọc các dòng thuộc split hiện tại
        empty_mask = sub["text"].str.len() == 0  # đánh dấu các câu trở thành chuỗi rỗng sau khi làm sạch
        n_empty = int(empty_mask.sum())  # đếm số dòng rỗng
        if n_empty > 0:  # nếu tồn tại dòng rỗng
            if split_name == "test":  # tuyệt đối không tự ý xóa mẫu tập test để giữ công bằng khi so sánh benchmark
                raise ValueError(  # báo lỗi để kiểm tra lại dữ liệu nguồn
                    f"Test split has {n_empty} empty rows after cleaning."
                )
            print(f"[preprocess] Dropped {n_empty} empty rows in {split_name}.")  # log số dòng rỗng bị loại ở train/dev
            sub = sub[~empty_mask].copy()  # giữ lại các dòng có nội dung
        splits[split_name] = sub[["text", "label"]].reset_index(drop=True)  # chỉ giữ 2 cột text, label và đánh lại chỉ số 0..n-1

    if splits["train"].empty:  # đảm bảo tập train không bị rỗng sau lọc
        raise ValueError("Train split is empty after standardization.")  # dừng sớm nếu không có dữ liệu huấn luyện

    if splits["dev"].empty:  # nhánh dự phòng: nếu không có tập dev thì tự chia phân tầng từ train
        print(  # thông báo rõ tỷ lệ và seed tách dev
            f"[preprocess] No dev split found; stratified split from train "
            f"(dev_ratio={dev_ratio}, seed={seed})."
        )
        train_df, dev_df = train_test_split(  # chia train/dev giữ nguyên tỷ lệ các lớp
            splits["train"],  # dữ liệu nguồn từ tập train
            test_size=dev_ratio,  # tỷ lệ trích sang dev (mặc định 10%)
            stratify=splits["train"]["label"],  # phân tầng theo nhãn để lớp hiếm vẫn xuất hiện ở dev
            random_state=seed,  # cố định seed để tái lập tập dev
        )
        splits["train"] = train_df.reset_index(drop=True)  # cập nhật lại train với chỉ số sạch
        splits["dev"] = dev_df.reset_index(drop=True)  # cập nhật lại dev với chỉ số sạch

    for split_name, sub in splits.items():  # cấp mã định danh duy nhất cho từng mẫu ở cả 3 split
        sub.insert(0, "id", [f"{split_name}_{i}" for i in range(len(sub))])  # chèn cột id (vd: train_0, test_15) vào vị trí đầu tiên

    return splits  # trả dict 3 bảng chuẩn có cột [id, text, label]


def leakage_report(splits: dict[str, pd.DataFrame]) -> dict[str, int]:  # đếm số câu trùng khớp chính xác giữa các split (chỉ báo cáo, không xóa để giữ nguyên split chuẩn)
    """Count exact-duplicate ``text`` overlaps across splits without deleting."""
    train_set = set(splits["train"]["text"])  # tập các câu duy nhất trong train
    dev_set = set(splits["dev"]["text"])  # tập các câu duy nhất trong dev
    test_set = set(splits["test"]["text"])  # tập các câu duy nhất trong test
    return {  # số câu giao nhau giữa từng cặp split để ghi vào meta.json
        "train_test": len(train_set & test_set),  # số câu trùng giữa train và test
        "train_dev": len(train_set & dev_set),  # số câu trùng giữa train và dev
        "dev_test": len(dev_set & test_set),  # số câu trùng giữa dev và test
    }


def _make_underthesea_segmenter() -> Callable[[str], str]:  # khởi tạo bộ tách từ tiếng Việt bằng underthesea (thuần Python)
    """Tạo hàm tách từ dùng underthesea (không cần Java)."""
    from underthesea import word_tokenize  # import lười để không bắt cài underthesea nếu chọn segmenter khác

    def _seg(text: str) -> str:  # tách từ 1 câu thành định dạng nối âm tiết bằng '_' (vd: "sinh_viên") cho PhoBERT
        seg = word_tokenize(text, format="text").replace("@ user", "@user")  # tách từ và nối lại token "@user" bị underthesea tách rời
        return _WHITESPACE_RE.sub(" ", seg).strip()  # chuẩn hóa lại khoảng trắng sau tách từ

    return _seg  # trả hàm tách từ đã đóng gói


def _make_vncorenlp_segmenter() -> Callable[[str], str]:  # khởi tạo bộ tách từ bằng VnCoreNLP (chuẩn gốc của PhoBERT)
    """Tạo hàm tách từ dùng py_vncorenlp (cần Java)."""
    import py_vncorenlp  # import lười vì thư viện này đòi hỏi môi trường Java (JVM)

    annotator = py_vncorenlp.VnCoreNLP(annotators=["wseg"])  # chỉ nạp module tách từ (wseg) để tiết kiệm RAM và thời gian

    def _seg(text: str) -> str:  # tách từ 1 văn bản (có thể gồm nhiều câu)
        sents = annotator.word_segment(text)  # VnCoreNLP trả list các câu đã tách từ
        return _WHITESPACE_RE.sub(" ", " ".join(sents)).strip()  # ghép các câu bằng dấu cách và chuẩn hóa khoảng trắng

    return _seg  # trả hàm tách từ VnCoreNLP


def _make_whitespace_segmenter() -> Callable[[str], str]:  # bộ tách từ giả giữ nguyên văn bản gốc (dùng khi kiểm thử hoặc không cài thư viện tách từ)
    """Fallback không cài bộ tách từ (giữ nguyên khoảng trắng)."""
    return lambda text: text  # trả nguyên chuỗi đầu vào không thay đổi


SEGMENTERS: dict[str, Callable[[], Callable[[str], str]]] = {  # bảng đăng ký các bộ tách từ cho cờ --segmenter
    "underthesea": _make_underthesea_segmenter,  # mặc định: cài đặt nhẹ, không cần Java
    "vncorenlp": _make_vncorenlp_segmenter,  # tùy chọn chuẩn PhoBERT gốc (cần Java)
    "whitespace": _make_whitespace_segmenter,  # tùy chọn dự phòng không tách từ
}


def segment(  # sinh cột text_seg cho cả 3 split để PhoBERT đọc trong src/data.py
    splits: dict[str, pd.DataFrame],  # dict 3 bảng [id, text, label] sau standardize()
    segmenter_name: str = "underthesea",  # tên bộ tách từ trong bảng SEGMENTERS
) -> dict[str, pd.DataFrame]:
    """Generate ``text_seg`` column using a registered word segmenter."""
    if segmenter_name not in SEGMENTERS:  # kiểm tra tên bộ tách từ hợp lệ
        raise ValueError(  # báo lỗi nếu truyền tên không hỗ trợ
            f"Unknown segmenter {segmenter_name!r}; expected {sorted(SEGMENTERS)}."
        )
    seg_fn = SEGMENTERS[segmenter_name]()  # khởi tạo bộ tách từ 1 lần duy nhất rồi dùng lại cho toàn bộ câu

    def _seg_one(text: str) -> str:  # bọc hàm tách từ để xử lý an toàn chuỗi rỗng
        stripped = text.strip()  # cắt khoảng trắng hai đầu
        return seg_fn(stripped) if stripped else ""  # chỉ gọi bộ tách từ khi câu không rỗng

    for split_name, df in splits.items():  # duyệt lần lượt train, dev, test
        seg_col = df["text"].map(_seg_one)  # áp dụng tách từ cho từng câu trong cột text
        out = df.copy()  # tạo bản sao bảng để chèn cột mới an toàn
        out.insert(2, "text_seg", seg_col)  # chèn cột text_seg vào vị trí 2 -> [id, text, text_seg, label]
        splits[split_name] = out  # cập nhật lại split đã có cột text_seg
    return splits  # trả dict 3 split hoàn chỉnh


def write_outputs(  # xuất 3 file CSV chuẩn và tổng hợp thống kê vào meta.json
    dataset: str,  # tên bộ dữ liệu (vsfc, viocd, vsmec, vihsd)
    splits: dict[str, pd.DataFrame],  # dict 3 bảng train/dev/test đã chuẩn hóa
    out_dir: Path,  # thư mục đích data/processed/<dataset>
    label_names: list[str],  # danh sách tên lớp theo thứ tự id 0..C-1
    task: str,  # mã bài toán (vd: sentiment_3, emotion_7)
    leakage: dict[str, int],  # báo cáo số câu trùng giữa các split từ leakage_report()
    segmented: bool,  # có sinh cột text_seg hay không
    keep_emoji: bool,  # có giữ emoji hay không
    segmenter_name: str | None = None,  # tên bộ tách từ đã dùng (nếu segmented=True)
    bg_label: str | None = None,  # tên lớp nền (hoặc None) cho Background-Aware SCL
) -> dict[str, Any]:
    """Write standardized ``train/dev/test.csv`` and ``meta.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)  # tạo thư mục đầu ra (kể cả thư mục cha nếu chưa tồn tại)
    cols = ["id", "text", "text_seg", "label"] if segmented else ["id", "text", "label"]  # thứ tự cột chuẩn ghi ra CSV

    for split_name in ("train", "dev", "test"):  # ghi từng split ra file CSV UTF-8
        splits[split_name][cols].to_csv(  # chọn đúng tập cột chuẩn và xuất file
            out_dir / f"{split_name}.csv", index=False, encoding="utf-8"  # không ghi chỉ số DataFrame để đọc lại sạch trong src/data.py
        )

    train_df = splits["train"]  # lấy tập train để tính thống kê phân bố lớp và độ dài từ
    counts_raw = train_df["label"].value_counts().to_dict()  # đếm số mẫu theo id nhãn trong train
    train_label_counts = {  # chuyển khóa từ id số sang tên nhãn theo đúng thứ tự label_names
        name: int(counts_raw.get(idx, 0)) for idx, name in enumerate(label_names)  # gán 0 nếu lớp không xuất hiện
    }
    nonzero_counts = [c for c in train_label_counts.values() if c > 0]  # lọc các lớp có số mẫu > 0 để tránh chia cho 0
    imbalance_ratio = (  # tỷ lệ mất cân bằng IR = lớp đông nhất / lớp hiếm nhất trên train
        round(max(nonzero_counts) / min(nonzero_counts), 2)  # làm tròn 2 chữ số thập phân
        if nonzero_counts  # kiểm tra danh sách không rỗng
        else 0.0  # giá trị dự phòng nếu không có mẫu
    )

    word_lens = np.array(  # mảng 1D [N_train] lưu độ dài từng câu train tính theo số từ tách bởi khoảng trắng
        [len(t.split()) for t in train_df["text"]], dtype=np.int64
    )
    meta: dict[str, Any] = {  # xây dựng metadata đầy đủ dùng cho data.py, train.py và báo cáo nghiên cứu
        "name": dataset,  # tên bộ dữ liệu
        "task": task,  # mã tác vụ phân loại
        "num_labels": len(label_names),  # tổng số lớp C (dùng trong config.validate và model.py)
        "label_names": label_names,  # danh sách tên lớp 0..C-1 (dùng trong results.compute_metrics)
        "bg_label": bg_label,  # tên lớp nền (train.py đọc khi cfg.bg_label == "auto")
        "sizes": {k: int(len(splits[k])) for k in ("train", "dev", "test")},  # số lượng mẫu từng split
        "train_label_counts": train_label_counts,  # phân bố số mẫu theo từng lớp trên tập train
        "label_counts": {  # phân bố chi tiết theo từng lớp cho cả 3 split train/dev/test
            name: {label: int((df["label"] == i).sum()) for i, label in enumerate(label_names)}  # đếm số mẫu lớp i trong split
            for name, df in splits.items()  # lặp qua 3 split
        },
        "imbalance_ratio": imbalance_ratio,  # chỉ số mất cân bằng lớp của tập train
        "text_len_words": {  # thống kê độ dài câu (theo từ) giúp chọn cfg.max_length hợp lý
            "mean": round(float(word_lens.mean()), 2) if len(word_lens) else 0.0,  # độ dài trung bình
            "p95": int(np.percentile(word_lens, 95)) if len(word_lens) else 0,  # phân vị thứ 95
            "p99": int(np.percentile(word_lens, 99)) if len(word_lens) else 0,  # phân vị thứ 99
        },
        "leakage_exact_dupes": leakage,  # số câu trùng khớp chính xác giữa các cặp split
        "preprocess": {  # lưu lại cờ tiền xử lý đã chạy để đảm bảo khả năng tái lập
            "segmented": segmented,  # đã tạo cột text_seg hay chưa
            "segmenter": segmenter_name if segmented else None,  # tên bộ tách từ đã dùng
            "keep_emoji": keep_emoji,  # có giữ emoji hay không
        },
    }

    with (out_dir / "meta.json").open("w", encoding="utf-8") as handle:  # mở file meta.json ở chế độ ghi UTF-8
        json.dump(meta, handle, indent=2, ensure_ascii=False)  # ghi JSON thụt lề đẹp, giữ nguyên chữ tiếng Việt có dấu

    return meta  # trả dict metadata để main() in kiểm tra ra màn hình


def parse_args() -> argparse.Namespace:  # định nghĩa các tham số dòng lệnh cho quá trình tiền xử lý
    parser = argparse.ArgumentParser(description="Raw -> CSV chuẩn + meta.json")  # khởi tạo parser kèm mô tả ngắn
    parser.add_argument("--dataset", required=True, choices=sorted(LOADERS))  # bắt buộc chọn 1 trong 4 dataset hỗ trợ
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))  # thư mục gốc chứa dữ liệu thô
    parser.add_argument("--out_dir", type=Path, default=Path("data/processed"))  # thư mục gốc lưu dữ liệu đã chuẩn hóa
    parser.add_argument("--segment", action="store_true", help="Sinh cột text_seg cho PhoBERT")  # cờ bật tách từ tạo cột text_seg
    parser.add_argument("--segmenter", default="underthesea", choices=sorted(SEGMENTERS))  # chọn công cụ tách từ (mặc định underthesea)
    parser.add_argument("--drop_emoji", action="store_true")  # cờ loại bỏ emoji nếu muốn thử nghiệm không dùng emoji
    return parser.parse_args()  # phân tích và trả về Namespace tham số


def main() -> None:  # điều phối trọn vẹn quy trình tiền xử lý cho 1 dataset
    args = parse_args()  # đọc cấu hình từ dòng lệnh
    raw_path = args.raw_dir / args.dataset  # đường dẫn thư mục raw của dataset mục tiêu
    if not raw_path.exists():  # kiểm tra thư mục raw đã được tải về chưa
        raise FileNotFoundError(f"Thiếu thư mục {raw_path}")  # báo lỗi rõ đường dẫn bị thiếu
    keep_emoji = not args.drop_emoji  # mặc định giữ emoji, chỉ bỏ khi có --drop_emoji

    spec = DATASET_SPECS[args.dataset]  # lấy đặc tả task, label_names và bg_label của dataset
    label_names = spec["label_names"]  # danh sách tên lớp theo thứ tự id 0..C-1
    raw_df = LOADERS[args.dataset](raw_path)  # gọi loader tương ứng đọc file thô thành bảng [text, label_name, split]
    splits = standardize(raw_df, label_names=label_names, keep_emoji=keep_emoji)  # làm sạch, mã hóa nhãn, lọc dòng rỗng và cấp id
    leakage = leakage_report(splits)  # đo mức độ trùng câu giữa các split (chỉ ghi nhận, không xóa)
    if args.segment:  # nếu bật --segment
        splits = segment(splits, args.segmenter)  # tạo thêm cột text_seg bằng bộ tách từ đã chọn

    out_path = args.out_dir / args.dataset  # thư mục đích data/processed/<dataset>
    meta = write_outputs(  # xuất 3 file CSV và meta.json
        dataset=args.dataset, splits=splits, out_dir=out_path, label_names=label_names,  # thông tin dataset và dữ liệu đã xử lý
        task=spec["task"], leakage=leakage, segmented=args.segment, keep_emoji=keep_emoji,  # thống kê leakage và cờ tiền xử lý
        segmenter_name=args.segmenter if args.segment else None,  # tên bộ tách từ (nếu có)
        bg_label=spec.get("bg_label"),  # tên lớp nền phục vụ Background-Aware SCL
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))  # in toàn bộ meta.json ra terminal để kiểm tra nhanh kết quả


if __name__ == "__main__":  # chỉ chạy main() khi gọi trực tiếp file preprocess.py
    main()  # khởi chạy pipeline tiền xử lý