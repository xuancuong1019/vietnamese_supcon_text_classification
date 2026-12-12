"""Raw -> CSV chuẩn cho 3 task: vsfc (cảm xúc 3 lớp), viocd (phàn nàn, 2 lớp), vsmec (7 cảm xúc).

    python src/preprocess.py --dataset vsfc  --segment
    python src/preprocess.py --dataset viocd --segment
    python src/preprocess.py --dataset vsmec --segment

Kết quả: data/processed/<ds>/{train,dev,test}.csv và meta.json
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]+")
_REPEAT_LETTER_RE = re.compile(r"([^\W\d_])\1{2,}")
_WHITESPACE_RE = re.compile(r"\s+")

# Thứ tự nhãn quyết định id 0, 1, 2...
# bg_label: lớp "nền" (nhiều, hỗn tạp) dùng cho mask lớp nền của SCL và cho phần phân tích lớp nền.
DATASET_SPECS = {
    "vsfc": {"task": "sentiment_3", "label_names": ["negative", "neutral", "positive"],
             "bg_label": "neutral"},
    "viocd": {"task": "complaint_2", "label_names": ["non_complaint", "complaint"],
              "bg_label": "non_complaint"},
    "vsmec": {"task": "emotion_7",
              "label_names": ["enjoyment", "disgust", "sadness", "anger", "surprise", "fear", "other"],
              "bg_label": "other"},
}


def clean_text(text: str, keep_emoji: bool = True) -> str:
    """Clean social-media Vietnamese text without destroying sentiment cues.

    Args:
        text: Raw input string.
        keep_emoji: Whether to preserve emojis (recommended for emotion tasks).

    Returns:
        Normalized text string (NFC, URL -> ``http``, mention -> ``@user``,
        repeated letters >= 3 collapsed to 1, whitespace normalized).
    """
    if not isinstance(text, str):
        # NaN/None (ô trống) phải thành chuỗi rỗng, không phải chữ "nan"
        text = "" if pd.isna(text) else str(text)

    out = unicodedata.normalize("NFC", text)
    out = _URL_RE.sub("http", out)
    out = _MENTION_RE.sub("@user", out)
    out = _REPEAT_LETTER_RE.sub(r"\1", out)
    if not keep_emoji:
        out = "".join(
            ch for ch in out if unicodedata.category(ch) not in {"So", "Cs"}
        )
    return _WHITESPACE_RE.sub(" ", out).strip()


def _normalize_split(value: Any) -> str:
    """Map raw split names to ``train``, ``dev``, or ``test``."""
    raw = str(value).strip().lower()
    if raw in {"train", "training"}:
        return "train"
    if raw in {"dev", "val", "valid", "validation"}:
        return "dev"
    if raw in {"test", "testing"}:
        return "test"
    raise ValueError(f"Unrecognized split: {value!r}")


def _read_split_files(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Tìm file parquet/csv của từng split theo tên file, tiền tố tên file hoặc tên thư mục cha."""
    aliases = {
        "train": "train", "training": "train",
        "dev": "dev", "val": "dev", "valid": "dev", "validation": "dev",
        "test": "test", "testing": "test",
    }
    parts: dict[str, list[pd.DataFrame]] = {}
    for path in sorted(raw_dir.rglob("*")):
        if path.suffix.lower() not in (".csv", ".parquet") or ".cache" in path.parts:
            continue
        # Thứ tự thử: Train.csv, rồi train-00000.parquet (tiền tố), rồi train/0000.parquet (thư mục cha)
        stem = path.stem.lower()
        prefix = re.split(r"[-_.]", stem)[0]
        split = aliases.get(stem) or aliases.get(prefix) or aliases.get(path.parent.name.lower())
        if split is None:
            raise ValueError(f"Không biết file thuộc split nào: {path}")
        read = pd.read_csv if path.suffix.lower() == ".csv" else pd.read_parquet
        parts.setdefault(split, []).append(read(path))
    if set(parts) != {"train", "dev", "test"}:
        raise FileNotFoundError(f"Cần đủ train/dev/test trong {raw_dir}, thấy {list(parts)}")
    return {split: pd.concat(frames, ignore_index=True) for split, frames in parts.items()}


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...], kind: str) -> str:
    """Tên cột đầu tiên khớp trong candidates (không phân biệt hoa/thường)."""
    lower_map = {col.lower(): col for col in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    raise KeyError(f"Không thấy cột {kind} trong {list(df.columns)} (cần một trong {candidates})")


def load_vsfc(raw_dir: Path) -> pd.DataFrame:
    """UIT-VSFC, task sentiment: cột sentence, sentiment (0/1/2). Bỏ qua topic."""
    frames = []
    for split, df in _read_split_files(raw_dir).items():
        ids = df["sentiment"].astype(int)
        if not ids.isin([0, 1, 2]).all():
            raise ValueError("Nhãn sentiment phải là 0, 1, 2")
        frames.append(pd.DataFrame({
            "text": df["sentence"],
            "label_name": [DATASET_SPECS["vsfc"]["label_names"][i] for i in ids],
            "split": split,
        }))
    return pd.concat(frames, ignore_index=True)


def load_viocd(raw_dir: Path) -> pd.DataFrame:
    """ViOCD: cột review, label (0.0 / 1.0).

    Cột review_tokenize có sẵn KHÔNG dùng: hai dataset đi qua cùng một bộ tách từ.
    """
    names = DATASET_SPECS["viocd"]["label_names"]
    frames = []
    for split, df in _read_split_files(raw_dir).items():
        if not df["label"].isin([0, 1]).all():       # bắt cả ô nhãn trống
            raise ValueError(f"Nhãn ViOCD phải là 0 hoặc 1 (split {split})")
        frames.append(pd.DataFrame({
            "text": df["review"],
            "label_name": [names[int(i)] for i in df["label"]],
            "split": split,
        }))
    return pd.concat(frames, ignore_index=True)


def load_vsmec(raw_dir: Path) -> pd.DataFrame:
    """UIT-VSMEC (7 cảm xúc): cột Sentence/sentence/text và Emotion/emotion/label.

    Nhãn dạng chữ (Enjoyment, Other...) được đổi sang chữ thường. Nhãn dạng số được ánh xạ
    theo thứ tự trong DATASET_SPECS: hãy đối chiếu phân bố nhãn trong meta.json với bài báo gốc.
    """
    names = DATASET_SPECS["vsmec"]["label_names"]
    frames = []
    for split, df in _read_split_files(raw_dir).items():
        text_col = _pick_col(df, ("Sentence", "sentence", "text"), "văn bản")
        label_col = _pick_col(df, ("Emotion", "emotion", "label"), "nhãn")
        raw = df[label_col]
        if pd.api.types.is_numeric_dtype(raw):
            mapped = [names[int(i)] for i in raw]
        else:
            mapped = [str(v).strip().lower() for v in raw]
        bad = set(mapped) - set(names)
        if bad:
            raise ValueError(f"Nhãn UIT-VSMEC không hợp lệ ở split {split}: {sorted(bad)}")
        frames.append(pd.DataFrame({"text": df[text_col], "label_name": mapped, "split": split}))
    return pd.concat(frames, ignore_index=True)


LOADERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "vsfc": load_vsfc,
    "viocd": load_viocd,
    "vsmec": load_vsmec,
}


def standardize(
    df: pd.DataFrame,
    label_names: list[str],
    seed: int = 42,
    dev_ratio: float = 0.1,
    keep_emoji: bool = True,
) -> dict[str, pd.DataFrame]:
    """Clean text, validate non-empty rows, encode labels, split dev if absent.

    Args:
        df: Raw DataFrame with columns ``["text", "label_name", "split"]``.
        label_names: Ordered class names defining label ids ``0..C-1``.
        seed: Random seed if stratified dev split is created from train.
        dev_ratio: Fraction of train used for dev when dev split is absent.
        keep_emoji: Passed to ``clean_text``.

    Returns:
        Dict mapping ``"train"``, ``"dev"``, ``"test"`` to DataFrames with
        columns ``["id", "text", "label"]``.
    """
    label2id = {name: idx for idx, name in enumerate(label_names)}
    work = df[["text", "label_name", "split"]].copy()
    work["split"] = work["split"].map(_normalize_split)

    work["text"] = work["text"].map(lambda t: clean_text(t, keep_emoji=keep_emoji))
    work["label"] = work["label_name"].map(label2id)
    if work["label"].isna().any():
        bad = sorted(set(work.loc[work["label"].isna(), "label_name"]))
        raise ValueError(f"Unmapped label names: {bad}")
    work["label"] = work["label"].astype(int)

    splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "dev", "test"):
        sub = work[work["split"] == split_name].copy()
        empty_mask = sub["text"].str.len() == 0
        n_empty = int(empty_mask.sum())
        if n_empty > 0:
            if split_name == "test":
                raise ValueError(
                    f"Test split has {n_empty} empty rows after cleaning."
                )
            print(f"[preprocess] Dropped {n_empty} empty rows in {split_name}.")
            sub = sub[~empty_mask].copy()
        splits[split_name] = sub[["text", "label"]].reset_index(drop=True)

    if splits["train"].empty:
        raise ValueError("Train split is empty after standardization.")

    if splits["dev"].empty:
        print(
            f"[preprocess] No dev split found; stratified split from train "
            f"(dev_ratio={dev_ratio}, seed={seed})."
        )
        train_df, dev_df = train_test_split(
            splits["train"],
            test_size=dev_ratio,
            stratify=splits["train"]["label"],
            random_state=seed,
        )
        splits["train"] = train_df.reset_index(drop=True)
        splits["dev"] = dev_df.reset_index(drop=True)

    for split_name, sub in splits.items():
        sub.insert(0, "id", [f"{split_name}_{i}" for i in range(len(sub))])

    return splits


def leakage_report(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Count exact-duplicate ``text`` overlaps across splits without deleting.

    Args:
        splits: Standardized ``train``, ``dev``, ``test`` DataFrames.

    Returns:
        Dict with keys ``train_test``, ``train_dev``, ``dev_test``.
    """
    train_set = set(splits["train"]["text"])
    dev_set = set(splits["dev"]["text"])
    test_set = set(splits["test"]["text"])
    return {
        "train_test": len(train_set & test_set),
        "train_dev": len(train_set & dev_set),
        "dev_test": len(dev_set & test_set),
    }


def _make_underthesea_segmenter() -> Callable[[str], str]:
    """Tạo hàm tách từ dùng underthesea (không cần Java)."""
    from underthesea import word_tokenize

    def _seg(text: str) -> str:
        seg = word_tokenize(text, format="text").replace("@ user", "@user")
        return _WHITESPACE_RE.sub(" ", seg).strip()

    return _seg


def _make_vncorenlp_segmenter() -> Callable[[str], str]:
    """Tạo hàm tách từ dùng py_vncorenlp (cần Java)."""
    import py_vncorenlp

    annotator = py_vncorenlp.VnCoreNLP(annotators=["wseg"])

    def _seg(text: str) -> str:
        sents = annotator.word_segment(text)
        return _WHITESPACE_RE.sub(" ", " ".join(sents)).strip()

    return _seg


def _make_whitespace_segmenter() -> Callable[[str], str]:
    """Fallback không cài bộ tách từ (giữ nguyên khoảng trắng)."""
    return lambda text: text


SEGMENTERS: dict[str, Callable[[], Callable[[str], str]]] = {
    "underthesea": _make_underthesea_segmenter,
    "vncorenlp": _make_vncorenlp_segmenter,
    "whitespace": _make_whitespace_segmenter,
}


def segment(
    splits: dict[str, pd.DataFrame],
    segmenter_name: str = "underthesea",
) -> dict[str, pd.DataFrame]:
    """Generate ``text_seg`` column using a registered word segmenter.

    Args:
        splits: Standardized ``train``, ``dev``, ``test`` DataFrames.
        segmenter_name: Key in ``SEGMENTERS`` (e.g. ``underthesea``, ``vncorenlp``).

    Returns:
        Updated splits dict with ``text_seg`` inserted after ``text``.
    """
    if segmenter_name not in SEGMENTERS:
        raise ValueError(
            f"Unknown segmenter {segmenter_name!r}; expected {sorted(SEGMENTERS)}."
        )
    seg_fn = SEGMENTERS[segmenter_name]()

    def _seg_one(text: str) -> str:
        stripped = text.strip()
        return seg_fn(stripped) if stripped else ""

    for split_name, df in splits.items():
        seg_col = df["text"].map(_seg_one)
        out = df.copy()
        out.insert(2, "text_seg", seg_col)
        splits[split_name] = out
    return splits


def write_outputs(
    dataset: str,
    splits: dict[str, pd.DataFrame],
    out_dir: Path,
    label_names: list[str],
    task: str,
    leakage: dict[str, int],
    segmented: bool,
    keep_emoji: bool,
    segmenter_name: str | None = None,
) -> dict[str, Any]:
    """Write standardized ``train/dev/test.csv`` and ``meta.json``.

    Args:
        dataset: Dataset name.
        splits: Standardized splits dict.
        out_dir: Target output directory (e.g., ``data/processed/vsfc``).
        label_names: Ordered list of class names.
        task: Task identifier (e.g., ``sentiment_3``).
        leakage: Exact-duplicate overlap counts from ``leakage_report``.
        segmented: Whether ``text_seg`` was generated.
        keep_emoji: Whether emojis were preserved during cleaning.

    Returns:
        Metadata dictionary written to ``meta.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "text_seg", "label"] if segmented else ["id", "text", "label"]

    for split_name in ("train", "dev", "test"):
        splits[split_name][cols].to_csv(
            out_dir / f"{split_name}.csv", index=False, encoding="utf-8"
        )

    train_df = splits["train"]
    counts_raw = train_df["label"].value_counts().to_dict()
    train_label_counts = {
        name: int(counts_raw.get(idx, 0)) for idx, name in enumerate(label_names)
    }
    nonzero_counts = [c for c in train_label_counts.values() if c > 0]
    imbalance_ratio = (
        round(max(nonzero_counts) / min(nonzero_counts), 2)
        if nonzero_counts
        else 0.0
    )

    word_lens = np.array(
        [len(t.split()) for t in train_df["text"]], dtype=np.int64
    )
    meta: dict[str, Any] = {
        "name": dataset,
        "task": task,
        "num_labels": len(label_names),
        "label_names": label_names,
        "sizes": {k: int(len(splits[k])) for k in ("train", "dev", "test")},
        "train_label_counts": train_label_counts,
        "imbalance_ratio": imbalance_ratio,
        "text_len_words": {
            "mean": round(float(word_lens.mean()), 2) if len(word_lens) else 0.0,
            "p95": int(np.percentile(word_lens, 95)) if len(word_lens) else 0,
            "p99": int(np.percentile(word_lens, 99)) if len(word_lens) else 0,
        },
        "leakage_exact_dupes": leakage,
        "preprocess": {
            "segmented": segmented,
            "segmenter": segmenter_name if segmented else None,
            "keep_emoji": keep_emoji,
        },
    }

    with (out_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Raw -> CSV chuẩn + meta.json")
    parser.add_argument("--dataset", required=True, choices=sorted(LOADERS))
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--segment", action="store_true", help="Sinh cột text_seg cho PhoBERT")
    parser.add_argument("--segmenter", default="underthesea", choices=sorted(SEGMENTERS))
    parser.add_argument("--drop_emoji", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_path = args.raw_dir / args.dataset
    if not raw_path.exists():
        raise FileNotFoundError(f"Thiếu thư mục {raw_path}")
    keep_emoji = not args.drop_emoji

    spec = DATASET_SPECS[args.dataset]
    label_names = spec["label_names"]
    raw_df = LOADERS[args.dataset](raw_path)
    splits = standardize(raw_df, label_names=label_names, keep_emoji=keep_emoji)
    leakage = leakage_report(splits)
    if args.segment:
        splits = segment(splits, args.segmenter)

    out_path = args.out_dir / args.dataset
    meta = write_outputs(
        dataset=args.dataset, splits=splits, out_dir=out_path, label_names=label_names,
        task=spec["task"], leakage=leakage, segmented=args.segment, keep_emoji=keep_emoji)
    # Bổ sung thông tin cần ghi trong báo cáo
    meta["bg_label"] = spec["bg_label"]
    meta["preprocess"]["segmenter"] = args.segmenter if args.segment else None
    meta["label_counts"] = {
        name: {label: int((df["label"] == i).sum()) for i, label in enumerate(label_names)}
        for name, df in splits.items()}
    (out_path / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()