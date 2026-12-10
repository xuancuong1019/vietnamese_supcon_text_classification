"""Đo và ghi kết quả; DL và ML dùng chung (ARCHITECTURE.md mục 4.6, 5)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score


def compute_metrics(y_true, y_pred, label_names) -> dict:
    """Truyền đủ danh sách nhãn: lớp không được dự đoán vẫn tính F1 = 0."""
    ids = list(range(len(label_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, zero_division=0)
    by_class = lambda values: {n: float(v) for n, v in zip(label_names, values)}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=ids, average="weighted",
                                      zero_division=0)),
        "per_class_precision": by_class(precision),
        "per_class_recall": by_class(recall),
        "per_class_f1": by_class(f1),
        "support": {n: int(v) for n, v in zip(label_names, support)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def embedding_stats(emb, labels, suffix: str) -> dict:
    """Cosine trung bình của cặp cùng nhãn, khác nhãn và hiệu của chúng."""
    emb = np.asarray(emb, dtype=np.float32)                       # [N,d]
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    labels = np.asarray(labels)
    sim = emb @ emb.T                                             # [N,N]
    same = labels[:, None] == labels[None, :]
    not_self = ~np.eye(len(labels), dtype=bool)
    cos_same = float(sim[same & not_self].mean()) if (same & not_self).any() else np.nan
    cos_diff = float(sim[~same].mean()) if (~same).any() else np.nan
    return {f"cos_same_{suffix}": cos_same, f"cos_diff_{suffix}": cos_diff,
            f"cos_gap_{suffix}": cos_same - cos_diff}


def build_summary_row(info: dict, dev: dict, test: dict | None, extra: dict) -> dict:
    """Một dòng summary. Giá trị dạng dict/list được ghi thành chuỗi JSON."""
    row = dict(info)
    for split, metrics in (("dev", dev), ("test", test)):
        for key in dev:
            value = metrics[key] if metrics else ""
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            row[f"{split}_{key}"] = value
    row.update(extra)
    return row


def _append(path, new: pd.DataFrame) -> None:
    """Nối vào CSV; dòng cũ cùng run_id bị thay (tránh trùng khi chạy lại)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_csv(path)
        old = old[~old["run_id"].isin(new["run_id"])]
        frames = [df for df in (old, new) if not df.empty]
        new = pd.concat(frames, ignore_index=True) if frames else new
    tmp = path.with_suffix(path.suffix + ".tmp")
    new.to_csv(tmp, index=False)
    tmp.replace(path)


def append_row(path, row: dict) -> None:
    _append(path, pd.DataFrame([row]))


def append_history(rows: list[dict], path) -> None:
    _append(path, pd.DataFrame(rows))


def run_is_done(run_id: str, summary_path) -> bool:
    path = Path(summary_path)
    return (
        path.exists()
        and path.stat().st_size > 0
        and run_id in set(pd.read_csv(path)["run_id"])
    )


def save_json(path, content: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")


def save_predictions(path, ids, texts, y_true, y_pred, probs=None) -> None:
    """id, text, y_true, y_pred, (prob_0..prob_C-1)."""
    preds = pd.DataFrame({"id": ids, "text": texts, "y_true": y_true, "y_pred": y_pred})
    if probs is not None:
        for c in range(probs.shape[1]):
            preds[f"prob_{c}"] = probs[:, c]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(path, index=False)


def save_embeddings(path, ids, y_true, arrays: dict) -> None:
    """arrays: {"h": [N,d], "z": [N,D]} lưu float16 để tiết kiệm đĩa."""
    small = {k: np.asarray(v, dtype=np.float16) for k, v in arrays.items()}
    np.savez_compressed(path, **small, y=np.asarray(y_true), id=np.asarray(ids, dtype=str))