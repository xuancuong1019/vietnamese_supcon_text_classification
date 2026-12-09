"""Từ CSV chuẩn đến DataLoader (ARCHITECTURE.md mục 4.3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler


def load_meta(cfg) -> dict:
    path = Path(cfg.data_dir) / cfg.dataset / "meta.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_split(cfg, split: str) -> pd.DataFrame:
    """Đọc một split. keep_default_na=False: câu "null"/"nan" vẫn là chuỗi."""
    path = Path(cfg.data_dir) / cfg.dataset / f"{split}.csv"
    return pd.read_csv(path, keep_default_na=False)


# Các họ backbone yêu cầu văn bản đã tách từ (âm tiết nối bằng '_')
SEGMENTED_BACKBONE_HINTS = ("phobert",)


def needs_word_segmentation(backbone: str) -> bool:
    """Trả True nếu backbone (như PhoBERT) cần cột text_seg; ViSoBERT/XLM-R thì không."""
    name = backbone.lower()
    return any(hint in name for hint in SEGMENTED_BACKBONE_HINTS)


def resolve_text_col(cfg, df: pd.DataFrame) -> str:
    """auto: PhoBERT dùng văn bản đã tách từ, backbone khác dùng văn bản thường."""
    col = cfg.text_col
    if col == "auto":
        col = "text_seg" if needs_word_segmentation(cfg.backbone) else "text"
    if col not in df.columns:
        raise ValueError(f"Thiếu cột {col}. Chạy lại preprocess.py với --segment.")
    return col


def make_collate_fn(tokenizer, max_length: int):
    """Trả về hàm gom list[(text, label, idx)] thành một batch tensor."""
    def collate(samples):
        texts, labels, idx = zip(*samples)
        encoded = tokenizer(
            list(texts),
            padding=True,            # đệm theo câu dài nhất TRONG batch
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],                 # [B,T]
            "attention_mask": encoded["attention_mask"],       # [B,T]
            "labels": torch.tensor(labels, dtype=torch.long),  # [B]
            "idx": torch.tensor(idx, dtype=torch.long),        # [B]
        }
    return collate


def compute_class_weights(labels, num_labels: int) -> torch.Tensor:
    """w_c = N / (C * N_c), chỉ tính trên train. Trả tensor [C]."""
    counts = np.bincount(labels, minlength=num_labels)
    if (counts == 0).any():
        raise ValueError(f"Có lớp không xuất hiện trong train: {counts}")
    return torch.tensor(len(labels) / (num_labels * counts), dtype=torch.float32)


class BalancedBatchSampler(Sampler):
    """Mỗi batch gồm K lớp, mỗi lớp M mẫu. Lớp hiếm sẽ bị lấy lặp."""

    def __init__(self, labels, k: int, m: int, seed: int):
        labels = np.asarray(labels)
        self.by_class = {int(c): np.where(labels == c)[0] for c in np.unique(labels)}
        self.k, self.m = k, m
        self.num_batches = max(1, len(labels) // (k * m))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        queues = {c: [] for c in self.by_class}   # mẫu chưa dùng của từng lớp
        classes = list(self.by_class)
        for _ in range(self.num_batches):
            batch = []
            for c in self.rng.choice(classes, size=self.k, replace=False):
                c = int(c)
                while len(queues[c]) < self.m:    # hết thì xáo trộn và nạp lại
                    queues[c].extend(self.rng.permutation(self.by_class[c]).tolist())
                batch.extend(queues[c][: self.m])
                queues[c] = queues[c][self.m:]
            yield batch


def token_length_stats(texts: list[str], tokenizer, max_length: int) -> dict:
    """Độ dài token (gồm token đặc biệt, chưa cắt) và tỷ lệ câu sẽ bị cắt."""
    lengths = np.array([len(tokenizer(t, truncation=False, verbose=False)["input_ids"])
                        for t in texts])
    return {"p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
            "truncated_frac": float((lengths > max_length).mean())}


def build_dataloaders(cfg, tokenizer) -> dict:
    """Trả: train, dev, test (DataLoader), meta, label_names, class_weights, ids."""
    meta = load_meta(cfg)
    collate = make_collate_fn(tokenizer, cfg.max_length)
    out = {"meta": meta, "label_names": meta["label_names"], "ids": {}, "texts": {},
           "token_stats": {}}

    for split in ("train", "dev", "test"):
        df = read_split(cfg, split)
        col = resolve_text_col(cfg, df)
        labels = df["label"].astype(int).tolist()
        # Dataset đơn giản nhất: một list các bộ (text, label, chỉ số dòng)
        samples = list(zip(df[col].astype(str), labels, range(len(df))))
        out["ids"][split] = df["id"].tolist()
        out["texts"][split] = df["text"].astype(str).tolist()
        out["token_stats"][split] = token_length_stats(
            df[col].astype(str).tolist(), tokenizer, cfg.max_length)

        if split != "train":   # không xáo trộn, không nhân view, batch gấp đôi
            out[split] = DataLoader(samples, batch_size=cfg.batch_size * 2,
                                    shuffle=False, collate_fn=collate)
            continue

        out["class_weights"] = (
            compute_class_weights(labels, meta["num_labels"]) if cfg.class_weight else None
        )
        if cfg.sampler == "balanced":
            sampler = BalancedBatchSampler(
                labels, cfg.classes_per_batch, cfg.samples_per_class, cfg.seed)
            out[split] = DataLoader(samples, batch_sampler=sampler, collate_fn=collate)
        else:
            generator = torch.Generator().manual_seed(cfg.seed)
            out[split] = DataLoader(samples, batch_size=cfg.batch_size, shuffle=True,
                                    generator=generator, collate_fn=collate)
    return out
