"""Chọn alpha, tau cho ce_scl theo DEV. Chỉ chạy tay; pipeline chính không gọi file này.

    python tools/tune.py --datasets vsfc
    python tools/tune.py --datasets vsfc viocd --alphas 0.1 0.5 --taus 0.1 0.3
    python tools/tune.py --datasets viocd --batch_size 16      (tham số lạ chuyển cho train.py)

Kết quả: <output_dir>/summary.csv (từng run) và tuning.csv (bảng xếp hạng).
Không bao giờ đánh giá test.
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIXED = ("--eval_test", "--exp", "--alpha", "--tau", "--dataset", "--output_dir")


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    parser.add_argument("--taus", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output_dir", default="results_tune")
    parser.add_argument("--dry_run", action="store_true", help="Chỉ in lệnh")
    args, train_args = parser.parse_known_args()
    if any(a.split("=")[0] in FIXED for a in train_args):
        parser.error(f"Không được truyền {FIXED} cho train.py từ tune.py")

    grid = list(itertools.product(args.datasets, args.alphas, args.taus))
    print(f"[tune] {len(grid) * len(args.seeds)} run")
    for dataset, alpha, tau in grid:
        command = [sys.executable, "src/train.py", "--dataset", dataset, "--exp", "ce_scl",
                   "--alpha", str(alpha), "--tau", str(tau), "--eval_test", "false",
                   "--save_embeddings", "false", "--output_dir", args.output_dir,
                   "--seeds", *map(str, args.seeds), *train_args]
        print(" ".join(command[1:]))
        if not args.dry_run:
            subprocess.run(command, check=True, cwd=ROOT)
    if args.dry_run:
        return

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    df = pd.read_csv(out_dir / "summary.csv")
    df = df[
        (df["method"] == "ce_scl")
        & (df["dataset"].isin(args.datasets))
        & (df["alpha"].astype(float).round(6).isin([round(a, 6) for a in args.alphas]))
        & (df["tau"].astype(float).round(6).isin([round(t, 6) for t in args.taus]))
        & (df["seed"].isin(args.seeds))
        & (df["eval_test"].astype(str).str.lower() == "false")
    ]
    # Gộp các seed; chỉ so các run có cùng cài đặt huấn luyện
    keys = [
        "dataset", "backbone", "pooling", "feature_mode", "scl_form",
        "class_weight", "scl_class_weight", "use_prototypes", "scl_balanced",
        "bg_aware", "batch_size", "max_length", "epochs", "lr", "alpha", "tau",
    ]
    table = (df.groupby(keys, dropna=False)["dev_macro_f1"].agg(["mean", "std", "count"]).reset_index()
             .sort_values(["dataset", "mean"], ascending=[True, False]))

    out_path = out_dir / "tuning.csv"
    tmp_path = out_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        table.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(out_path)

    print(table.to_string(index=False))
    print(f"[đã lưu] {out_path}  (nhóm tự chọn alpha, tau)")


if __name__ == "__main__":
    main()