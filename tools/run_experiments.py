"""Pipeline thực nghiệm chính.

    python tools/run_experiments.py --groups main
    python tools/run_experiments.py --groups batch
    python tools/run_experiments.py --groups ablation --datasets vsfc

main    : TF-IDF + SVM, và ce / ce_multiview / ce_scl / ce_scl_w / ce_scl_full x 3 seed (test)
batch   : batch size 16 và 64 cho ce, ce_scl và ce_scl_w, chỉ trên dev (B=32 lấy từ main)
ablation: kiểm chứng từng đóng góp: scl_logits -> ce_scl -> ce_scl_proto -> ce_scl_bal -> ce_scl_bg -> ce_scl_full
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCL_EXPS = (
    "ce_scl", "ce_scl_w", "scl_logits", "scl_pooled", "scl_negonly",
    "ce_scl_proto", "ce_scl_bal", "ce_scl_bg", "ce_scl_full",
)


def build_commands(args, train_args: list[str]) -> list[list[str]]:
    scl = []                                  # alpha/tau chỉ áp cho các exp có SupCon
    if args.alpha is not None:
        scl += ["--alpha", str(args.alpha)]
    if args.tau is not None:
        scl += ["--tau", str(args.tau)]
    out = ["--output_dir", args.output_dir, "--data_dir", args.data_dir]

    commands = []
    for dataset in args.datasets:
        base = ["src/train.py", "--dataset", dataset, *out, *train_args]
        if "main" in args.groups:
            commands.append(["src/baseline_ml.py", "--dataset", dataset, *out])
            for exp in ("ce", "ce_multiview", "ce_scl", "ce_scl_w", "ce_scl_full"):
                commands.append([*base, "--exp", exp, *(scl if exp in SCL_EXPS else []),
                                 "--seeds", *map(str, args.seeds)])
        if "ablation" in args.groups:
            for exp in ("scl_logits", "ce_scl", "ce_scl_proto", "ce_scl_bal", "ce_scl_bg", "ce_scl_full"):
                commands.append([*base, "--exp", exp, *(scl if exp in SCL_EXPS else []),
                                 "--seeds", *map(str, args.seeds)])
        if "batch" in args.groups:
            for size in (16, 64):
                for exp in ("ce", "ce_scl", "ce_scl_w"):
                    commands.append([*base, "--exp", exp, *(scl if exp in SCL_EXPS else []),
                                     "--batch_size", str(size), "--eval_test", "false",
                                     "--seeds", *map(str, args.seeds)])
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--groups", nargs="+", default=["main"],
                        choices=("main", "batch", "ablation"))
    parser.add_argument("--datasets", nargs="+", default=["vsfc", "viocd"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--tau", type=float)
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--dry_run", action="store_true", help="Chỉ in lệnh")
    args, train_args = parser.parse_known_args()   # vd --epochs 20 chuyển cho train.py

    for command in build_commands(args, train_args):
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, *command], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()