"""Pipeline thực nghiệm chính.

    python tools/run_experiments.py --groups main --datasets vsfc --alpha 0.5 --tau 0.7

main: TF-IDF + SVM, và 4 mô hình DL x 3 seed (có đánh giá test):
      ce, ce_multiview, ce_scl, ce_scl_bg
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_EXPS = ("ce", "ce_multiview", "ce_scl", "ce_scl_bg")
SCL_EXPS = ("ce_scl", "ce_scl_bg")        # các preset có alpha > 0


def build_commands(args, train_args: list[str]) -> list[list[str]]:
    scl = []                                  # alpha/tau chỉ áp cho các preset có SCL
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
            for exp in MAIN_EXPS:
                commands.append([*base, "--exp", exp, *(scl if exp in SCL_EXPS else []),
                                 "--seeds", *map(str, args.seeds)])
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--groups", nargs="+", default=["main"], choices=("main",))
    parser.add_argument("--datasets", nargs="+", default=["vsfc", "viocd", "vsmec"])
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