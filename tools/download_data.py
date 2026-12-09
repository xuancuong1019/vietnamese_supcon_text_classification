"""Tải dữ liệu thô vào data/raw/<dataset>/.

    python tools/download_data.py --datasets vsfc viocd
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

# Cả hai dùng bản parquet do HuggingFace tự chuyển đổi
HF_REPOS = {
    "vsfc": "uitnlp/vietnamese_students_feedback",
    "viocd": "tarudesu/ViOCD",
}


def download(name: str, target: Path) -> None:
    snapshot_download(HF_REPOS[name], repo_type="dataset", revision="refs/convert/parquet",
                      allow_patterns="*.parquet", local_dir=str(target))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(HF_REPOS),
                        choices=sorted(HF_REPOS))
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    for name in args.datasets:
        target = args.raw_dir / name
        target.mkdir(parents=True, exist_ok=True)
        download(name, target)
        print(f"[xong] {name} -> {target}")


if __name__ == "__main__":
    main()
