"""Chạy thông pipeline trên dữ liệu GIẢ + model tí hon, không cần mạng.

    python tools/smoke_test.py            (thêm --segment nếu đã cài underthesea)
Số F1 in ra KHÔNG có ý nghĩa.
"""
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from transformers import BertTokenizerFast, RobertaConfig, RobertaModel

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "smoke_tmp"
WORDS = "tệ bình tốt quá lắm em máy pin cô học".split()
EMOTIONS = ["Enjoyment", "Disgust", "Sadness", "Anger", "Surprise", "Fear", "Other"]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def make_raw_data():
    """Giả đúng định dạng thật: parquet trong thư mục default/<split>/."""
    rng = random.Random(0)
    for split, n in (("train", 60), ("validation", 18), ("test", 18)):
        texts = [f"{WORDS[i % 3]} " + " ".join(rng.choices(WORDS, k=5)) for i in range(n)]
        tables = {
            "vsfc": pd.DataFrame({"sentence": texts, "sentiment": [i % 3 for i in range(n)]}),
            "viocd": pd.DataFrame({"review": texts, "label": [float(i % 2) for i in range(n)]}),
            "vsmec": pd.DataFrame({"Sentence": texts, "Emotion": [EMOTIONS[i % 7] for i in range(n)]}),
        }
        for name, table in tables.items():
            folder = WORK / "raw" / name / "default" / split
            folder.mkdir(parents=True)
            table.to_parquet(folder / "0000.parquet")


def make_tiny_model() -> Path:
    model_dir = WORK / "tiny-model"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=False,
                      strip_accents=False).save_pretrained(model_dir)
    RobertaModel(RobertaConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=66, pad_token_id=0),
        add_pooling_layer=False).save_pretrained(model_dir)
    return model_dir


def main():
    shutil.rmtree(WORK, ignore_errors=True)
    make_raw_data()
    model_dir = make_tiny_model()
    out, res, tune = WORK / "processed", WORK / "results", WORK / "tune"
    segment = ["--segment"] if "--segment" in sys.argv else []
    run("src/losses.py")
    for dataset in ("vsfc", "viocd", "vsmec"):
        run("src/preprocess.py", "--dataset", dataset, "--raw_dir", WORK / "raw",
            "--out_dir", out, *segment)

    small = ["--backbone", model_dir, "--data_dir", out, "--epochs", "2",
             "--max_length", "32"]
    run("tools/run_experiments.py", "--groups", "main", "--seeds", "42",
        "--output_dir", res, "--alpha", "0.3", *small)
    run("tools/tune.py", "--datasets", "vsfc", "--alphas", "0.3", "--taus", "0.1", "0.5",
        "--output_dir", tune, *small)

    summary = pd.read_csv(res / "summary.csv")
    print(summary[["dataset", "method", "batch_size", "dev_macro_f1", "test_macro_f1"]].to_string())
    # Mỗi dataset: 1 ML + 4 run main (ce, ce_multiview, ce_scl, ce_scl_bg)
    assert len(summary) == 15, f"Thiếu run (có {len(summary)})"
    bg = summary[summary["method"] == "ce_scl_bg"]
    assert len(bg) == 3 and bg["bg_aware"].all(), "ce_scl_bg phải bật bg_aware"
    assert not summary[summary["method"] == "ce_scl"]["bg_aware"].any()
    assert len(pd.read_csv(tune / "tuning.csv")) == 2
    assert not list(tune.rglob("preds_test.csv")), "Tune không được đụng test"
    # run chính thức của ce_scl (không phải run thử batch size)
    run_dir = next(p for p in (res / "runs").glob("vsfc__*__ce_scl*__seed42")
                   if "eval_test=False" not in p.name)
    for name in ("config.json", "metrics.json", "preds_dev.csv", "preds_test.csv",
                 "embeddings_dev.npz", "embeddings_test.npz"):
        assert (run_dir / name).is_file(), f"Thiếu {name}"
    assert not list(WORK.rglob("*.png")), "Không được sinh hình"
    print("SMOKE TEST: ĐẠT")


if __name__ == "__main__":
    main()