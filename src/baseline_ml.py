"""Baseline ML duy nhất: TF-IDF ký tự + Linear SVM, cùng CSV và metric với DL."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

import results
from config import Config
from data import load_meta, read_split

METHOD = "tfidf_char_svm"
C_GRID = (0.1, 0.3, 1, 3, 10)


def run_baseline(dataset: str, data_dir: str, output_dir: str) -> None:
    run_id = f"{dataset}__ml__{METHOD}__seed0"
    summary_path = Path(output_dir) / "summary.csv"
    if results.run_is_done(run_id, summary_path):
        print(f"[bỏ qua] {run_id}")
        return
    cfg = Config(dataset=dataset, data_dir=data_dir)
    meta = load_meta(cfg)
    label_names = meta["label_names"]
    frames = {s: read_split(cfg, s) for s in ("train", "dev", "test")}
    texts = {s: df["text"].astype(str).tolist() for s, df in frames.items()}
    y = {s: df["label"].to_numpy() for s, df in frames.items()}

    start = time.time()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    x = {"train": vectorizer.fit_transform(texts["train"])}      # CHỈ fit trên train
    x.update({s: vectorizer.transform(texts[s]) for s in ("dev", "test")})
    best_f1, dev_by_c = -1.0, {}
    for c in C_GRID:                                             # chọn C theo dev macro-F1
        candidate = LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=0)
        candidate.fit(x["train"], y["train"])
        f1 = results.compute_metrics(y["dev"], candidate.predict(x["dev"]),
                                     label_names)["macro_f1"]
        dev_by_c[str(c)] = f1
        if f1 > best_f1:
            best_f1, best_c, model = f1, c, candidate
    train_time = time.time() - start

    run_dir = Path(output_dir) / "runs" / run_id
    metrics = {}
    for split in ("dev", "test"):                                # test đúng một lần
        y_pred = model.predict(x[split])
        metrics[split] = results.compute_metrics(y[split], y_pred, label_names)
        results.save_predictions(run_dir / f"preds_{split}.csv", frames[split]["id"],
                                 texts[split], y[split], y_pred)
    extra = {"extra": json.dumps({"best_C": best_c, "dev_macro_f1_by_C": dev_by_c}),
             "n_params": model.coef_.size + model.intercept_.size,
             "vocab_size": len(vectorizer.vocabulary_),
             "train_time_sec": round(train_time, 1)}
    results.save_json(run_dir / "metrics.json",
                      {"label_names": label_names, **metrics, "extra": extra,
                       "data_meta": meta})
    info = {"run_id": run_id, "dataset": dataset, "family": "ml", "method": METHOD,
            "backbone": "", "seed": 0}
    results.append_row(summary_path, results.build_summary_row(
        info, metrics["dev"], metrics["test"], extra))
    print(f"[xong] {run_id}: test_macro_f1={metrics['test']['macro_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()
    run_baseline(args.dataset, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
