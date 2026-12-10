"""Điều phối một run từ đầu đến cuối (ARCHITECTURE.md mục 4.7)."""
from __future__ import annotations

import json
import platform
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import results
from config import Config, parse_args, validate
from data import build_dataloaders
from losses import ce_loss, supcon_loss
from model import SCLClassifier, count_params
from preprocess import DATASET_SPECS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)      # gồm cả CPU và GPU


def build_optimizer(model, cfg: Config, steps_per_epoch: int):
    """AdamW + warmup rồi giảm tuyến tính về 0."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    total = steps_per_epoch * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total * cfg.warmup_ratio), total)
    return optimizer, scheduler


def make_views(batch: dict, num_views: int, device):
    """Nhân batch V lần theo bố cục view-major: [B,T] -> [V*B,T].

    Hiện dùng dropout view (kiểu SimCSE): lặp nguyên batch rồi forward ở chế độ train().
    Nếu sau này muốn dùng view biến đổi văn bản (xóa từ, thay từ...), thay tại hàm này.
    """
    input_ids = batch["input_ids"].to(device).repeat(num_views, 1)
    mask = batch["attention_mask"].to(device).repeat(num_views, 1)
    labels = batch["labels"].to(device).repeat(num_views)        # [V*B]
    sample_ids = batch["idx"].to(device).repeat(num_views)       # [V*B] chỉ số câu gốc
    return input_ids, mask, labels, sample_ids


def resolve_bg_label(cfg: Config, meta: dict, label_names: list[str]) -> int | None:
    """Xác định id của lớp nền/hỗn tạp (vd neutral/other) khi bg_aware=True."""
    if not cfg.bg_aware:
        return None
    raw = cfg.bg_label
    if raw == "auto":
        if "bg_label" in meta:
            raw = meta["bg_label"]
        else:
            raw = DATASET_SPECS.get(cfg.dataset, {}).get("bg_label")
    if raw is None:
        print(f"[cảnh báo] {cfg.dataset} không có bg_label; tắt bg_aware.")
        return None
    if isinstance(raw, int) or str(raw).isdigit():
        idx = int(raw)
        if not 0 <= idx < len(label_names):
            raise ValueError(f"bg_label={idx} ngoài phạm vi 0..{len(label_names) - 1}")
        return idx
    lowered = [name.lower() for name in label_names]
    target = str(raw).strip().lower()
    if target not in lowered:
        raise ValueError(f"bg_label={raw!r} không thuộc {label_names}")
    return lowered.index(target)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, class_weights,
                    cfg: Config, device, bg_label_id: int | None = None) -> dict:
    """Trả trung bình theo batch: loss, ce, (scl, avg_pos, frac_cross_pos)."""
    model.train()                          # dropout BẬT: nguồn khác biệt giữa các view
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    v = cfg.num_views
    for batch in loader:
        # 1) Nhân view theo view-major: [B,T] -> [V*B,T]
        input_ids, mask, labels, sample_ids = make_views(batch, v, device)
        # 2) Xóa gradient cũ
        optimizer.zero_grad()
        # 3) Forward + CE (mixed precision khi fp16)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            out = model(input_ids, mask)
            logits = out["logits"]
            if cfg.l2_logits_ce:
                logits = F.normalize(logits.float(), dim=1)
            ce = ce_loss(logits, labels, class_weights)
        # 4) Loss tổng; SCL nằm ngoài autocast, tính ở float32
        step = {"ce": ce.item()}
        loss = ce
        if cfg.alpha > 0:
            scl_w = class_weights if cfg.scl_class_weight else None
            prototypes, proto_labels = model.get_prototypes()
            scl, stats = supcon_loss(
                out["z"], labels, cfg.tau, cfg.scl_form,
                sample_ids, class_weights=scl_w,
                prototypes=prototypes,
                proto_labels=proto_labels,
                bg_label=bg_label_id,
                balanced=cfg.scl_balanced,
            )
            loss = cfg.alpha * scl + (1 - cfg.alpha) * ce
            step.update(scl=scl.item(), avg_pos=stats["avg_pos"],
                        frac_cross_pos=stats["frac_cross_pos"])
        step["loss"] = loss.item()
        # 5) Backward (scaler nhân loss lên để gradient float16 không bị về 0)
        scaler.scale(loss).backward()
        # 6) Cắt gradient (phải unscale trước khi đo chuẩn)
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        if np.isfinite(grad_norm):          # fp16 đôi khi tràn số, scaler sẽ bỏ bước đó
            step["grad_norm"] = grad_norm
        # 7) Cập nhật tham số, 8) cập nhật lr khi optimizer thực sự step
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            scheduler.step()
        for key, value in step.items():
            totals[key] = totals.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + 1
    return {key: value / counts[key] for key, value in totals.items()}


@torch.no_grad()
def evaluate(model, loader, device, with_embeddings: bool = False,
             l2_logits_ce: bool = False) -> dict:
    """Không nhân view. Trả y_true, y_pred, probs, idx, loss (và h, z)."""
    model.eval()
    keys = ["logits", "labels", "idx"] + (["h", "z"] if with_embeddings else [])
    store = {k: [] for k in keys}
    for batch in loader:
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        store["logits"].append(out["logits"].float().cpu())
        store["labels"].append(batch["labels"])
        store["idx"].append(batch["idx"])
        if with_embeddings:
            store["h"].append(out["h"].float().cpu())
            store["z"].append(out["z"].float().cpu())
    cat = {k: torch.cat(v) for k, v in store.items()}
    logits = F.normalize(cat["logits"], dim=1) if l2_logits_ce else cat["logits"]
    result = {
        "y_true": cat["labels"].numpy(),
        "y_pred": logits.argmax(dim=1).numpy(),
        "probs": logits.softmax(dim=1).numpy(),
        "idx": cat["idx"].numpy(),
        "loss": F.cross_entropy(logits, cat["labels"]).item(),  # CE thuần
    }
    if with_embeddings:
        result.update(h=cat["h"].numpy(), z=cat["z"].numpy())
    return result


def fit(model, data, cfg: Config, device):
    """Vòng epoch + early stopping. Trả (history, best_epoch, best_state)."""
    weights = data["class_weights"]
    if weights is not None:
        weights = weights.to(device)
    bg_label_id = resolve_bg_label(cfg, data["meta"], data["label_names"])
    optimizer, scheduler = build_optimizer(model, cfg, len(data["train"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and device.type == "cuda")

    history, best_f1, best_epoch, best_state = [], -1.0, 0, None
    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.time()
        train = train_one_epoch(model, data["train"], optimizer, scheduler, scaler,
                                weights, cfg, device, bg_label_id=bg_label_id)
        dev = evaluate(model, data["dev"], device, l2_logits_ce=cfg.l2_logits_ce)
        metrics = results.compute_metrics(dev["y_true"], dev["y_pred"],
                                          data["label_names"])
        history.append({
            "run_id": cfg.run_id, "epoch": epoch,
            "train_loss": train["loss"], "train_ce": train["ce"],
            "train_scl": train.get("scl", ""),
            "scl_avg_pos": train.get("avg_pos", ""),
            "scl_frac_cross_pos": train.get("frac_cross_pos", ""),
            "dev_loss": dev["loss"], "dev_accuracy": metrics["accuracy"],
            "dev_macro_f1": metrics["macro_f1"], "dev_weighted_f1": metrics["weighted_f1"],
            "dev_per_class_f1": json.dumps(metrics["per_class_f1"]),
            "grad_norm": train.get("grad_norm", ""), "lr": scheduler.get_last_lr()[0],
            "epoch_time_sec": round(time.time() - epoch_start, 1),
        })
        print(f"  epoch {epoch}: train_loss={train['loss']:.4f} "
              f"dev_macro_f1={metrics['macro_f1']:.4f}")
        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = metrics["macro_f1"], epoch
            # Giữ checkpoint tốt nhất trong RAM (không tốn đĩa Kaggle)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            break
    return history, best_epoch, best_state


def evaluate_final(model, data, split: str, cfg: Config, device, run_dir: Path):
    """Đánh giá một split bằng checkpoint tốt nhất, ghi preds và embeddings.

    Trả (metrics, extra) với extra là thống kê cosine và thời gian suy luận.
    """
    start = time.time()
    out = evaluate(model, data[split], device, with_embeddings=True,
                   l2_logits_ce=cfg.l2_logits_ce)
    seconds = time.time() - start
    metrics = results.compute_metrics(out["y_true"], out["y_pred"], data["label_names"])
    # DataLoader dev/test không xáo trộn nên thứ tự khớp với ids và texts
    ids = data["ids"][split]
    results.save_predictions(run_dir / f"preds_{split}.csv", ids, data["texts"][split],
                             out["y_true"], out["y_pred"], out["probs"])
    extra = {f"{split}_infer_time_sec": round(seconds, 2),
             **results.embedding_stats(out["h"], out["y_true"], f"h_{split}")}
    arrays = {"h": out["h"]}
    if cfg.alpha > 0:        # CE thuần không train projector nên z không có ý nghĩa
        extra.update(results.embedding_stats(out["z"], out["y_true"], f"z_{split}"))
        arrays["z"] = out["z"]
    if cfg.save_embeddings:
        results.save_embeddings(run_dir / f"embeddings_{split}.npz", ids, out["y_true"], arrays)
    return metrics, extra


def environment_info(device) -> dict:
    """Ghi lại phần cứng và phiên bản để báo cáo và tái lập."""
    return {"gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def run_one(cfg: Config) -> None:
    summary_path = Path(cfg.output_dir) / "summary.csv"
    if results.run_is_done(cfg.run_id, summary_path):
        print(f"[bỏ qua] {cfg.run_id} đã xong")
        return
    print(f"[run] {cfg.run_id}")
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone)
    data = build_dataloaders(cfg, tokenizer)
    label_names = data["label_names"]
    validate(cfg, num_labels=len(label_names))
    model = SCLClassifier(cfg, len(label_names)).to(device)

    start = time.time()
    history, best_epoch, best_state = fit(model, data, cfg, device)
    train_time = time.time() - start
    model.load_state_dict(best_state)

    run_dir = Path(cfg.output_dir) / "runs" / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dev_metrics, extra = evaluate_final(model, data, "dev", cfg, device, run_dir)
    test_metrics = None
    if cfg.eval_test:                       # test chỉ chạy MỘT lần ở đây
        test_metrics, test_extra = evaluate_final(model, data, "test", cfg, device, run_dir)
        extra.update(test_extra)

    best_row = history[best_epoch - 1]
    extra.update({
        "best_epoch": best_epoch, "epochs_run": len(history),
        "steps_per_epoch": len(data["train"]),
        "scl_avg_pos": best_row["scl_avg_pos"],
        "scl_frac_cross_pos": best_row["scl_frac_cross_pos"],
        "n_params": count_params(model),
        "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_time_sec": round(train_time, 1),
        "peak_vram_mb": (round(torch.cuda.max_memory_allocated() / 2**20)
                         if device.type == "cuda" else ""),
        "token_stats": json.dumps(data["token_stats"]),
        **environment_info(device),
    })

    info = {"run_id": cfg.run_id, "family": "dl", "method": cfg.exp, **cfg.to_dict()}
    row = results.build_summary_row(info, dev_metrics, test_metrics, extra)
    results.save_json(run_dir / "config.json", cfg.to_dict())
    results.save_json(run_dir / "metrics.json", {
        "label_names": label_names, "dev": dev_metrics, "test": test_metrics,
        "extra": extra, "data_meta": data["meta"]})
    results.append_history(history, Path(cfg.output_dir) / "history.csv")
    # Dòng summary ghi SAU CÙNG: có dòng nghĩa là run đã xong hẳn
    results.append_row(summary_path, row)
    print(f"[xong] dev_macro_f1={dev_metrics['macro_f1']:.4f}"
          + (f" test_macro_f1={test_metrics['macro_f1']:.4f}" if test_metrics else ""))


def main() -> None:
    cfg, seeds = parse_args()
    for seed in seeds:
        run_one(replace(cfg, seed=seed))


if __name__ == "__main__":
    main()