"""Mọi tham số của một run nằm ở đây (ARCHITECTURE.md mục 4.1)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    # Định danh
    dataset: str = "vsfc"
    exp: str = "ce"
    seed: int = 42
    tag: str = ""                 # tự sinh từ các tham số bị ghi đè
    # Dữ liệu
    data_dir: str = "data/processed"
    text_col: str = "auto"
    max_length: int = 128
    batch_size: int = 32          # số câu gốc B (model nhận V*B dòng)
    sampler: str = "random"
    classes_per_batch: int = 4    # K, chỉ dùng khi sampler=balanced
    samples_per_class: int = 8    # M, chỉ dùng khi sampler=balanced
    # Mô hình
    backbone: str = "vinai/phobert-base"
    pooling: str = "cls"
    feature_mode: str = "proj_head"
    proj_dim: int = 128
    dropout: float = 0.1
    freeze_encoder: bool = False  # True: chỉ train head, giữ nguyên encoder
    # Loss
    alpha: float = 0.0
    tau: float = 0.1
    num_views: int = 1
    scl_form: str = "out"
    class_weight: bool = True
    scl_class_weight: bool = False
    l2_logits_ce: bool = False
    use_prototypes: bool = False  # Learnable Class Prototypes cho lớp hiếm
    scl_balanced: bool = False    # Balanced Contrastive Loss (chuẩn hóa mẫu số theo lớp)
    bg_aware: bool = False        # Background-Aware SCL cho lớp nền/hỗn tạp (vd neutral/other)
    bg_label: str = "auto"        # "auto" lấy từ meta.json, hoặc tên/id nhãn cụ thể
    # Tối ưu
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 15
    patience: int = 3
    grad_clip: float = 1.0
    fp16: bool = True
    # Đầu ra
    output_dir: str = "results"
    eval_test: bool = True
    save_embeddings: bool = True

    @property
    def run_id(self) -> str:
        """Ví dụ: vsfc__phobert-base__ce_scl[tau=0.1]__seed42"""
        backbone_name = self.backbone.rstrip("/").split("/")[-1]
        tag = f"[{self.tag}]" if self.tag else ""
        return f"{self.dataset}__{backbone_name}__{self.exp}{tag}__seed{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "ce":           {"alpha": 0.0, "num_views": 1},
    "ce_multiview": {"alpha": 0.0, "num_views": 2},
    "ce_l2logits":  {"alpha": 0.0, "num_views": 1, "l2_logits_ce": True},
    "ce_scl":       {"alpha": 0.5, "num_views": 2},
    "scl_pooled":   {"alpha": 0.5, "num_views": 2, "feature_mode": "pooled"},
    "scl_logits":   {"alpha": 0.5, "num_views": 2, "feature_mode": "logits"},
    "scl_negonly":  {"alpha": 0.5, "num_views": 2, "scl_form": "neg_only"},
    "ce_scl_w":     {"alpha": 0.5, "num_views": 2, "scl_class_weight": True},
    "ce_scl_proto": {"alpha": 0.5, "num_views": 2, "use_prototypes": True},
    "ce_scl_bal":   {"alpha": 0.5, "num_views": 2, "use_prototypes": True, "scl_balanced": True},
    "ce_scl_bg":    {"alpha": 0.5, "num_views": 2, "bg_aware": True},
    "ce_scl_full": {
        "alpha": 0.5, "num_views": 2,
        "use_prototypes": True, "scl_balanced": True, "bg_aware": True,
    },
}

CHOICES = {
    "text_col": ("auto", "text", "text_seg"),
    "sampler": ("random", "balanced"),
    "pooling": ("cls", "mean"),
    "feature_mode": ("proj_head", "logits", "pooled"),
    "scl_form": ("out", "in", "neg_only"),
}

# Không đưa vào tag: đã có trong run_id, hoặc chỉ là đường dẫn.
NOT_IN_TAG = {"dataset", "exp", "seed", "backbone", "data_dir", "output_dir"}


def str2bool(value: str) -> bool:
    """argparse không tự hiểu 'false', nên phải đổi bằng tay."""
    if value.lower() in ("1", "true", "yes"):
        return True
    if value.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Không phải giá trị đúng/sai: {value}")


def parse_args(argv: list[str] | None = None) -> tuple[Config, list[int]]:
    """Ưu tiên tăng dần: mặc định Config -> preset (--exp) -> dòng lệnh."""
    parser = argparse.ArgumentParser()
    for field in fields(Config):
        if field.name == "tag":
            continue
        default = field.default
        arg_type = str2bool if isinstance(default, bool) else type(default)
        # SUPPRESS: tham số không gõ thì không xuất hiện trong kết quả parse
        parser.add_argument(f"--{field.name}", type=arg_type, default=argparse.SUPPRESS)
    parser.add_argument("--seeds", type=int, nargs="+")
    given = vars(parser.parse_args(argv))
    seeds = given.pop("seeds", None)

    exp = given.get("exp", "ce")
    if exp not in PRESETS:
        parser.error(f"exp phải thuộc {list(PRESETS)}")

    base_values = {**Config().to_dict(), **PRESETS[exp]}
    values = {**PRESETS[exp], **given}   # dòng lệnh ghi đè preset
    tag_parts = [
        f"{k}={v}" for k, v in sorted(given.items())
        if k not in NOT_IN_TAG and v != base_values.get(k)
    ]
    cfg = Config(**values, tag=",".join(tag_parts))
    validate(cfg)
    if cfg.alpha > 0 and cfg.num_views == 1:
        print("[cảnh báo] alpha > 0 nhưng V = 1: nhiều neo có thể không có positive.")
    return cfg, seeds or [cfg.seed]


def validate(cfg: Config, num_labels: int | None = None) -> None:
    """Báo lỗi sớm. num_labels chỉ biết sau khi đọc meta.json."""
    for name, allowed in CHOICES.items():
        if getattr(cfg, name) not in allowed:
            raise ValueError(f"{name}={getattr(cfg, name)!r}, phải thuộc {allowed}")
    if not 0.0 <= cfg.alpha <= 1.0 or cfg.tau <= 0 or cfg.num_views < 1:
        raise ValueError("Cần 0 <= alpha <= 1, tau > 0, num_views >= 1")
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.max_length < 1 or cfg.patience < 1:
        raise ValueError("Cần epochs, batch_size, max_length, patience >= 1")
    if cfg.sampler == "balanced":
        if cfg.batch_size != cfg.classes_per_batch * cfg.samples_per_class:
            raise ValueError("sampler=balanced yêu cầu batch_size = K * M")
        if num_labels is not None and cfg.classes_per_batch > num_labels:
            raise ValueError(f"K={cfg.classes_per_batch} vượt số lớp {num_labels}")
    if cfg.scl_class_weight and not cfg.class_weight:
        raise ValueError("scl_class_weight=True cần class_weight=True")
    if cfg.bg_aware and cfg.num_views < 2:
        raise ValueError("bg_aware=True yêu cầu num_views >= 2 để mẫu lớp nền có view positive")