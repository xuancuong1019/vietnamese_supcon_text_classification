"""Mọi tham số của một run nằm ở đây (ARCHITECTURE.md mục 4.1)."""
from __future__ import annotations  # cho phép trì hoãn đánh giá type hint (hỗ trợ cú pháp list[int] | None)

import argparse  # phân tích tham số dòng lệnh (CLI) để ghi đè cấu hình
from dataclasses import asdict, dataclass, fields  # tạo lớp dữ liệu gọn nhẹ, duyệt danh sách trường và chuyển sang dict


@dataclass  # tự sinh __init__, __repr__, __eq__ cho lớp chứa toàn bộ siêu tham số
class Config:  # cấu hình trung tâm dùng chung xuyên suốt data.py, model.py, losses.py và train.py
    # Định danh
    dataset: str = "vsfc"  # tên bộ dữ liệu đầu vào (vsfc, viocd, vsmec, vihsd)
    exp: str = "ce"  # tên preset thực nghiệm trong PRESETS (từ ce đến ce_scl_full)
    seed: int = 42  # hạt giống ngẫu nhiên cố định để tái lập kết quả huấn luyện
    tag: str = ""  # hậu tố tự sinh từ các tham số CLI bị ghi đè so với preset
    # Dữ liệu
    data_dir: str = "data/processed"  # thư mục chứa dữ liệu đã tiền xử lý và meta.json
    text_col: str = "auto"  # cột văn bản sử dụng ("auto": chọn text_seg cho PhoBERT, text cho backbone khác)
    max_length: int = 128  # độ dài chuỗi token tối đa T khi cắt/tokenize mỗi câu
    batch_size: int = 32  # số câu gốc B trong 1 batch (khi tạo đa view, model nhận N = V * B dòng)
    sampler: str = "random"  # chiến lược lấy mẫu train ("random" hoặc "balanced" theo K lớp × M mẫu)
    classes_per_batch: int = 4  # số lớp K trong mỗi batch, chỉ dùng khi sampler="balanced"
    samples_per_class: int = 8  # số mẫu M mỗi lớp trong 1 batch, chỉ dùng khi sampler="balanced"
    # Mô hình
    backbone: str = "vinai/phobert-base"  # tên hoặc đường dẫn HuggingFace Transformer encoder
    pooling: str = "cls"  # cách gộp [N, T, d] -> [N, d] ("cls" lấy token đầu hoặc "mean" trung bình bỏ padding)
    feature_mode: str = "proj_head"  # nguồn vector z [N, D] cho SupCon ("proj_head", "logits", hoặc "pooled")
    proj_dim: int = 128  # số chiều D của vector z khi feature_mode="proj_head"
    dropout: float = 0.1  # xác suất dropout trong classifier head (và tạo nhiễu đa view kiểu SimCSE)
    freeze_encoder: bool = False  # True: đóng băng trọng số backbone, chỉ huấn luyện các head phía trên
    # Loss
    alpha: float = 0.0  # trọng số cân bằng tổng loss: alpha * scl + (1 - alpha) * ce
    tau: float = 0.1  # nhiệt độ (temperature) chia ma trận cosine trong supcon_loss
    num_views: int = 1  # số view V tạo ra cho mỗi câu (V=2 lặp batch 2 lần qua dropout)
    scl_form: str = "out"  # dạng công thức SupCon trong losses.py ("out", "in", hoặc "neg_only")
    class_weight: bool = True  # bật trọng số lớp ngược tần suất w_c = N/(C*N_c) cho CE loss
    scl_class_weight: bool = False  # áp dụng thêm trọng số lớp w_c lên từng anchor trong SupCon loss
    l2_logits_ce: bool = False  # chuẩn hóa L2 vector logits trước khi tính CE (ablation kiểm chứng)
    use_prototypes: bool = False  # bật Learnable Class Prototypes trong model.py giúp lớp hiếm luôn có positive
    scl_balanced: bool = False  # bật Balanced Contrastive Loss chuẩn hóa mẫu số theo tần suất từng lớp
    bg_aware: bool = False  # bật Background-Aware SCL: mẫu lớp nền chỉ kéo view tăng cường của chính nó
    bg_label: str = "auto"  # nhãn lớp nền ("auto" đọc từ meta.json, hoặc truyền tên/id lớp thủ công)
    # Tối ưu
    lr: float = 2e-5  # tốc độ học (learning rate) cho AdamW
    weight_decay: float = 0.01  # hệ số điều chuẩn L2 (weight decay) chống overfitting
    warmup_ratio: float = 0.1  # tỷ lệ bước đầu tăng dần learning rate theo lịch tuyến tính
    epochs: int = 15  # số epoch huấn luyện tối đa
    patience: int = 3  # số epoch liên tiếp không cải thiện dev_macro_f1 trước khi early stopping
    grad_clip: float = 1.0  # ngưỡng cắt chuẩn gradient (gradient clipping) tránh bùng nổ gradient
    fp16: bool = True  # bật mixed precision fp16 (autocast + GradScaler; riêng supcon_loss vẫn ép float32)
    # Đầu ra
    output_dir: str = "results"  # thư mục gốc lưu runs/<run_id>/ và summary.csv
    eval_test: bool = True  # False khi dò siêu tham số (tools/tune.py) để không chạm tập test
    save_embeddings: bool = True  # lưu embedding float16 (embeddings_*.npz) phục vụ phân tích/vẽ đồ thị

    @property  # thuộc tính tính toán động, truy cập như biến cfg.run_id
    def run_id(self) -> str:  # sinh mã định danh duy nhất cho 1 lần chạy, dùng đặt tên thư mục và kiểm tra run_is_done
        """Ví dụ: vsfc__phobert-base__ce_scl[tau=0.1]__seed42"""
        backbone_name = self.backbone.rstrip("/").split("/")[-1]  # lấy tên ngắn sau dấu "/" cuối (vd: phobert-base)
        tag = f"[{self.tag}]" if self.tag else ""  # chỉ bọc ngoặc vuông nếu có tham số CLI bị ghi đè
        return f"{self.dataset}__{backbone_name}__{self.exp}{tag}__seed{self.seed}"  # ghép thành mã run chuẩn hóa

    def to_dict(self) -> dict:  # chuyển toàn bộ trường của Config thành dict thường để ghi JSON/so sánh
        return asdict(self)  # dùng tiện ích asdict của dataclass


PRESETS = {  # 12 cấu hình thực nghiệm chuẩn (từ baseline CE đến đầy đủ 3 mở rộng BPB-SCL)
    "ce":           {"alpha": 0.0, "num_views": 1},  # baseline thuần Cross-Entropy, 1 view
    "ce_multiview": {"alpha": 0.0, "num_views": 2},  # CE với 2 view (ablation tách tác động của multi-view khỏi SCL)
    "ce_l2logits":  {"alpha": 0.0, "num_views": 1, "l2_logits_ce": True},  # CE chuẩn hóa L2 trên logits
    "ce_scl":       {"alpha": 0.5, "num_views": 2},  # kết hợp CE + SupCon chuẩn (dùng proj_head mặc định)
    "scl_pooled":   {"alpha": 0.5, "num_views": 2, "feature_mode": "pooled"},  # SupCon trực tiếp trên vector pooled [N, d]
    "scl_logits":   {"alpha": 0.5, "num_views": 2, "feature_mode": "logits"},  # SupCon trên không gian logits [N, C]
    "scl_negonly":  {"alpha": 0.5, "num_views": 2, "scl_form": "neg_only"},  # biến thể SupCon chỉ giữ negative ở mẫu số
    "ce_scl_w":     {"alpha": 0.5, "num_views": 2, "scl_class_weight": True},  # SupCon có gắn trọng số lớp theo tần suất
    "ce_scl_proto": {"alpha": 0.5, "num_views": 2, "use_prototypes": True},  # bật nhánh mở rộng 1: Class Prototypes
    "ce_scl_bal":   {"alpha": 0.5, "num_views": 2, "use_prototypes": True, "scl_balanced": True},  # bật thêm nhánh 2: Balanced Contrastive Loss
    "ce_scl_bg":    {"alpha": 0.5, "num_views": 2, "bg_aware": True},  # bật riêng nhánh 3: Background-Aware SCL
    "ce_scl_full": {  # cấu hình đề xuất đầy đủ BPB-SCL (Prototypes + Balanced + Background-Aware)
        "alpha": 0.5, "num_views": 2,  # kết hợp cân bằng CE và SCL trên 2 view
        "use_prototypes": True, "scl_balanced": True, "bg_aware": True,  # kích hoạt đồng thời cả 3 thành phần mở rộng
    },
}

CHOICES = {  # tập giá trị hợp lệ cho các tham số dạng chuỗi, dùng kiểm tra sớm trong validate()
    "text_col": ("auto", "text", "text_seg"),  # cột văn bản hợp lệ trong CSV đã tiền xử lý
    "sampler": ("random", "balanced"),  # 2 loại sampler được hỗ trợ trong src/data.py
    "pooling": ("cls", "mean"),  # 2 chiến lược pooling được hỗ trợ trong src/model.py
    "feature_mode": ("proj_head", "logits", "pooled"),  # 3 chế độ trích xuất z trong src/model.py
    "scl_form": ("out", "in", "neg_only"),  # 3 công thức tính SupCon trong src/losses.py
}

# Không đưa vào tag: đã có trong run_id, hoặc chỉ là đường dẫn.
NOT_IN_TAG = {"dataset", "exp", "seed", "backbone", "data_dir", "output_dir"}  # tránh lặp thông tin đã nằm sẵn trong run_id hoặc không đổi hành vi mô hình


def str2bool(value: str) -> bool:  # hàm chuyển đổi chuỗi CLI thành kiểu bool
    """argparse không tự hiểu 'false', nên phải đổi bằng tay."""
    if value.lower() in ("1", "true", "yes"):  # chấp nhận các chuỗi mang nghĩa True (không phân biệt hoa/thường)
        return True  # trả về True
    if value.lower() in ("0", "false", "no"):  # chấp nhận các chuỗi mang nghĩa False
        return False  # trả về False
    raise argparse.ArgumentTypeError(f"Không phải giá trị đúng/sai: {value}")  # báo lỗi cú pháp CLI rõ ràng nếu nhập sai


def parse_args(argv: list[str] | None = None) -> tuple[Config, list[int]]:  # đọc CLI, hợp nhất cấu hình theo đúng thứ tự ưu tiên và trả về (Config, danh sách seed)
    """Ưu tiên tăng dần: mặc định Config -> preset (--exp) -> dòng lệnh."""
    parser = argparse.ArgumentParser()  # khởi tạo bộ phân tích đối số dòng lệnh
    for field in fields(Config):  # tự động đăng ký mọi trường của dataclass Config làm cờ CLI
        if field.name == "tag":  # bỏ qua tag vì trường này chỉ tự sinh nội bộ, không cho truyền tay
            continue  # sang trường tiếp theo
        default = field.default  # lấy giá trị mặc định để suy ra kiểu dữ liệu
        arg_type = str2bool if isinstance(default, bool) else type(default)  # dùng str2bool cho kiểu bool, còn lại dùng đúng kiểu gốc (int/float/str)
        # SUPPRESS: tham số không gõ thì không xuất hiện trong kết quả parse
        parser.add_argument(f"--{field.name}", type=arg_type, default=argparse.SUPPRESS)  # giúp phân biệt rõ tham số nào thực sự do người dùng truyền qua CLI
    parser.add_argument("--seeds", type=int, nargs="+")  # cờ phụ nhận nhiều seed liên tiếp (vd: --seeds 42 43 44) để train.py chạy vòng lặp
    given = vars(parser.parse_args(argv))  # chuyển Namespace thành dict chỉ chứa các cờ thực sự được truyền
    seeds = given.pop("seeds", None)  # tách riêng danh sách seeds ra khỏi dict trước khi khởi tạo Config

    exp = given.get("exp", "ce")  # lấy tên preset người dùng chọn (mặc định là "ce")
    if exp not in PRESETS:  # kiểm tra tên preset có tồn tại trong bảng PRESETS không
        parser.error(f"exp phải thuộc {list(PRESETS)}")  # dừng chương trình và in hướng dẫn lỗi CLI

    base_values = {**Config().to_dict(), **PRESETS[exp]}  # giá trị chuẩn của preset (mặc định Config được ghi đè bởi PRESETS[exp])
    values = {**PRESETS[exp], **given}  # gộp cuối cùng: tham số CLI (given) ghi đè lên PRESETS[exp]
    tag_parts = [  # tạo danh sách các cặp "k=v" cho những tham số bị ghi đè khác với giá trị chuẩn của preset
        f"{k}={v}" for k, v in sorted(given.items())  # sắp xếp theo tên khóa để tag luôn nhất quán bất kể thứ tự gõ CLI
        if k not in NOT_IN_TAG and v != base_values.get(k)  # bỏ qua trường định danh/đường dẫn và trường trùng giá trị gốc của preset
    ]
    cfg = Config(**values, tag=",".join(tag_parts))  # khởi tạo đối tượng Config hoàn chỉnh kèm chuỗi tag ghép bằng dấu phẩy
    validate(cfg)  # kiểm tra toàn bộ ràng buộc hợp lệ ngay trước khi nạp dữ liệu/mô hình
    if cfg.alpha > 0 and cfg.num_views == 1:  # cảnh báo sớm trường hợp bật SupCon nhưng chỉ dùng 1 view
        print("[cảnh báo] alpha > 0 nhưng V = 1: nhiều neo có thể không có positive.")  # nếu lớp hiếm chỉ có 1 mẫu trong batch và không có prototype thì anchor đó bị bỏ qua
    return cfg, seeds or [cfg.seed]  # trả về cfg cùng danh sách seed (nếu không truyền --seeds thì dùng [cfg.seed])


def validate(cfg: Config, num_labels: int | None = None) -> None:  # kiểm tra tính hợp lệ của siêu tham số (gọi lần 1 sau parse_args, lần 2 sau khi đọc meta.json)
    """Báo lỗi sớm. num_labels chỉ biết sau khi đọc meta.json."""
    for name, allowed in CHOICES.items():  # kiểm tra tất cả các tham số dạng lựa chọn cố định
        if getattr(cfg, name) not in allowed:  # nếu giá trị nằm ngoài tập cho phép
            raise ValueError(f"{name}={getattr(cfg, name)!r}, phải thuộc {allowed}")  # ném lỗi ngay để tránh lỗi ngầm khi train
    if not 0.0 <= cfg.alpha <= 1.0 or cfg.tau <= 0 or cfg.num_views < 1:  # kiểm tra miền giá trị toán học của các tham số loss/view
        raise ValueError("Cần 0 <= alpha <= 1, tau > 0, num_views >= 1")  # alpha là hệ số trộn, tau ở mẫu số nên phải > 0, V >= 1
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.max_length < 1 or cfg.patience < 1:  # kiểm tra các kích thước huấn luyện phải nguyên dương
        raise ValueError("Cần epochs, batch_size, max_length, patience >= 1")  # tránh vòng lặp rỗng hoặc batch/chuỗi kích thước 0
    if cfg.sampler == "balanced":  # kiểm tra ràng buộc riêng cho BalancedBatchSampler (K lớp × M mẫu)
        if cfg.batch_size != cfg.classes_per_batch * cfg.samples_per_class:  # đảm bảo batch_size khớp chính xác tích K * M
            raise ValueError("sampler=balanced yêu cầu batch_size = K * M")  # tránh sai lệch kích thước batch giữa cấu hình và sampler
        if num_labels is not None and cfg.classes_per_batch > num_labels:  # khi đã biết số lớp C từ meta.json, kiểm tra K không vượt quá C
            raise ValueError(f"K={cfg.classes_per_batch} vượt số lớp {num_labels}")  # không thể lấy nhiều lớp khác nhau hơn tổng số lớp C của dataset
    if cfg.scl_class_weight and not cfg.class_weight:  # ràng buộc phụ thuộc: muốn cân bằng trọng số trong SCL thì phải bật tính class_weight trước
        raise ValueError("scl_class_weight=True cần class_weight=True")  # vì vector trọng số lớp chỉ được tính khi class_weight=True
    if cfg.bg_aware and cfg.num_views < 2:  # ràng buộc cốt lõi của Background-Aware SCL
        raise ValueError("bg_aware=True yêu cầu num_views >= 2 để mẫu lớp nền có view positive")  # mẫu lớp nền không kéo mẫu khác và không có prototype, nên bắt buộc cần >= 2 view