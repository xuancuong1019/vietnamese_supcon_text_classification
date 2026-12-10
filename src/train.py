"""Điều phối một run từ đầu đến cuối (ARCHITECTURE.md mục 4.7)."""
from __future__ import annotations  # trì hoãn đánh giá type hint (hỗ trợ cú pháp int | None)

import json  # tuần tự hóa per_class_f1 và token_stats thành chuỗi JSON khi ghi CSV
import platform  # lấy phiên bản Python phục vụ ghi nhận môi trường tái lập
import random  # cố định hạt giống ngẫu nhiên cho thư viện chuẩn Python
import time  # đo thời gian từng epoch, tổng thời gian train và thời gian suy luận
from dataclasses import replace  # tạo bản sao Config mới chỉ đổi trường seed khi chạy nhiều seed
from pathlib import Path  # thao tác đường dẫn thư mục kết quả độc lập hệ điều hành

import numpy as np  # cố định seed NumPy và kiểm tra hữu hạn grad_norm
import torch  # huấn luyện trên GPU/CPU, mixed precision (autocast/GradScaler) và quản lý VRAM
import torch.nn.functional as F  # dùng normalize (khi bật l2_logits_ce) và cross_entropy (khi eval)
import transformers  # đọc phiên bản thư viện transformers lưu vào environment_info()
from transformers import AutoTokenizer, get_linear_schedule_with_warmup  # nạp tokenizer theo backbone và lịch giảm lr tuyến tính có warmup

import results  # module src/results.py: tính metric, thống kê embedding, lưu JSON/preds/npz và summary.csv
from config import Config, parse_args, validate  # từ src/config.py: dataclass cấu hình, đọc CLI và kiểm tra ràng buộc
from data import build_dataloaders  # từ src/data.py: tạo DataLoader train/dev/test, class_weights và token_stats
from losses import ce_loss, supcon_loss  # từ src/losses.py: hàm loss CE và SupCon (kèm BPB-SCL)
from model import SCLClassifier, count_params  # từ src/model.py: kiến trúc phân loại + chiếu + prototype và hàm đếm tham số
from preprocess import DATASET_SPECS  # từ src/preprocess.py: dùng làm nguồn dự phòng tra bg_label nếu meta.json cũ không có


def set_seed(seed: int) -> None:  # cố định đồng bộ các bộ sinh số ngẫu nhiên để tái lập kết quả
    random.seed(seed)  # cố định seed cho module random chuẩn của Python
    np.random.seed(seed)  # cố định seed cho các thao tác ngẫu nhiên của NumPy
    torch.manual_seed(seed)  # cố định seed cho PyTorch trên cả CPU và mọi thiết bị CUDA


def build_optimizer(model, cfg: Config, steps_per_epoch: int):  # khởi tạo AdamW và lịch điều chỉnh learning rate theo từng bước
    """AdamW + warmup rồi giảm tuyến tính về 0."""
    params = [p for p in model.parameters() if p.requires_grad]  # chỉ truyền các tham số được học (bỏ qua encoder nếu freeze_encoder=True)
    optimizer = torch.optim.AdamW(params, lr=cfg.lr,  # khởi tạo AdamW tách biệt weight decay chuẩn cho Transformer
                                  weight_decay=cfg.weight_decay)  # áp dụng hệ số điều chuẩn L2 theo cấu hình
    total = steps_per_epoch * cfg.epochs  # tổng số bước cập nhật dự kiến xuyên suốt toàn bộ quá trình huấn luyện
    scheduler = get_linear_schedule_with_warmup(  # tăng tuyến tính lr trong giai đoạn đầu rồi giảm đều về 0
        optimizer, int(total * cfg.warmup_ratio), total)  # số bước warmup chiếm cfg.warmup_ratio tổng số bước
    return optimizer, scheduler  # trả cặp (optimizer, scheduler) cho vòng lặp fit()


def make_views(batch: dict, num_views: int, device):  # nhân bản batch tạo V góc nhìn (view) cho mỗi câu theo bố cục view-major
    """Nhân batch V lần theo bố cục view-major: [B,T] -> [V*B,T].

    Hiện dùng dropout view (kiểu SimCSE): lặp nguyên batch rồi forward ở chế độ train().
    Nếu sau này muốn dùng view biến đổi văn bản (xóa từ, thay từ...), thay tại hàm này.
    """
    input_ids = batch["input_ids"].to(device).repeat(num_views, 1)  # đẩy lên device và lặp V lần theo trục 0: [B, T] -> [N, T] (N = V*B)
    mask = batch["attention_mask"].to(device).repeat(num_views, 1)  # lặp tương ứng mặt nạ padding: [B, T] -> [N, T]
    labels = batch["labels"].to(device).repeat(num_views)  # lặp nhãn tương ứng từng view: [B] -> [N]
    sample_ids = batch["idx"].to(device).repeat(num_views)  # lặp chỉ số câu gốc [B] -> [N] để supcon_loss nhận biết các view cùng 1 câu
    return input_ids, mask, labels, sample_ids  # trả bộ 4 tensor đầu vào cỡ N = V*B


def resolve_bg_label(cfg: Config, meta: dict, label_names: list[str]) -> int | None:  # quy đổi cấu hình bg_label thành id số nguyên 0..C-1 cho supcon_loss
    """Xác định id của lớp nền/hỗn tạp (vd neutral/other) khi bg_aware=True."""
    if not cfg.bg_aware:  # nếu tắt Background-Aware SCL thì trả None ngay
        return None  # supcon_loss sẽ chạy chế độ thường, không tách lớp nền
    raw = cfg.bg_label  # đọc giá trị cấu hình ("auto", tên nhãn, hoặc id số)
    if raw == "auto":  # tự động tra cứu lớp nền của dataset
        if "bg_label" in meta:  # ưu tiên lấy trực tiếp từ meta.json do preprocess.py tạo
            raw = meta["bg_label"]  # có thể là tên nhãn (vd "neutral") hoặc None (như ViOCD)
        else:  # dự phòng cho dữ liệu tiền xử lý bản cũ chưa ghi trường bg_label
            raw = DATASET_SPECS.get(cfg.dataset, {}).get("bg_label")  # tra lại bảng đặc tả chuẩn trong src/preprocess.py
    if raw is None:  # dataset không có lớp nền (vd ViOCD nhị phân)
        print(f"[cảnh báo] {cfg.dataset} không có bg_label; tắt bg_aware.")  # thông báo tự động hạ cấp về SCL không có bg_aware
        return None  # trả None để không lọc nhầm lớp nào
    if isinstance(raw, int) or str(raw).isdigit():  # trường hợp người dùng truyền thẳng id dạng số (vd "1" hoặc 1)
        idx = int(raw)  # ép về int để kiểm tra biên
        if not 0 <= idx < len(label_names):  # xác thực id nằm trong khoảng hợp lệ 0..C-1
            raise ValueError(f"bg_label={idx} ngoài phạm vi 0..{len(label_names) - 1}")  # dừng sớm nếu id vượt số lớp
        return idx  # trả id số nguyên của lớp nền
    lowered = [name.lower() for name in label_names]  # chuyển danh sách tên nhãn về chữ thường để so khớp linh hoạt
    target = str(raw).strip().lower()  # chuẩn hóa tên nhãn cần tìm
    if target not in lowered:  # báo lỗi nếu tên lớp nền không tồn tại trong dataset
        raise ValueError(f"bg_label={raw!r} không thuộc {label_names}")  # dừng sớm tránh lỗi ngầm
    return lowered.index(target)  # trả vị trí chỉ số (id 0..C-1) tương ứng với tên lớp nền


def train_one_epoch(model, loader, optimizer, scheduler, scaler, class_weights,  # chạy huấn luyện trọn vẹn 1 epoch trên tập train
                    cfg: Config, device, bg_label_id: int | None = None) -> dict:  # trả dict giá trị trung bình các loss và thống kê theo batch
    """Trả trung bình theo batch: loss, ce, (scl, avg_pos, frac_cross_pos)."""
    model.train()  # bật chế độ train để kích hoạt dropout ngẫu nhiên -> tạo sự khác biệt giữa V view cùng 1 câu (kiểu SimCSE)
    totals: dict[str, float] = {}  # cộng dồn giá trị từng chỉ số qua các batch trong epoch
    counts: dict[str, int] = {}  # đếm số batch hợp lệ cho từng chỉ số (vì grad_norm có thể bị bỏ qua nếu tràn fp16)
    v = cfg.num_views  # số view V cần nhân bản cho mỗi câu
    for batch in loader:  # duyệt từng batch gốc kích thước B từ DataLoader train
        # 1) Nhân view theo view-major: [B,T] -> [V*B,T]
        input_ids, mask, labels, sample_ids = make_views(batch, v, device)  # tạo N = V*B mẫu đưa vào mô hình
        # 2) Xóa gradient cũ
        optimizer.zero_grad()  # đặt lại gradient về None/0 trước bước lan truyền ngược mới
        # 3) Forward + CE (mixed precision khi fp16)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):  # bật tính toán nửa chính xác fp16 trên GPU khi scaler bật
            out = model(input_ids, mask)  # lan truyền xuôi qua SCLClassifier -> dict {"h": [N,d], "logits": [N,C], "z": [N,D]}
            logits = out["logits"]  # lấy điểm phân loại [N, C]
            if cfg.l2_logits_ce:  # tùy chọn ablation: chuẩn hóa L2 vector logits trước khi tính CE
                logits = F.normalize(logits.float(), dim=1)  # ép float32 rồi đưa mỗi hàng logits [N, C] về chuẩn 1
            ce = ce_loss(logits, labels, class_weights)  # tính Cross-Entropy (trong losses.py tự ép float32) có trọng số lớp [C] nếu bật
        # 4) Loss tổng; SCL nằm ngoài autocast, tính ở float32
        step = {"ce": ce.item()}  # ghi nhận giá trị vô hướng CE của bước hiện tại
        loss = ce  # mặc định tổng loss = CE khi alpha == 0
        if cfg.alpha > 0:  # chỉ tính nhánh SupCon khi hệ số alpha > 0
            scl_w = class_weights if cfg.scl_class_weight else None  # chỉ áp trọng số lớp vào anchor SCL khi bật scl_class_weight
            prototypes, proto_labels = model.get_prototypes()  # lấy tâm cụm [C, D] đã chuẩn hóa L2 và nhãn [C] (hoặc None, None)
            scl, stats = supcon_loss(  # tính Supervised Contrastive Loss ở float32 ngoài vùng autocast để chống tràn exp/log
                out["z"], labels, cfg.tau, cfg.scl_form,  # truyền đặc trưng z [N, D], nhãn [N], nhiệt độ tau và công thức out/in/neg_only
                sample_ids, class_weights=scl_w,  # truyền sample_ids [N] để phân biệt view cùng câu và trọng số lớp tùy chọn
                prototypes=prototypes,  # truyền tâm cụm học được (BPB-SCL nhánh 1)
                proto_labels=proto_labels,  # nhãn tương ứng của các tâm cụm
                bg_label=bg_label_id,  # id lớp nền cho Background-Aware SCL (BPB-SCL nhánh 3)
                balanced=cfg.scl_balanced,  # bật chuẩn hóa mẫu số theo tần suất lớp (BPB-SCL nhánh 2)
            )
            loss = cfg.alpha * scl + (1 - cfg.alpha) * ce  # tổ hợp tuyến tính loss mục tiêu: alpha * SCL + (1 - alpha) * CE
            step.update(scl=scl.item(), avg_pos=stats["avg_pos"],  # lưu thêm scl loss và số positive trung bình mỗi anchor
                        frac_cross_pos=stats["frac_cross_pos"])  # lưu tỷ lệ anchor có positive từ câu khác hoặc prototype
        step["loss"] = loss.item()  # lưu tổng loss của batch
        # 5) Backward (scaler nhân loss lên để gradient float16 không bị về 0)
        scaler.scale(loss).backward()  # phóng đại loss bằng hệ số scale trước khi backward để tránh underflow ở fp16
        # 6) Cắt gradient (phải unscale trước khi đo chuẩn)
        scaler.unscale_(optimizer)  # chia ngược gradient về thang đo thực trước khi áp ngưỡng clip_grad_norm_
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()  # cắt tổng chuẩn L2 gradient tối đa cfg.grad_clip
        if np.isfinite(grad_norm):  # chỉ ghi log grad_norm hợp lệ (tràn số fp16 tạo inf/nan sẽ được scaler tự bỏ qua ở bước step)
            step["grad_norm"] = grad_norm  # lưu chuẩn gradient trước khi cắt để theo dõi độ ổn định huấn luyện
        # 7) Cập nhật tham số, 8) cập nhật lr khi optimizer thực sự step
        old_scale = scaler.get_scale()  # lưu hệ số scale trước khi gọi step để phát hiện xem bước này có bị bỏ qua do tràn số không
        scaler.step(optimizer)  # chỉ gọi optimizer.step() nếu mọi gradient đều hữu hạn (không inf/nan)
        scaler.update()  # tự động giảm scale nếu gặp tràn số hoặc tăng dần scale sau chuỗi bước ổn định
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:  # chỉ dịch lịch lr khi optimizer thực sự cập nhật (scale không bị hạ)
            scheduler.step()  # cập nhật learning rate theo lịch warmup/giảm tuyến tính
        for key, value in step.items():  # cộng dồn tất cả chỉ số thu được ở batch này
            totals[key] = totals.get(key, 0.0) + value  # cộng giá trị
            counts[key] = counts.get(key, 0) + 1  # tăng bộ đếm số batch tương ứng
    return {key: value / counts[key] for key, value in totals.items()}  # trả trung bình toàn epoch của từng chỉ số


@torch.no_grad()  # tắt autograd trong toàn bộ quá trình suy luận để tiết kiệm VRAM và tăng tốc độ
def evaluate(model, loader, device, with_embeddings: bool = False,  # chạy suy luận trên dev hoặc test (không nhân view)
             l2_logits_ce: bool = False) -> dict:  # trả dự đoán, xác suất, CE loss thuần và tùy chọn embedding h, z
    """Không nhân view. Trả y_true, y_pred, probs, idx, loss (và h, z)."""
    model.eval()  # tắt dropout để đầu ra tất định
    keys = ["logits", "labels", "idx"] + (["h", "z"] if with_embeddings else [])  # chỉ gom h, z khi đánh giá cuối (evaluate_final) để tiết kiệm RAM
    store = {k: [] for k in keys}  # dict danh sách tensor tích lũy từng batch trên CPU
    for batch in loader:  # duyệt từng batch cỡ 2*B (không xáo trộn)
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))  # forward 1 view -> logits [B', C], h [B', d], z [B', D]
        store["logits"].append(out["logits"].float().cpu())  # ép float32 và chuyển về CPU để tránh giữ bộ nhớ GPU
        store["labels"].append(batch["labels"])  # giữ nhãn gốc trên CPU
        store["idx"].append(batch["idx"])  # giữ chỉ số dòng gốc trên CPU
        if with_embeddings:  # chỉ trích xuất không gian biểu diễn khi cần tính embedding_stats / lưu .npz
            store["h"].append(out["h"].float().cpu())  # lưu vector pooled h [B', d]
            store["z"].append(out["z"].float().cpu())  # lưu vector chuẩn hóa L2 z [B', D]
    cat = {k: torch.cat(v) for k, v in store.items()}  # ghép tất cả batch lại thành tensor đầy đủ [N_split, ...]
    logits = F.normalize(cat["logits"], dim=1) if l2_logits_ce else cat["logits"]  # áp dụng chuẩn hóa L2 lên logits nếu cấu hình l2_logits_ce=True
    result = {  # đóng gói kết quả suy luận dạng NumPy và loss vô hướng
        "y_true": cat["labels"].numpy(),  # mảng nhãn thật [N_split]
        "y_pred": logits.argmax(dim=1).numpy(),  # nhãn dự đoán có logit lớn nhất [N_split]
        "probs": logits.softmax(dim=1).numpy(),  # phân phối xác suất từng lớp [N_split, C] để lưu vào preds_*.csv
        "idx": cat["idx"].numpy(),  # chỉ số dòng gốc [N_split]
        "loss": F.cross_entropy(logits, cat["labels"]).item(),  # tính CE không trọng số trên toàn split để theo dõi hội tụ
    }
    if with_embeddings:  # đính kèm mảng embedding NumPy nếu được yêu cầu
        result.update(h=cat["h"].numpy(), z=cat["z"].numpy())  # h: [N_split, d], z: [N_split, D]
    return result  # trả dict kết quả cho fit() hoặc evaluate_final()


def fit(model, data, cfg: Config, device):  # điều phối vòng lặp các epoch, lưu lịch sử và thực hiện early stopping theo dev_macro_f1
    """Vòng epoch + early stopping. Trả (history, best_epoch, best_state)."""
    weights = data["class_weights"]  # lấy vector trọng số lớp [C] (hoặc None nếu tắt class_weight) từ build_dataloaders()
    if weights is not None:  # nếu có dùng trọng số lớp
        weights = weights.to(device)  # chuyển lên cùng GPU/CPU với logits để tránh lỗi lệch thiết bị
    bg_label_id = resolve_bg_label(cfg, data["meta"], data["label_names"])  # xác định id lớp nền (int hoặc None) 1 lần duy nhất trước khi train
    optimizer, scheduler = build_optimizer(model, cfg, len(data["train"]))  # tạo AdamW và lịch lr dựa trên số batch/epoch của tập train
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and device.type == "cuda")  # chỉ bật GradScaler fp16 khi vừa chọn fp16 vừa có GPU CUDA

    history, best_f1, best_epoch, best_state = [], -1.0, 0, None  # khởi tạo nhật ký từng epoch và biến theo dõi checkpoint tốt nhất
    for epoch in range(1, cfg.epochs + 1):  # lặp từ epoch 1 đến tối đa cfg.epochs
        epoch_start = time.time()  # bấm giờ bắt đầu epoch hiện tại
        train = train_one_epoch(model, data["train"], optimizer, scheduler, scaler,  # huấn luyện 1 epoch trên tập train
                                weights, cfg, device, bg_label_id=bg_label_id)  # truyền trọng số lớp và id lớp nền
        dev = evaluate(model, data["dev"], device, l2_logits_ce=cfg.l2_logits_ce)  # đánh giá cuối epoch trên tập dev (chưa cần lấy embedding)
        metrics = results.compute_metrics(dev["y_true"], dev["y_pred"],  # tính đầy đủ metric phân loại trên tập dev
                                          data["label_names"])  # truyền đủ danh sách nhãn để macro_f1 không bỏ sót lớp hiếm
        history.append({  # ghi lại 1 dòng nhật ký chi tiết của epoch để cuối run nối vào history.csv
            "run_id": cfg.run_id, "epoch": epoch,  # định danh run và số thứ tự epoch
            "train_loss": train["loss"], "train_ce": train["ce"],  # tổng loss và CE loss trung bình trên train
            "train_scl": train.get("scl", ""),  # SCL loss (để trống nếu alpha == 0)
            "scl_avg_pos": train.get("avg_pos", ""),  # số positive trung bình mỗi anchor
            "scl_frac_cross_pos": train.get("frac_cross_pos", ""),  # tỷ lệ anchor có positive chéo câu/prototype
            "dev_loss": dev["loss"], "dev_accuracy": metrics["accuracy"],  # CE loss và accuracy trên dev
            "dev_macro_f1": metrics["macro_f1"], "dev_weighted_f1": metrics["weighted_f1"],  # macro_f1 (tiêu chí chọn model) và weighted_f1
            "dev_per_class_f1": json.dumps(metrics["per_class_f1"]),  # chuỗi JSON F1 từng lớp trên dev
            "grad_norm": train.get("grad_norm", ""), "lr": scheduler.get_last_lr()[0],  # chuẩn gradient trung bình và learning rate hiện tại
            "epoch_time_sec": round(time.time() - epoch_start, 1),  # thời lượng chạy epoch (giây)
        })
        print(f"  epoch {epoch}: train_loss={train['loss']:.4f} "  # in nhanh tiến độ train_loss
              f"dev_macro_f1={metrics['macro_f1']:.4f}")  # và dev_macro_f1 ra terminal
        if metrics["macro_f1"] > best_f1:  # nếu dev_macro_f1 phá kỷ lục hiện tại
            best_f1, best_epoch = metrics["macro_f1"], epoch  # cập nhật điểm và mốc epoch tốt nhất
            # Giữ checkpoint tốt nhất trong RAM (không tốn đĩa Kaggle)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}  # sao chép trọng số về CPU RAM để tránh giữ bản sao trên VRAM và tiết kiệm đĩa
        elif epoch - best_epoch >= cfg.patience:  # nếu đã qua cfg.patience epoch liên tiếp không cải thiện dev_macro_f1
            break  # kích hoạt early stopping, thoát vòng lặp huấn luyện sớm
    return history, best_epoch, best_state  # trả toàn bộ nhật ký, số epoch tốt nhất và state_dict tốt nhất trên RAM


def evaluate_final(model, data, split: str, cfg: Config, device, run_dir: Path):  # đánh giá chính thức 1 split bằng trọng số tốt nhất và lưu hiện vật
    """Đánh giá một split bằng checkpoint tốt nhất, ghi preds và embeddings.

    Trả (metrics, extra) với extra là thống kê cosine và thời gian suy luận.
    """
    start = time.time()  # bấm giờ bắt đầu suy luận toàn bộ split
    out = evaluate(model, data[split], device, with_embeddings=True,  # suy luận kèm trích xuất cả h [N_split, d] và z [N_split, D]
                   l2_logits_ce=cfg.l2_logits_ce)  # giữ đồng nhất chế độ chuẩn hóa logits như lúc huấn luyện
    seconds = time.time() - start  # tổng thời gian suy luận trên split (giây)
    metrics = results.compute_metrics(out["y_true"], out["y_pred"], data["label_names"])  # tính trọn bộ metric phân loại
    # DataLoader dev/test không xáo trộn nên thứ tự khớp với ids và texts
    ids = data["ids"][split]  # lấy danh sách mã mẫu gốc khớp đúng thứ tự với đầu ra evaluate()
    results.save_predictions(run_dir / f"preds_{split}.csv", ids, data["texts"][split],  # xuất file dự đoán từng câu kèm text thô dễ đọc
                             out["y_true"], out["y_pred"], out["probs"])  # kèm xác suất softmax prob_0..prob_C-1
    extra = {f"{split}_infer_time_sec": round(seconds, 2),  # ghi thời gian suy luận làm tròn 2 chữ số
             **results.embedding_stats(out["h"], out["y_true"], f"h_{split}")}  # tính cos_same, cos_diff, cos_gap trên không gian pooled h
    arrays = {"h": out["h"]}  # khởi tạo dict mảng embedding cần nén lưu .npz
    if cfg.alpha > 0:  # chỉ đo và lưu z khi có huấn luyện SupCon (với CE thuần, projector không tồn tại hoặc không được tối ưu cho đối sánh)
        extra.update(results.embedding_stats(out["z"], out["y_true"], f"z_{split}"))  # bổ sung thống kê cosine trên không gian chiếu z
        arrays["z"] = out["z"]  # thêm ma trận z [N_split, D] vào gói lưu trữ
    if cfg.save_embeddings:  # chỉ ghi file .npz xuống đĩa khi bật cờ save_embeddings
        results.save_embeddings(run_dir / f"embeddings_{split}.npz", ids, out["y_true"], arrays)  # nén float16 lưu kèm id và nhãn thật
    return metrics, extra  # trả bộ metric chính và dict chỉ số bổ sung (thời gian + cosine)


def environment_info(device) -> dict:  # thu thập thông tin phần cứng, phiên bản thư viện và thời điểm hoàn tất
    """Ghi lại phần cứng và phiên bản để báo cáo và tái lập."""
    return {"gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",  # tên card GPU đang dùng (hoặc "cpu")
            "python": platform.python_version(), "torch": torch.__version__,  # phiên bản Python và PyTorch
            "transformers": transformers.__version__,  # phiên bản HuggingFace Transformers
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # dấu thời gian hoàn tất run theo giờ địa phương


def run_one(cfg: Config) -> None:  # điều phối trọn vẹn 1 run DL từ kiểm tra trạng thái, huấn luyện, đánh giá đến ghi kết quả
    summary_path = Path(cfg.output_dir) / "summary.csv"  # đường dẫn file bảng tổng hợp kết quả chung
    if results.run_is_done(cfg.run_id, summary_path):  # kiểm tra summary.csv: đã tồn tại run_id thì bỏ qua không chạy lại
        print(f"[bỏ qua] {cfg.run_id} đã xong")  # thông báo bỏ qua run đã hoàn tất
        return  # thoát sớm
    print(f"[run] {cfg.run_id}")  # thông báo bắt đầu thực thi run mới
    set_seed(cfg.seed)  # cố định toàn bộ hạt giống ngẫu nhiên theo cfg.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # ưu tiên chạy trên GPU CUDA nếu sẵn có
    if device.type == "cuda":  # nếu dùng GPU
        torch.cuda.reset_peak_memory_stats()  # đặt lại bộ đếm đỉnh VRAM về 0 để đo chính xác peak_vram_mb của riêng run này

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone)  # nạp tokenizer tương ứng với backbone (vd vinai/phobert-base)
    data = build_dataloaders(cfg, tokenizer)  # tạo đủ DataLoader train/dev/test, class_weights, meta và token_stats
    label_names = data["label_names"]  # danh sách tên lớp chuẩn 0..C-1 từ meta.json
    validate(cfg, num_labels=len(label_names))  # gọi kiểm tra ràng buộc lần 2 khi đã biết chính xác số lớp C (vd K <= C cho balanced sampler)
    model = SCLClassifier(cfg, len(label_names)).to(device)  # khởi tạo mô hình SCLClassifier và chuyển sang GPU/CPU

    start = time.time()  # bấm giờ bắt đầu toàn bộ quá trình huấn luyện
    history, best_epoch, best_state = fit(model, data, cfg, device)  # chạy vòng epoch + early stopping, lấy checkpoint tốt nhất trên RAM
    train_time = time.time() - start  # tổng thời gian huấn luyện (giây)
    model.load_state_dict(best_state)  # nạp lại trọng số ở best_epoch vào mô hình trước khi đánh giá chính thức

    run_dir = Path(cfg.output_dir) / "runs" / cfg.run_id  # thư mục riêng chứa toàn bộ hiện vật (config, metrics, preds, embeddings) của run
    run_dir.mkdir(parents=True, exist_ok=True)  # tạo thư mục đích nếu chưa tồn tại
    dev_metrics, extra = evaluate_final(model, data, "dev", cfg, device, run_dir)  # đánh giá tập dev bằng best_state và lưu preds/embeddings dev
    test_metrics = None  # mặc định chưa đánh giá test (giữ None khi tune.py truyền --eval_test false)
    if cfg.eval_test:  # chỉ chạm tập test duy nhất 1 lần sau khi đã chọn xong best_state bằng dev
        test_metrics, test_extra = evaluate_final(model, data, "test", cfg, device, run_dir)  # đánh giá tập test và lưu preds/embeddings test
        extra.update(test_extra)  # gộp thời gian suy luận và thống kê cosine của test vào dict extra

    best_row = history[best_epoch - 1]  # lấy lại dòng lịch sử tại đúng best_epoch (chỉ số mảng bắt đầu từ 0)
    extra.update({  # bổ sung đầy đủ thông số vận hành, quy mô mô hình và tài nguyên vào cột extra của summary.csv
        "best_epoch": best_epoch, "epochs_run": len(history),  # mốc epoch tốt nhất và tổng số epoch thực tế đã chạy trước khi dừng
        "steps_per_epoch": len(data["train"]),  # số bước cập nhật trọng số mỗi epoch
        "scl_avg_pos": best_row["scl_avg_pos"],  # thống kê số positive trung bình tại best_epoch
        "scl_frac_cross_pos": best_row["scl_frac_cross_pos"],  # tỷ lệ positive chéo câu/prototype tại best_epoch
        "n_params": count_params(model),  # tổng số tham số của toàn bộ mô hình
        "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),  # số tham số thực sự được cập nhật (nhỏ hơn nhiều nếu freeze_encoder=True)
        "train_time_sec": round(train_time, 1),  # tổng thời gian huấn luyện làm tròn 1 chữ số thập phân
        "peak_vram_mb": (round(torch.cuda.max_memory_allocated() / 2**20)  # quy đổi đỉnh VRAM từ byte sang MB (chia 2^20)
                         if device.type == "cuda" else ""),  # để trống nếu chạy trên CPU
        "token_stats": json.dumps(data["token_stats"]),  # chuỗi JSON thống kê độ dài token và tỷ lệ bị cắt của 3 split
        **environment_info(device),  # gộp thông tin GPU, Python, PyTorch, Transformers và thời gian hoàn tất
    })

    info = {"run_id": cfg.run_id, "family": "dl", "method": cfg.exp, **cfg.to_dict()}  # thông tin định danh và toàn bộ siêu tham số theo schema chung của summary.csv
    row = results.build_summary_row(info, dev_metrics, test_metrics, extra)  # gộp info, dev, test, extra thành 1 dòng chuẩn hóa
    results.save_json(run_dir / "config.json", cfg.to_dict())  # lưu cấu hình đầy đủ của run ra config.json
    results.save_json(run_dir / "metrics.json", {  # lưu toàn bộ báo cáo chi tiết của run ra metrics.json
        "label_names": label_names, "dev": dev_metrics, "test": test_metrics,  # nhãn lớp và metric chi tiết dev/test
        "extra": extra, "data_meta": data["meta"]})  # kèm thông số tài nguyên/embedding và metadata bộ dữ liệu
    results.append_history(history, Path(cfg.output_dir) / "history.csv")  # ghi nối lịch sử huấn luyện từng epoch vào history.csv chung
    # Dòng summary ghi SAU CÙNG: có dòng nghĩa là run đã xong hẳn
    results.append_row(summary_path, row)  # ghi dòng chốt vào summary.csv sau cùng để đảm bảo cơ chế run_is_done() không bao giờ đánh dấu nhầm run dở dang
    print(f"[xong] dev_macro_f1={dev_metrics['macro_f1']:.4f}"  # in kết quả dev_macro_f1 cuối cùng
          + (f" test_macro_f1={test_metrics['macro_f1']:.4f}" if test_metrics else ""))  # in thêm test_macro_f1 nếu có đánh giá test


def main() -> None:  # điểm vào CLI của quá trình huấn luyện DL
    cfg, seeds = parse_args()  # phân tích tham số dòng lệnh -> Config chuẩn hóa và danh sách seed cần chạy
    for seed in seeds:  # lặp qua từng seed (từ --seeds hoặc 1 phần tử [cfg.seed])
        run_one(replace(cfg, seed=seed))  # tạo bản sao Config gắn seed hiện tại rồi chạy trọn vẹn 1 run độc lập


if __name__ == "__main__":  # chỉ thực thi khi chạy trực tiếp file src/train.py
    main()  # khởi chạy pipeline huấn luyện