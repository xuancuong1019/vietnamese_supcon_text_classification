"""CE, SupCon (3 dạng, có tùy chọn mask lớp nền), thống kê positive. Kiểm thử: python src/losses.py"""
import math

import torch
import torch.nn.functional as F

BIG_NEG = -1e9   # dùng thay -inf để backward không ra NaN


def ce_loss(logits, labels, class_weights=None):
    """logits [N,C], labels [N] -> số vô hướng."""
    return F.cross_entropy(logits.float(), labels, weight=class_weights)


def supcon_loss(z, labels, tau: float, form: str = "out", sample_ids=None, bg_label=None):
    """z [N,D] đã chuẩn hóa L2, labels [N], sample_ids [N] -> (loss, stats).

    bg_label: id của lớp nền (vd neutral). Neo thuộc lớp này CHỈ coi view khác của chính câu đó
    là positive (giống SimCSE), không kéo các câu nền khác vào cùng cụm. None = SupCon thường.
    """
    if form not in ("out", "in", "neg_only"):
        raise ValueError(f"form không hợp lệ: {form}")
    z = z.float()                       # float16 không đủ chính xác cho bước này
    n = z.shape[0]
    if sample_ids is None:
        sample_ids = torch.arange(n, device=z.device)

    # 1) Độ tương đồng
    sim = z @ z.T / tau                                              # [N,N]
    # 2) Ổn định số: trừ max mỗi hàng (không đổi softmax, không truyền gradient)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    # 3) Mặt nạ
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    same_label = labels.unsqueeze(0) == labels.unsqueeze(1)          # [N,N]
    if bg_label is not None:
        same_sentence = sample_ids.unsqueeze(0) == sample_ids.unsqueeze(1)   # [N,N] cùng câu gốc
        is_bg = (labels == bg_label).unsqueeze(1)                            # [N,1] neo thuộc lớp nền?
        # neo nền: positive = cùng câu (view khác); neo còn lại: positive = cùng nhãn
        pos_mask = torch.where(is_bg, same_sentence, same_label) & ~self_mask
    else:
        pos_mask = same_label & ~self_mask
    neg_mask = ~same_label
    # 4) log mẫu số
    den_mask = neg_mask if form == "neg_only" else ~self_mask
    log_den = torch.logsumexp(sim.masked_fill(~den_mask, BIG_NEG), dim=1)   # [N]
    # 5) log "xác suất" (với neg_only đây không còn là xác suất)
    log_prob = sim - log_den.unsqueeze(1)                            # [N,N]

    n_pos = pos_mask.sum(dim=1)                                      # [N]
    valid = n_pos > 0
    if form == "neg_only":
        valid = valid & neg_mask.any(dim=1)

    # Thống kê (trên mọi neo): positive có phải là câu KHÁC không?
    other_sentence = sample_ids.unsqueeze(0) != sample_ids.unsqueeze(1)
    stats = {
        "avg_pos": n_pos.float().mean().item(),
        "frac_cross_pos": (pos_mask & other_sentence).any(dim=1).float().mean().item(),
        "n_valid": int(valid.sum().item()),
    }
    if stats["n_valid"] == 0:
        return z.sum() * 0.0, stats      # loss 0 nhưng vẫn nằm trong đồ thị

    # 6) Gộp theo positive
    count = n_pos.clamp(min=1)           # tránh chia 0 ở neo không hợp lệ
    if form == "in":                     # log nằm NGOÀI trung bình
        masked = log_prob.masked_fill(~pos_mask, BIG_NEG)
        per_anchor = -(torch.logsumexp(masked, dim=1) - count.float().log())
    else:                                # log nằm TRONG trung bình
        per_anchor = -(log_prob * pos_mask).sum(dim=1) / count
    # 7) Trung bình trên neo hợp lệ
    return per_anchor[valid].mean(), stats


def self_test() -> None:
    """Bốn kiểm thử bắt buộc (tex mục 5.4 và 7.4)."""
    def points(degrees):
        rad = torch.tensor(degrees, dtype=torch.float64) * math.pi / 180
        return torch.stack([rad.cos(), rad.sin()], dim=1).float()

    labels = torch.tensor([0, 0, 1, 1])
    good, bad = points([0, 20, 90, 110]), points([0, 90, 20, 110])
    table = {0.1: (0.001, 9.398), 0.5: (0.291, 2.170), 0.9: (0.545, 1.589)}
    for tau, (expect_good, expect_bad) in table.items():             # (i)
        got_good = supcon_loss(good, labels, tau)[0].item()
        got_bad = supcon_loss(bad, labels, tau)[0].item()
        print(f"tau={tau}: tốt={got_good:.3f}  xấu={got_bad:.3f}")
        assert abs(got_good - expect_good) < 1e-3 and abs(got_bad - expect_bad) < 1e-3

    torch.manual_seed(0)
    raw = torch.randn(6, 8, requires_grad=True)
    cases = ([0, 0, 0, 0, 0, 1], [0, 1, 2, 3, 4, 5], [0, 0, 0, 0, 0, 0])
    for form in ("out", "in", "neg_only"):                           # (ii)
        for case in cases:
            raw.grad = None
            loss, _ = supcon_loss(F.normalize(raw, dim=1), torch.tensor(case), 0.1, form)
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()

    z = F.normalize(raw.detach(), dim=1).requires_grad_()            # (iii)
    y = torch.tensor([0, 1, 0, 1, 2, 2])
    supcon_loss(z, y, 0.1)[0].backward()     # chỉ z cần gradient; nhãn/mask thì không
    assert z.grad is not None and z.grad.abs().sum() > 0

    perm = torch.randperm(6)                                         # (iv)
    for form in ("out", "in", "neg_only"):
        a = supcon_loss(z, y, 0.1, form)[0]
        b = supcon_loss(z[perm], y[perm], 0.1, form)[0]
        assert torch.isclose(a, b, atol=1e-5)
    # (v) Mask lớp nền: lớp 2 là nền; 3 câu x 2 view, câu 0 thuộc lớp 0, câu 1 và 2 thuộc lớp 2
    y_bg = torch.tensor([0, 2, 2, 0, 2, 2])
    sids = torch.tensor([0, 1, 2, 0, 1, 2])
    z_bg = F.normalize(torch.randn(6, 8), dim=1).requires_grad_()
    for form in ("out", "in", "neg_only"):
        _, plain = supcon_loss(z_bg, y_bg, 0.1, form, sids)
        loss_bg, with_bg = supcon_loss(z_bg, y_bg, 0.1, form, sids, bg_label=2)
        # không bg: 2 neo lớp 0 có 1 positive, 4 neo lớp 2 có 3 positive -> (2*1 + 4*3)/6
        assert abs(plain["avg_pos"] - 14 / 6) < 1e-6
        # có bg: neo lớp 2 chỉ còn 1 positive (view của chính nó) -> mọi neo đều có 1 positive
        assert abs(with_bg["avg_pos"] - 1.0) < 1e-6 and with_bg["n_valid"] == 6
        # positive là câu KHÁC: không bg thì 4 neo lớp 2 có (4/6); có bg thì không neo nào có
        assert abs(plain["frac_cross_pos"] - 4 / 6) < 1e-6 and with_bg["frac_cross_pos"] == 0.0
        assert torch.isfinite(loss_bg)
    loss_bg.backward()
    assert z_bg.grad.abs().sum() > 0
    # bg_label không có trong batch thì phải bằng SupCon thường
    a = supcon_loss(z, y, 0.1, sample_ids=torch.arange(6))[0]
    b = supcon_loss(z, y, 0.1, sample_ids=torch.arange(6), bg_label=9)[0]
    assert torch.isclose(a, b, atol=1e-6)
    print("losses.self_test: ĐẠT")


if __name__ == "__main__":
    self_test()