"""CE, SupCon (3 dạng), thống kê positive. Kiểm thử: python src/losses.py"""
import math

import torch
import torch.nn.functional as F

BIG_NEG = -1e9   # dùng thay -inf để backward không ra NaN


def ce_loss(logits, labels, class_weights=None):
    """logits [N,C], labels [N] -> số vô hướng."""
    return F.cross_entropy(logits.float(), labels, weight=class_weights)


def supcon_loss(z, labels, tau: float, form: str = "out", sample_ids=None, class_weights=None):
    """z [N,D] đã chuẩn hóa L2, labels [N], sample_ids [N] -> (loss, stats)."""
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
    if class_weights is None:
        return per_anchor[valid].mean(), stats
    weights = class_weights[labels][valid]                       # [n_valid]
    return (per_anchor[valid] * weights).sum() / weights.sum(), stats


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

    ones = torch.ones(3)                                             # (v)
    for form in ("out", "in", "neg_only"):
        a = supcon_loss(z, y, 0.1, form)[0]
        b = supcon_loss(z, y, 0.1, form, class_weights=ones)[0]
        assert torch.isclose(a, b, atol=1e-6)    # trọng số đều = bản không trọng số
    print("losses.self_test: ĐẠT")


if __name__ == "__main__":
    self_test()