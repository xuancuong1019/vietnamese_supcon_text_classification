"""CE, SupCon (gồm Prototypes, Balanced SCL, Background-Aware SCL), self_test.

Kiểm thử: python src/losses.py
"""
import math

import torch
import torch.nn.functional as F

BIG_NEG = -1e9   # dùng thay -inf để backward không ra NaN


def ce_loss(logits, labels, class_weights=None):
    """logits [N,C], labels [N] -> số vô hướng."""
    return F.cross_entropy(logits.float(), labels, weight=class_weights)


def supcon_loss(
    z,
    labels,
    tau: float,
    form: str = "out",
    sample_ids=None,
    class_weights=None,
    prototypes=None,
    proto_labels=None,
    bg_label: int | None = None,
    balanced: bool = False,
):
    """z [N,D] đã chuẩn hóa L2, labels [N], sample_ids [N] -> (loss, stats).

    Tham số mở rộng (BPB-SCL):
    - prototypes [K,D] (+ proto_labels [K]): tâm cụm học được đã chuẩn hóa L2;
      tự động bỏ prototype của bg_label nếu bg_label được bật.
    - bg_label: id của lớp nền/hỗn tạp (vd neutral/other); mẫu thuộc lớp này chỉ lấy
      chính view tăng cường của nó làm positive nhưng vẫn làm negative với các lớp khác.
    - balanced: chuẩn hóa mẫu số theo tần suất từng lớp trong tập candidate (kiểu BCL).
    """
    if form not in ("out", "in", "neg_only"):
        raise ValueError(f"form không hợp lệ: {form}")
    z = z.float()                       # float16 không đủ chính xác cho bước này
    n = z.shape[0]
    if sample_ids is None:
        sample_ids = torch.arange(n, device=z.device)

    # 0) Ghép Class Prototypes vào tập candidate nếu có
    cand_z_parts = [z]
    cand_label_parts = [labels]
    cand_sid_parts = [sample_ids]

    if prototypes is not None and prototypes.shape[0] > 0:
        proto = prototypes.float()
        if proto_labels is None:
            p_labels = torch.arange(proto.shape[0], device=z.device, dtype=labels.dtype)
        else:
            p_labels = proto_labels.to(device=z.device, dtype=labels.dtype)
        if bg_label is not None:
            keep = p_labels != bg_label
            proto = proto[keep]
            p_labels = p_labels[keep]
        if proto.shape[0] > 0:
            proto_ids = -(p_labels + 1)     # âm, luôn khác mọi sample_id >= 0
            cand_z_parts.append(proto)
            cand_label_parts.append(p_labels)
            cand_sid_parts.append(proto_ids)

    cand_z = torch.cat(cand_z_parts, dim=0)                 # [M,D]
    cand_labels = torch.cat(cand_label_parts, dim=0)        # [M]
    cand_sample_ids = torch.cat(cand_sid_parts, dim=0)      # [M]
    m = cand_z.shape[0]

    # 1) Độ tương đồng [N,M]
    sim = z @ cand_z.T / tau
    # 2) Ổn định số: trừ max mỗi hàng (không đổi softmax, không truyền gradient)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    # 3) Mặt nạ [N,M]
    self_mask = torch.zeros((n, m), dtype=torch.bool, device=z.device)
    self_mask[:, :n] = torch.eye(n, dtype=torch.bool, device=z.device)
    same_label = labels.unsqueeze(1) == cand_labels.unsqueeze(0)          # [N,M]
    if bg_label is not None:
        same_sample = sample_ids.unsqueeze(1) == cand_sample_ids.unsqueeze(0)
        is_bg = (labels == bg_label).unsqueeze(1)                         # [N,1]
        pos_mask = torch.where(is_bg, same_sample, same_label) & ~self_mask
    else:
        pos_mask = same_label & ~self_mask
    neg_mask = ~same_label

    # 4) log mẫu số
    den_mask = neg_mask if form == "neg_only" else ~self_mask
    if balanced:
        # Chuẩn hóa trọng số mỗi nhóm trong mẫu số: nhóm positive có trọng số 1/|P(i)|,
        # mỗi lớp negative c có trọng số 1/|N_c(i)| để lớp hiếm không bị lấn át.
        num_classes = int(cand_labels.max().item()) + 1
        den_neg = den_mask & ~pos_mask
        one_hot = F.one_hot(cand_labels, num_classes=num_classes).float()  # [M,C]
        neg_counts_per_class = den_neg.float() @ one_hot                   # [N,C]
        neg_counts = neg_counts_per_class[:, cand_labels]                  # [N,M]
        pos_counts = pos_mask.sum(dim=1, keepdim=True).float()             # [N,1]
        cand_counts = torch.where(pos_mask, pos_counts, neg_counts).clamp(min=1.0)
        sim_den = sim - cand_counts.log()
        log_den = torch.logsumexp(sim_den.masked_fill(~den_mask, BIG_NEG), dim=1)
    else:
        log_den = torch.logsumexp(sim.masked_fill(~den_mask, BIG_NEG), dim=1)   # [N]
    # 5) log "xác suất" (với neg_only đây không còn là xác suất)
    log_prob = sim - log_den.unsqueeze(1)                            # [N,M]

    n_pos = pos_mask.sum(dim=1)                                      # [N]
    valid = n_pos > 0
    if form == "neg_only":
        valid = valid & neg_mask.any(dim=1)

    # Thống kê (trên mọi neo): positive có phải là câu KHÁC (hoặc prototype) không?
    other_sentence = sample_ids.unsqueeze(1) != cand_sample_ids.unsqueeze(0)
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
    """Kiểm thử bắt buộc: bản gốc + Prototypes + Background-Aware + Balanced SCL."""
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

    # (vi) Learnable Class Prototypes: lớp hiếm chỉ có 1 mẫu vẫn có positive (= prototype)
    z_rare = F.normalize(torch.randn(4, 8), dim=1).requires_grad_()
    y_rare = torch.tensor([0, 0, 0, 1])      # lớp 1 chỉ có 1 mẫu duy nhất
    proto = F.normalize(torch.randn(2, 8), dim=1).requires_grad_()
    loss_p, stats_p = supcon_loss(z_rare, y_rare, 0.1, prototypes=proto)
    loss_p.backward()
    assert stats_p["n_valid"] == 4           # cả 4 mẫu đều hợp lệ nhờ prototype
    assert torch.isfinite(loss_p) and proto.grad is not None and proto.grad.abs().sum() > 0

    # (vii) Background-Aware SCL: lớp bg (nhãn 2) chỉ nhận view cùng câu làm positive
    z_bg = F.normalize(torch.randn(6, 8), dim=1).requires_grad_()
    y_bg = torch.tensor([0, 2, 2, 0, 2, 2])  # 2 view của 3 câu: câu 0 (lớp 0), câu 1 & 2 (lớp 2)
    sids = torch.tensor([0, 1, 2, 0, 1, 2])
    loss_bg, stats_bg = supcon_loss(z_bg, y_bg, 0.1, sample_ids=sids, bg_label=2)
    loss_bg.backward()
    assert abs(stats_bg["avg_pos"] - 1.0) < 1e-6
    assert stats_bg["n_valid"] == 6 and torch.isfinite(loss_bg)

    # (viii) Kết hợp cả 3: Prototypes + Background-Aware + Balanced SCL
    z_all = F.normalize(torch.randn(6, 8), dim=1).requires_grad_()
    proto_all = F.normalize(torch.randn(3, 8), dim=1).requires_grad_()
    loss_all, stats_all = supcon_loss(
        z_all, y_bg, 0.1, sample_ids=sids, prototypes=proto_all, bg_label=2, balanced=True
    )
    loss_all.backward()
    assert torch.isfinite(loss_all) and loss_all.item() >= 0.0
    assert stats_all["n_valid"] == 6
    # Prototype của lớp bg (index 2) bị loại khỏi tập candidate nên không nhận gradient
    assert proto_all.grad[2].abs().sum().item() == 0.0
    assert proto_all.grad[:2].abs().sum().item() > 0.0
    print("losses.self_test: ĐẠT")


if __name__ == "__main__":
    self_test()