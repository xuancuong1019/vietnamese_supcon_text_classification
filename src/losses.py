"""CE, SupCon (gồm Prototypes, Balanced SCL, Background-Aware SCL), self_test.

Kiểm thử: python src/losses.py
"""
import math  # dùng hằng số pi để quy đổi độ sang radian trong hàm self_test

import torch  # thư viện tính toán tensor và autograd cho các hàm loss
import torch.nn.functional as F  # chứa cross_entropy, one_hot và normalize

BIG_NEG = -1e9  # số âm lớn thay thế -inf khi mask; tránh phép 0 * (-inf) gây NaN lúc backward


def ce_loss(logits, labels, class_weights=None):  # tính Cross-Entropy chuẩn (có tùy chọn trọng số lớp [C])
    """logits [N,C], labels [N] -> số vô hướng."""
    return F.cross_entropy(logits.float(), labels, weight=class_weights)  # ép logits [N, C] về float32 để ổn định số dưới fp16 autocast


def supcon_loss(  # hàm Supervised Contrastive Loss lõi kèm 3 mở rộng BPB-SCL
    z,  # vector đặc trưng đã chuẩn hóa L2 từ model.py, chiều [N, D]
    labels,  # nhãn lớp của N mẫu (N = V * B), chiều [N]
    tau: float,  # nhiệt độ (temperature > 0) điều chỉnh độ nhọn của phân phối cosine
    form: str = "out",  # dạng công thức SupCon: "out" (log trong mean), "in" (log ngoài mean), hoặc "neg_only"
    sample_ids=None,  # chỉ số câu gốc [N] để nhận diện các view cùng 1 câu (bắt buộc khi bật bg_aware)
    class_weights=None,  # trọng số lớp [C] áp dụng lên từng anchor khi bật scl_class_weight
    prototypes=None,  # ma trận tâm cụm học được đã chuẩn hóa L2 từ model.py, chiều [K, D]
    proto_labels=None,  # nhãn tương ứng của từng prototype [K] (mặc định 0..K-1)
    bg_label: int | None = None,  # id lớp nền/hỗn tạp (vd neutral/other/clean); None nếu tắt bg_aware
    balanced: bool = False,  # True: bật Balanced Contrastive Loss chuẩn hóa mẫu số theo tần suất từng lớp
):
    """z [N,D] đã chuẩn hóa L2, labels [N], sample_ids [N] -> (loss, stats).

    Tham số mở rộng (BPB-SCL):
- prototypes [K,D] (+ proto_labels [K]): tâm cụm học được đã chuẩn hóa L2;
      tự động bỏ prototype của bg_label nếu bg_label được bật.
- bg_label: id của lớp nền/hỗn tạp (vd neutral/other); mẫu thuộc lớp này chỉ lấy
      chính view tăng cường của nó làm positive nhưng vẫn làm negative với các lớp khác.
- balanced: chuẩn hóa mẫu số theo tần suất từng lớp trong tập candidate (kiểu BCL).
    """
    if form not in ("out", "in", "neg_only"):  # chặn sớm giá trị form không hợp lệ
        raise ValueError(f"form không hợp lệ: {form}")  # báo lỗi rõ tham số bị sai
    z = z.float()  # ép z [N, D] sang float32 vì exp(sim/tau) và logsumexp rất dễ tràn số ở float16
    n = z.shape[0]  # lấy tổng số mẫu anchor N trong batch (N = V * B)
    if sample_ids is None:  # nếu không truyền sample_ids (mỗi dòng coi là 1 câu riêng biệt)
        sample_ids = torch.arange(n, device=z.device)  # tạo dãy id 0..N-1 trên cùng GPU/CPU với z, chiều [N]

    # 0) Ghép Class Prototypes vào tập candidate nếu có
    cand_z_parts = [z]  # danh sách các khối vector ứng viên (khởi đầu gồm N mẫu trong batch)
    cand_label_parts = [labels]  # danh sách nhãn ứng viên tương ứng
    cand_sid_parts = [sample_ids]  # danh sách sample_id ứng viên tương ứng

    if prototypes is not None and prototypes.shape[0] > 0:  # chỉ xử lý khi có bật use_prototypes và có ít nhất 1 tâm cụm
        proto = prototypes.float()  # ép prototype [K, D] sang float32 đồng bộ với z
        if proto_labels is None:  # mặc định prototype thứ k ứng với lớp k
            p_labels = torch.arange(proto.shape[0], device=z.device, dtype=labels.dtype)  # tạo nhãn 0..K-1, chiều [K]
        else:  # trường hợp truyền tường minh nhãn cho từng prototype
            p_labels = proto_labels.to(device=z.device, dtype=labels.dtype)  # đưa về cùng thiết bị và kiểu dữ liệu với labels
        if bg_label is not None:  # khi bật Background-Aware SCL: lớp nền hỗn tạp không có tâm cụm chung
            keep = p_labels != bg_label  # mặt nạ giữ lại các prototype khác lớp nền
            proto = proto[keep]  # lọc bỏ vector prototype của lớp nền -> [K', D]
            p_labels = p_labels[keep]  # lọc nhãn prototype tương ứng -> [K']
        if proto.shape[0] > 0:  # đảm bảo vẫn còn prototype sau khi lọc
            proto_ids = -(p_labels + 1)  # gán sample_id âm (-1, -2, ...) để luôn khác mọi sample_id >= 0 của câu thật
            cand_z_parts.append(proto)  # thêm các prototype hoạt động vào danh sách ứng viên
            cand_label_parts.append(p_labels)  # thêm nhãn prototype vào danh sách nhãn ứng viên
            cand_sid_parts.append(proto_ids)  # thêm id âm của prototype vào danh sách id ứng viên

    cand_z = torch.cat(cand_z_parts, dim=0)  # ghép thành ma trận ứng viên hoàn chỉnh, chiều [M, D] (M = N + số prototype hoạt động)
    cand_labels = torch.cat(cand_label_parts, dim=0)  # ghép nhãn ứng viên, chiều [M]
    cand_sample_ids = torch.cat(cand_sid_parts, dim=0)  # ghép sample_id ứng viên, chiều [M]
    m = cand_z.shape[0]  # tổng số ứng viên M trong bài toán đối sánh

    # 1) Độ tương đồng [N,M]
    sim = z @ cand_z.T / tau  # tích vô hướng hai vector đơn vị = cosine similarity [N, M], chia nhiệt độ tau
    # 2) Ổn định số: trừ max mỗi hàng (không đổi softmax, không truyền gradient)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()  # giữ max mỗi hàng = 0 chống tràn exp; detach() ngăn gradient đi qua phép max
    # 3) Mặt nạ [N,M]
    self_mask = torch.zeros((n, m), dtype=torch.bool, device=z.device)  # khởi tạo mặt nạ tự đối sánh toàn False, chiều [N, M]
    self_mask[:, :n] = torch.eye(n, dtype=torch.bool, device=z.device)  # đánh dấu đường chéo khối [N, N] bên trái (mẫu i không đối sánh với chính nó)
    same_label = labels.unsqueeze(1) == cand_labels.unsqueeze(0)  # so sánh cặp nhãn [N, 1] với [1, M] -> True nếu cùng lớp, chiều [N, M]
    if bg_label is not None:  # nhánh Background-Aware SCL
        same_sample = sample_ids.unsqueeze(1) == cand_sample_ids.unsqueeze(0)  # True nếu cùng câu gốc (các view tăng cường của nhau), chiều [N, M]
        is_bg = (labels == bg_label).unsqueeze(1)  # xác định anchor nào thuộc lớp nền, chiều [N, 1]
        pos_mask = torch.where(is_bg, same_sample, same_label) & ~self_mask  # lớp nền chỉ lấy view cùng câu; lớp khác lấy mọi ứng viên cùng lớp; luôn loại chính nó
    else:  # nhánh SupCon tiêu chuẩn
        pos_mask = same_label & ~self_mask  # mọi ứng viên cùng lớp trừ chính anchor đều là positive, chiều [N, M]
    neg_mask = ~same_label  # ứng viên khác lớp là negative (kể cả giữa lớp nền và lớp thường), chiều [N, M]

    # 4) log mẫu số
    den_mask = neg_mask if form == "neg_only" else ~self_mask  # neg_only chỉ để negative ở mẫu số; out/in dùng toàn bộ ứng viên trừ chính anchor
    if balanced:  # nhánh Balanced Contrastive Loss (chuẩn hóa mẫu số theo tần suất từng lớp)
        # Chuẩn hóa trọng số mỗi nhóm trong mẫu số: nhóm positive có trọng số 1/|P(i)|,
        # mỗi lớp negative c có trọng số 1/|N_c(i)| để lớp hiếm không bị lấn át.
        num_classes = int(cand_labels.max().item()) + 1  # xác định số lớp C tối thiểu để mã hóa one-hot không thiếu chiều
        den_neg = den_mask & ~pos_mask  # các ứng viên nằm ở mẫu số nhưng không phải positive của anchor i, chiều [N, M]
        one_hot = F.one_hot(cand_labels, num_classes=num_classes).float()  # biểu diễn nhãn ứng viên dạng one-hot, chiều [M, C]
        neg_counts_per_class = den_neg.float() @ one_hot  # nhân ma trận [N, M] @ [M, C] -> đếm số mẫu mỗi lớp c trong phần không phải positive của anchor i [N, C]
        neg_counts = neg_counts_per_class[:, cand_labels]  # ánh xạ số lượng theo lớp của từng ứng viên j về lại ma trận [N, M]
        pos_counts = pos_mask.sum(dim=1, keepdim=True).float()  # đếm tổng số positive |P(i)| của mỗi anchor i, chiều [N, 1]
        cand_counts = torch.where(pos_mask, pos_counts, neg_counts).clamp(min=1.0)  # chọn |P(i)| cho vị trí positive, |N_c(i)| cho vị trí còn lại; chặn dưới 1.0 tránh log(0)
        sim_den = sim - cand_counts.log()  # trừ log(count) tương đương nhân trọng số 1/count trước khi lấy exp trong logsumexp
        log_den = torch.logsumexp(sim_den.masked_fill(~den_mask, BIG_NEG), dim=1)  # tính log mẫu số đã cân bằng lớp cho từng anchor, chiều [N]
    else:  # nhánh mẫu số chuẩn không cân bằng tần suất
        log_den = torch.logsumexp(sim.masked_fill(~den_mask, BIG_NEG), dim=1)  # tính log(sum exp(sim)) trên các vị trí hợp lệ của mẫu số, chiều [N]
    # 5) log "xác suất" (với neg_only đây không còn là xác suất)
    log_prob = sim - log_den.unsqueeze(1)  # log(exp(sim_ij) / den_i) cho từng cặp (anchor i, ứng viên j), chiều [N, M]

    n_pos = pos_mask.sum(dim=1)  # số lượng positive |P(i)| của mỗi anchor i, chiều [N]
    valid = n_pos > 0  # anchor chỉ hợp lệ để tính loss khi có ít nhất 1 positive, chiều [N]
    if form == "neg_only":  # riêng neg_only cần mẫu số (chỉ gồm negative) không bị rỗng
        valid = valid & neg_mask.any(dim=1)  # yêu cầu anchor đồng thời có ít nhất 1 negative

    # Thống kê (trên mọi neo): positive có phải là câu KHÁC (hoặc prototype) không?
    other_sentence = sample_ids.unsqueeze(1) != cand_sample_ids.unsqueeze(0)  # True nếu ứng viên là câu khác hoặc prototype (id âm), chiều [N, M]
    stats = {  # đóng gói chỉ số theo dõi chất lượng cặp đối sánh trong batch để train.py log lại
        "avg_pos": n_pos.float().mean().item(),  # số positive trung bình mỗi anchor trong batch
        "frac_cross_pos": (pos_mask & other_sentence).any(dim=1).float().mean().item(),  # tỷ lệ anchor có ít nhất 1 positive đến từ câu khác hoặc prototype
        "n_valid": int(valid.sum().item()),  # tổng số anchor hợp lệ thực sự đóng góp vào loss
    }
    if stats["n_valid"] == 0:  # trường hợp cực hiếm: cả batch không có anchor nào hợp lệ
        return z.sum() * 0.0, stats  # trả về 0 nhưng vẫn nối đồ thị tính toán với z để .backward() không lỗi

    # 6) Gộp theo positive
    count = n_pos.clamp(min=1)  # chặn dưới bằng 1 cho các anchor không hợp lệ để phép chia / log không sinh NaN
    if form == "in":  # dạng SupCon-in: log nằm NGOÀI trung bình trên tập positive
        masked = log_prob.masked_fill(~pos_mask, BIG_NEG)  # che các vị trí không phải positive bằng BIG_NEG trước khi logsumexp
        per_anchor = -(torch.logsumexp(masked, dim=1) - count.float().log())  # -log( (1/|P(i)|) * sum_{p in P(i)} prob_ip ), chiều [N]
    else:  # dạng SupCon-out (mặc định) và neg_only: trung bình của log_prob trên tập positive
        per_anchor = -(log_prob * pos_mask).sum(dim=1) / count  # -(1/|P(i)|) * sum_{p in P(i)} log_prob_ip, chiều [N]
    # 7) Trung bình trên neo hợp lệ
    if class_weights is None:  # mặc định: mọi anchor hợp lệ có trọng số ngang nhau
        return per_anchor[valid].mean(), stats  # trả về (loss vô hướng, dict thống kê)
    weights = class_weights[labels][valid]  # lấy trọng số lớp w_{y_i} tương ứng với các anchor hợp lệ, chiều [n_valid]
    return (per_anchor[valid] * weights).sum() / weights.sum(), stats  # tính trung bình có trọng số chuẩn hóa theo tổng trọng số batch


def self_test() -> None:  # bộ 8 bài kiểm thử đơn vị xác minh tính đúng đắn toán học và gradient của supcon_loss
    """Kiểm thử bắt buộc: bản gốc + Prototypes + Background-Aware + Balanced SCL."""
    def points(degrees):  # tạo các vector đơn vị 2D trên đường tròn từ danh sách góc (độ)
        rad = torch.tensor(degrees, dtype=torch.float64) * math.pi / 180  # đổi độ sang radian ở float64 cho chính xác
        return torch.stack([rad.cos(), rad.sin()], dim=1).float()  # ghép (cos, sin) thành ma trận [4, 2] chuẩn hóa L2

    labels = torch.tensor([0, 0, 1, 1])  # 4 điểm thuộc 2 lớp cân bằng
    good, bad = points([0, 20, 90, 110]), points([0, 90, 20, 110])  # good: cùng lớp nằm gần nhau; bad: cùng lớp nằm xa nhau
    table = {0.1: (0.001, 9.398), 0.5: (0.291, 2.170), 0.9: (0.545, 1.589)}  # giá trị giải tích chuẩn ứng với từng tau
    for tau, (expect_good, expect_bad) in table.items():  # (i) kiểm tra độ chính xác số học với công thức giải tích
        got_good = supcon_loss(good, labels, tau)[0].item()  # tính loss cho cấu hình cụm tốt
        got_bad = supcon_loss(bad, labels, tau)[0].item()  # tính loss cho cấu hình cụm xấu
        print(f"tau={tau}: tốt={got_good:.3f}  xấu={got_bad:.3f}")  # in đối chiếu kết quả
        assert abs(got_good - expect_good) < 1e-3 and abs(got_bad - expect_bad) < 1e-3  # xác nhận sai số nhỏ hơn 1e-3

    torch.manual_seed(0)  # cố định seed cho các bài kiểm thử ngẫu nhiên phía dưới
    raw = torch.randn(6, 8, requires_grad=True)  # tạo đặc trưng giả [6, 8] có theo dõi gradient
    cases = ([0, 0, 0, 0, 0, 1], [0, 1, 2, 3, 4, 5], [0, 0, 0, 0, 0, 0])  # 3 ca biên: lớp hiếm 1 mẫu, 0 positive, 0 negative
    for form in ("out", "in", "neg_only"):  # (ii) kiểm tra ổn định số và không sinh NaN ở cả 3 dạng công thức
        for case in cases:  # duyệt từng ca biên
            raw.grad = None  # xóa gradient cũ trước mỗi lần kiểm thử
            loss, _ = supcon_loss(F.normalize(raw, dim=1), torch.tensor(case), 0.1, form)  # chuẩn hóa L2 rồi tính loss
            loss.backward()  # lan truyền ngược kiểm tra gradient
            assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()  # đảm bảo cả loss và mọi phần tử gradient đều hữu hạn

    z = F.normalize(raw.detach(), dim=1).requires_grad_()  # (iii) tạo bản sao z [6, 8] làm nút lá có gradient
    y = torch.tensor([0, 1, 0, 1, 2, 2])  # nhãn 3 lớp, mỗi lớp 2 mẫu
    supcon_loss(z, y, 0.1)[0].backward()  # lan truyền ngược kiểm tra gradient có chảy về z không
    assert z.grad is not None and z.grad.abs().sum() > 0  # xác nhận gradient tồn tại và khác 0

    perm = torch.randperm(6)  # (iv) sinh hoán vị ngẫu nhiên thứ tự mẫu trong batch
    for form in ("out", "in", "neg_only"):  # kiểm tra tính bất biến theo hoán vị cho cả 3 dạng
        a = supcon_loss(z, y, 0.1, form)[0]  # loss trên thứ tự gốc
        b = supcon_loss(z[perm], y[perm], 0.1, form)[0]  # loss sau khi xáo trộn hàng của z và y
        assert torch.isclose(a, b, atol=1e-5)  # xác nhận hai giá trị bằng nhau (bất biến thứ tự batch)

    ones = torch.ones(3)  # (v) vector trọng số đều bằng 1 cho 3 lớp
    for form in ("out", "in", "neg_only"):  # kiểm tra trọng số đều cho kết quả y hệt bản không trọng số
        a = supcon_loss(z, y, 0.1, form)[0]  # loss không dùng class_weights
        b = supcon_loss(z, y, 0.1, form, class_weights=ones)[0]  # loss dùng class_weights toàn 1
        assert torch.isclose(a, b, atol=1e-6)  # xác nhận khớp tuyệt đối trong sai số 1e-6

    # (vi) Learnable Class Prototypes: lớp hiếm chỉ có 1 mẫu vẫn có positive (= prototype)
    z_rare = F.normalize(torch.randn(4, 8), dim=1).requires_grad_()  # 4 mẫu đặc trưng [4, 8]
    y_rare = torch.tensor([0, 0, 0, 1])  # lớp 1 chỉ có đúng 1 mẫu duy nhất trong batch
    proto = F.normalize(torch.randn(2, 8), dim=1).requires_grad_()  # 2 prototype [2, 8] cho lớp 0 và lớp 1
    loss_p, stats_p = supcon_loss(z_rare, y_rare, 0.1, prototypes=proto)  # tính loss có kèm prototypes
    loss_p.backward()  # lan truyền ngược kiểm tra gradient của cả z_rare và proto
    assert stats_p["n_valid"] == 4  # cả 4 mẫu (kể cả mẫu đơn lẻ lớp 1) đều hợp lệ nhờ có prototype làm positive
    assert torch.isfinite(loss_p) and proto.grad is not None and proto.grad.abs().sum() > 0  # prototype nhận gradient hợp lệ

    # (vii) Background-Aware SCL: lớp bg (nhãn 2) chỉ nhận view cùng câu làm positive
    z_bg = F.normalize(torch.randn(6, 8), dim=1).requires_grad_()  # 6 vector đặc trưng (V=2 view × B=3 câu)
    y_bg = torch.tensor([0, 2, 2, 0, 2, 2])  # câu 0 thuộc lớp 0; câu 1 và câu 2 đều thuộc lớp nền 2
    sids = torch.tensor([0, 1, 2, 0, 1, 2])  # sample_id khớp đúng 2 view của mỗi câu
    loss_bg, stats_bg = supcon_loss(z_bg, y_bg, 0.1, sample_ids=sids, bg_label=2)  # bật bg_aware cho nhãn 2
    loss_bg.backward()  # lan truyền ngược kiểm tra tính hữu hạn
    assert abs(stats_bg["avg_pos"] - 1.0) < 1e-6  # mỗi mẫu chỉ có đúng 1 positive (view kia của chính nó), không gom câu 1 với câu 2
    assert stats_bg["n_valid"] == 6 and torch.isfinite(loss_bg)  # cả 6 mẫu đều hợp lệ và loss hữu hạn

    # (viii) Kết hợp cả 3: Prototypes + Background-Aware + Balanced SCL
    z_all = F.normalize(torch.randn(6, 8), dim=1).requires_grad_()  # đặc trưng [6, 8] cho bài test tổ hợp BPB-SCL
    proto_all = F.normalize(torch.randn(3, 8), dim=1).requires_grad_()  # 3 prototype [3, 8] cho các lớp 0, 1, 2
    loss_all, stats_all = supcon_loss(  # chạy đầy đủ 3 mở rộng đồng thời
        z_all, y_bg, 0.1, sample_ids=sids, prototypes=proto_all, bg_label=2, balanced=True  # bật prototypes, bg_label=2 và balanced=True
    )
    loss_all.backward()  # lan truyền ngược kiểm tra gradient trên từng prototype
    assert torch.isfinite(loss_all) and loss_all.item() >= 0.0  # loss hữu hạn và không âm
    assert stats_all["n_valid"] == 6  # toàn bộ 6 anchor đều hợp lệ
    # Prototype của lớp bg (index 2) bị loại khỏi tập candidate nên không nhận gradient
    assert proto_all.grad[2].abs().sum().item() == 0.0  # xác nhận prototype lớp nền bị loại hoàn toàn khỏi đồ thị tính toán
    assert proto_all.grad[:2].abs().sum().item() > 0.0  # xác nhận prototype lớp 0 và 1 vẫn nhận gradient bình thường
    print("losses.self_test: ĐẠT")  # báo toàn bộ 8 kiểm thử đơn vị đã vượt qua


if __name__ == "__main__":  # chỉ chạy bộ kiểm thử khi thực thi trực tiếp file src/losses.py
    self_test()  # kích hoạt 8 bài kiểm thử đơn vị