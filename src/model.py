"""Encoder + pooling + head phân loại + head chiếu + learnable class prototypes."""
import torch  # thao tác tensor, khởi tạo tham số prototype và dãy nhãn
import torch.nn as nn  # xây dựng kiến trúc mạng nơ-ron (Module, Linear, Dropout, Sequential, Parameter)
import torch.nn.functional as F  # chuẩn hóa L2 vector đặc trưng và tâm cụm lên mặt cầu đơn vị
from transformers import AutoModel  # nạp backbone Transformer tiền huấn luyện (mặc định vinai/phobert-base)


class SCLClassifier(nn.Module):  # mô hình phân loại văn bản kết hợp Cross-Entropy và Supervised Contrastive Learning
    def __init__(self, cfg, num_labels: int):  # khởi tạo các tầng dựa trên Config (src/config.py) và số lớp C (num_labels)
        super().__init__()  # khởi tạo lớp cha nn.Module để PyTorch theo dõi tham số và submodule
        # add_pooling_layer=False: không dùng pooler_output (không được pretrain ở RoBERTa)
        self.encoder = AutoModel.from_pretrained(cfg.backbone, add_pooling_layer=False)  # nạp trọng số backbone, bỏ pooler mặc định tránh tham số thừa
        if cfg.freeze_encoder:  # tùy chọn đóng băng toàn bộ encoder, chỉ huấn luyện các head phía trên
            for param in self.encoder.parameters():  # duyệt toàn bộ tensor trọng số của backbone
                param.requires_grad = False  # tắt tính gradient để không cập nhật encoder khi backward
        d = self.encoder.config.hidden_size  # lấy số chiều ẩn d của backbone (vd: 768 với phobert-base)
        self.pooling = cfg.pooling  # lưu kiểu gộp chuỗi token ("cls" hoặc "mean")
        self.feature_mode = cfg.feature_mode  # lưu nguồn trích xuất đặc trưng z cho SupCon ("proj_head", "logits", hoặc "pooled")
        self.dropout = nn.Dropout(cfg.dropout)  # lớp dropout trước classifier (cùng dropout trong encoder tạo đa view kiểu SimCSE)
        self.classifier = nn.Linear(d, num_labels)  # đầu phân loại tuyến tính ánh xạ [N, d] -> [N, C]

        self.projector = None  # mặc định không dùng MLP projection head (khi alpha == 0 hoặc không chọn proj_head)
        if cfg.alpha > 0 and cfg.feature_mode == "proj_head":  # chỉ khởi tạo projection head khi bật SupCon ở chế độ proj_head
            self.projector = nn.Sequential(  # MLP 2 tầng kiểu SimCLR/SupCon chiếu biểu diễn sang không gian đối sánh
                nn.Linear(d, d), nn.ReLU(), nn.Linear(d, cfg.proj_dim))  # biến đổi chiều [N, d] -> [N, d] -> ReLU -> [N, proj_dim]
            z_dim = cfg.proj_dim  # số chiều D của vector z và prototype bằng proj_dim (mặc định 128)
        elif cfg.feature_mode == "logits":  # trường hợp chạy SupCon trực tiếp trên không gian logits
            z_dim = num_labels  # số chiều D của vector z bằng số lớp C
        else:  # trường hợp feature_mode == "pooled" hoặc chỉ chạy CE (alpha == 0)
            z_dim = d  # số chiều D của vector z bằng hidden_size d của backbone

        # Learnable Class Prototypes trên mặt cầu đơn vị (chỉ dùng trong SCL khi train)
        self.prototypes = None  # mặc định tắt tâm cụm học được
        if cfg.alpha > 0 and getattr(cfg, "use_prototypes", False):  # chỉ tạo prototype khi bật đồng thời SupCon và use_prototypes
            self.prototypes = nn.Parameter(torch.empty(num_labels, z_dim))  # tham số học được [C, D], mỗi hàng là tâm cụm của 1 lớp
            nn.init.orthogonal_(self.prototypes)  # khởi tạo trực giao giúp các tâm cụm tách biệt tối đa ngay từ bước đầu

    def get_prototypes(self):  # cung cấp cặp (proto, proto_labels) cho supcon_loss trong src/losses.py
        """Trả (proto [K, D], proto_labels [K]) đã chuẩn hóa L2, hoặc (None, None)."""
        if self.prototypes is None:  # nếu không bật use_prototypes thì trả về None để supcon_loss bỏ qua bước ghép prototype
            return None, None  # không có prototype nào hoạt động
        proto = F.normalize(self.prototypes.float(), dim=1)  # ép float32 và chuẩn hóa L2 từng hàng [C, D] lên mặt cầu đơn vị
        labels = torch.arange(proto.shape[0], device=proto.device, dtype=torch.long)  # tạo vector nhãn lớp 0..C-1 [C] trên cùng thiết bị
        return proto, labels  # trả về tâm cụm và nhãn tương ứng (src/losses.py sẽ tự lọc bỏ lớp bg_label nếu cần)

    def pool(self, hidden, attention_mask):  # gộp biểu diễn mức token [N, T, d] thành 1 vector câu [N, d]
        """hidden [B,T,d] -> [B,d]"""
        if self.pooling == "cls":  # chiến lược lấy thẳng vector của token đặc biệt đầu câu (<s> ở PhoBERT/RoBERTa)
            return hidden[:, 0]  # trích vị trí token 0 -> chiều [N, d]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)  # mở rộng mặt nạ [N, T] -> [N, T, 1] và ép cùng dtype (fp16/fp32) với hidden
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)  # trung bình các token thật (bỏ padding), chặn mẫu số >= 1e-9 tránh chia 0 -> [N, d]

    def forward(self, input_ids, attention_mask) -> dict:  # lan truyền xuôi; nhận [N, T] (N = V*B khi train đa view, N = B khi eval)
        """Trả h [B,d], logits [B,C], z [B,D] (đã chuẩn hóa L2)."""
        hidden = self.encoder(input_ids=input_ids,  # đưa chuỗi mã token [N, T] qua backbone Transformer
                              attention_mask=attention_mask).last_hidden_state  # lấy tầng ẩn cuối cùng, chiều [N, T, d]
        h = self.pool(hidden, attention_mask)  # gộp theo chiều chuỗi T thành vector câu h, chiều [N, d]
        logits = self.classifier(self.dropout(h))  # áp dropout lên h rồi chiếu tuyến tính tạo điểm phân loại [N, C]

        if self.projector is not None:  # khi dùng proj_head (và alpha > 0): đưa h qua MLP 2 tầng
            features = self.projector(h)  # chiều [N, d] -> [N, proj_dim]
        elif self.feature_mode == "logits":  # khi đối sánh trên không gian logits
            features = logits  # chiều [N, C]
        else:  # chế độ "pooled" hoặc khi tắt SupCon (alpha == 0)
            features = h  # dùng thẳng vector pooled, chiều [N, d]
        z = F.normalize(features.float(), dim=1)  # ép float32 chống sai số fp16 và chuẩn hóa L2 từng hàng [N, D] để tích vô hướng = cosine
        return {"h": h, "logits": logits, "z": z}  # trả dict cho train.py (logits -> ce_loss, z -> supcon_loss, h/z -> lưu embedding)


def count_params(model: nn.Module) -> int:  # đếm tổng số tham số của mô hình để ghi vào metrics.json và summary.csv
    return sum(p.numel() for p in model.parameters())  # cộng tổng số phần tử (numel) của mọi tensor tham số trong mô hình