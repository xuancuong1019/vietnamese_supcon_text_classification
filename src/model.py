"""Encoder + pooling + head phân loại + head chiếu (ARCHITECTURE.md mục 4.4)."""
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class SCLClassifier(nn.Module):
    def __init__(self, cfg, num_labels: int):
        super().__init__()
        # add_pooling_layer=False: không dùng pooler_output (không được pretrain ở RoBERTa)
        self.encoder = AutoModel.from_pretrained(cfg.backbone, add_pooling_layer=False)
        if cfg.freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        d = self.encoder.config.hidden_size
        self.pooling = cfg.pooling
        self.feature_mode = cfg.feature_mode
        self.dropout = nn.Dropout(cfg.dropout)
        self.classifier = nn.Linear(d, num_labels)
        self.projector = None
        if cfg.alpha > 0 and cfg.feature_mode == "proj_head":
            self.projector = nn.Sequential(
                nn.Linear(d, d), nn.ReLU(), nn.Linear(d, cfg.proj_dim))

    def pool(self, hidden, attention_mask):
        """hidden [B,T,d] -> [B,d]"""
        if self.pooling == "cls":
            return hidden[:, 0]                                   # token <s>
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)      # [B,T,1]
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)  # bỏ token đệm

    def forward(self, input_ids, attention_mask) -> dict:
        """Trả h [B,d], logits [B,C], z [B,D] (đã chuẩn hóa L2)."""
        hidden = self.encoder(input_ids=input_ids,
                              attention_mask=attention_mask).last_hidden_state  # [B,T,d]
        h = self.pool(hidden, attention_mask)                     # [B,d]
        logits = self.classifier(self.dropout(h))                 # [B,C]

        if self.projector is not None:
            features = self.projector(h)                          # [B,proj_dim]
        elif self.feature_mode == "logits":
            features = logits                                     # [B,C]
        else:                                                     # "pooled" hoặc alpha == 0
            features = h                                          # [B,d]
        z = F.normalize(features.float(), dim=1)                  # mỗi dòng có chuẩn 1
        return {"h": h, "logits": logits, "z": z}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())