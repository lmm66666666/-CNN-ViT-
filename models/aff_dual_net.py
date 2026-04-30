import torch
import torch.nn as nn
import timm
from transformers import ViTModel


class AdaptiveGateFusion(nn.Module):
    """自适应门控融合模块"""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        concat = torch.cat([x1, x2], dim=1)
        gate = self.fusion(concat)  # (B, 1)
        fused = gate * x1 + (1 - gate) * x2
        return fused, gate.squeeze()


class AFFDualMalariaNet(nn.Module):
    """AFF-Dual Net: CNN + ViT 双流自适应门控融合网络"""

    def __init__(self, config):
        super().__init__()
        # CNN分支 (EfficientNetV2-S)
        self.cnn = timm.create_model(config.cnn_model_name, pretrained=True, num_classes=0)
        cnn_dim = self.cnn.num_features  # EfficientNetV2-S输出512

        # ViT分支
        self.vit = ViTModel.from_pretrained(config.vit_model_name)
        vit_dim = self.vit.config.hidden_size  # 768

        # 特征投影到统一维度
        self.proj_cnn = nn.Linear(cnn_dim, config.proj_dim)
        self.proj_vit = nn.Linear(vit_dim, config.proj_dim)

        # 自适应门控融合
        self.gate = AdaptiveGateFusion(config.proj_dim, config.fusion_hidden_dim)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(config.proj_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, config.num_classes)
        )

    def forward(self, x):
        # CNN路径
        cnn_feat = self.cnn(x)  # (B, 512)
        cnn_feat = self.proj_cnn(cnn_feat)  # (B, proj_dim)

        # ViT路径
        vit_out = self.vit(x)
        vit_feat = vit_out.pooler_output  # (B, 768)
        vit_feat = self.proj_vit(vit_feat)  # (B, proj_dim)

        # 门控融合
        fused, gate_weight = self.gate(cnn_feat, vit_feat)  # (B, proj_dim)

        logits = self.classifier(fused)
        return logits, gate_weight


def create_model(model_type='aff_dual', config=None):
    """模型工厂，用于消融实验"""
    if model_type == 'aff_dual':
        return AFFDualMalariaNet(config)
    elif model_type == 'cnn_only':
        model = timm.create_model(config.cnn_model_name, pretrained=True,
                                  num_classes=config.num_classes)
        return model, None
    elif model_type == 'vit_only':
        vit = ViTModel.from_pretrained(config.vit_model_name)
        classifier = nn.Linear(vit.config.hidden_size, config.num_classes)
        return vit, classifier
    else:
        raise ValueError(f"Unknown model type: {model_type}")