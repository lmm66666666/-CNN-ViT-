import torch
import torch.nn as nn
from config import Config
from data.download import get_dataloaders
from models.aff_dual_net import create_model
from utils.train_one_epoch import train_one_epoch
from utils.validate import validate


def run_ablation(model_type, epochs=20):
    """快速训练一定epochs评估基础性能（用于对比）"""
    train_loader, val_loader, _ = get_dataloaders(Config.data_root)
    if model_type == 'aff_dual':
        model, _ = create_model('aff_dual', Config)
    elif model_type == 'cnn_only':
        model, _ = create_model('cnn_only', Config)
    elif model_type == 'vit_only':
        model, classifier = create_model('vit_only', Config)

        # 包装成一个完整模型
        class VitWrapper(nn.Module):
            def __init__(self, vit, classifier):
                super().__init__()
                self.vit = vit
                self.classifier = classifier

            def forward(self, x):
                out = self.vit(x).pooler_output
                return self.classifier(out), None

        model = VitWrapper(model, classifier)
    else:
        raise ValueError("Unknown model type")

    model = model.to(Config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.lr, weight_decay=Config.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.label_smoothing)

    best_val_acc = 0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion,
                                                Config.device, epoch, log_interval=50)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, Config.device)
        print(f"{model_type} - Epoch {epoch}: Val Acc={val_acc:.2f}%")
        best_val_acc = max(best_val_acc, val_acc)
    return best_val_acc


if __name__ == '__main__':
    results = {}
    print("Running ablation: CNN only")
    results['CNN only'] = run_ablation('cnn_only', epochs=20)
    print("\nRunning ablation: ViT only")
    results['ViT only'] = run_ablation('vit_only', epochs=20)
    print("\nRunning ablation: AFF-Dual (full)")
    results['AFF-Dual'] = run_ablation('aff_dual', epochs=20)

    print("\n=== Ablation Study Results ===")
    for name, acc in results.items():
        print(f"{name}: Best Val Acc = {acc:.2f}%")