import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from config import Config
from data.download import get_dataloaders
from models.aff_dual_net import create_model
from utils.train_one_epoch import train_one_epoch
from utils.validate import validate

# 设置随机种子
torch.manual_seed(Config.seed)


def main():
    # 准备数据
    train_loader, val_loader, _ = get_dataloaders(Config.data_root)

    # 创建模型
    model, _ = create_model('aff_dual', Config)
    model = model.to(Config.device)

    # 损失函数（标签平滑）
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.label_smoothing)

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=Config.lr, weight_decay=Config.weight_decay)

    # 学习率调度：Warmup + Cosine Annealing
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                total_iters=Config.warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=Config.epochs - Config.warmup_epochs)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
                             milestones=[Config.warmup_epochs])

    # 早停
    best_val_loss = float('inf')
    patience_counter = 0

    # 记录指标
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    # 创建保存目录
    os.makedirs(Config.save_dir, exist_ok=True)

    for epoch in range(1, Config.epochs + 1):
        print(f"\n===== Epoch {epoch}/{Config.epochs} =====")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion,
                                                Config.device, epoch, Config.log_interval)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, Config.device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # 学习率调度
        scheduler.step()

        # 早停逻辑
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(Config.save_dir, 'best_model.pth'))
            print("✓ 模型已保存")
        else:
            patience_counter += 1
            if patience_counter >= Config.early_stop_patience:
                print(f"早停触发，最佳验证损失: {best_val_loss:.4f}")
                break

    # 保存训练历史
    torch.save(history, os.path.join(Config.save_dir, 'training_history.pt'))
    print("训练完成！")


if __name__ == '__main__':
    main()