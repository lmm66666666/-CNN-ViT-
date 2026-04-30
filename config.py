import torch


class Config:
    # 数据
    data_root = 'D:/111/2/llllllllearning/data/cell_images'  # 数据集解压根目录
    batch_size = 64
    num_workers = 4

    # 图像尺寸
    img_size = 224

    # 模型参数
    num_classes = 2
    cnn_model_name = 'efficientnetv2_s'
    vit_model_name = 'google/vit-base-patch16-224-in21k'
    fusion_hidden_dim = 256
    proj_dim = 384  # 投影后的公共维度

    # 训练超参数
    epochs = 50
    lr = 1e-4
    weight_decay = 1e-4
    warmup_epochs = 5
    label_smoothing = 0.05
    early_stop_patience = 10

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 日志与保存
    save_dir = './checkpoints'
    log_interval = 10  # 每N个batch打印一次loss

    # 随机种子
    seed = 42