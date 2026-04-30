import os
import zipfile
import kagglehub
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from config import Config


def download_dataset():
    print("正在从Kaggle下载NIH疟疾数据集...")
    path = kagglehub.dataset_download("iarunava/cell-images-for-detecting-malaria")
    print(f"下载完成，路径: {path}")

    # 如果下载的是zip文件，则解压
    zip_path = os.path.join(path, "cell_images.zip")
    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(os.path.dirname(zip_path))
        print("解压完成")
        data_dir = os.path.join(os.path.dirname(zip_path), "cell_images")
    else:
        # 有时kagglehub直接解压好了
        for root, dirs, files in os.walk(path):
            if "cell_images" in dirs:
                data_dir = os.path.join(root, "cell_images")
                break
        else:
            raise FileNotFoundError("未找到cell_images文件夹")
    return data_dir


def get_dataloaders(data_root):
    if not os.path.exists(data_root):
        data_root = download_dataset()

    # 数据增强（训练集）
    train_transform = transforms.Compose([
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(root=data_root, transform=train_transform)

    # 划分训练/验证/测试 (70% / 15% / 15%)
    total = len(full_dataset)
    train_len = int(0.7 * total)
    val_len = int(0.15 * total)
    test_len = total - train_len - val_len
    train_ds, val_ds, test_ds = random_split(full_dataset, [train_len, val_len, test_len])

    # 验证集和测试集使用不带增强的transform
    val_ds.dataset.transform = val_test_transform
    test_ds.dataset.transform = val_test_transform

    train_loader = DataLoader(train_ds, batch_size=Config.batch_size, shuffle=True,
                              num_workers=Config.num_workers)
    val_loader = DataLoader(val_ds, batch_size=Config.batch_size, shuffle=False,
                            num_workers=Config.num_workers)
    test_loader = DataLoader(test_ds, batch_size=Config.batch_size, shuffle=False,
                             num_workers=Config.num_workers)

    return train_loader, val_loader, test_loader