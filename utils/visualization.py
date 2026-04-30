import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from config import Config


def plot_training_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_title('Loss Curves')

    axes[1].plot(history['train_acc'], label='Train Acc')
    axes[1].plot(history['val_acc'], label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True)
    axes[1].set_title('Accuracy Curves')
    plt.savefig('training_curves.png', dpi=150)
    plt.show()


def plot_confusion_matrix(cm, classes=['Uninfected', 'Infected']):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()


def grad_cam_demo(model, dataloader, device, target_layer_name='cnn.conv_head'):
    """对验证集前10张图生成Grad-CAM热力图"""
    model.eval()
    # 定位目标层（CNN分支的最后卷积层）
    target_layers = [getattr(model.cnn, target_layer_name)]
    cam = GradCAM(model=model, target_layers=target_layers)

    images, labels = next(iter(dataloader))
    images = images[:10].to(device)
    labels = labels[:10]

    input_tensor = images
    grayscale_cams = cam(input_tensor=input_tensor, targets=None)

    for i in range(len(images)):
        img_np = images[i].cpu().numpy().transpose(1, 2, 0)
        # 反归一化以便显示
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = std * img_np + mean
        img_np = np.clip(img_np, 0, 1)

        visualization = show_cam_on_image(img_np, grayscale_cams[i], use_rgb=True)
        plt.imshow(visualization)
        plt.title(f'True: {labels[i].item()} → {"Infected" if labels[i].item() == 1 else "Uninfected"}')
        plt.axis('off')
        plt.savefig(f'gradcam_{i}.png')
        plt.show()