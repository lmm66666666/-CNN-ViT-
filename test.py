import torch
from sklearn.metrics import classification_report, confusion_matrix
from config import Config
from data.download import get_dataloaders
from models.aff_dual_net import create_model
from utils.validate import validate


def test():
    _, _, test_loader = get_dataloaders(Config.data_root)
    model, _ = create_model('aff_dual', Config)
    model.load_state_dict(torch.load(f'{Config.save_dir}/best_model.pth', map_location=Config.device))
    model = model.to(Config.device)

    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, preds, targets = validate(model, test_loader, criterion, Config.device)

    print(f"\n=== Test Results ===")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print("\nClassification Report:")
    print(classification_report(targets, preds, target_names=['Uninfected', 'Infected']))
    print("Confusion Matrix:")
    print(confusion_matrix(targets, preds))


if __name__ == '__main__':
    test()