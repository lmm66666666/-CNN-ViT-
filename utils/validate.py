import torch
from tqdm import tqdm


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    pbar = tqdm(loader, desc='Validating')
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs, _ = model(inputs) if hasattr(model, 'classifier') else (model(inputs), None)
        loss = criterion(outputs, targets)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

        pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})

    avg_loss = total_loss / len(loader)
    acc = 100. * correct / total
    return avg_loss, acc, all_preds, all_targets