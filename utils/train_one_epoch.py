import torch
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, log_interval=10):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs, _ = model(inputs) if hasattr(model, 'classifier') else (model(inputs), None)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})
        if batch_idx % log_interval == 0:
            print(f'Train Batch {batch_idx}: Loss={loss.item():.4f}')

    avg_loss = total_loss / len(loader)
    acc = 100. * correct / total
    return avg_loss, acc