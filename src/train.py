import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

def train_model(model, loader, val_loader=None, teacher=None, epochs=20,
                is_first=False, T=4.0, alpha=0.7, lr=1e-4, device='cuda'):
    model.to(device)
    if teacher:
        teacher.to(device)
        teacher.eval()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for imgs, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)

            if is_first:
                loss = criterion(outputs, labels)
            else:
                with torch.no_grad():
                    teacher_out = teacher(imgs)
                ce = criterion(outputs, labels)
                kd = F.kl_div(
                    F.log_softmax(outputs / T, dim=1),
                    F.softmax(teacher_out / T, dim=1),
                    reduction='batchmean'
                ) * (T ** 2)
                loss = alpha * ce + (1 - alpha) * kd

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f} | Acc: {acc:.2f}%")
        scheduler.step()
