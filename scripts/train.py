"""Fine-tune MobileNetV2 on the landmark images.

Usage: python scripts/train.py <data_dir> <out_dir> [epochs]
Writes model.pt, classes.json, metrics.json (accuracy, confusion matrix, history).
"""
import json
import os
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

data_dir, out_dir = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(42)
random.seed(42)
device = "mps" if torch.backends.mps.is_available() else "cpu"

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(), norm,
])
val_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), norm])

base = datasets.ImageFolder(data_dir)
classes = base.classes
# stratified 80/20 split
by_cls = {}
for i, (_, y) in enumerate(base.samples):
    by_cls.setdefault(y, []).append(i)
train_idx, val_idx = [], []
for y, idx in by_cls.items():
    random.shuffle(idx)
    k = max(1, int(len(idx) * 0.2))
    val_idx += idx[:k]
    train_idx += idx[k:]

train_ds = Subset(datasets.ImageFolder(data_dir, transform=train_tf), train_idx)
val_ds = Subset(datasets.ImageFolder(data_dir, transform=val_tf), val_idx)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model = model.to(device)
crit = nn.CrossEntropyLoss()


def evaluate():
    model.eval()
    cm = [[0] * len(classes) for _ in classes]
    correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            p = model(x.to(device)).argmax(1).cpu()
            for t, q in zip(y.tolist(), p.tolist()):
                cm[t][q] += 1
            correct += (p == y).sum().item()
            total += len(y)
    return correct / total, cm


history = []
best = 0.0
for ep in range(epochs):
    # first 3 epochs: train only the new head; then fine-tune the whole net
    for name, p in model.features.named_parameters():
        p.requires_grad = ep >= 3
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3 if ep < 3 else 1e-4)
    model.train()
    run_loss = n = 0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        run_loss += loss.item() * len(y)
        n += len(y)
    acc, cm = evaluate()
    history.append({"epoch": ep + 1, "train_loss": round(run_loss / n, 4), "val_acc": round(acc, 4)})
    print(history[-1], flush=True)
    if acc > best:
        best = acc
        torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        best_cm = cm

json.dump(classes, open(os.path.join(out_dir, "classes.json"), "w"))
json.dump({"best_val_acc": best, "train_images": len(train_idx), "val_images": len(val_idx),
           "classes": classes, "confusion_matrix": best_cm, "history": history},
          open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
print("BEST", best)
