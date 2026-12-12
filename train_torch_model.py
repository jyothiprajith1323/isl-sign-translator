"""
High-Accuracy Deep CNN Training Pipeline for SignBridge gesture recognition
Features: Data Augmentation, 4 Conv Blocks + BatchNorm, Learning Rate Scheduler, L2 Regularization
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# Custom Dataset with PyTorch Data Augmentations
class GestureDataset(Dataset):
    def __init__(self, features, labels, is_train=True):
        self.features = features # (N, 1, 64, 64)
        self.labels = torch.tensor(labels, dtype=torch.int64)
        self.is_train = is_train

        # Real-world webcam data augmentation
        self.transform = T.Compose([
            T.RandomRotation(degrees=10),
            T.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.95, 1.05)),
        ])

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        if self.is_train:
            x = self.transform(x)
        y = self.labels[idx]
        return x, y


# Advanced 4-Block CNN Architecture
class GestureCNN(nn.Module):
    def __init__(self, num_classes=9):
        super(GestureCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1: 64x64 -> 32x32
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            # Block 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),

            # Block 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),

            # Block 4: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_best_model():
    print("Loading dataset from gesture_dataset.npz...", flush=True)
    data = np.load("gesture_dataset.npz")
    X = data['features']
    y = data['labels']

    # Reshape from NHWC to NCHW
    X = np.transpose(X, (0, 3, 1, 2)).astype(np.float32)
    if X.max() > 1.0:
        X = X / 255.0

    num_classes = len(np.unique(y))
    print(f"Total Samples: {len(X)} across {num_classes} gesture classes", flush=True)

    # 90/10 Train-Val Split with fixed seed
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    split = int(0.9 * len(X))
    
    train_dataset = GestureDataset(X[indices[:split]], y[indices[:split]], is_train=True)
    val_dataset = GestureDataset(X[indices[split:]], y[indices[split:]], is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = GestureCNN(num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    best_val_acc = 0.0
    epochs = 15

    print("\nTraining High-Accuracy Model with Data Augmentation & Cosine LR...", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        total_train = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(batch_y)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == batch_y).sum().item()
            total_train += len(batch_y)

        scheduler.step()

        # Validation
        model.eval()
        val_correct = 0
        total_val = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == batch_y).sum().item()
                total_val += len(batch_y)

        train_acc = train_correct / total_train
        val_acc = val_correct / total_val

        print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {train_loss/total_train:.4f} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%", flush=True)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/gesture_model.pt")

    print(f"\nTraining Completed! Highest Accuracy: {best_val_acc*100:.2f}%", flush=True)
    print("Saved optimal weights to models/gesture_model.pt", flush=True)


if __name__ == '__main__':
    train_best_model()
