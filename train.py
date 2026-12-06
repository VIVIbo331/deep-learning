"""
MNIST 手写数字分类 —— 基于卷积神经网络 (CNN)
=============================================
使用本地下载的 MNIST 数据集,搭建一个简单的 CNN 做 10 分类。

运行: python src/train.py
"""

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------------------- 配置区(可按需修改) --------------------
SEED = 42
BATCH_SIZE = 128
EPOCHS = 10              # 训练轮数
LR = 1e-3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "mnist.npz")
RESULT_DIR = os.path.join(ROOT, "results")


def set_seed(seed=42):
    """固定随机种子,保证结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    """从本地 npz 文件加载 MNIST,并做归一化与张量转换。"""
    with np.load(DATA_PATH) as f:
        x_train, y_train = f["x_train"], f["y_train"]
        x_test, y_test = f["x_test"], f["y_test"]

    # 归一化到 [0,1],并增加通道维度 (N,1,28,28)
    x_train = torch.tensor(x_train, dtype=torch.float32).unsqueeze(1) / 255.0
    x_test = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1) / 255.0
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test),
                             batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader, len(x_train), len(x_test)


class CNN(nn.Module):
    """一个简单的卷积神经网络: 两组卷积+池化,接两层全连接。"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 28x28 -> 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 28x28 -> 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 14x14 -> 14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch,返回平均损失和准确率。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, return_preds=False):
    """在测试集上评估,返回平均损失、准确率和(可选)预测结果。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        if return_preds:
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / total
    acc = correct / total
    if return_preds:
        return avg_loss, acc, np.array(all_preds), np.array(all_labels)
    return avg_loss, acc


def plot_curves(history, result_dir):
    """绘制训练/测试的 Loss 与 Accuracy 曲线。"""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], "o-", label="Train loss")
    axes[0].plot(epochs, history["test_loss"], "s-", label="Test loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and test loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "o-", label="Train acc")
    axes[1].plot(epochs, history["test_acc"], "s-", label="Test acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training and test accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(result_dir, "training_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[信息] 曲线图已保存: {path}")


def plot_confusion_matrix(preds, labels, result_dir):
    """绘制混淆矩阵热力图(用 numpy + matplotlib 实现)。"""
    n = 10
    cm = np.zeros((n, n), dtype=int)
    for true, pred in zip(labels, preds):
        cm[true][pred] += 1
    classes = [str(i) for i in range(n)]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix on MNIST test set")
    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > threshold else "black", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path = os.path.join(result_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[信息] 混淆矩阵已保存: {path}")


def main():
    set_seed(SEED)
    os.makedirs(RESULT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[信息] 使用设备: {device}")
    train_loader, test_loader, n_train, n_test = load_data()
    print(f"[信息] 训练集 {n_train} 张,测试集 {n_test} 张")

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        for key, value in zip(history, [train_loss, test_loss, train_acc, test_acc]):
            history[key].append(value)
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(RESULT_DIR, "best_model.pth"))
        print(f"Epoch [{epoch:02d}/{EPOCHS}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}", flush=True)

    # 用最佳模型生成混淆矩阵
    model.load_state_dict(torch.load(os.path.join(RESULT_DIR, "best_model.pth"),
                                     map_location=device))
    _, final_acc, preds, labels = evaluate(model, test_loader, criterion, device,
                                           return_preds=True)

    plot_curves(history, RESULT_DIR)
    plot_confusion_matrix(preds, labels, RESULT_DIR)

    metrics = {
        "model": "CNN (2 conv blocks)",
        "dataset": "MNIST",
        "epochs": EPOCHS,
        "best_test_accuracy": round(best_acc, 4),
        "final_test_accuracy": round(final_acc, 4),
        "device": str(device),
    }
    with open(os.path.join(RESULT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[完成] 最佳测试准确率: {best_acc:.4f}")
    print(f"[完成] 指标已保存: {os.path.join(RESULT_DIR, 'metrics.json')}")


if __name__ == "__main__":
    main()
