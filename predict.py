"""
模型推理演示
=============
加载训练好的最佳模型,对 MNIST 测试集图片做预测并可视化。

运行: python src/predict.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import CNN, DATA_PATH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "results", "best_model.pth")


def load_model(device):
    """加载最佳模型权重。"""
    model = CNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATA_PATH) as f:
        x_test, y_test = f["x_test"], f["y_test"]

    model = load_model(device)
    indices = [0, 1, 2, 3, 4, 5, 6, 7]  # 挑前 8 张展示
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    print("[预测结果]")
    for ax, idx in zip(axes.ravel(), indices):
        image = torch.tensor(x_test[idx], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
        with torch.no_grad():
            output = model(image.to(device))
            pred = output.argmax(1).item()
        ax.imshow(x_test[idx], cmap="gray")
        mark = "OK" if pred == y_test[idx] else "NG"
        ax.set_title(f"{mark} true:{y_test[idx]} pred:{pred}", fontsize=10)
        ax.axis("off")
        print(f"  #{idx}: 真实={y_test[idx]} 预测={pred} "
              f"{'正确' if pred == y_test[idx] else '错误'}")

    fig.tight_layout()
    out = os.path.join(ROOT, "results", "prediction_samples.png")
    fig.savefig(out, dpi=150)
    print(f"[完成] 预测可视化已保存: {out}")


if __name__ == "__main__":
    main()
