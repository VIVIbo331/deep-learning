"""
MNIST 手写数字识别 —— 网页交互演示
===================================
用 Gradio 搭建网页界面:在画板上写数字,点击识别,实时显示结果。

运行: python src/app.py
然后在浏览器打开终端显示的地址(通常是 http://127.0.0.1:7860)
"""

import os
import sys
import numpy as np
import torch
import gradio as gr
from PIL import Image

# 让脚本能找到同目录下的 train.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import CNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "results", "best_model.pth")

# 加载训练好的模型
device = torch.device("cpu")
model = CNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("[信息] 模型加载完成")


def preprocess(image):
    """把画板图片转换为模型输入格式 (1,1,28,28)。"""
    # 兼容 dict / PIL / numpy 三种返回格式
    if isinstance(image, dict):
        image = image.get("image", image.get("composite", None))
    if isinstance(image, np.ndarray):
        img = Image.fromarray(image).convert("L").resize((28, 28))
    else:
        img = image.convert("L").resize((28, 28))
    arr = np.array(img, dtype=np.float32) / 255.0
    # MNIST 是白字黑底,画板默认黑字白底,需要反色
    arr = 1.0 - arr
    return torch.tensor(arr).unsqueeze(0).unsqueeze(0)


def recognize(image):
    """识别手写数字,返回预测结果和各类别置信度。"""
    if image is None:
        return "请先在画板上写一个数字", {}
    tensor = preprocess(image)
    with torch.no_grad():
        output = model(tensor.to(device))
        probs = torch.softmax(output, dim=1)[0].numpy()
    pred = int(probs.argmax())
    # 返回 top-3 置信度
    top_indices = np.argsort(probs)[::-1][:3]
    confidences = {str(int(i)): float(probs[i]) for i in top_indices}
    return f"识别结果: {pred}", confidences


# 构建网页界面
demo = gr.Interface(
    fn=recognize,
    inputs=gr.Sketchpad(label="在这里写一个数字 (0-9)", canvas_size=(280, 280)),
    outputs=[
        gr.Textbox(label="预测结果"),
        gr.Label(label="各类别置信度", num_top_classes=3),
    ],
    title="MNIST 手写数字识别",
    description="基于 PyTorch 卷积神经网络,测试集准确率 99.30%。在下方画板上写一个数字,点击「提交」即可识别。",
    examples=[],
    live=False,  # 点按钮才识别,避免拖拽时频繁计算
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
