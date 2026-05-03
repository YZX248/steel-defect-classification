import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import json

from config.config import *
from dataset.dataset import get_dataloaders
from models.model import build_model

# ================== 训练一个epoch ==================
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for x, y in tqdm(loader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        outputs = model(x)
        loss = criterion(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / len(loader), correct / total

# ================== 评估 ==================
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)

    return correct / total

# ================== 主流程 ==================
def main():
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    print("✅ 数据集加载完成，类别：", classes)

    # ================== 【你只改这里】 ==================
    model_name = "resnet18"       # resnet18 / vgg16 / mobilenetv2
    optimizer_name = "sgd"       # adam  /  sgd   <--- 切换优化器！
    # ===================================================

    # 构建模型
    model = build_model(model_name=model_name)
    criterion = nn.CrossEntropyLoss()

    # 优化器选择
    if optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=LR)
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    else:
        raise ValueError("优化器只能填 adam 或 sgd")

    # 保存每一轮日志
    epoch_logs = []

    # 训练
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_acc = evaluate(model, val_loader)

        log_str = f"Epoch {epoch+1:2d} | Loss {train_loss:.3f} | Train {train_acc:.1%} | Val {val_acc:.1%}"
        print(log_str)
        epoch_logs.append(log_str)

    # 最终测试
    test_acc = evaluate(model, test_loader)
    print(f"\n🎉 训练完成！测试集准确率: {test_acc:.2%}")

    # ================== 保存JSON ==================
    os.makedirs("results", exist_ok=True)
    save_path = f"results/{model_name}_{optimizer_name}.json"

    result = {
        "model": model_name,
        "optimizer": optimizer_name,
        "test_accuracy": f"{test_acc:.2%}",
        "epoch_logs": epoch_logs
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"✅ 结果已保存到：{save_path}")

if __name__ == "__main__":
    main()