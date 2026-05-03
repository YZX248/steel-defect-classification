# README.md
# 钢材表面缺陷分类实验 

## 项目结构
```
computer_vision_2_1/
├── config/
│   └── config.py           # 超参数配置
├── data/
│   └── NEU-CLS-64/         # 数据集
├── dataset/
│   └── dataset.py          # 数据加载与划分
├── models/
│   └── model.py            # 模型定义
├── results/                # 训练日志JSON
├── image/
│   └── plot_comparison.py  # 绘图脚本
├── utils/
├── requirements.txt
└── train.py                # 训练主程序
```

## 0. 初始环境配置
**Python 版本要求：3.8 ~ 3.11**

### 创建虚拟环境（推荐）
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

## 1. 安装项目依赖
```bash
pip install -r requirements.txt
```

**requirements.txt 内容（如无该文件可手动创建）**
```
torch>=2.0.0
torchvision>=0.15.0
matplotlib>=3.7.0
numpy>=1.24.0
Pillow>=9.0.0
```

## 2. 数据集准备
数据集名称：NEU-CLS 钢材表面缺陷数据集
官方下载页面：
http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm

将下载后的 NEU-CLS-64 数据集解压，按类别分文件夹放入 data/NEU-CLS-64/ 目录下，结构如下：
```
data/NEU-CLS-64/
  ├── cr/
  ├── gg/
  ├── in/
  ├── pa/
  ├── ps/
  ├── rp/
  ├── rs/
  ├── sc/
  └── sp/
```

## 3. 训练模型
修改 `config/config.py` 设置参数：
- model: resnet18/mobilenetv2/vgg16
- lr: 0.001
- batch_size: 32
- optimizer: adam/sgd

运行训练：
```bash
python train.py
```
日志自动保存至 `results/`。

## 4. 生成对比图表
```bash
cd image
python plot_comparison.py
```
图表自动保存至 `image/`。

## 5. 最优复现配置
```
model: resnet18
optimizer: adam
lr: 0.001
batch_size: 32
epochs: 30
```
运行 `train.py` 即可复现最优结果。