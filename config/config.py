import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_ROOT = "data/NEU-CLS-64"
BATCH_SIZE = 32
EPOCHS = 30
LR = 0.001
NUM_CLASSES = 9
IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
