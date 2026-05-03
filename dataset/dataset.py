from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from config.config import *

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

def get_dataloaders():
    dataset = datasets.ImageFolder(
        root=DATA_ROOT,
        transform=get_transform()
    )

    total = len(dataset)
    train_n = int(0.7 * total)
    val_n = int(0.1 * total)
    test_n = total - train_n - val_n

    train_ds, val_ds, test_ds = random_split(dataset, [train_n, val_n, test_n])

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader, dataset.classes
