import torch
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA = Path(__file__).resolve().parent.parent / "data"
train = datasets.MNIST(DATA, train = True, transform = transforms.ToTensor())
print("images:", len(train))

img, label= train[0]
print("shape:", img.shape, "min:", img.min().item(), "max:", img.max().item(), "label:", label)
print("counts:", torch.bincount(train.targets).tolist())
loader = DataLoader(train, batch_size=64, shuffle = True)
xb,yb = next(iter(loader))
print("batch", xb.shape, yb.shape)

plt.imshow(img.squeeze(), cmap = "gray")
plt.title(f"(label): {label}")
plt.show()