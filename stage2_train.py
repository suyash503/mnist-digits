import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
def get_loaders(batch_size=64):
    """Piece 2: return (train_loader, test_loader)."""
    train =     datasets.MNIST(DATA, train = True, transform=transforms.ToTensor())
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    test = datasets.MNIST(DATA, train=False, transform=transforms.ToTensor())
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


class SimpleNet(nn.Module):
    """Piece 3: [batch, 1, 28, 28] in, [batch, 10] scores out."""

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(784, 128)
        self.layer2  = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.flatten(x)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

def train_one_epoch(model, loader, loss_fn, optimizer):
    """Piece 4: one pass over the loader. Return the average batch loss."""
    raise NotImplementedError("piece 4")


def evaluate(model, loader):
    """Piece 5: return accuracy from 0 to 1. Must not change the model."""
    raise NotImplementedError("piece 5")


def main():
    """Piece 6: put the pieces together and train."""
    raise NotImplementedError("piece 6")


if __name__ == "__main__":
    main()
