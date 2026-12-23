"""Quick checks for stage 2.

python check.py 2     check one piece
python check.py       check pieces 2 to 5
"""
import copy
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

import stage2_train as s


def need(ok, message):
    if not ok:
        raise AssertionError(message)


def fake_loader(n, batch_size):
    """Random images and labels, so the checks take no time."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, 1, 28, 28, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def tiny_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))


def check_loaders():
    out = s.get_loaders(batch_size=64)
    need(isinstance(out, tuple) and len(out) == 2, "return two things: train_loader, test_loader")
    train, test = out
    need(isinstance(train, DataLoader) and isinstance(test, DataLoader), "both should be DataLoaders, not datasets")
    need(len(train.dataset) == 60000, f"train has {len(train.dataset)} images, expected 60000")
    need(len(test.dataset) == 10000, f"test has {len(test.dataset)} images, expected 10000. Which MNIST split is it?")
    x, y = next(iter(train))
    need(tuple(x.shape) == (64, 1, 28, 28), f"train batch is {tuple(x.shape)}, expected (64, 1, 28, 28)")
    need(isinstance(train.sampler, RandomSampler), "the training images should come in a new order each epoch")
    need(not isinstance(test.sampler, RandomSampler), "the test loader does not need shuffling")
    return f"{len(train)} train batches, {len(test)} test batches"


def check_model():
    torch.manual_seed(0)
    model = s.SimpleNet().eval()
    x = torch.rand(64, 1, 28, 28)
    out = model(x)
    need(out is not None, "forward returned None. Did you forget return?")
    need(tuple(out.shape) == (64, 10), f"output is {tuple(out.shape)}, expected (64, 10)")
    sums_to_one = torch.allclose(out.sum(1), torch.ones(64), atol=1e-4)
    need(not (sums_to_one and (out >= 0).all()), "return raw scores. CrossEntropyLoss does the softmax itself")
    need((out < 0).any(), "no score is ever negative. Is there a ReLU after the last layer? Scores must be free to go below 0")
    a, b, zero = x[:8], x[8:16], torch.zeros(8, 1, 28, 28)
    bend = model(a + b) - model(a) - model(b) + model(zero)
    need(bend.abs().max() > 1e-4, "the net is one straight line. What goes between two Linear layers?")
    return f"{sum(p.numel() for p in model.parameters()):,} weights"


def check_train():
    loader, loss_fn = fake_loader(256, 64), nn.CrossEntropyLoss()
    mine = tiny_model()
    start, ref = copy.deepcopy(mine), copy.deepcopy(mine)
    got = s.train_one_epoch(mine, loader, loss_fn, torch.optim.SGD(mine.parameters(), lr=0.1))

    opt, losses = torch.optim.SGD(ref.parameters(), lr=0.1), []
    for x, y in loader:
        loss = loss_fn(ref(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    need(not torch.equal(mine[1].weight, start[1].weight), "the weights never changed. Which line updates them?")
    need(torch.allclose(mine[1].weight, ref[1].weight, atol=1e-5),
         "the weights moved, but not to the right place. Check all five lines, their order, and that every batch is used")
    need(got is not None, "return the average loss")
    need(abs(float(got) - sum(losses) / len(losses)) < 1e-3,
         f"returned {float(got):.4f}, but the average batch loss is {sum(losses) / len(losses):.4f}")
    return f"average loss {float(got):.4f}"


def check_evaluate():
    loader, model = fake_loader(1000, 64), tiny_model()
    before, seen = copy.deepcopy(model.state_dict()), []
    model.train()
    model.register_forward_hook(lambda m, i, o: seen.append((m.training, o.requires_grad)))
    got = s.evaluate(model, loader)
    need(got is not None, "return the accuracy")
    need(seen and not any(t for t, _ in seen), "switch the model to evaluation mode first")
    need(not any(g for _, g in seen), "turn gradient tracking off while testing")
    need(all(torch.equal(before[k], v) for k, v in model.state_dict().items()), "testing changed the weights")
    with torch.no_grad():
        right = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    need(abs(float(got) - right / 1000) < 1e-6,
         f"returned {float(got):.5f}, expected {right / 1000:.5f} (correct images / all images)")
    return f"accuracy {float(got):.3f} on random noise"


CHECKS = {"2": ("loaders", check_loaders), "3": ("model", check_model),
          "4": ("training", check_train), "5": ("evaluate", check_evaluate)}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(CHECKS)
    failed = False
    for key in wanted:
        if key not in CHECKS:
            sys.exit(f"no check called {key}. Pick from {', '.join(CHECKS)}")
        name, check = CHECKS[key]
        try:
            print(f"PASS  piece {key} {name}: {check()}")
        except NotImplementedError:
            failed = True
            print(f"TODO  piece {key} {name}")
        except AssertionError as e:
            failed = True
            print(f"FAIL  piece {key} {name}: {e}")
    sys.exit(failed)
