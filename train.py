"""Fit a linear model on synthetic data. Runs inside the GPU image."""

import json
from pathlib import Path

import torch


def main():
    torch.manual_seed(10)
    x = torch.randn(256, 4, device="cuda")
    y = x.sum(dim=1, keepdim=True)
    model = torch.nn.Linear(4, 1).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    losses = []
    for _ in range(30):
        loss = (model(x) - y).square().mean()
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if not losses[-1] < losses[0]:
        raise RuntimeError("Training did not reduce the loss")
    result = {
        "gpu": torch.cuda.get_device_name(),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
    }
    Path("result.json").write_text(json.dumps(result))
    print(result)


if __name__ == "__main__":
    main()
