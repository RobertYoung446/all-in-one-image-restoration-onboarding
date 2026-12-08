"""A minimal, fully verified PyTorch training loop on synthetic data."""

from __future__ import annotations

import torch
from torch import nn


class LinearRegression(nn.Module):
    """Learn the weight and bias in a one-dimensional linear relation."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def main() -> None:
    """Train y = 3x + 0.5 and verify that optimization succeeds."""
    torch.manual_seed(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.linspace(-1.0, 1.0, steps=64).reshape(-1, 1).to(device)
    target = (3.0 * x + 0.5).to(device)

    model = LinearRegression().to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with torch.no_grad():
        initial_loss = loss_fn(model(x), target).item()

    print("最小训练循环：optimizer.zero_grad → forward → loss → backward → step")
    print(f"device={device}, x shape={tuple(x.shape)}, target shape={tuple(target.shape)}")
    print(f"初始 loss: {initial_loss:.6f}")

    model.train()
    epochs = 150
    report_epochs = {1, 10, 50, 100, epochs}

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        prediction = model(x)
        loss = loss_fn(prediction, target)
        loss.backward()
        optimizer.step()

        if epoch in report_epochs:
            print(f"epoch={epoch:3d}, loss={loss.item():.8f}")

    model.eval()
    with torch.no_grad():
        eval_prediction = model(x)
        final_loss = loss_fn(eval_prediction, target).item()

    learned_weight = model.linear.weight.item()
    learned_bias = model.linear.bias.item()

    print(f"最终 loss: {final_loss:.8f}")
    print(f"学到的关系: y = {learned_weight:.4f}x + {learned_bias:.4f}")
    print(f"model.training={model.training}")
    print(f"评估输出 requires_grad={eval_prediction.requires_grad}")
    print("说明：eval() 切换层的行为；no_grad() 停止记录梯度，二者职责不同。")

    assert final_loss < initial_loss * 0.01
    assert abs(learned_weight - 3.0) < 0.01
    assert abs(learned_bias - 0.5) < 0.01
    assert not model.training
    assert not eval_prediction.requires_grad

    print("\n最小训练循环检查：PASS")


if __name__ == "__main__":
    main()
