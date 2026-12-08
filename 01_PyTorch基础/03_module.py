"""Runnable nn.Module basics for image-restoration beginners."""

from __future__ import annotations

import torch
from torch import nn


def print_section(title: str, intuition: str) -> None:
    """Print a compact section header followed by its one-line intuition."""
    print(f"\n{'=' * 72}\n{title}\n直觉：{intuition}")


class LinearRegression(nn.Module):
    """Map one input feature to one output with y = wx + b."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Describe how an input tensor flows through this model."""
        return self.linear(x)


class TwoLayerMLP(nn.Module):
    """A two-layer multilayer perceptron with one nonlinear activation."""

    def __init__(self, hidden_features: int = 8) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TinyConvBlock(nn.Module):
    """Keep an RGB image's BCHW shape while transforming its features."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 3, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def main() -> None:
    """Create three small modules and verify their parameters and shapes."""
    torch.manual_seed(0)

    print_section(
        "1. nn.Module、__init__ 与 forward",
        "__init__ 注册模型层，forward 描述输入经过这些层后如何得到输出。",
    )
    x = torch.tensor([[-1.0], [0.0], [1.0], [2.0]])
    linear_model = LinearRegression()
    linear_output = linear_model(x)

    print(f"输入 shape: {tuple(x.shape)}")
    print(f"线性回归输出 shape: {tuple(linear_output.shape)}")
    print("调用 model(x) 会自动执行 forward，并保留 nn.Module 的完整机制。")

    assert linear_output.shape == (4, 1)

    print_section(
        "2. 两层 MLP 与非线性激活",
        "两层 Linear 之间加入 ReLU，模型才不只是两个线性变换的合并。",
    )
    mlp = TwoLayerMLP(hidden_features=8)
    mlp_output = mlp(x)

    print(f"MLP 输入 shape: {tuple(x.shape)}")
    print(f"MLP 输出 shape: {tuple(mlp_output.shape)}")
    print(f"MLP 结构:\n{mlp}")

    assert mlp_output.shape == (4, 1)

    print_section(
        "3. Conv2d 与图像张量",
        "Conv2d 接收 BCHW 图像；padding=1 让 3×3 卷积保持空间尺寸不变。",
    )
    image_batch = torch.randn(2, 3, 16, 16)
    conv_block = TinyConvBlock()
    restored_like = conv_block(image_batch)

    print(f"卷积输入 BCHW shape: {tuple(image_batch.shape)}")
    print(f"卷积输出 BCHW shape: {tuple(restored_like.shape)}")

    assert restored_like.shape == image_batch.shape

    print_section(
        "4. parameters 与 named_parameters",
        "模型参数是需要通过梯度学习的权重和偏置，优化器会持有这些参数。",
    )
    total_parameters = 0
    for name, parameter in mlp.named_parameters():
        count = parameter.numel()
        total_parameters += count
        print(
            f"{name}: shape={tuple(parameter.shape)}, "
            f"requires_grad={parameter.requires_grad}, 元素数={count}"
        )

    parameter_list = list(mlp.parameters())
    print(f"MLP 参数张量数量: {len(parameter_list)}")
    print(f"MLP 可学习标量总数: {total_parameters}")

    assert len(parameter_list) == 4
    assert total_parameters == 25
    assert all(parameter.requires_grad for parameter in parameter_list)

    print("\nnn.Module 基础检查：PASS")


if __name__ == "__main__":
    main()
