"""Runnable PyTorch autograd basics for image-restoration beginners."""

from __future__ import annotations

import torch


def print_section(title: str, intuition: str) -> None:
    """Print a compact section header followed by its one-line intuition."""
    print(f"\n{'=' * 72}\n{title}\n直觉：{intuition}")


def main() -> None:
    """Build a scalar computation graph and verify its gradients."""
    print_section(
        "1. requires_grad 与计算图",
        "requires_grad=True 会让 PyTorch 记录后续运算，以便反向计算梯度。",
    )
    x = torch.tensor(2.0, requires_grad=True)
    y = x**2 + 3 * x

    print(f"x = {x.item()}, requires_grad={x.requires_grad}, is_leaf={x.is_leaf}")
    print(f"y = x² + 3x = {y.item()}")
    print(f"y.requires_grad={y.requires_grad}, y.grad_fn={y.grad_fn}")

    assert x.is_leaf
    assert y.requires_grad
    assert y.grad_fn is not None

    print_section(
        "2. backward 与 grad",
        "backward() 从结果沿计算图反向传播，叶子 Tensor 的梯度保存在 .grad 中。",
    )
    y.backward()

    expected_grad = 2 * x.item() + 3
    print("手算：dy/dx = 2x + 3")
    print(f"x=2 时，预期梯度={expected_grad}")
    print(f"PyTorch 得到 x.grad={x.grad.item()}")

    assert torch.isclose(x.grad, torch.tensor(7.0))

    print_section(
        "3. 梯度默认累积",
        "每次 backward() 得到的新梯度会加到旧梯度上，所以训练前需要清零梯度。",
    )
    x.grad.zero_()
    square = x**2
    square.backward()
    grad_after_square = x.grad.item()

    linear = 3 * x
    linear.backward()
    grad_after_accumulation = x.grad.item()

    print(f"清零后，对 x² 反向传播：x.grad={grad_after_square}")
    print(f"再对 3x 反向传播，梯度累积：x.grad={grad_after_accumulation}")

    assert grad_after_square == 4.0
    assert grad_after_accumulation == 7.0

    print_section(
        "4. no_grad 与 detach",
        "验证或推理不需要更新参数时，可以停止记录计算图以减少开销。",
    )
    with torch.no_grad():
        prediction = x * 10
    detached = x.detach()

    print(f"no_grad 中的结果 requires_grad={prediction.requires_grad}")
    print(f"detach 后 requires_grad={detached.requires_grad}")

    assert not prediction.requires_grad
    assert not detached.requires_grad

    print("\nAutograd 基础检查：PASS")


if __name__ == "__main__":
    main()
