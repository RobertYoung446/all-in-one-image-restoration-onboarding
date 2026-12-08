"""Runnable PyTorch tensor basics for image-restoration beginners."""

from __future__ import annotations

import torch


def print_section(title: str, intuition: str) -> None:
    """Print a compact section header followed by its one-line intuition."""
    print(f"\n{'=' * 72}\n{title}\n直觉：{intuition}")


def main() -> None:
    """Demonstrate the tensor operations needed to read restoration code."""
    torch.manual_seed(0)

    print_section(
        "1. 创建 Tensor，并查看 shape / dtype / device",
        "Tensor 是带有形状、数据类型和所在设备的多维数组。",
    )
    vector = torch.tensor([1.0, 2.0, 3.0])
    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    image_batch = torch.zeros((2, 3, 4, 5), dtype=torch.float32)

    print(f"vector = {vector}")
    print(
        f"matrix: shape={tuple(matrix.shape)}, "
        f"dtype={matrix.dtype}, device={matrix.device}"
    )
    print(f"image_batch 的 B×C×H×W shape = {tuple(image_batch.shape)}")

    assert matrix.shape == (3, 4)
    assert matrix.dtype == torch.float32
    assert image_batch.shape == (2, 3, 4, 5)

    print_section(
        "2. 索引与切片",
        "索引是在指定维度上取一个位置，切片是在指定维度上取一段范围。",
    )
    second_row = matrix[1]
    first_two_columns = matrix[:, :2]
    print(f"matrix =\n{matrix}")
    print(f"matrix[1]（第二行）= {second_row}")
    print(f"matrix[:, :2]（所有行的前两列）=\n{first_two_columns}")

    assert torch.equal(second_row, torch.tensor([4.0, 5.0, 6.0, 7.0]))
    assert first_two_columns.shape == (3, 2)

    print_section(
        "3. reshape 与 permute",
        "reshape 重组每个维度的大小；permute 重新排列维度的顺序。",
    )
    flat = torch.arange(24)
    reshaped = flat.reshape(2, 3, 4)
    image_hwc = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
    image_chw = image_hwc.permute(2, 0, 1)

    print(f"flat shape: {tuple(flat.shape)}")
    print(f"reshape 后 shape: {tuple(reshaped.shape)}")
    print(f"图像 HWC shape: {tuple(image_hwc.shape)}")
    print(f"permute 为 CHW 后 shape: {tuple(image_chw.shape)}")

    assert reshaped.numel() == flat.numel()
    assert image_chw.shape == (3, 2, 4)
    assert image_chw[1, 0, 2].item() == image_hwc[0, 2, 1].item()

    print_section(
        "4. Broadcast（广播）",
        "尺寸兼容时，小 Tensor 会沿缺少的方向参与运算，不必手动复制。",
    )
    image = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
    channel_mean = torch.tensor([1.0, 10.0, 100.0]).reshape(3, 1, 1)
    centered = image - channel_mean

    print(f"image shape: {tuple(image.shape)}")
    print(f"channel_mean shape: {tuple(channel_mean.shape)}")
    print(f"广播后 centered shape: {tuple(centered.shape)}")
    print(f"各通道左上角结果: {centered[:, 0, 0]}")

    assert centered.shape == image.shape
    assert torch.equal(centered[:, 0, 0], torch.tensor([-1.0, -6.0, -92.0]))

    print_section(
        "5. dtype 转换",
        "图像文件常用 uint8 存储，神经网络通常用 float32 做连续数值计算。",
    )
    pixels_uint8 = torch.tensor([0, 127, 255], dtype=torch.uint8)
    pixels_float = pixels_uint8.to(torch.float32) / 255.0
    print(f"转换前: {pixels_uint8}, dtype={pixels_uint8.dtype}")
    print(f"转换后: {pixels_float}, dtype={pixels_float.dtype}")

    assert pixels_float.dtype == torch.float32
    assert torch.isclose(pixels_float[-1], torch.tensor(1.0))

    print_section(
        "6. device 与 CPU/GPU 迁移",
        "Tensor 和模型必须位于同一设备；.to(device) 让同一份代码适配 CPU 或 GPU。",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_tensor = torch.ones((2, 3), dtype=torch.float32).to(device)
    back_on_cpu = work_tensor.cpu()

    print(f"自动选择的设备: {device}")
    print(f"迁移后的 Tensor device: {work_tensor.device}")
    print(f"调用 .cpu() 后的 device: {back_on_cpu.device}")
    if torch.cuda.is_available():
        print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
    else:
        print("本机无 CUDA GPU：已验证 CPU 路径，CUDA 分支将在 GPU 环境中自动启用。")

    assert work_tensor.device.type == device.type
    assert back_on_cpu.device.type == "cpu"

    print("\nTensor 基础检查：PASS")


if __name__ == "__main__":
    main()
