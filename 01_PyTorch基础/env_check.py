"""Print the local image-restoration environment and run a tiny tensor check."""

from __future__ import annotations

import platform
import sys

import cv2
import numpy as np
import torch


def main() -> None:
    """Report versions/device information and verify basic tensor operations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"Selected device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA runtime: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA runtime: not available (expected for this local AMD-only device)")

    matrix = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    gram = matrix @ matrix.T
    print(f"Input tensor (shape={tuple(matrix.shape)}, dtype={matrix.dtype}):\n{matrix}")
    print(f"Matrix product (shape={tuple(gram.shape)}):\n{gram}")

    expected = torch.tensor([[5.0, 14.0], [14.0, 50.0]], device=device)
    assert torch.equal(gram, expected), "Tensor verification failed"
    print("Environment check: PASS")


if __name__ == "__main__":
    main()
