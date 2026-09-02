# Local Environment Report

- Date: 2026-09-02
- Workspace: `C:\Users\ThinkBook\Desktop\AllinOne`
- Conda environment: `ir-basics`
- Decision: CPU PyTorch for local study and smoke tests
- Verification status: PASS

## 1. Host audit

| Item | Observed value |
|---|---|
| OS | Microsoft Windows 11 Home, 64-bit, build 10.0.26200 |
| CPU | AMD Ryzen 7 8845H, 8 cores / 16 logical processors |
| Memory | 27.8 GB |
| Display adapter | AMD Radeon 780M Graphics |
| NVIDIA GPU / `nvidia-smi` | Not present |
| Free space on C: before setup | Approximately 40.0 GB |
| Git | 2.53.0 |
| GitHub CLI | 2.97.0, authenticated |

The machine has no NVIDIA CUDA device. CPU PyTorch is therefore the simplest reproducible choice for Week 1 fundamentals and small DnCNN smoke tests. Formal PromptIR training and ablation remain assigned to a ModelScope NVIDIA GPU in later weeks.

## 2. Environment installation

Miniforge 26.5.3 was installed for the current Windows user. The environment was created from conda-forge with strict channel priority:

```powershell
winget install --id CondaForge.Miniforge3 --exact --scope user --silent `
  --accept-source-agreements --accept-package-agreements --disable-interactivity

conda create -n ir-basics -c conda-forge --strict-channel-priority `
  python=3.10 pytorch torchvision numpy opencv matplotlib scikit-image `
  tqdm pyyaml tensorboard -y

conda init powershell
```

Close and reopen PowerShell after `conda init`, then use:

```powershell
conda activate ir-basics
python 01_pytorch_basics/env_check.py
```

The portable, intent-level dependency specification is stored in `environment.yml`. It intentionally omits the machine-specific Conda prefix.

## 3. Verified package versions

| Package | Version |
|---|---:|
| Python | 3.10.21 |
| PyTorch | 2.12.0 (`cpu_mkl`) |
| torchvision | 0.27.1 (CPU build) |
| OpenCV | 5.0.0 |
| NumPy | 2.2.6 |
| Matplotlib | 3.10.9 |
| scikit-image | 0.25.2 |
| tqdm | 4.70.0 |
| PyYAML | 6.0.3 |
| TensorBoard | 2.20.0 |

All listed libraries imported successfully in the `ir-basics` environment.

## 4. Tensor/device verification

Command:

```powershell
conda run -n ir-basics python 01_pytorch_basics/env_check.py
```

Observed result:

```text
Selected device: cpu
CUDA available: False
Input tensor shape: (2, 3)
Matrix product shape: (2, 2)
Environment check: PASS
```

The script verifies the exact matrix product with an assertion, so a printed PASS confirms that imports, tensor creation, reshape, device placement, and matrix multiplication all worked.

## 5. What to observe

- `shape` describes tensor dimensions; the sample changes from `2×3` to a `2×2` Gram matrix.
- `dtype=torch.float32` is the standard starting point for image restoration models.
- `device=cpu` is expected on this machine; `CUDA available: False` is not an error.
- Run commands only after the shell prompt shows `(ir-basics)`, or use `conda run -n ir-basics ...` explicitly.

## 6. Common failure diagnosis

- `conda` is not recognized: open a new PowerShell window after initialization, or run `C:\Users\ThinkBook\miniforge3\Scripts\conda.exe` directly.
- `ModuleNotFoundError`: confirm `conda info --envs` and activate `ir-basics`; do not install into the unrelated system Python.
- `torch.cuda.is_available()` is false: expected locally because there is no NVIDIA CUDA GPU.
- Package solve/download failure: retry on a stable network before changing versions or channels.
- PromptIR later rejects these modern versions: create a separate `promptir` environment based on the upstream repository; do not downgrade `ir-basics` in place.

## 7. Known constraints

- Local formal PromptIR GPU training is unavailable; use ModelScope in Week 3/4.
- Miniforge also detected an older `C:\Users\ThinkBook\miniconda3` directory that was not on PATH. This project uses the newly verified `C:\Users\ThinkBook\miniforge3\envs\ir-basics` environment to avoid ambiguity.
- The exact resolved package set is newer than some historical image-restoration repositories. Compatibility-sensitive upstream projects must use their own audited environment.
