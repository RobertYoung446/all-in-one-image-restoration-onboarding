# All-in-One Image Restoration Onboarding

> A four-week research onboarding workspace: from PyTorch fundamentals to PromptIR reproduction and controlled ablation.

## 1. Project Goal

Build a reproducible foundation for All-in-One image restoration, then progress from a minimal DnCNN denoising loop to PromptIR inference, evaluation, source tracing, and prompt-injection ablation.

## 2. Current Status

| Stage | Status | Evidence |
|---|---|---|
| Workspace and environment | Complete | `environment.yml`, `env_report.md` |
| PyTorch basics | Not started | `01_pytorch_basics/` |
| DnCNN closed loop | Not started | `02_mini_dncnn/` |
| PromptIR reproduction | Not started | `04_promptir/` |
| Prompt-layer ablation | Not started | `05_experiments/` |

## 3. Roadmap

```text
PyTorch Basics
    -> Image I/O and PSNR/SSIM
    -> DnCNN Mini Project
    -> Restormer / AirNet / PromptIR Paper-Code Mapping
    -> PromptIR Reproduction
    -> Prompt Injection Ablation
    -> Open-world and Mixed-Degradation Questions
```

## 4. Environment

The local development environment is named `ir-basics` and uses Python 3.10 with CPU PyTorch. Exact versions and verification results are recorded in `env_report.md`.

```powershell
conda activate ir-basics
python 01_pytorch_basics/env_check.py
```

## 5. Reproduction Status

No model result has been produced yet. Reproduction metrics will be added only after a run is traceable to a configuration, checkpoint, environment, and Git commit.

## 6. Experiment Results

No completed experiments yet. Planned experiments will be registered under `05_experiments/` without fabricated placeholder metrics.

## 7. Weekly Progress

### Week 1

- [x] Reproducible Conda and CPU PyTorch environment
- [ ] Tensor, autograd, module, and training-loop demonstrations
- [ ] Image I/O and PSNR/SSIM validation
- [ ] First DnCNN smoke test

## 8. Reproducibility

Every formal experiment should record its experiment ID, Git commit, configuration, environment, device, seed, checkpoint, and result directory. Large datasets and checkpoints are kept outside ordinary Git history.

## 9. Repository Policy / Upstream Attribution

- Datasets, model weights, credentials, large logs, and local/internal reference materials are excluded from Git.
- Third-party source code must retain its license and upstream attribution. Prefer an upstream link, fork, submodule, or a small project-owned adapter/patch over republishing a full repository.
- Paper-reported metrics and locally reproduced metrics must always be presented separately.
- Public visibility requires a separate security, privacy, and license review.
