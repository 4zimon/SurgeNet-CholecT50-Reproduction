# Strict RDV Official `run.py` Results

This file records the results obtained with the official Rendezvous PyTorch `run.py` pipeline, official `dataloader.py` splits, and official `ivtmetrics`.

## Environment Fixes Needed

The official PyTorch code was originally written for older package versions and Linux-style dataloading. The following compatibility fixes were applied:

- `external/rendezvous_pytorch/dataloader.py`: replaced deprecated `np.int` with built-in `int`.
- `external/rendezvous_pytorch/run.py`: added `--num_workers`; default is `0` for stable Windows execution.
- `prepare_rdv_official_format.py`: converted local CholecT50 JSON labels into the txt layout expected by official RDV code.

These fixes do not change the model architecture, weights, split definitions, or metric formulas.

## Data Preparation

Command:

```powershell
conda run -n surgenet_stable_py311 python prepare_rdv_official_format.py
```

Output:

```text
Prepared: .prepared\rdv_cholect50_official_format
Videos: 50
Frames: 100863
```

Official RDV `cholect50` paper split loaded by `dataloader.py`:

```text
Train frames: 72815
Val frames: 6797
Test frames: 21251
Test videos: VID06, VID51, VID10, VID73, VID14, VID74, VID32, VID80, VID42, VID111
```

## Official `run.py` Results

### A. Challenge checkpoint evaluated on RDV paper split

Checkpoint:

```text
E:\project\SurgeNet_Project\weights\rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth
```

Command:

```powershell
cd external\rendezvous_pytorch
conda run -n surgenet_stable_py311 python run.py --test --dataset_variant cholect50 --data_dir ..\..\.prepared\rdv_cholect50_official_format --test_ckpt E:\project\SurgeNet_Project\weights\rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth --batch 32 --num_workers 0
```

Result:

| Metric | AP |
|---|---:|
| AP_I | 0.9577 |
| AP_V | 0.8053 |
| AP_T | 0.6129 |
| AP_IV | 0.4685 |
| AP_IT | 0.3333 |
| AP_IVT | 0.2277 |

### B. Challenge checkpoint evaluated on challenge split

Command:

```powershell
cd external\rendezvous_pytorch
conda run -n surgenet_stable_py311 python run.py --test --dataset_variant cholect50-challenge --data_dir ..\..\.prepared\rdv_cholect50_official_format --test_ckpt E:\project\SurgeNet_Project\weights\rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth --batch 32 --num_workers 0
```

Result:

| Metric | AP |
|---|---:|
| AP_I | 0.7786 |
| AP_V | 0.4637 |
| AP_T | 0.2936 |
| AP_IV | 0.2174 |
| AP_IT | 0.1611 |
| AP_IVT | 0.0919 |

### C. Official hidden RDV split low-res checkpoint evaluated on RDV paper split

Checkpoint downloaded from the commented official README model-zoo link:

```text
E:\project\SurgeNet_Project\weights\rendezvous_l8_cholect50_batchnorm_lowres.pth
```

Command:

```powershell
cd external\rendezvous_pytorch
conda run -n surgenet_stable_py311 python run.py --test --dataset_variant cholect50 --data_dir ..\..\.prepared\rdv_cholect50_official_format --test_ckpt E:\project\SurgeNet_Project\weights\rendezvous_l8_cholect50_batchnorm_lowres.pth --batch 32 --num_workers 0
```

Result:

| Metric | AP |
|---|---:|
| AP_I | 0.8819 |
| AP_V | 0.5834 |
| AP_T | 0.3287 |
| AP_IV | 0.2788 |
| AP_IT | 0.1897 |
| AP_IVT | 0.1193 |

### D. Official CholecT50 crossval layernorm checkpoints

Commands were run through:

```powershell
conda run -n surgenet_stable_py311 python run_official_rdv_reproduction.py --case crossval_k1 --case crossval_k2 --case crossval_k3 --case crossval_k4 --case crossval_k5 --execute
```

Each fold used:

```text
dataset_variant: cholect50-crossval
kfold: 1..5
normalization: layernorm (--use_ln)
weights: official CAMMA/S3 crossval k1-k5 PyTorch checkpoints
```

Per-fold results:

| Fold | AP_I | AP_V | AP_T | AP_IV | AP_IT | AP_IVT |
|---:|---:|---:|---:|---:|---:|---:|
| k1 | 0.8577 | 0.5900 | 0.3448 | 0.2596 | 0.1830 | 0.1134 |
| k2 | 0.8222 | 0.5356 | 0.3307 | 0.2444 | 0.1779 | 0.1085 |
| k3 | 0.8777 | 0.5713 | 0.3438 | 0.2781 | 0.1876 | 0.1175 |
| k4 | 0.8617 | 0.5536 | 0.2921 | 0.2518 | 0.1617 | 0.0995 |
| k5 | 0.8363 | 0.5475 | 0.3029 | 0.2517 | 0.1569 | 0.0975 |
| mean | 0.8511 | 0.5596 | 0.3229 | 0.2571 | 0.1734 | 0.1073 |

## Paper Target

Rendezvous paper table:

| Metric | AP |
|---|---:|
| AP_I | 0.920 |
| AP_V | 0.607 |
| AP_T | 0.383 |
| AP_IV | 0.394 |
| AP_IT | 0.369 |
| AP_IVT | 0.299 |

## Interpretation

The official PyTorch pipeline now runs end to end. However, the available PyTorch checkpoints tested here do not reproduce the paper AP_IVT of 0.299:

- Best AP_IVT so far: 0.2277, using the challenge checkpoint on the RDV paper split.
- The hidden RDV split low-res checkpoint gives AP_IVT 0.1193, which is much lower.
- The challenge checkpoint on the challenge split gives AP_IVT 0.0919.
- The official CholecT50 crossval k1-k5 PyTorch checkpoints average AP_IVT 0.1073.

Therefore the current bottleneck is not code execution. The bottleneck is identifying the exact checkpoint/framework/split combination corresponding to the paper table.

The README baseline-model table suggests the AP_IVT 29.9 model may correspond to the original TensorFlow v1 baseline release, while the PyTorch model zoo entry is incomplete/commented for the RDV split. This should be reported as a reproduction limitation unless the exact paper checkpoint is obtained.

## Next Action

1. If strict paper-number reproduction is required, the remaining path is official training from the RDV paper split, or obtaining the exact TensorFlow/PyTorch checkpoint that produced AP_IVT 29.9.
2. Do not claim the paper table is fully reproduced yet.
