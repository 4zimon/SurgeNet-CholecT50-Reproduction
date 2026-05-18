# Surgical Triplet Recognition Reproduction and SurgeNet Transfer

This repository provides a reproduction-oriented study of surgical action triplet recognition on CholecT50. The project evaluates a public RDV/Rendezvous PyTorch baseline and explores the transfer of a SurgeNet/CAFormer surgical visual backbone to instrument-verb-target (IVT) triplet recognition.

## Overview

The repository contains:

- RDV/Rendezvous public PyTorch baseline evaluation on CholecT50.
- CholecT50 data preparation utilities for the RDV official pipeline.
- SurgeNet/CAFormer transfer experiments for 100-class IVT triplet recognition.
- A direct IVT classification head and a component-aware multi-task head.
- Training, evaluation, and monitoring scripts for Windows/PowerShell.

Dataset files and model checkpoints are not included.

## Experimental Setting

### Dataset

Experiments use CholecT50 frame-level annotations for surgical triplet recognition. The task is to predict instrument, verb, target, and IVT triplet labels from laparoscopic cholecystectomy video frames.

### Metrics

The main metric is video-wise average precision (AP), following the RDV/Rendezvous evaluation protocol:

- AP_I: instrument AP
- AP_V: verb AP
- AP_T: target AP
- AP_IV: instrument-verb AP
- AP_IT: instrument-target AP
- AP_IVT: instrument-verb-target triplet AP

## Results

### RDV/Rendezvous Public PyTorch Baseline

Using the public RDV PyTorch checkpoint and official `ivtmetrics` evaluation:

| Metric | AP (%) |
|---|---:|
| AP_I | 95.8 |
| AP_V | 80.5 |
| AP_T | 61.3 |
| AP_IV | 46.9 |
| AP_IT | 33.3 |
| AP_IVT | 22.8 |

The reproduced public PyTorch result does not exactly match the RDV paper AP_IVT of 29.9. The difference is likely related to checkpoint version, input resolution, data split, and PyTorch/TensorFlow implementation differences.

### SurgeNet Transfer Experiments

| Model | Fold 1 Test AP_IVT (%) |
|---|---:|
| SurgeNet + direct 100-class IVT head | 20.10 |
| SurgeNet + component-aware multi-task head + positive class weighting | 17.72 |
| SurgeNet + stable multi-task head without positive class weighting | 19.08 |
| RDV public PyTorch baseline | 22.77 |

The current SurgeNet single-frame transfer models do not outperform RDV on test AP_IVT. The results suggest that SurgeNet is better used as a surgical visual backbone and requires stronger downstream temporal or triplet-association modeling for robust IVT recognition.

## Repository Structure

```text
.
├── train_cholect50_surgenet.py              # Direct 100-class IVT head
├── train_cholect50_surgenet_multitask.py    # Component-aware multi-task head
├── validate_cholect50.py                    # RDV-style validation wrapper
├── run_official_rdv_reproduction.py         # Public RDV reproduction runner
├── prepare_rdv_official_format.py           # CholecT50 to RDV format conversion
├── external/rendezvous_pytorch/             # Minimal RDV PyTorch files used for evaluation
├── splits/                                  # CholecT50 fold definitions
└── *.ps1                                    # Windows PowerShell run/check scripts
```

## Usage

### RDV Public Baseline

Prepare the RDV-style data layout:

```powershell
python prepare_rdv_official_format.py
```

Run public RDV reproduction:

```powershell
python run_official_rdv_reproduction.py --case challenge_k0_on_paper_split --batch 32 --num-workers 0 --execute
```

### SurgeNet Direct IVT Head

```powershell
python train_cholect50_surgenet.py --fold 1 --epochs 50 --batch-size 16 --accum-steps 2
```

### SurgeNet Component-Aware Multi-task Head

Frozen backbone stage:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_surgenet_multitask_frozen.ps1
```

Fine-tuning stage:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_surgenet_multitask_stable_finetune.ps1
```

## Notes

- CholecT50 data must be obtained from the official dataset source.
- Model checkpoints are not redistributed in this repository.
- Reported SurgeNet results are fold-1 transfer experiments, not a full 5-fold final benchmark.
- RDV is used as a public reference baseline for CholecT50 triplet recognition.

## Future Work

- Full 5-fold evaluation.
- Per-class AP and validation/test distribution analysis.
- Temporal modeling with TCN, temporal attention, or lightweight transformers.
- Triplet-association modules and component-consistency losses.
- Downstream CVS safety assessment with appropriate datasets.
