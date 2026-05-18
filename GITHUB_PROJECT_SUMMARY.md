# Surgical Triplet Recognition Reproduction and SurgeNet Transfer

This repository contains a reproduction-oriented study of surgical action triplet recognition on CholecT50. It includes:

- RDV/Rendezvous public PyTorch baseline evaluation.
- SurgeNet/CAFormer backbone transfer to CholecT50 IVT triplet recognition.
- Direct 100-class IVT head and component-aware multi-task head experiments.
- Training/evaluation scripts and experiment notes.

## Main Results

### RDV/Rendezvous Public PyTorch Baseline

Using the public RDV PyTorch checkpoint and official `ivtmetrics` video-wise AP evaluation:

| Metric | AP |
|---|---:|
| AP_I | 95.8 |
| AP_V | 80.5 |
| AP_T | 61.3 |
| AP_IV | 46.9 |
| AP_IT | 33.3 |
| AP_IVT | 22.8 |

The reproduced public PyTorch result differs from the Rendezvous paper AP_IVT of 29.9, likely due to checkpoint version, input resolution, split, and PyTorch/TensorFlow implementation differences.

### SurgeNet Transfer Experiments

| Model | Fold 1 Test AP_IVT |
|---|---:|
| SurgeNet + direct 100-class IVT head | 20.10 |
| SurgeNet + component-aware multi-task head + pos_weight | 17.72 |
| SurgeNet + stable multi-task head without pos_weight | 19.08 |
| RDV public PyTorch baseline | 22.77 |

The current SurgeNet static transfer experiments do not outperform RDV on test AP_IVT. However, the experiments show that SurgeNet can be transferred to CholecT50 triplet recognition and that validation performance benefits from structure-aware multi-task modeling.

## Key Finding

RDV remains a stronger dedicated CholecT50 triplet recognition baseline. SurgeNet is better viewed as a surgical visual backbone that requires stronger downstream temporal modeling or triplet-association modules for robust IVT recognition.

## Suggested Next Steps

- Add temporal modeling, such as TCN, temporal attention, or a lightweight transformer.
- Analyze per-class AP and validation/test distribution shifts.
- Evaluate full 5-fold performance.
- Explore CVS safety assessment as a downstream SurgeNet task.

## Not Included

This repository should not include:

- CholecT50 dataset files.
- Model checkpoints or downloaded weights.
- Large logs and generated prediction files.
- Personal paths or private notes.
