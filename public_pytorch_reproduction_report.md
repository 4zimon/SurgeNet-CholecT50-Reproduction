# Public PyTorch RDV Reproduction Report

Date: 2026-05-15

## Scope

This report records the reproducible baseline obtained with publicly available Rendezvous/RDV PyTorch weights on local CholecT50.

This is a **public checkpoint reproduction**, not a claim that the paper's TensorFlow v1 AP_IVT `29.9` checkpoint has been exactly reproduced.

## Data And Evaluation

```text
Dataset: E:\project\SurgeNet_Project\data\CholecT50
Prepared RDV format: .prepared\rdv_cholect50_official_format
Videos: 50
Frames: 100,863
Official code: external\rendezvous_pytorch\run.py
Metric package: ivtmetrics
Metric protocol: video-wise AP
Split: dataset_variant=cholect50, RDV paper split
Test frames: 21,251
```

## Checkpoint

```text
E:\project\SurgeNet_Project\weights\rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth
```

This checkpoint is the strongest public PyTorch checkpoint we have verified locally.

## Final Confirmation Command

```powershell
C:\Users\Today\anaconda3\envs\surgenet_stable_py311\python.exe run_official_rdv_reproduction.py --case challenge_k0_on_paper_split --batch 32 --num-workers 0 --execute
```

Runtime on local machine:

```text
6.9 min
```

Official log:

```text
external\rendezvous_pytorch\__checkpoint__\run_0\rendezvous_l8_cholectcholect50_k0_batchnorm_lowres.log
```

## Reproduced Metrics

| Metric | AP | Percent |
|---|---:|---:|
| AP_I | 0.9577 | 95.8 |
| AP_V | 0.8053 | 80.5 |
| AP_T | 0.6129 | 61.3 |
| AP_IV | 0.4685 | 46.9 |
| AP_IT | 0.3333 | 33.3 |
| AP_IVT | 0.2277 | 22.8 |

## Paper Comparison

| Method / Source | AP_I | AP_V | AP_T | AP_IV | AP_IT | AP_IVT |
|---|---:|---:|---:|---:|---:|---:|
| Rendezvous paper | 92.0 | 60.7 | 38.3 | 39.4 | 36.9 | 29.9 |
| Local public PyTorch reproduction | 95.8 | 80.5 | 61.3 | 46.9 | 33.3 | 22.8 |

Interpretation:

- Component-level AP values are high.
- AP_IVT is lower than the paper's `29.9`.
- The gap is likely checkpoint/framework related rather than a basic label or metric failure.

## Other Checked Public Weights

| Weight / Setting | AP_IVT | Comment |
|---|---:|---|
| challenge k0 lowres on paper split | 0.2277 | Best verified public PyTorch result |
| hidden RDV split lowres checkpoint | 0.1193 | README commented lowres RDV checkpoint |
| crossval k1-k5 layernorm lowres mean | 0.1073 | Official public crossval checkpoints |

## Training Diagnostics

Several local training attempts were tested to see whether the public PyTorch code could be trained back toward the paper number.

| Setup | Result | Decision |
|---|---:|---|
| lowres, no ImageNet init | best val AP_IVT about 0.095 | stopped |
| lowres, ImageNet init, default LR | best val AP_IVT 0.10332 | stopped |
| lowres, ImageNet init, official example LR | epoch 4 AP_IVT 0.01479 | stopped |
| highres, batch64, official example LR | about 3h without finishing epoch 0 | stopped |

Conclusion:

Local long training is not currently the best route. The public checkpoint baseline is more reliable for immediate research discussion.

## Reproduction Limitation

The official README reports `Rendezvous layer size 8 Proposed AP_IVT 29.9` under TensorFlow v1 baseline models. The corresponding high-resolution/TensorFlow checkpoint links appear as `[Download]` placeholders rather than public direct links.

Therefore:

```text
Public PyTorch baseline reproduced: yes, AP_IVT = 22.8.
Exact paper AP_IVT 29.9 reproduced: no, likely requires exact TensorFlow v1/high-resolution checkpoint.
```

## Research Takeaway

The main research bottleneck is not recognizing individual components. The public PyTorch checkpoint gives high AP_I/AP_V/AP_T, but AP_IVT is much lower. This suggests that **triplet association**, namely modeling the relation among instrument, verb, and target, remains the key difficulty.

Potential next directions:

1. Improve triplet association with stronger visual backbones such as SurgeNet/CAFormer or CLIP-like representations.
2. Add temporal modeling to stabilize action-target association across frames.
3. Analyze low-AP triplet classes and null verb/null target categories.
4. If focusing on SurgeNet, consider CVS safety classification or other downstream tasks better aligned with SurgeNet's design.

## Short Advisor / Outreach Summary

I reproduced a public PyTorch RDV/Rendezvous baseline on CholecT50 using the official `run.py`, official split, and `ivtmetrics` video-wise AP. The best verified public PyTorch checkpoint gives:

```text
AP_I / AP_V / AP_T / AP_IV / AP_IT / AP_IVT
= 95.8 / 80.5 / 61.3 / 46.9 / 33.3 / 22.8
```

The paper reports AP_IVT `29.9`, but the README places that result under TensorFlow v1 baseline models, while the exact TensorFlow/high-resolution checkpoint does not appear to have a public direct link. Thus, the public PyTorch baseline is reproducible, but the exact paper checkpoint likely differs.

This gives a useful research starting point: component detection is strong, while triplet association remains the bottleneck. I plan to analyze low-performing triplet classes and explore stronger backbones, VLM/CLIP-style features, temporal modeling, or CVS safety assessment as follow-up directions.
