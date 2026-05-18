# CholecT50/Rendezvous and SurgeNet Reproduction Status

This project currently has a working CholecT50 triplet-recognition evaluation
path using the official CAMMA Rendezvous checkpoint. For Rendezvous, report the
RDV-style video-wise metrics below as the main result. The pooled-frame number is
kept only as a debugging/reference number.

Important: this is not yet a strict reproduction of the SurgeNetXL paper. The
SurgeNetXL paper evaluates the released SurgeNet/SurgeNetXL backbones by
fine-tuning them on downstream tasks such as CholecSeg8k semantic segmentation,
phase recognition, and CVS classification. It does not report a direct
CholecT50 100-triplet recognition result using the released backbone alone.

## Correct Entrypoint

## Route A: Rendezvous Baseline

Run the full CholecT50 dataset with the Rendezvous checkpoint:

```powershell
conda run -n surgenet_stable_py311 python validate_cholect50.py
```

Run the challenge-validation subset only:

```powershell
conda run -n surgenet_stable_py311 python validate_cholect50.py --dataset challenge-val
```

Run VID68 only from the full CholecT50 dataset:

```powershell
conda run -n surgenet_stable_py311 python validate_cholect50.py --video VID68 --limit 100 --batch-size 16
```

## Route B: SurgeNet Backbone Training on CholecT50

This is the strict reproduction direction for running SurgeNet on CholecT50:
initialize the CAFormer backbone from the SurgeNet checkpoint, train a 100-class
multilabel triplet head, and evaluate by official CholecT50 5-fold split.

Smoke-test one fold with a tiny frame limit:

```powershell
conda run -n surgenet_stable_py311 python train_cholect50_surgenet.py --fold 1 --epochs 1 --batch-size 4 --limit-per-video 4 --freeze-backbone
```

Train one full fold with the backbone frozen:

```powershell
conda run -n surgenet_stable_py311 python train_cholect50_surgenet.py --fold 1 --epochs 50 --batch-size 32 --freeze-backbone
```

Fine-tune one full fold:

```powershell
conda run -n surgenet_stable_py311 python train_cholect50_surgenet.py --fold 1 --epochs 50 --batch-size 16 --accum-steps 2
```

Repeat `--fold 1` through `--fold 5` for official 5-fold reporting.

## Model

The current CholecT50 triplet-recognition smoke-test model is the CAMMA
Rendezvous checkpoint:

```text
E:\project\SurgeNet_Project\weights\rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth
```

The SurgeNet backbone checkpoint is not sufficient for direct CholecT50 triplet
classification because it does not contain a trained 100-class triplet head. A
strict SurgeNet-style reproduction requires downstream training/fine-tuning, not
only inference.

## Outputs

Outputs are saved under:

```text
.logs\rdv_validation
```

SurgeNet training outputs are saved under:

```text
.logs\surgenet_cholect50
```

Each fold exports:

```text
best.pt
last.pt
history.csv
summary.json
report.md
```

Each run exports:

```text
*_summary.json
*_predictions.csv
*_per_class_ap.csv
*_report.md
results_report.md
```

`results_report.md` is overwritten on each saved run and always points to the
latest human-readable validation report.

Advisor-facing summary:

```text
results_summary_for_advisor.md
```

Strict RDV reproduction checklist:

```text
final_reproduction_plan.md
strict_reproduction_checklist.md
strict_rdv_official_results.md
```

## Current Verified Result

Full CholecT50 contains 50 videos and 100,863 numeric PNG frames in this local
copy. The old challenge-validation-only run contains 1,223 frames and should be
treated as a fast smoke test, not the full CT50 reproduction.

Latest full CholecT50/Rendezvous result, using RDV-style video-wise metrics:

```text
Frames: 100863
Checkpoint load: missing=0, unexpected=0
AP_I:   0.918011
AP_V:   0.774721
AP_T:   0.587007
AP_IV:  0.440132
AP_IT:  0.313799
AP_IVT: 0.210485
```

Debug/reference pooled-frame AP_IVT on the same full CholecT50 run:

```text
Pooled AP_IVT: 0.663317
Positive IVT classes: 100
```

Important: use the RDV-style video-wise numbers for paper comparison. The
pooled-frame number is much higher and should not be compared with the
Rendezvous paper table.

Latest challenge-validation smoke-test result, also video-wise:

```text
Frames: 1223
Checkpoint load: missing=0, unexpected=0
AP_I:   0.842340
AP_V:   0.658955
AP_T:   0.476995
AP_IV:  0.360464
AP_IT:  0.248416
AP_IVT: 0.152849
```

Challenge-validation pooled-frame AP_IVT is 0.658044 over 46 positive IVT
classes. This is not the main reporting standard.

VID68 first 100 frames:

```text
Frames: 100
mAP: 0.949497
Positive classes: 14
```

Index 93 is `irrigator,retract,omentum`. In the challenge-validation smoke test
it is not present as a ground-truth label, so expecting VID68 frame 000016 to be
Index 93 is a label/target mismatch rather than a model failure.

## SurgeNet-on-CholecT50 Triplet Attempt Status

Fold 1 direct fine-tune was tested and early-stopped:

```text
Best val mAP: 0.254331 at epoch 1
Test mAP: 0.200965
```

Fold 1 frozen-backbone head training was tested and early-stopped:

```text
Best val mAP: 0.177796 at epoch 1
Test mAP: 0.143774
```

Conclusion: do not continue folds 2-5 with the current direct 100-triplet head
configuration. The results indicate this is not matching the SurgeNetXL paper's
reported downstream protocol. The SurgeNetXL repository provides self-supervised
backbones for downstream fine-tuning, but the paper does not provide a direct
CholecT50 100-triplet recognition checkpoint/protocol equivalent to Rendezvous.

Next strict-reproduction step: reproduce one of the downstream tasks explicitly
reported by the SurgeNetXL paper, or obtain the exact CholecT50 triplet
fine-tuning protocol if that is the intended target.
