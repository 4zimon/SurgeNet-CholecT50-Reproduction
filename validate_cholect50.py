import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
import ivtmetrics
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


"""
Official CholecT50 challenge-validation reproduction entrypoint.

This script evaluates the CAMMA Rendezvous triplet-recognition model on the
local CholecT50 challenge validation split and exports summary, per-frame
predictions, and per-class AP files.
"""

PROJECT_ROOT = Path(r"E:\project\SurgeNet_Project")
CODE_ROOT = Path(__file__).resolve().parent
RDV_ROOT = CODE_ROOT / "external" / "rendezvous_pytorch"
RDV_WEIGHT = PROJECT_ROOT / "weights" / "rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth"
FULL_CT50_ROOT = PROJECT_ROOT / "data" / "CholecT50"
CHALLENGE_VAL_ROOT = PROJECT_ROOT / "data" / "CholecT50-Challenge-Validation" / "cholect50-challenge-val"
DEFAULT_OUT_DIR = CODE_ROOT / ".logs" / "rdv_validation"

NUM_CLASSES = 100
METRIC_DIMS = {"AP_I": 6, "AP_V": 10, "AP_T": 15, "AP_IV": 60, "AP_IT": 90, "AP_IVT": 100}


class VidFrameDataset(Dataset):
    def __init__(self, samples, annotations_by_video, transform):
        self.samples = samples
        self.annotations_by_video = annotations_by_video
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        video, path = self.samples[index]
        frame_id = int(path.stem)
        image = Image.open(path).convert("RGB")
        target = torch.zeros(NUM_CLASSES, dtype=torch.float32)
        for row in self.annotations_by_video[video].get(str(frame_id), []):
            label = int(row[0])
            if 0 <= label < NUM_CLASSES:
                target[label] = 1.0
        return self.transform(image), target, video, frame_id, path.name


def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    triplet_names = {int(k): v for k, v in data["categories"]["triplet"].items()}
    return triplet_names, data["annotations"]


def load_label_mapping(dataset_root):
    mapping_path = dataset_root / "label_mapping.txt"
    mapping = {}
    with open(mapping_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            ivt, instrument, verb, target, iv, it = [int(x) for x in line.split(",")]
            mapping[ivt] = {"AP_I": instrument, "AP_V": verb, "AP_T": target, "AP_IV": iv, "AP_IT": it, "AP_IVT": ivt}
    return mapping


def resolve_dataset_root(dataset_arg, dataset_root_arg):
    if dataset_root_arg is not None:
        return dataset_root_arg, dataset_root_arg.name
    if dataset_arg == "full-ct50":
        return FULL_CT50_ROOT, "full-ct50"
    if dataset_arg == "challenge-val":
        return CHALLENGE_VAL_ROOT, "challenge-val"
    raise ValueError(f"Unknown dataset preset: {dataset_arg}")


def collect_samples(dataset_root, video_arg, limit):
    if video_arg.lower() == "all":
        videos = sorted(p.name for p in (dataset_root / "videos").iterdir() if p.is_dir())
    else:
        videos = [video_arg.upper()]

    samples = []
    annotations_by_video = {}
    triplet_names = None
    for video in videos:
        label_path = dataset_root / "labels" / f"{video}.json"
        video_dir = dataset_root / "videos" / video
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label file: {label_path}")
        if not video_dir.exists():
            raise FileNotFoundError(f"Missing video directory: {video_dir}")
        triplet_names, annotations = load_labels(label_path)
        annotations_by_video[video] = annotations
        paths = [p for p in video_dir.glob("*.png") if re.fullmatch(r"\d+", p.stem)]
        paths = sorted(paths, key=lambda p: int(p.stem))
        if limit > 0:
            paths = paths[:limit]
        samples.extend((video, path) for path in paths)
    return triplet_names, annotations_by_video, samples


def average_precision(scores, targets):
    order = torch.argsort(scores, descending=True)
    y = targets[order].to(torch.float32)
    positives = y.sum()
    if positives <= 0:
        return None
    precision = torch.cumsum(y, dim=0) / torch.arange(1, y.numel() + 1, dtype=torch.float32)
    return ((precision * y).sum() / positives).item()


def per_class_average_precision(prob_matrix, target_matrix):
    ap_by_class = {}
    for cls in range(prob_matrix.shape[1]):
        ap = average_precision(prob_matrix[:, cls], target_matrix[:, cls])
        if ap is not None:
            ap_by_class[cls] = ap
    return ap_by_class


def multilabel_map(prob_matrix, target_matrix):
    ap_by_class = per_class_average_precision(prob_matrix, target_matrix)
    aps = list(ap_by_class.values())
    if not aps:
        return float("nan"), 0, ap_by_class
    return sum(aps) / len(aps), len(aps), ap_by_class


def project_ivt_to_metric(ivt_matrix, mapping, metric_name):
    if metric_name == "AP_IVT":
        return ivt_matrix

    out = torch.zeros((ivt_matrix.shape[0], METRIC_DIMS[metric_name]), dtype=ivt_matrix.dtype)
    for ivt, parts in mapping.items():
        dst = parts[metric_name]
        if 0 <= dst < out.shape[1]:
            out[:, dst] = torch.maximum(out[:, dst], ivt_matrix[:, ivt])
    return out


def compute_pooled_and_video_metrics(metric_matrices, row_videos):
    metrics = {}
    videos = sorted(set(row_videos))
    for metric_name in METRIC_DIMS:
        metric_probs, metric_targets = metric_matrices[metric_name]
        pooled_map, pooled_positive, _ = multilabel_map(metric_probs, metric_targets)

        video_maps = []
        video_positive = {}
        for video in videos:
            indices = [idx for idx, row_video in enumerate(row_videos) if row_video == video]
            if not indices:
                continue
            video_probs = metric_probs[indices]
            video_targets = metric_targets[indices]
            video_map, positive_classes, _ = multilabel_map(video_probs, video_targets)
            if not torch.isnan(torch.tensor(video_map)):
                video_maps.append(video_map)
                video_positive[video] = positive_classes

        metrics[metric_name] = {
            "pooled": pooled_map,
            "pooled_positive_classes": pooled_positive,
            "video_wise": sum(video_maps) / len(video_maps) if video_maps else float("nan"),
            "video_count": len(video_maps),
            "video_positive_classes": video_positive,
        }
    return metrics


def compute_official_rdv_metrics(prob_matrix, target_matrix, component_prob_matrices, row_videos, mapping, ignore_null=False):
    records = {
        "AP_I": ivtmetrics.Recognition(6),
        "AP_V": ivtmetrics.Recognition(10),
        "AP_T": ivtmetrics.Recognition(15),
        "AP_IVT": ivtmetrics.Recognition(100),
    }
    for metric in records.values():
        metric.reset_global()

    videos = sorted(set(row_videos))
    for video in videos:
        indices = [idx for idx, row_video in enumerate(row_videos) if row_video == video]
        if not indices:
            continue

        ivt_targets = target_matrix[indices].numpy()
        ivt_probs = prob_matrix[indices].numpy()
        records["AP_IVT"].update(ivt_targets, ivt_probs)
        records["AP_IVT"].video_end()

        for metric_name in ("AP_I", "AP_V", "AP_T"):
            component_targets = project_ivt_to_metric(target_matrix[indices], mapping, metric_name).numpy()
            component_probs = component_prob_matrices[metric_name][indices].numpy()
            records[metric_name].update(component_targets, component_probs)
            records[metric_name].video_end()

    official = {
        "AP_I": records["AP_I"].compute_video_AP(ignore_null=False),
        "AP_V": records["AP_V"].compute_video_AP(ignore_null=False),
        "AP_T": records["AP_T"].compute_video_AP(ignore_null=False),
        "AP_IV": records["AP_IVT"].compute_video_AP("iv", ignore_null=ignore_null),
        "AP_IT": records["AP_IVT"].compute_video_AP("it", ignore_null=ignore_null),
        "AP_IVT": records["AP_IVT"].compute_video_AP("ivt", ignore_null=ignore_null),
    }
    return {
        metric_name: {
            "video_wise": float(values["mAP"]),
            "ap": [None if x != x else float(x) for x in values["AP"]],
        }
        for metric_name, values in official.items()
    }


def write_outputs(out_dir, run_name, summary, rows, ap_by_class, triplet_names):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{run_name}_summary.json"
    prediction_path = out_dir / f"{run_name}_predictions.csv"
    ap_path = out_dir / f"{run_name}_per_class_ap.csv"
    report_path = out_dir / f"{run_name}_report.md"
    latest_report_path = out_dir / "results_report.md"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(prediction_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["video", "frame", "file", "gt", "top1", "top1_name", "top1_prob", "top10"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "video": row["video"],
                    "frame": row["frame"],
                    "file": row["file"],
                    "gt": " ".join(str(x) for x in row["gt"]),
                    "top1": row["top1"],
                    "top1_name": triplet_names.get(row["top1"], "UNKNOWN"),
                    "top1_prob": f"{row['top1_prob']:.8f}",
                    "top10": " ".join(str(x) for x in row["top10"]),
                }
            )

    with open(ap_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class_index", "triplet", "ap"])
        writer.writeheader()
        for cls, ap in sorted(ap_by_class.items()):
            writer.writerow(
                {
                    "class_index": cls,
                    "triplet": triplet_names.get(cls, "UNKNOWN"),
                    "ap": f"{ap:.8f}",
                }
            )

    report = build_markdown_report(summary, ap_by_class, triplet_names, prediction_path, ap_path)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    with open(latest_report_path, "w", encoding="utf-8") as f:
        f.write(report)

    return summary_path, prediction_path, ap_path, report_path, latest_report_path


def build_markdown_report(summary, ap_by_class, triplet_names, prediction_path, ap_path):
    gt_rows = "\n".join(
        f"| {cls} | {triplet_names.get(cls, 'UNKNOWN')} | {count} |"
        for cls, count in summary["gt_top_labels"][:15]
    )
    pred_rows = "\n".join(
        f"| {cls} | {triplet_names.get(cls, 'UNKNOWN')} | {count} |"
        for cls, count in summary["pred_top1_distribution"][:15]
    )
    ap_rows = "\n".join(
        f"| {cls} | {triplet_names.get(cls, 'UNKNOWN')} | {ap:.6f} |"
        for cls, ap in sorted(ap_by_class.items(), key=lambda item: item[1], reverse=True)
    )
    metric_rows = "\n".join(
        f"| {name} | {values['video_wise']:.6f} | {values['pooled']:.6f} | {values['video_count']} | {values['pooled_positive_classes']} |"
        for name, values in summary["rdv_metrics"].items()
    )

    target_note = (
        "The target index has no ground-truth positives in this validation subset."
        if summary["target_gt_count"] == 0
        else "The target index appears in the ground truth."
    )
    compare_note = (
        "The compare index has no ground-truth positives in this validation subset."
        if summary["compare_gt_count"] == 0
        else "The compare index appears in the ground truth."
    )

    return f"""# CholecT50 Validation Report

## Run Summary

| Field | Value |
|---|---:|
| Model | {summary["model"]} |
| Dataset | {summary["dataset"]} |
| Dataset root | {summary["dataset_root"]} |
| Video selection | {summary["video"]} |
| Limit per video | {summary["limit_per_video"]} |
| Frames | {summary["frames"]} |
| First frame | {summary["first"]} |
| Last frame | {summary["last"]} |
| Positive classes | {summary["positive_classes"]} |
| mAP | {summary["map"]:.6f} |

Checkpoint:

```text
{summary["checkpoint"]}
```

## RDV-Style Metrics

Primary RDV-style values are video-wise AP: AP is computed per video, then
averaged across videos. Pooled-frame values are included only for debugging.

| Metric | Video-wise | Pooled-frame | Videos | Pooled positive classes |
|---|---:|---:|---:|---:|
{metric_rows}

## Label Checks

| Check | Index | Triplet | GT count | Top-1 count | Top-10 count |
|---|---:|---|---:|---:|---:|
| Target | {summary["target_index"]} | {summary["target_name"]} | {summary["target_gt_count"]} | {summary["target_top1_count"]} | {summary["target_top10_count"]} |
| Compare | {summary["compare_index"]} | {summary["compare_name"]} | {summary["compare_gt_count"]} | {summary["compare_top1_count"]} | {summary["compare_top10_count"]} |

{target_note}

{compare_note}

## Top Ground-Truth Labels

| Class | Triplet | Count |
|---:|---|---:|
{gt_rows}

## Top-1 Prediction Distribution

| Class | Triplet | Count |
|---:|---|---:|
{pred_rows}

## Per-Class AP

| Class | Triplet | AP |
|---:|---|---:|
{ap_rows}

## Output Files

```text
{prediction_path}
{ap_path}
```

## Conclusion

The CholecT50 challenge-validation reproduction ran successfully with the official
Rendezvous checkpoint. The SurgeNet backbone checkpoint remains useful for
representation experiments, but it is not a direct CholecT50 100-triplet classifier
because it has no trained triplet head.
"""


def build_model(device):
    sys.path.insert(0, str(RDV_ROOT))
    import network

    model = network.Rendezvous(
        basename="resnet18",
        num_tool=6,
        num_verb=10,
        num_target=15,
        num_triplet=100,
        layer_size=8,
        num_heads=4,
        d_model=128,
        hr_output=False,
        use_ln=False,
    )
    state_dict = torch.load(RDV_WEIGHT, map_location="cpu")
    msg = model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model, msg


def main():
    parser = argparse.ArgumentParser(description="Official Rendezvous validation probe for CholecT50 challenge validation.")
    parser.add_argument("--dataset", type=str, default="full-ct50", choices=["full-ct50", "challenge-val"])
    parser.add_argument("--dataset-root", type=Path, default=None, help="Override dataset root containing videos/ and labels/.")
    parser.add_argument("--video", type=str, default="all", help="Video id, e.g. VID68, or all.")
    parser.add_argument("--limit", type=int, default=0, help="Frames per video. 0 means all frames.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--target-index", type=int, default=93)
    parser.add_argument("--compare-index", type=int, default=11)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--details", type=int, default=20, help="Number of detailed frame rows to print.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA float16 autocast. Disabled by default for metric stability.")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Device: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA is not available; running on CPU.")

    if not RDV_WEIGHT.exists():
        raise FileNotFoundError(f"Missing Rendezvous weight: {RDV_WEIGHT}")

    dataset_root, dataset_name = resolve_dataset_root(args.dataset, args.dataset_root)
    triplet_names, annotations_by_video, samples = collect_samples(dataset_root, args.video, args.limit)
    mapping = load_label_mapping(dataset_root)
    if not samples:
        raise RuntimeError(f"No valid numeric PNG frames found for --video {args.video}.")
    print(f"Dataset: {dataset_name}")
    print(f"Dataset root: {dataset_root}")
    print(f"Index {args.compare_index}: {triplet_names.get(args.compare_index, 'UNKNOWN')}")
    print(f"Index {args.target_index}: {triplet_names.get(args.target_index, 'UNKNOWN')}")

    transform = transforms.Compose(
        [
            transforms.Resize((256, 448)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = VidFrameDataset(samples, annotations_by_video, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model, msg = build_model(device)
    print(f"Loaded RDV checkpoint: {RDV_WEIGHT.name}")
    print(f"Missing keys: {len(msg.missing_keys)} | Unexpected keys: {len(msg.unexpected_keys)}")

    gt_counter = Counter()
    pred_counter = Counter()
    target_top1 = []
    target_top10 = []
    compare_top1 = []
    compare_top10 = []
    rows = []
    all_probs = []
    all_targets = []
    all_component_probs = {"AP_I": [], "AP_V": [], "AP_T": []}
    row_videos = []

    with torch.inference_mode():
        for images, targets, videos, frame_ids, names in loader:
            images = images.to(device, non_blocking=True)
            if device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                tool, verb, target, logits = model(images)
                _, logit_i = tool
                _, logit_v = verb
                _, logit_t = target
            probs = torch.sigmoid(logits).detach().cpu()
            all_component_probs["AP_I"].append(torch.sigmoid(logit_i).detach().cpu())
            all_component_probs["AP_V"].append(torch.sigmoid(logit_v).detach().cpu())
            all_component_probs["AP_T"].append(torch.sigmoid(logit_t).detach().cpu())
            top_values, top_indices = torch.topk(probs, k=10, dim=1)

            all_probs.append(probs)
            all_targets.append(targets)

            for b, frame_tensor in enumerate(frame_ids):
                frame_id = int(frame_tensor)
                gt = torch.nonzero(targets[b], as_tuple=False).flatten().tolist()
                top10 = [int(x) for x in top_indices[b].tolist()]
                top1 = top10[0]
                gt_counter.update(gt)
                pred_counter[top1] += 1

                if top1 == args.target_index:
                    target_top1.append(f"{videos[b]}/{frame_id}")
                if args.target_index in top10:
                    target_top10.append(f"{videos[b]}/{frame_id}")
                if top1 == args.compare_index:
                    compare_top1.append(f"{videos[b]}/{frame_id}")
                if args.compare_index in top10:
                    compare_top10.append(f"{videos[b]}/{frame_id}")

                rows.append(
                    {
                        "video": videos[b],
                        "frame": frame_id,
                        "file": names[b],
                        "gt": gt,
                        "top1": top1,
                        "top1_prob": float(top_values[b, 0]),
                        "top10": top10,
                    }
                )
                row_videos.append(str(videos[b]))

    prob_matrix = torch.cat(all_probs, dim=0)
    target_matrix = torch.cat(all_targets, dim=0)
    component_prob_matrices = {name: torch.cat(chunks, dim=0) for name, chunks in all_component_probs.items()}
    metric_matrices = {
        "AP_I": (component_prob_matrices["AP_I"], project_ivt_to_metric(target_matrix, mapping, "AP_I")),
        "AP_V": (component_prob_matrices["AP_V"], project_ivt_to_metric(target_matrix, mapping, "AP_V")),
        "AP_T": (component_prob_matrices["AP_T"], project_ivt_to_metric(target_matrix, mapping, "AP_T")),
        "AP_IV": (
            project_ivt_to_metric(prob_matrix, mapping, "AP_IV"),
            project_ivt_to_metric(target_matrix, mapping, "AP_IV"),
        ),
        "AP_IT": (
            project_ivt_to_metric(prob_matrix, mapping, "AP_IT"),
            project_ivt_to_metric(target_matrix, mapping, "AP_IT"),
        ),
        "AP_IVT": (prob_matrix, target_matrix),
    }
    eval_map, positive_classes, ap_by_class = multilabel_map(prob_matrix, target_matrix)
    pooled_metrics = compute_pooled_and_video_metrics(metric_matrices, row_videos)
    rdv_metrics = compute_official_rdv_metrics(
        prob_matrix,
        target_matrix,
        component_prob_matrices,
        row_videos,
        mapping,
        ignore_null=dataset_name == "challenge-val",
    )
    for metric_name, values in rdv_metrics.items():
        values["pooled"] = pooled_metrics[metric_name]["pooled"]
        values["pooled_positive_classes"] = pooled_metrics[metric_name]["pooled_positive_classes"]
        values["video_count"] = len(set(row_videos))

    run_dataset = dataset_name.lower().replace(" ", "_")
    run_video = args.video.lower()
    run_limit = "allframes" if args.limit == 0 else f"limit{args.limit}"
    run_name = f"rdv_{run_dataset}_{run_video}_{run_limit}"
    summary = {
        "model": "Rendezvous",
        "checkpoint": str(RDV_WEIGHT),
        "dataset": dataset_name,
        "dataset_root": str(dataset_root),
        "video": args.video,
        "limit_per_video": args.limit,
        "frames": len(rows),
        "first": f"{rows[0]['video']}/{rows[0]['frame']}",
        "last": f"{rows[-1]['video']}/{rows[-1]['frame']}",
        "map": eval_map,
        "rdv_metrics": rdv_metrics,
        "positive_classes": positive_classes,
        "target_index": args.target_index,
        "target_name": triplet_names.get(args.target_index, "UNKNOWN"),
        "target_gt_count": gt_counter[args.target_index],
        "target_top1_count": len(target_top1),
        "target_top10_count": len(target_top10),
        "target_top1_frames": target_top1,
        "target_top10_frames": target_top10,
        "compare_index": args.compare_index,
        "compare_name": triplet_names.get(args.compare_index, "UNKNOWN"),
        "compare_gt_count": gt_counter[args.compare_index],
        "compare_top1_count": len(compare_top1),
        "compare_top10_count": len(compare_top10),
        "compare_top1_frames": compare_top1,
        "compare_top10_frames": compare_top10,
        "gt_top_labels": gt_counter.most_common(20),
        "pred_top1_distribution": pred_counter.most_common(20),
    }

    output_paths = None
    if not args.no_save:
        output_paths = write_outputs(args.out_dir, run_name, summary, rows, ap_by_class, triplet_names)

    print("\nGround truth summary:")
    print(f"Frames: {len(rows)} | first={rows[0]['video']}/{rows[0]['frame']} | last={rows[-1]['video']}/{rows[-1]['frame']}")
    print(f"GT count Index {args.target_index}: {gt_counter[args.target_index]}")
    print(f"GT count Index {args.compare_index}: {gt_counter[args.compare_index]}")
    print(f"GT top labels: {gt_counter.most_common(15)}")

    print("\nRDV prediction summary:")
    print(f"Top-1 count Index {args.target_index}: {len(target_top1)} | frames={target_top1[:30]}")
    print(f"Top-10 count Index {args.target_index}: {len(target_top10)} | frames={target_top10[:30]}")
    print(f"Top-1 count Index {args.compare_index}: {len(compare_top1)} | frames={compare_top1[:30]}")
    print(f"Top-10 count Index {args.compare_index}: {len(compare_top10)} | frames={compare_top10[:30]}")
    print(f"Pred top-1 distribution: {pred_counter.most_common(15)}")
    print(f"Pooled AP_IVT over {positive_classes} positive classes: {eval_map:.6f}")
    print("\nRDV-style metrics (video-wise primary | pooled debug):")
    for metric_name, values in rdv_metrics.items():
        print(f"{metric_name}: video-wise={values['video_wise']:.6f} | pooled={values['pooled']:.6f}")

    if output_paths:
        print("\nSaved outputs:")
        for path in output_paths:
            print(path)

    print(f"\nFirst {args.details} frame details:")
    for row in rows[: args.details]:
        gt_names = [triplet_names.get(x, "UNKNOWN") for x in row["gt"]]
        print(
            f"{row['video']}/{row['file']} frame={row['frame']} "
            f"gt={row['gt']} gt_names={gt_names} "
            f"top1={row['top1']}({triplet_names.get(row['top1'], 'UNKNOWN')}) "
            f"p={row['top1_prob']:.6f} top10={row['top10']}"
        )


if __name__ == "__main__":
    main()
