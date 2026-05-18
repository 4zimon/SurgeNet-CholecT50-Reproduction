import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PROJECT_ROOT = Path(r"E:\project\SurgeNet_Project")
CODE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "CholecT50"
SURGENET_WEIGHT = PROJECT_ROOT / "weights" / "surgenet_vit_base.pth"
SPLIT_PATH = CODE_ROOT / "splits" / "cholect50_official_5fold.json"
OUT_ROOT = CODE_ROOT / ".logs" / "surgenet_cholect50_multitask"

NUM_I = 6
NUM_V = 10
NUM_T = 15
NUM_IVT = 100


class CholecT50MultiTaskDataset(Dataset):
    def __init__(self, data_root, videos, transform, limit_per_video=0):
        self.data_root = Path(data_root)
        self.videos = videos
        self.transform = transform
        self.annotations_by_video = {}
        self.triplet_names = None
        self.samples = []

        for video in videos:
            label_path = self.data_root / "labels" / f"{video}.json"
            video_dir = self.data_root / "videos" / video
            with open(label_path, "r", encoding="utf-8") as f:
                label_json = json.load(f)
            self.annotations_by_video[video] = label_json["annotations"]
            if self.triplet_names is None:
                self.triplet_names = {int(k): v for k, v in label_json["categories"]["triplet"].items()}

            paths = [p for p in video_dir.glob("*.png") if re.fullmatch(r"\d+", p.stem)]
            paths = sorted(paths, key=lambda p: int(p.stem))
            if limit_per_video > 0:
                paths = paths[:limit_per_video]
            self.samples.extend((video, p) for p in paths)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        video, path = self.samples[index]
        frame_id = int(path.stem)
        image = Image.open(path).convert("RGB")
        target_i = torch.zeros(NUM_I, dtype=torch.float32)
        target_v = torch.zeros(NUM_V, dtype=torch.float32)
        target_t = torch.zeros(NUM_T, dtype=torch.float32)
        target_ivt = torch.zeros(NUM_IVT, dtype=torch.float32)

        for row in self.annotations_by_video[video].get(str(frame_id), []):
            triplet_id = int(row[0])
            instrument_id = int(row[1])
            verb_id = int(row[7])
            target_id = int(row[8])
            if 0 <= instrument_id < NUM_I:
                target_i[instrument_id] = 1.0
            if 0 <= verb_id < NUM_V:
                target_v[verb_id] = 1.0
            if 0 <= target_id < NUM_T:
                target_t[target_id] = 1.0
            if 0 <= triplet_id < NUM_IVT:
                target_ivt[triplet_id] = 1.0

        return self.transform(image), {
            "i": target_i,
            "v": target_v,
            "t": target_t,
            "ivt": target_ivt,
        }


def load_split(path=SPLIT_PATH):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data["folds"].items()}


def split_videos(fold, val_count=5):
    folds = load_split()
    test_videos = folds[fold]
    train_pool = []
    for k, videos in folds.items():
        if k != fold:
            train_pool.extend(videos)
    val_videos = train_pool[-val_count:]
    train_videos = train_pool[:-val_count]
    return train_videos, val_videos, test_videos


def build_transforms(image_size):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor(), normalize])
    return train_tf, eval_tf


def average_precision(scores, targets):
    order = torch.argsort(scores, descending=True)
    y = targets[order].to(torch.float32)
    positives = y.sum()
    if positives <= 0:
        return None
    precision = torch.cumsum(y, dim=0) / torch.arange(1, y.numel() + 1, dtype=torch.float32)
    return ((precision * y).sum() / positives).item()


def multilabel_map(prob_matrix, target_matrix):
    aps = []
    for cls in range(prob_matrix.shape[1]):
        ap = average_precision(prob_matrix[:, cls], target_matrix[:, cls])
        if ap is not None:
            aps.append(ap)
    if not aps:
        return float("nan"), 0
    return sum(aps) / len(aps), len(aps)


def compute_pos_weight(dataset, key, num_classes, max_weight=20.0):
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for video, path in dataset.samples:
        frame_id = int(path.stem)
        frame_labels = set()
        for row in dataset.annotations_by_video[video].get(str(frame_id), []):
            if key == "i":
                label = int(row[1])
            elif key == "v":
                label = int(row[7])
            elif key == "t":
                label = int(row[8])
            else:
                label = int(row[0])
            if 0 <= label < num_classes:
                frame_labels.add(label)
        for label in frame_labels:
            counts[label] += 1.0
    negatives = len(dataset) - counts
    return (negatives / counts.clamp_min(1.0)).clamp(min=1.0, max=max_weight)


class SurgeNetMultiTaskTriplet(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        from metaformer import caformer_s18

        self.backbone = caformer_s18(num_classes=NUM_IVT, pretrained="SurgeNet")
        self.backbone.head = nn.Identity()
        dim = 512
        self.shared = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout))
        self.head_i = nn.Linear(dim, NUM_I)
        self.head_v = nn.Linear(dim, NUM_V)
        self.head_t = nn.Linear(dim, NUM_T)
        self.fusion = nn.Sequential(
            nn.Linear(dim + NUM_I + NUM_V + NUM_T, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_ivt = nn.Linear(dim, NUM_IVT)

    def forward(self, x):
        features, _ = self.backbone.forward_features(x)
        features = self.shared(features)
        logits_i = self.head_i(features)
        logits_v = self.head_v(features)
        logits_t = self.head_t(features)
        component_context = torch.cat(
            [features, torch.sigmoid(logits_i), torch.sigmoid(logits_v), torch.sigmoid(logits_t)], dim=1
        )
        fused = self.fusion(component_context)
        logits_ivt = self.head_ivt(fused)
        return {"i": logits_i, "v": logits_v, "t": logits_t, "ivt": logits_ivt}


def load_surgenet_weights(model):
    checkpoint = torch.load(SURGENET_WEIGHT, map_location="cpu")
    state_dict = checkpoint.get("teacher", checkpoint.get("model", checkpoint.get("state_dict", checkpoint)))
    model_state = model.backbone.state_dict()
    clean = {}
    for key, value in state_dict.items():
        name = key.replace("module.", "").replace("backbone.", "").replace("metaformer.", "")
        if name in model_state and model_state[name].shape == value.shape:
            clean[name] = value
    msg = model.backbone.load_state_dict(clean, strict=False)
    return len(clean), msg


def build_model(device, freeze_backbone=False, dropout=0.1, init_checkpoint=None):
    model = SurgeNetMultiTaskTriplet(dropout=dropout)
    loaded_count, msg = load_surgenet_weights(model)
    if init_checkpoint is not None:
        checkpoint = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint)
        init_msg = model.load_state_dict(state, strict=False)
        print(
            f"Loaded init checkpoint: {init_checkpoint} "
            f"| missing={len(init_msg.missing_keys)} unexpected={len(init_msg.unexpected_keys)}"
        )
    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model, loaded_count, msg


def build_optimizer(model, args):
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)
    groups = [{"params": head_params, "lr": args.lr}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def make_loader(dataset, batch_size, shuffle, workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def move_targets(targets, device):
    return {k: v.to(device, non_blocking=True) for k, v in targets.items()}


def multitask_loss(logits, targets, criterions, weights):
    losses = {k: criterions[k](logits[k], targets[k]) for k in logits}
    total = sum(weights[k] * losses[k] for k in losses)
    return total, losses


def train_one_epoch(model, loader, criterions, loss_weights, optimizer, scaler, device, accum_steps, log_interval):
    model.train()
    total_loss = 0.0
    start = time.time()
    optimizer.zero_grad(set_to_none=True)
    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = move_targets(targets, device)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images)
            loss, _ = multitask_loss(logits, targets, criterions, loss_weights)
            loss = loss / accum_steps

        scaler.scale(loss).backward()
        if step % accum_steps == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum_steps
        if log_interval > 0 and (step % log_interval == 0 or step == len(loader)):
            elapsed = time.time() - start
            steps_per_second = step / max(elapsed, 1e-6)
            remaining = (len(loader) - step) / max(steps_per_second, 1e-6)
            print(
                f"  train step {step}/{len(loader)} loss={total_loss / step:.6f} "
                f"elapsed={elapsed / 60:.1f}m eta={remaining / 60:.1f}m",
                flush=True,
            )
    return total_loss / max(len(loader), 1)


@torch.inference_mode()
def evaluate(model, loader, criterions, loss_weights, device):
    model.eval()
    total_loss = 0.0
    probs = {k: [] for k in ["i", "v", "t", "ivt"]}
    targets_all = {k: [] for k in ["i", "v", "t", "ivt"]}
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = move_targets(targets, device)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images)
            loss, _ = multitask_loss(logits, targets, criterions, loss_weights)
        total_loss += loss.item()
        for key in probs:
            probs[key].append(torch.sigmoid(logits[key]).detach().cpu())
            targets_all[key].append(targets[key].detach().cpu())

    metrics = {}
    for key in probs:
        prob_matrix = torch.cat(probs[key], dim=0)
        target_matrix = torch.cat(targets_all[key], dim=0)
        metrics[f"map_{key}"], metrics[f"positive_{key}"] = multilabel_map(prob_matrix, target_matrix)
    return total_loss / max(len(loader), 1), metrics


def write_report(out_dir, history, config, best):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "history.csv"
    json_path = out_dir / "summary.json"
    md_path = out_dir / "report.md"
    fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_map_i",
        "val_map_v",
        "val_map_t",
        "val_map_ivt",
        "seconds",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)

    summary = {"config": make_json_safe(config), "best": make_json_safe(best), "history": make_json_safe(history)}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rows = "\n".join(
        f"| {h['epoch']} | {h['train_loss']:.6f} | {h['val_loss']:.6f} | "
        f"{h['val_map_i']:.4f} | {h['val_map_v']:.4f} | {h['val_map_t']:.4f} | "
        f"{h['val_map_ivt']:.4f} | {h['seconds']:.1f} |"
        for h in history
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(
            f"""# SurgeNet Multi-task CholecT50 Fold {config['fold']} Report

| Field | Value |
|---|---:|
| Fold | {config['fold']} |
| Epochs requested | {config['epochs']} |
| Train videos | {len(config['train_videos'])} |
| Val videos | {len(config['val_videos'])} |
| Test videos | {len(config['test_videos'])} |
| Freeze backbone | {config['freeze_backbone']} |
| Best epoch | {best['epoch']} |
| Best val AP_IVT | {best['val_map_ivt']:.6f} |
| Test AP_IVT | {best.get('test_map_ivt', float('nan')):.6f} |

## Epoch History

| Epoch | Train loss | Val loss | AP_I | AP_V | AP_T | AP_IVT | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}
"""
        )
    return csv_path, json_path, md_path


def make_json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description="Train SurgeNet multi-task heads on CholecT50 triplet recognition.")
    parser.add_argument("--fold", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-per-video", type=int, default=0)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--pos-weight", action="store_true")
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--loss-i", type=float, default=0.25)
    parser.add_argument("--loss-v", type=float, default=0.25)
    parser.add_argument("--loss-t", type=float, default=0.25)
    parser.add_argument("--loss-ivt", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    train_videos, val_videos, test_videos = split_videos(args.fold)
    train_tf, eval_tf = build_transforms(args.image_size)
    train_ds = CholecT50MultiTaskDataset(DATA_ROOT, train_videos, train_tf, args.limit_per_video)
    val_ds = CholecT50MultiTaskDataset(DATA_ROOT, val_videos, eval_tf, args.limit_per_video)
    test_ds = CholecT50MultiTaskDataset(DATA_ROOT, test_videos, eval_tf, args.limit_per_video)
    print(f"Fold {args.fold}: train frames={len(train_ds)} val frames={len(val_ds)} test frames={len(test_ds)}")

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, device)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, device)
    test_loader = make_loader(test_ds, args.batch_size, False, args.num_workers, device)

    model, loaded_count, msg = build_model(device, args.freeze_backbone, args.dropout, args.init_checkpoint)
    print(f"Loaded SurgeNet backbone keys: {loaded_count}")
    print(f"Missing keys: {len(msg.missing_keys)} | Unexpected keys: {len(msg.unexpected_keys)}")

    pos_weights = {}
    if args.pos_weight:
        pos_weights = {
            "i": compute_pos_weight(train_ds, "i", NUM_I, args.max_pos_weight).to(device),
            "v": compute_pos_weight(train_ds, "v", NUM_V, args.max_pos_weight).to(device),
            "t": compute_pos_weight(train_ds, "t", NUM_T, args.max_pos_weight).to(device),
            "ivt": compute_pos_weight(train_ds, "ivt", NUM_IVT, args.max_pos_weight).to(device),
        }
        print("Using BCE pos_weight for all heads.")

    criterions = {
        "i": nn.BCEWithLogitsLoss(pos_weight=pos_weights.get("i")),
        "v": nn.BCEWithLogitsLoss(pos_weight=pos_weights.get("v")),
        "t": nn.BCEWithLogitsLoss(pos_weight=pos_weights.get("t")),
        "ivt": nn.BCEWithLogitsLoss(pos_weight=pos_weights.get("ivt")),
    }
    loss_weights = {"i": args.loss_i, "v": args.loss_v, "t": args.loss_t, "ivt": args.loss_ivt}
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    mode = "frozen" if args.freeze_backbone else "finetune"
    out_dir = args.out_root / f"fold{args.fold}_{mode}_multitask"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "out_root": str(args.out_root),
        "train_videos": train_videos,
        "val_videos": val_videos,
        "test_videos": test_videos,
        "surgenet_weight": str(SURGENET_WEIGHT),
    }
    history = []
    best = {"epoch": 0, "val_map_ivt": -math.inf, "checkpoint": str(out_dir / "best.pt")}
    stale = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterions, loss_weights, optimizer, scaler, device, args.accum_steps, args.log_interval
        )
        val_loss, val_metrics = evaluate(model, val_loader, criterions, loss_weights, device)
        scheduler.step()
        seconds = time.time() - start
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_map_i": val_metrics["map_i"],
            "val_map_v": val_metrics["map_v"],
            "val_map_t": val_metrics["map_t"],
            "val_map_ivt": val_metrics["map_ivt"],
            "seconds": seconds,
        }
        history.append(record)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"AP_I={record['val_map_i']:.4f} AP_V={record['val_map_v']:.4f} "
            f"AP_T={record['val_map_t']:.4f} AP_IVT={record['val_map_ivt']:.4f} "
            f"time={seconds:.1f}s",
            flush=True,
        )

        if record["val_map_ivt"] > best["val_map_ivt"]:
            best = {"epoch": epoch, "val_map_ivt": record["val_map_ivt"], "checkpoint": str(out_dir / "best.pt")}
            torch.save({"model": model.state_dict(), "config": config, "best": best}, out_dir / "best.pt")
            stale = 0
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, out_dir / "last.pt")
        write_report(out_dir, history, config, best)

        if stale >= args.patience:
            print(f"Early stopping after {stale} epochs without val AP_IVT improvement.")
            break

    if not args.skip_test and Path(best["checkpoint"]).exists():
        checkpoint = torch.load(best["checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        test_loss, test_metrics = evaluate(model, test_loader, criterions, loss_weights, device)
        best.update(
            {
                "test_loss": test_loss,
                "test_map_i": test_metrics["map_i"],
                "test_map_v": test_metrics["map_v"],
                "test_map_t": test_metrics["map_t"],
                "test_map_ivt": test_metrics["map_ivt"],
            }
        )

    paths = write_report(out_dir, history, config, best)
    print("Saved training outputs:")
    for path in paths:
        print(path)
    print(f"Best val AP_IVT: {best['val_map_ivt']:.6f} at epoch {best['epoch']}")
    if "test_map_ivt" in best:
        print(
            f"Test AP: I={best['test_map_i']:.6f} V={best['test_map_v']:.6f} "
            f"T={best['test_map_t']:.6f} IVT={best['test_map_ivt']:.6f}"
        )


if __name__ == "__main__":
    main()
