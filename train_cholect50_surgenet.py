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
OUT_ROOT = CODE_ROOT / ".logs" / "surgenet_cholect50"
NUM_CLASSES = 100


class CholecT50TripletDataset(Dataset):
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
        target = torch.zeros(NUM_CLASSES, dtype=torch.float32)
        for row in self.annotations_by_video[video].get(str(frame_id), []):
            label = int(row[0])
            if 0 <= label < NUM_CLASSES:
                target[label] = 1.0
        return self.transform(image), target


def compute_pos_weight(dataset, max_weight=20.0):
    counts = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for video, path in dataset.samples:
        frame_id = int(path.stem)
        frame_labels = set()
        for row in dataset.annotations_by_video[video].get(str(frame_id), []):
            label = int(row[0])
            if 0 <= label < NUM_CLASSES:
                frame_labels.add(label)
        for label in frame_labels:
            counts[label] += 1.0
    negatives = len(dataset) - counts
    weights = negatives / counts.clamp_min(1.0)
    weights = weights.clamp(min=1.0, max=max_weight)
    return weights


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
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


def build_model(device, freeze_backbone=False, init_checkpoint=None):
    from metaformer import caformer_s18

    model = caformer_s18(num_classes=NUM_CLASSES, pretrained="SurgeNet")
    checkpoint = torch.load(SURGENET_WEIGHT, map_location="cpu")
    state_dict = checkpoint.get("teacher", checkpoint.get("model", checkpoint.get("state_dict", checkpoint)))
    model_state = model.state_dict()
    clean = {}
    for key, value in state_dict.items():
        name = key.replace("module.", "").replace("backbone.", "").replace("metaformer.", "")
        if name in model_state and model_state[name].shape == value.shape:
            clean[name] = value
    msg = model.load_state_dict(clean, strict=False)

    if init_checkpoint is not None:
        checkpoint = torch.load(init_checkpoint, map_location="cpu")
        state = checkpoint.get("model", checkpoint)
        init_msg = model.load_state_dict(state, strict=False)
        print(
            f"Loaded init checkpoint: {init_checkpoint} "
            f"| missing={len(init_msg.missing_keys)} unexpected={len(init_msg.unexpected_keys)}"
        )

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("head."):
                param.requires_grad = False

    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model, len(clean), msg


def build_optimizer(model, args):
    if args.freeze_backbone:
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)

    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("head."):
            head_params.append(param)
        else:
            backbone_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )


def make_loader(dataset, batch_size, shuffle, workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, accum_steps, log_interval):
    model.train()
    total_loss = 0.0
    start = time.time()
    optimizer.zero_grad(set_to_none=True)
    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets) / accum_steps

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
                f"  train step {step}/{len(loader)} "
                f"loss={total_loss / step:.6f} "
                f"elapsed={elapsed / 60:.1f}m eta={remaining / 60:.1f}m",
                flush=True,
            )
    return total_loss / max(len(loader), 1)


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    probs = []
    targets_all = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        total_loss += loss.item()
        probs.append(torch.sigmoid(logits).detach().cpu())
        targets_all.append(targets.detach().cpu())

    prob_matrix = torch.cat(probs, dim=0)
    target_matrix = torch.cat(targets_all, dim=0)
    map_value, positive_classes = multilabel_map(prob_matrix, target_matrix)
    return total_loss / max(len(loader), 1), map_value, positive_classes


def write_report(out_dir, history, config, best):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "history.csv"
    json_path = out_dir / "summary.json"
    md_path = out_dir / "report.md"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_map", "positive_classes", "seconds"])
        writer.writeheader()
        writer.writerows(history)

    summary = {"config": config, "best": best, "history": history}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rows = "\n".join(
        f"| {h['epoch']} | {h['train_loss']:.6f} | {h['val_loss']:.6f} | {h['val_map']:.6f} | {h['seconds']:.1f} |"
        for h in history
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(
            f"""# SurgeNet CholecT50 Fold {config['fold']} Training Report

| Field | Value |
|---|---:|
| Fold | {config['fold']} |
| Epochs requested | {config['epochs']} |
| Train videos | {len(config['train_videos'])} |
| Val videos | {len(config['val_videos'])} |
| Test videos | {len(config['test_videos'])} |
| Freeze backbone | {config['freeze_backbone']} |
| Best epoch | {best['epoch']} |
| Best val mAP | {best['val_map']:.6f} |
| Test mAP | {best.get('test_map', float('nan')):.6f} |

## Epoch History

| Epoch | Train loss | Val loss | Val mAP | Seconds |
|---:|---:|---:|---:|---:|
{rows}
"""
        )
    return csv_path, json_path, md_path


def main():
    parser = argparse.ArgumentParser(description="Train SurgeNet CAFormer on CholecT50 triplet recognition.")
    parser.add_argument("--fold", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=50)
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
    parser.add_argument("--patience", type=int, default=10)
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
    train_ds = CholecT50TripletDataset(DATA_ROOT, train_videos, train_tf, args.limit_per_video)
    val_ds = CholecT50TripletDataset(DATA_ROOT, val_videos, eval_tf, args.limit_per_video)
    test_ds = CholecT50TripletDataset(DATA_ROOT, test_videos, eval_tf, args.limit_per_video)
    print(f"Fold {args.fold}: train frames={len(train_ds)} val frames={len(val_ds)} test frames={len(test_ds)}")

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, device)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, device)
    test_loader = make_loader(test_ds, args.batch_size, False, args.num_workers, device)

    model, loaded_count, msg = build_model(device, args.freeze_backbone, args.init_checkpoint)
    print(f"Loaded SurgeNet backbone keys: {loaded_count}")
    print(f"Missing keys: {len(msg.missing_keys)} | Unexpected keys: {len(msg.unexpected_keys)}")

    pos_weight = compute_pos_weight(train_ds, args.max_pos_weight).to(device) if args.pos_weight else None
    if pos_weight is not None:
        print(f"Using BCE pos_weight: min={pos_weight.min().item():.2f} max={pos_weight.max().item():.2f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    out_dir = args.out_root / f"fold{args.fold}_{'frozen' if args.freeze_backbone else 'finetune'}"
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
    best = {"epoch": 0, "val_map": -math.inf, "checkpoint": str(out_dir / "best.pt")}
    stale = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            args.accum_steps,
            args.log_interval,
        )
        val_loss, val_map, positive_classes = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        seconds = time.time() - start
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_map": val_map,
            "positive_classes": positive_classes,
            "seconds": seconds,
        }
        history.append(record)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} val_mAP={val_map:.6f} time={seconds:.1f}s"
        )

        if val_map > best["val_map"]:
            best = {"epoch": epoch, "val_map": val_map, "checkpoint": str(out_dir / "best.pt")}
            torch.save({"model": model.state_dict(), "config": config, "best": best}, out_dir / "best.pt")
            stale = 0
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, out_dir / "last.pt")
        write_report(out_dir, history, config, best)

        if stale >= args.patience:
            print(f"Early stopping after {stale} epochs without val mAP improvement.")
            break

    if not args.skip_test and Path(best["checkpoint"]).exists():
        checkpoint = torch.load(best["checkpoint"], map_location=device)
        model.load_state_dict(checkpoint["model"])
        test_loss, test_map, test_positive_classes = evaluate(model, test_loader, criterion, device)
        best.update(
            {
                "test_loss": test_loss,
                "test_map": test_map,
                "test_positive_classes": test_positive_classes,
            }
        )

    paths = write_report(out_dir, history, config, best)
    print("Saved training outputs:")
    for path in paths:
        print(path)
    print(f"Best val mAP: {best['val_map']:.6f} at epoch {best['epoch']}")
    if "test_map" in best:
        print(f"Test mAP from best checkpoint: {best['test_map']:.6f}")


if __name__ == "__main__":
    main()
