import argparse
import csv
import json
import os
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(r"E:\project\SurgeNet_Project")
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "CholecT50"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / ".prepared" / "rdv_cholect50_official_format"

NUM_TRIPLET = 100
NUM_INSTRUMENT = 6
NUM_VERB = 10
NUM_TARGET = 15


def ensure_video_link(source_video_dir, output_video_dir):
    if output_video_dir.exists():
        return
    output_video_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(source_video_dir, output_video_dir, target_is_directory=True)
        return
    except OSError:
        pass
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(output_video_dir), str(source_video_dir)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def write_multihot(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def one_row(frame_id, width):
    return [frame_id] + [0] * width


def build_video_labels(label_path, frame_ids):
    with open(label_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    annotations = payload["annotations"]

    triplet_rows = []
    instrument_rows = []
    verb_rows = []
    target_rows = []

    for frame_id in frame_ids:
        triplet = one_row(frame_id, NUM_TRIPLET)
        instrument = one_row(frame_id, NUM_INSTRUMENT)
        verb = one_row(frame_id, NUM_VERB)
        target = one_row(frame_id, NUM_TARGET)

        for ann in annotations.get(str(frame_id), []):
            triplet_id = int(ann[0])
            instrument_id = int(ann[1])
            verb_id = int(ann[7])
            target_id = int(ann[8])

            if 0 <= triplet_id < NUM_TRIPLET:
                triplet[triplet_id + 1] = 1
            if 0 <= instrument_id < NUM_INSTRUMENT:
                instrument[instrument_id + 1] = 1
            if 0 <= verb_id < NUM_VERB:
                verb[verb_id + 1] = 1
            if 0 <= target_id < NUM_TARGET:
                target[target_id + 1] = 1

        triplet_rows.append(triplet)
        instrument_rows.append(instrument)
        verb_rows.append(verb)
        target_rows.append(target)

    return triplet_rows, instrument_rows, verb_rows, target_rows


def prepare(source_root, output_root):
    videos_root = source_root / "videos"
    labels_root = source_root / "labels"
    if not videos_root.exists() or not labels_root.exists():
        raise FileNotFoundError(f"Expected videos/ and labels/ under {source_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    video_dirs = sorted(p for p in videos_root.iterdir() if p.is_dir())

    total_frames = 0
    for video_dir in video_dirs:
        video = video_dir.name
        label_path = labels_root / f"{video}.json"
        if not label_path.exists():
            raise FileNotFoundError(label_path)

        frame_paths = sorted(
            (p for p in video_dir.glob("*.png") if p.stem.isdigit()),
            key=lambda p: int(p.stem),
        )
        frame_ids = [int(p.stem) for p in frame_paths]
        total_frames += len(frame_ids)

        ensure_video_link(video_dir, output_root / "data" / video)
        triplet, instrument, verb, target = build_video_labels(label_path, frame_ids)
        write_multihot(output_root / "triplet" / f"{video}.txt", triplet)
        write_multihot(output_root / "instrument" / f"{video}.txt", instrument)
        write_multihot(output_root / "verb" / f"{video}.txt", verb)
        write_multihot(output_root / "target" / f"{video}.txt", target)

    return len(video_dirs), total_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    videos, frames = prepare(args.source_root, args.output_root)
    print(f"Prepared RDV official-format dataset: {args.output_root}")
    print(f"Videos: {videos}")
    print(f"Frames: {frames}")
    print("Use this path as --data_dir for external/rendezvous_pytorch/run.py")


if __name__ == "__main__":
    main()
