import argparse
import subprocess
import sys
import time
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parent
RDV_ROOT = CODE_ROOT / "external" / "rendezvous_pytorch"
PREPARED_DATA = CODE_ROOT / ".prepared" / "rdv_cholect50_official_format"
WEIGHTS_ROOT = Path(r"E:\project\SurgeNet_Project\weights")


CHECKPOINTS = {
    "paper_low": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_batchnorm_lowres.pth",
        "dataset_variant": "cholect50",
        "kfold": None,
        "use_ln": False,
        "expected_test_frames": 21251,
        "note": "Official README hidden CholecT50 RDV low-res checkpoint on original paper split.",
    },
    "challenge_k0_on_paper_split": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth",
        "dataset_variant": "cholect50",
        "kfold": None,
        "use_ln": False,
        "expected_test_frames": 21251,
        "note": "Challenge checkpoint evaluated on original paper split.",
    },
    "challenge_k0_on_challenge_split": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_challenge_k0_batchnorm_lowres.pth",
        "dataset_variant": "cholect50-challenge",
        "kfold": None,
        "use_ln": False,
        "expected_test_frames": 8200,
        "note": "Challenge checkpoint evaluated on challenge split.",
    },
    "crossval_k1": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_crossval_k1_layernorm_lowres.pth",
        "dataset_variant": "cholect50-crossval",
        "kfold": 1,
        "use_ln": True,
        "expected_test_frames": 21895,
        "note": "Official CholecT50 crossval k1 layernorm checkpoint.",
    },
    "crossval_k2": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_crossval_k2_layernorm_lowres.pth",
        "dataset_variant": "cholect50-crossval",
        "kfold": 2,
        "use_ln": True,
        "expected_test_frames": None,
        "note": "Official CholecT50 crossval k2 layernorm checkpoint.",
    },
    "crossval_k3": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_crossval_k3_layernorm_lowres.pth",
        "dataset_variant": "cholect50-crossval",
        "kfold": 3,
        "use_ln": True,
        "expected_test_frames": None,
        "note": "Official CholecT50 crossval k3 layernorm checkpoint.",
    },
    "crossval_k4": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_crossval_k4_layernorm_lowres.pth",
        "dataset_variant": "cholect50-crossval",
        "kfold": 4,
        "use_ln": True,
        "expected_test_frames": None,
        "note": "Official CholecT50 crossval k4 layernorm checkpoint.",
    },
    "crossval_k5": {
        "checkpoint": WEIGHTS_ROOT / "rendezvous_l8_cholect50_crossval_k5_layernorm_lowres.pth",
        "dataset_variant": "cholect50-crossval",
        "kfold": 5,
        "use_ln": True,
        "expected_test_frames": None,
        "note": "Official CholecT50 crossval k5 layernorm checkpoint.",
    },
}


def build_command(config, batch_size, num_workers):
    cmd = [
        sys.executable,
        "run.py",
        "--test",
        "--dataset_variant",
        config["dataset_variant"],
        "--data_dir",
        str(PREPARED_DATA),
        "--test_ckpt",
        str(config["checkpoint"]),
        "--batch",
        str(batch_size),
        "--num_workers",
        str(num_workers),
    ]
    if config["kfold"] is not None:
        cmd.extend(["--kfold", str(config["kfold"])])
    if config["use_ln"]:
        cmd.append("--use_ln")
    return cmd


def print_plan(selected):
    print("Official RDV reproduction run plan")
    print("=" * 42)
    print(f"Data dir: {PREPARED_DATA}")
    print(f"RDV code: {RDV_ROOT}")
    print()
    for name in selected:
        config = CHECKPOINTS[name]
        frames = config["expected_test_frames"]
        estimate = "unknown, likely 4-8 min" if frames is None else f"about {max(2, round(frames / 4000))}-{max(4, round(frames / 2500))} min"
        print(f"- {name}")
        print(f"  checkpoint: {config['checkpoint'].name}")
        print(f"  split: {config['dataset_variant']}" + (f" k{config['kfold']}" if config["kfold"] else ""))
        print(f"  expected frames: {frames if frames is not None else 'not pre-counted'}")
        print(f"  time estimate: {estimate}")
        print(f"  note: {config['note']}")
    print()
    print("This script only runs when --execute is provided.")


def run_one(name, batch_size, num_workers):
    config = CHECKPOINTS[name]
    if not config["checkpoint"].exists():
        raise FileNotFoundError(f"Missing checkpoint: {config['checkpoint']}")
    cmd = build_command(config, batch_size, num_workers)
    print(f"\nRunning {name}")
    print(" ".join(str(x) for x in cmd))
    start = time.time()
    subprocess.run(cmd, cwd=RDV_ROOT, check=True)
    minutes = (time.time() - start) / 60.0
    print(f"Finished {name} in {minutes:.1f} min")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", choices=sorted(CHECKPOINTS), help="Case to run. Repeatable.")
    parser.add_argument("--all", action="store_true", help="Run all known official cases.")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--execute", action="store_true", help="Actually run the selected cases.")
    args = parser.parse_args()

    if args.all:
        selected = list(CHECKPOINTS)
    else:
        selected = args.case or ["paper_low", "challenge_k0_on_paper_split"]

    print_plan(selected)
    if not args.execute:
        return

    for name in selected:
        run_one(name, args.batch, args.num_workers)


if __name__ == "__main__":
    main()
