"""Train SPCF-Net or the six discussion configurations on MCST-Flood."""
import argparse
from pathlib import Path

import json
import math
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader_Siamese import SiameseFloodDataset
from Network.Mynetwork.modality_ablations import GROUP_NAMES, build_ablation
from utils.dice_loss import DiceLoss
from utils.focal_loss import FocalLoss
from utils.metrix_compute import evaluate_metrics


EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
BETAS = (0.9, 0.999)
EPS = 1e-8
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
FOCAL_WEIGHT = 1.0
DICE_WEIGHT = 1.0
THRESHOLD = 0.5


def run_phase(model, loader, criterion, progress, device, optimizer=None):
    training = optimizer is not None
    phase = "train" if training else "valid"
    progress.set_postfix_str(phase)
    model.train(training)
    losses, predictions, targets = [], [], []
    with torch.set_grad_enabled(training):
        for optical, pre, post, labels, names in loader:
            optical, pre, post, labels = [
                x.to(device, dtype=torch.float32, non_blocking=True)
                for x in (optical, pre, post, labels)
            ]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(optical, pre, post)
            loss = criterion(logits, labels)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"{progress.desc} {phase} loss={value}, samples={names}")
            losses.append(value)
            if training:
                loss.backward()
                optimizer.step()
            else:
                predictions.append((logits.sigmoid() > THRESHOLD).cpu())
                targets.append(labels.byte().cpu())
            progress.update(1)

    average = sum(losses) / len(losses)
    if training:
        return average
    iou, f1, recall, precision = evaluate_metrics(torch.cat(predictions), torch.cat(targets))
    return average, {"IoU": iou, "F1": f1, "Recall": recall, "Precision": precision}


def save_weights(model, path):
    temporary = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def draw_curves(directory, history):
    for filename, keys, ylabel in (
        ("loss_curve.png", ("Train Loss", "Val Loss"), "Loss"),
        ("metrics_curve.png", ("IoU", "F1", "Recall", "Precision"), "Validation score"),
    ):
        fig, ax = plt.subplots(figsize=(10, 5))
        for key in keys:
            ax.plot(
                range(1, len(history) + 1),
                [row[key] for row in history],
                label=key,
                marker="." if len(history) == 1 else None,
            )
        ax.set(xlabel="Epoch", ylabel=ylabel, title=directory.name)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.savefig(directory / filename, bbox_inches="tight")
        plt.close(fig)


def train_group(group, directory, train_data, valid_data, epochs, args):
    loader_options = dict(
        num_workers=args.num_workers,
        pin_memory=torch.device(args.device).type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_options
    )
    valid_loader = DataLoader(
        valid_data, batch_size=args.batch_size, shuffle=False, **loader_options
    )
    model = build_ablation(group).to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, betas=BETAS, eps=EPS
    )
    focal = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
    dice = DiceLoss()

    def criterion(logits, labels):
        return FOCAL_WEIGHT * focal(logits, labels) + DICE_WEIGHT * dice(logits, labels)

    directory.mkdir()
    settings = {
        "group": group,
        "model": GROUP_NAMES[group],
        "parameters": sum(p.numel() for p in model.parameters()),
        "split_id": train_data.split_id,
        "train_samples": len(train_data),
        "valid_samples": len(valid_data),
        "smoke_test": args.smoke_test,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "val_batch_size": args.batch_size,
        "threshold": THRESHOLD,
        "device": args.device,
        "num_workers": args.num_workers,
        "optimizer": "Adam",
        "lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "betas": BETAS,
        "eps": EPS,
        "focal_alpha": FOCAL_ALPHA,
        "focal_gamma": FOCAL_GAMMA,
        "focal_weight": FOCAL_WEIGHT,
        "dice_weight": DICE_WEIGHT,
        "normalization": {
            key: getattr(train_data, key)
            for key in (
                "opt_mean",
                "opt_std",
                "sar_pre_mean",
                "sar_pre_std",
                "sar_post_mean",
                "sar_post_std",
            )
        },
    }
    (directory / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    best_loss = best_metrics = None
    history = []
    with (directory / "train_log.txt").open("w", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            step = f"{group} {epoch}/{epochs}"
            with tqdm(
                total=len(train_loader) + len(valid_loader),
                desc=step,
                unit="batch",
                dynamic_ncols=True,
            ) as progress:
                train_loss = run_phase(
                    model, train_loader, criterion, progress, args.device, optimizer
                )
                val_loss, metrics = run_phase(model, valid_loader, criterion, progress, args.device)
                progress.set_postfix_str("done", refresh=False)
            row = {"epoch": epoch, "Train Loss": train_loss, "Val Loss": val_loss, **metrics}
            history.append(row)
            if best_loss is None or val_loss < best_loss["Val Loss"]:
                save_weights(model, directory / "best_loss.pth")
                best_loss = row
            if best_metrics is None or (
                metrics["IoU"] > best_metrics["IoU"] and metrics["F1"] > best_metrics["F1"]
            ):
                save_weights(model, directory / "best_metric.pth")
                best_metrics = row
            line = f"[{step}] " + ", ".join(f"{k}: {v:.6f}" for k, v in row.items() if k != "epoch")
            print(line, flush=True)
            print(line, file=log, flush=True)
    draw_curves(directory, history)
    return {"directory": directory.name, "best_metric": best_metrics, "best_loss": best_loss}


def main(default_groups=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=tuple(GROUP_NAMES),
        default=default_groups or list(GROUP_NAMES),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="One batch each for training and validation per group.",
    )
    args = parser.parse_args()
    if len(set(args.groups)) != len(args.groups):
        parser.error("Choose each group only once.")
    if min(args.epochs, args.batch_size) < 1 or args.num_workers < 0:
        parser.error("Invalid batch size, worker count or epoch count.")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Try --device cpu.")
    limit = args.batch_size if args.smoke_test else None
    train_data = SiameseFloodDataset(args.data_root, "train", limit)
    valid_data = SiameseFloodDataset(args.data_root, "valid", limit)
    if train_data.split_id != valid_data.split_id:
        raise ValueError("Training and validation must use the same partition.")
    if len(train_data) < args.batch_size:
        parser.error("Batch size exceeds training set size.")
    epochs = 1 if args.smoke_test else args.epochs
    prefix = "smoke" if args.smoke_test else "run"
    root = args.output_root / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    root.mkdir(parents=True, exist_ok=False)
    print(f"Output: {root.resolve()}", flush=True)
    summary = {}
    for group in args.groups:
        directory = root / f"{group}_{GROUP_NAMES[group]}"
        summary[group] = train_group(group, directory, train_data, valid_data, epochs, args)
        temporary = root / "validation_summary.tmp"
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        temporary.replace(root / "validation_summary.json")
    print(f"Finished: {root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
