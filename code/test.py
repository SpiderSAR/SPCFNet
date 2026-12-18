"""Evaluate a trained configuration on the held-out MCST-Flood test set."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader_Siamese import SiameseFloodDataset
from Network.Mynetwork.modality_ablations import GROUP_NAMES, build_ablation
from utils.error_maps import save_error_map


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(GROUP_NAMES), default="E2")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-samples", type=int, help="Evaluate only the first N tiles")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"]
    )
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.batch_size < 1 or args.num_workers < 0 or not 0 <= args.threshold <= 1:
        parser.error("Invalid batch size, worker count or prediction threshold")
    return args


def main():
    args = parse_args()
    checkpoint = args.checkpoint
    # C3, C4 and E2 can have identical tensor shapes despite different routing.
    config = checkpoint.with_name("config.json")
    settings = {}
    if config.is_file():
        settings = json.loads(config.read_text(encoding="utf-8"))
        group = settings.get("group")
        if group and group != args.model:
            raise ValueError(f"Checkpoint belongs to {group}. Use --model {group}.")
    output_dir = args.output_dir or checkpoint.parent / f"test_{args.model}_{checkpoint.stem}"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output_dir}")
    test_dataset = SiameseFloodDataset(args.data_root, "test", args.max_samples)
    if settings.get("split_id") and settings["split_id"] != test_dataset.split_id:
        raise ValueError("This checkpoint was trained on another partition. Restore its local files.")
    for key, values in settings.get("normalization", {}).items():
        if not np.allclose(getattr(test_dataset, key), values, rtol=1e-7, atol=1e-9):
            raise ValueError("Training statistics differ from the checkpoint configuration.")
    if not settings.get("split_id"):
        print("Warning: no partition identifier found. Verify the checkpoint and test subset.")
    device = torch.device(args.device)
    model = build_ablation(args.model).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.eval()
    prediction_dir = output_dir / "predictions"
    error_map_dir = output_dir / "error_maps"
    metrics_path = output_dir / "test_metrics.txt"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    error_map_dir.mkdir(parents=True, exist_ok=True)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )

    tp = fp = fn = tn = 0
    with torch.inference_mode():
        for *inputs, labels, names in tqdm(test_loader, desc=f"Testing {args.model}"):
            inputs = [
                tensor.to(device, dtype=torch.float32, non_blocking=True) for tensor in inputs
            ]
            labels = labels.to(device, non_blocking=True).bool()

            logits = model(*inputs)
            if logits.shape != labels.shape:
                raise ValueError(
                    f"Prediction and label shapes differ for {names[0]}: "
                    f"{tuple(logits.shape)} vs {tuple(labels.shape)}"
                )
            predictions = torch.sigmoid(logits) > args.threshold

            tp += torch.logical_and(predictions, labels).sum().item()
            fp += torch.logical_and(predictions, torch.logical_not(labels)).sum().item()
            fn += torch.logical_and(torch.logical_not(predictions), labels).sum().item()
            tn += (
                torch.logical_and(torch.logical_not(predictions), torch.logical_not(labels))
                .sum()
                .item()
            )

            prediction_arrays = predictions.squeeze(1).cpu().numpy()
            label_arrays = labels.squeeze(1).cpu().numpy()
            for prediction, label, name in zip(prediction_arrays, label_arrays, names):
                output_name = Path(name).with_suffix(".png").name
                Image.fromarray(prediction.astype(np.uint8) * 255).save(
                    prediction_dir / output_name
                )
                save_error_map(prediction, label, error_map_dir / output_name)

    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    oa = (tp + tn) / (tp + tn + fp + fn + eps)

    result = (
        "====================================\n"
        "SPCF-Net Pixel-wise Test Results\n"
        "====================================\n"
        f"Model: {args.model}\n"
        f"Checkpoint: {checkpoint.name}\n"
        f"Test images: {len(test_dataset)}\n"
        f"Threshold: {args.threshold}\n"
        f"TP: {tp}\nFP: {fp}\nFN: {fn}\nTN: {tn}\n"
        "------------------------------------\n"
        f"Precision: {precision:.6f}\n"
        f"Recall:    {recall:.6f}\n"
        f"F1-score:  {f1:.6f}\n"
        f"IoU:       {iou:.6f}\n"
        f"OA:        {oa:.6f}\n"
        "====================================\n"
    )
    print(result)
    metrics_path.write_text(result, encoding="utf-8")
    print(f"Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
