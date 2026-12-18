"""Load paired MCST-Flood tiles using one local partition for every group."""
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from prepare_data import SOURCES, fingerprint, read_splits


class SiameseFloodDataset(Dataset):
    def __init__(self, root, split, limit=None):
        self.root = Path(root)
        groups = read_splits(self.root)
        self.file_names = groups[split][:limit]
        self.split_id = fingerprint(groups)
        settings = self.root / "spcfnet_normalization.json"
        if not settings.is_file():
            raise FileNotFoundError("Run prepare_data.py --data-root DATA_DIR first.")
        profile = json.loads(settings.read_text(encoding="utf-8"))
        if profile.get("split_id") != self.split_id:
            raise ValueError("Local partition changed. Run prepare_data.py again.")
        for key, (_, bands) in SOURCES.items():
            for suffix in ("mean", "std"):
                field = key + "_" + suffix
                values = np.asarray(profile["normalization"][field], dtype=np.float64)
                if (values.shape != (bands,) or not np.isfinite(values).all()
                        or (suffix == "std" and (values <= 0).any())):
                    raise ValueError(f"Invalid training statistics for {field}.")
                setattr(self, field, values.tolist())

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        name = self.file_names[idx]

        def image(folder, mean, std):
            with rasterio.open(self.root / folder / name) as src:
                data = src.read().astype(np.float32)
            if data.shape != (len(mean), 256, 256) or not np.isfinite(data).all():
                raise ValueError(f"Invalid raster in {folder}/{name}")
            for c in range(len(mean)):
                data[c] = (data[c] - mean[c]) / std[c]
            return torch.from_numpy(data)

        optical = image("pre_Opt", self.opt_mean, self.opt_std)
        pre = image("pre_SAR", self.sar_pre_mean, self.sar_pre_std)
        post = image("post_SAR", self.sar_post_mean, self.sar_post_std)
        with rasterio.open(self.root / "labels" / name) as src:
            label = src.read()
        if label.shape != (1, 256, 256) or not ((label == 0) | (label == 1)).all():
            raise ValueError(f"Invalid binary mask for {name}")
        return optical, pre, post, torch.from_numpy(label.astype(np.int64)), name
