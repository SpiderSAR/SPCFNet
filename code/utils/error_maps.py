"""RGB visualizations of binary flood predictions against reference masks."""

import numpy as np
from PIL import Image


def save_error_map(prediction, label, path):
    """Save a pixel-aligned PNG from two 2D boolean masks."""
    if prediction.ndim != 2 or prediction.shape != label.shape:
        raise ValueError(
            f"{path}: prediction and label must be aligned 2D masks, "
            f"got {prediction.shape} and {label.shape}"
        )

    rgb = np.zeros((*label.shape, 3), dtype=np.uint8)
    rgb[prediction & label] = (255, 255, 255)  # TP: white
    rgb[prediction & ~label] = (255, 0, 0)  # FP: red
    rgb[~prediction & label] = (0, 0, 255)  # FN: blue
    Image.fromarray(rgb).save(path)
