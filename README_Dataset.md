# MCST-Flood

MCST-Flood contains 2,073 matched flood-detection samples from five regions. Each sample comprises a pre-event optical tile, pre-event and post-event synthetic aperture radar (SAR) tiles, and a binary flood mask. The release contains 8,292 GeoTIFFs. Each tile is 256 × 256 pixels with 10 m pixel spacing.

## Files

| Archive | Extracted folder | Contents | Bands | Stored type |
| --- | --- | --- | ---: | --- |
| SPCFNet-pre-opt.zip | pre_Opt/ | Pre-event optical imagery | 4 | uint16 |
| SPCFNet-pre-sar.zip | pre_SAR/ | Pre-event SAR | 2 | float32 |
| SPCFNet-post-sar.zip | post_SAR/ | Post-event SAR | 2 | float32 |
| SPCFNet-labels.zip | labels/ | Flood mask | 1 | uint8 |

Match files by identical filename, including the suffix. For example, `Hebei_1024.tif` occurs in all four folders. Keep bands in the order stored in each file. The mask values are 0 for background and 1 for flooded pixels.

## Subset sizes by region

The table summarizes the study partition. The data record contains all samples together. It does not include individual training, validation or test assignments. The companion software can generate a new local partition with these regional counts or read a partition you supply. Matching the counts does not reproduce the original sample assignments.

| Region | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Hebei | 82 | 26 | 30 | 138 |
| Henan | 102 | 30 | 38 | 170 |
| Hunan | 129 | 41 | 54 | 224 |
| Jiangxi | 106 | 47 | 33 | 186 |
| Pakistan | 824 | 270 | 261 | 1,355 |
| **Total** | **1,243** | **414** | **416** | **2,073** |

## Use with SPCF-Net

1. Download the four ZIPs, this README and `SHA256SUMS.txt` into one directory. On systems with sha256sum, verify the download with `sha256sum -c SHA256SUMS.txt`.
2. Extract each archive in place. Avoid adding another directory level for each archive.
3. Run `python prepare_data.py --data-root DATA_DIR` from the companion SPCF-Net source directory. Replace `DATA_DIR` with the directory containing the four extracted folders. This creates a local partition and computes per-band statistics from its training images. For a custom partition, follow the software README before running this command.
4. Pass the same directory to the training and evaluation scripts. The loader standardizes imagery and leaves masks binary. Keep your partition and statistics together for all experiments.

When using the data, cite the dataset version and describe how you assigned samples to subsets. The companion SPCF-Net software has a separate record.
