# MCST-Flood

MCST-Flood contains 2,073 matched flood-detection samples from five regions. Each sample comprises a pre-event optical tile, pre-event and post-event synthetic aperture radar (SAR) tiles, and a binary flood mask. The release contains 8,292 GeoTIFFs. Each tile is 256 × 256 pixels with 10 m pixel spacing.

## Download

Save all four archives from [MCST-Flood V1.0.0](https://github.com/SpiderSAR/SPCFNet/releases/tag/MCST-Flood) in `dataset/`. Click each filename below to download it.

| Archive | Extracted folder | Contents | Bands | Stored type |
| --- | --- | --- | ---: | --- |
| [SPCFNet-pre-opt.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-pre-opt.zip) | pre_Opt/ | Pre-event optical imagery | 4 | uint16 |
| [SPCFNet-pre-sar.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-pre-sar.zip) | pre_SAR/ | Pre-event SAR | 2 | float32 |
| [SPCFNet-post-sar.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-post-sar.zip) | post_SAR/ | Post-event SAR | 2 | float32 |
| [SPCFNet-labels.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-labels.zip) | labels/ | Flood mask | 1 | uint8 |

### Verify and extract

Save [SHA256SUMS.txt](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SHA256SUMS.txt) alongside the ZIPs if you have not cloned the repository. From that directory, run `sha256sum -c SHA256SUMS.txt` on systems with GNU coreutils. In PowerShell, run `Get-FileHash *.zip -Algorithm SHA256` and compare each hash with the [checksum list](SHA256SUMS.txt).

Extract each ZIP in place so that `pre_Opt/`, `pre_SAR/`, `post_SAR/` and `labels/` sit directly under `dataset/`.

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

Follow the [setup and partition instructions](../code/README.md#set-up) to generate or supply a split and compute normalization statistics from the training images. Keep the split and statistics together for all experiments.

When using the data, cite the dataset version and describe how you assigned samples to subsets.
