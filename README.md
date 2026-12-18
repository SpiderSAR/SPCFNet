# SPCF-Net for flood detection

[Source code and training instructions](code/) · [MCST-Flood dataset](dataset/) · [Download all four archives from V1.0.0](https://github.com/SpiderSAR/SPCFNet/releases/tag/MCST-Flood)

SPCF-Net uses pre-event optical imagery and pre- and post-event SAR imagery to map flooding. MCST-Flood contains 2,073 matched samples from five regions, each with a binary flood mask.

## Prepare the data

Download these files into the cloned repository's `dataset/` directory. The archives are stored in GitHub Releases and are downloaded separately from the source code.

| Input | Archive |
| --- | --- |
| Pre-event optical | [SPCFNet-pre-opt.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-pre-opt.zip) |
| Pre-event SAR | [SPCFNet-pre-sar.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-pre-sar.zip) |
| Post-event SAR | [SPCFNet-post-sar.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-post-sar.zip) |
| Flood masks | [SPCFNet-labels.zip](https://github.com/SpiderSAR/SPCFNet/releases/download/MCST-Flood/SPCFNet-labels.zip) |

Verify the files against [SHA256SUMS.txt](dataset/SHA256SUMS.txt) and extract each archive directly into `dataset/`. Follow the [environment setup](code/README.md) before running these commands from the repository root.

```bash
cd code
python prepare_data.py --data-root ../dataset
```

Use `--data-root ../dataset` for training and evaluation from `code/`. The generated split matches the regional counts but does not recover the original sample assignments. Keep the split and training statistics for reproducible comparisons.
