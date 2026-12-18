# SPCF-Net for flood detection

SPCF-Net combines pre-event optical imagery with pre- and post-event SAR imagery to map flooding. The MCST-Flood dataset contains 2,073 matched samples from five regions, each with a binary flood mask.

## Getting started

1. [Download MCST-Flood](dataset/README.md#download). Save the four ZIPs from [Release V1.0.0](https://github.com/SpiderSAR/SPCFNet/releases/tag/MCST-Flood) in `dataset/`, verify their checksums and extract them there. Cloning the repository does not download the imagery.
2. [Set up SPCF-Net](code/README.md#set-up). Run the installation and data preparation commands from `code/`.
3. [Train and evaluate](code/README.md#train-and-evaluate) the full model or compare the six experimental configurations.
