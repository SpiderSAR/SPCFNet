# SPCF-Net for flood detection on MCST-Flood

This release contains the full SPCF-Net model (E2), the five controls used to study input combinations and fusion, and their shared training and evaluation scripts. It covers MCST-Flood. The dataset, trained weights, external baselines and third-party data are separate from this source archive.

## Set up

Use Python 3.10 and a PyTorch build compatible with your hardware. The reference environment uses Python 3.10.14, PyTorch 2.2.2 and torchvision 0.17.2. Run the commands below from this directory. CUDA is selected when available. Pass `--device cpu` to use the CPU.

```bash
python -m pip install -r requirements.txt
```

From the companion MCST-Flood record, extract all four ZIPs into a single directory and keep the original folder names. The examples use a sibling directory called `MCST-Flood`. Change `--data-root` to match your local directory.

```text
MCST-Flood/
    pre_Opt/
    pre_SAR/
    post_SAR/
    labels/
SPCF-Net/
    prepare_data.py
    train.py
    train_ablations.py
    test.py
```

## Prepare a local partition

The dataset contains the complete set of 2,073 samples. Individual study assignments are not distributed. Run this command before training, using a writable directory for the extracted data.

```bash
python prepare_data.py --data-root ../MCST-Flood
```

- **Default.** On first use, the script shuffles the samples within each region and writes a new local `splits.csv` with 1,243 training, 414 validation and 416 test samples. The regional counts match the aggregate table in the data README. Actual assignments will differ from the study.
- **Custom.** To choose your own assignments or subset sizes, place a UTF-8 `splits.csv` in the data root before running the command. Use the header `filename,split`. Each row contains one TIFF basename including its extension and one of `train`, `valid` or `test`. Assign every sample exactly once and keep all subsets nonempty. All four rasters for a sample follow the same assignment.
- **Reuse.** Preparation validates an existing table without overwriting it. It computes band means and population standard deviations using training images only and writes `spcfnet_normalization.json`. Keep both local files for all groups and future evaluations. Archive both locally before changing the partition. For a new partition, use a separate data directory or move the two local files aside and rerun preparation.
- **Evaluation.** Training saves a partition fingerprint and statistics with each checkpoint in `config.json`. Evaluation checks these against the local files when available. Report the partition protocol with your results. A new partition can change the scores.

## Train and evaluate

First check the installation with one training batch and one validation batch per group. The resulting weights serve only to check the workflow.

```bash
python train_ablations.py --data-root ../MCST-Flood --smoke-test --batch-size 1
```

Choose one training command. The first runs the main model. The second runs all six groups, including the main model. The third illustrates a subset.

```bash
python train.py --data-root ../MCST-Flood
python train_ablations.py --data-root ../MCST-Flood
python train_ablations.py --data-root ../MCST-Flood --groups C3 C4 E1
```

Use `--epochs`, `--batch-size`, `--num-workers` and `--output-root` to override runtime settings. Each run creates a new directory under `runs/` by default. The group directory holds `config.json`, curves, a log and two state dictionaries. The script saves `best_loss.pth` at minimum validation loss and updates `best_metric.pth` when both validation IoU and F1 improve. Keep the configuration and weights together.

Replace `RUN_DIR` with the run directory printed by training. Use the group name matching the weights.

```bash
python test.py --data-root ../MCST-Flood --model E2 --checkpoint RUN_DIR/E2_preOpt_preSAR_postSAR_cmcca/best_metric.pth
```

The test script processes every tile in the local test subset (416 for the default partition). Use `--max-samples 2` for a short check and `--output-dir` to specify a fresh destination. It aggregates pixel counts across tiles to calculate precision, recall, F1, IoU and overall accuracy. The output includes `test_metrics.txt`, binary PNG predictions (0 or 255) and RGB error maps. White denotes true positives, red false positives, blue false negatives and black true negatives.

## Experimental design

Every configuration reads the same paired tiles. Each source is standardized band by band with the training-set means and population standard deviations computed by `prepare_data.py`. Input substitutions are applied **after** standardization.

| Group | Inputs used | Fusion |
| --- | --- | --- |
| C1 | Pre- and post-event SAR | Shared SAR encoder, concatenation and projection |
| C2 | Pre-event optical and post-event SAR | Separate encoders, concatenation and projection |
| C3 | Pre-event optical and two copies of post-event SAR | CMCCA uses post-event SAR in the pre-event SAR slot |
| C4 | Pre-event SAR expanded to four channels, pre-event SAR and post-event SAR | CMCCA uses the expanded SAR tensor in the optical slot |
| E1 | Pre-event optical, pre-event SAR and post-event SAR | Concatenation, 1 × 1 convolution, batch normalization and ReLU replace CMCCA |
| E2 | Pre-event optical, pre-event SAR and post-event SAR | Full SPCF-Net with CMCCA |

C4 repeats each pre-event SAR channel twice, in the order VV, VV, VH, VH. E1 retains the four subsequent post-event SAR fusion blocks. C3, C4 and E2 can have identical parameter shapes. Their forward passes differ.

## Implementation and defaults

- `Network/Mynetwork/modality_ablations.py` selects the group. E2 uses `SiameseSAR_OptChangeNet_final` in `PVTEncoder.py`. The optical stream uses ShuffleNet. The SAR streams share a ShuffleNet/PVT encoder. At four scales the model fuses the pre-event features through recurrent cross-modal criss-cross attention in `CCAttention.py`, then incorporates post-event SAR and decodes the resulting features.
- Training uses 100 epochs, batches of 3, Adam with learning rate and weight decay both set to 0.0001, betas (0.9, 0.999) and epsilon 1e-8. The objective adds focal loss (alpha 0.25, gamma 2) and Dice loss with equal weights. The training loader shuffles tiles and drops the last incomplete batch. Validation and testing keep all tiles.
- Predictions use a sigmoid probability strictly above 0.5 by default. Independent training runs may produce different scores. The smoke test verifies execution only.

