# SPCFNet Dataset

The dataset contains 2,073 matched samples for disaster change detection. Each sample has a pre-event optical image, a pre-event synthetic aperture radar (SAR) image, a post-event SAR image, and a label raster. All 8,292 files are in TIFF format.

| Release asset | Directory | Contents |
| --- | --- | --- |
| `SPCFNet-pre-opt.zip` | `pre_Opt/` | Pre-event optical imagery |
| `SPCFNet-pre-sar.zip` | `pre_SAR/` | Pre-event SAR imagery |
| `SPCFNet-post-sar.zip` | `post_SAR/` | Post-event SAR imagery |
| `SPCFNet-labels.zip` | `labels/` | Label rasters |

Download the four ZIP assets and `SHA256SUMS.txt` from the dataset release. Extract all four ZIPs into the same directory. TIFFs with the same basename across the four folders form a sample.

On systems with `sha256sum`, run `sha256sum -c SHA256SUMS.txt` in the download directory to verify the ZIPs.
