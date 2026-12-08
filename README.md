# White matter hyperintensity segmentation

A PyTorch implementation of a 2D U-Net baseline for segmenting white matter hyperintensities (WMH) in brain FLAIR MRI. The results below are from the completed run `2d-verified59-20261208`.

## Held-out performance

Five-fold patient-level cross-validation covered 59 patients. Each patient contributed one held-out volume, evaluated with the checkpoint selected on that rotation’s separate validation fold. The table summarizes scores across all 59 held-out patients.

| Metric | Mean | Median |
| --- | ---: | ---: |
| Dice | 0.8028 | 0.8348 |
| HD95 (mm) | 5.26 | 3.00 |
| Lesion precision | 0.7307 | 0.7500 |
| Lesion recall | 0.7163 | 0.7097 |
| Absolute lesion count error | 13.05 | 10 |

## Training and evaluation figures

![Training loss, validation loss, and validation Dice for all five folds](figures/training_curves.png)

[Validation Dice curves](figures/validation_dice.png)

![Aggregate distributions of held-out evaluation metrics](figures/metric_distributions.png)

![Aggregate held-out lesion count analysis](figures/lesion_count_analysis.png)

### Selected held-out segmentation overlays

![Two anonymized held-out axial FLAIR slices with reference and prediction contours](figures/segmentation_overlays.png)

The examples were selected near the lower and upper quartiles of held-out Dice. Each row shows the acquired axial slice with the largest reference WMH area for that example. Display changes include slice extraction, cropping, grayscale intensity windowing, and reference and prediction contours. The figure omits case labels and source image headers. Source imagery and annotations are from Kuijf et al., [DataverseNL v1.0](https://doi.org/10.34894/AECRSD), under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Method

- **Preprocessing.** Z-score normalize positive-intensity voxels within each FLAIR volume, zero-pad each axial slice to 256 × 256, and train on individual slices. Label 1 is the WMH target. Label 2 and padded pixels are excluded from the loss.
- **Training.** Train a single-channel U-Net with skip connections and a masked binary cross-entropy and soft Dice loss. The training loop uses Adam and selects the checkpoint with the highest validation Dice. Each of five rotations holds out one patient fold for testing, uses the next fold for validation, and trains on the other three.
- **Inference.** Apply sigmoid and a configurable threshold to slice logits, stack the predicted slices, and crop to the input volume dimensions. NIfTI export preserves the input affine.
- **Evaluation.** Evaluate held-out volumes with Dice, voxel-spacing-aware 95th percentile Hausdorff distance, and overlap-based lesion precision, recall, and count error using 3D connected components. The metrics exclude voxels with reference label 2.

## Code

| File | Purpose |
| --- | --- |
| [src/dataset.py](src/dataset.py) | FLAIR normalization, padding, and slice loading |
| [src/model.py](src/model.py) | 2D U-Net |
| [src/losses.py](src/losses.py) | Masked BCE–Dice loss |
| [src/train.py](src/train.py) | Fold training, validation, and checkpointing |
| [src/predict.py](src/predict.py) | Volumetric inference and NIfTI export |
| [src/metrics.py](src/metrics.py) | Volume and lesion metrics |

## Try the model on CPU

From the repository root with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python - <<'PY'
import torch
from src.model import UNet2D

model = UNet2D().eval()
with torch.inference_mode():
    logits = model(torch.zeros(1, 1, 64, 64))
print(logits.shape)
PY
```

The example uses randomly initialized weights and a synthetic tensor.

For training with independently authorized inputs, call `src.train.train_fold` from Python. Supply a local input directory, a CSV with unique `patient` entries (relative case directories) and integer `fold` values 0–4, and a local output directory. Each case directory should contain aligned NIfTI files at `orig/FLAIR.nii.gz` and `wmh.nii.gz`. Use a separate output directory for experimental artifacts.

## Data and references

The cohort comes from the WMH Segmentation Challenge. A mirror supplied all scans and masks. DataverseNL supplied the official checksum metadata. All 118 files used in this run (59 FLAIR scans and 59 reference masks) were rehashed and matched the published SHA-1 checksums for DataverseNL v1.0. Both files for Singapore/63 were excluded because its reference mask failed checksum verification.

Dr. Hugo Kuijf offered his qualified opinion that the requested materials could be shared in a professional portfolio under the DataverseNL license. His response was informal guidance. The release relies on the published dataset license. The checksum comparison verifies file integrity against DataverseNL.

- Ronneberger, Fischer, and Brox (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://doi.org/10.1007/978-3-319-24574-4_28).
- Kuijf et al. (2019). [Standardized Assessment of Automatic Segmentation of White Matter Hyperintensities and Results of the WMH Segmentation Challenge](https://doi.org/10.1109/TMI.2019.2905770).
- Kuijf et al. (2022). [Data of the White Matter Hyperintensity (WMH) Segmentation Challenge](https://doi.org/10.34894/AECRSD), DataverseNL.

## License

The [MIT License](LICENSE) applies only to the original project code in `src/`. Dataset-derived material is credited to Kuijf et al., DataverseNL v1.0 ([DOI 10.34894/AECRSD](https://doi.org/10.34894/AECRSD)), under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Third-party dependencies retain their own terms.
