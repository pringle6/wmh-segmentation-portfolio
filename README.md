# White matter hyperintensity segmentation

A PyTorch implementation of a 2D U-Net baseline for segmenting white matter hyperintensities (WMH) in brain FLAIR MRI. This portfolio snapshot contains the original implementation and a description of the method.

## Portfolio Release

This repository is a code-only release of a project developed, trained, and evaluated in a separate private repository. Performance metrics and visualizations are withheld pending clarification of dataset redistribution permissions.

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

The method was developed for FLAIR volumes from the WMH Segmentation Challenge. This snapshot contains no MRI data, annotations, fold assignments, weights, predictions, figures, or experimental results. Access and reuse of third-party material depend on the applicable dataset and challenge terms.

- Ronneberger, Fischer, and Brox (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://doi.org/10.1007/978-3-319-24574-4_28).
- Kuijf et al. (2019). [Standardized Assessment of Automatic Segmentation of White Matter Hyperintensities and Results of the WMH Segmentation Challenge](https://doi.org/10.1109/TMI.2019.2905770).
- Kuijf et al. (2022). [Data of the White Matter Hyperintensity (WMH) Segmentation Challenge](https://doi.org/10.34894/AECRSD), DataverseNL.

## License

The [MIT License](LICENSE) applies only to the original project code in `src/`. Third-party dependencies and materials retain their own terms.
