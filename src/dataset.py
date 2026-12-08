import numpy as np
import nibabel as nib
import torch

from pathlib import Path
from torch.utils.data import Dataset

def normalize_flair(image):
    foreground = image > 0
    if not foreground.any():
        return np.zeros_like(image, dtype=np.float32)

    mean = image[foreground].mean()
    std = image[foreground].std()

    normalized = np.zeros_like(image, dtype=np.float32)

    normalized[foreground] = (
        image[foreground] - mean
    ) / max(std, 1e-8)

    return normalized

def pad_volume(volume, target_shape=(256, 256)):
    x, y, z = volume.shape

    pad_x = target_shape[0] - x
    pad_y = target_shape[1] - y

    if pad_x < 0 or pad_y < 0:
        raise ValueError("Volume exceeds target dimensions")

    padding = (
        (pad_x // 2, pad_x - pad_x // 2),
        (pad_y // 2, pad_y - pad_y // 2),
        (0, 0)
    )

    return np.pad(volume, padding, mode="constant")

class WMHDataset2D(Dataset):

    def __init__(self, training_dir, patients):

        self.training_dir = Path(training_dir)
        self.volumes = []
        self.samples = []

        for patient in patients:
            patient_dir = self.training_dir / patient

            flair = nib.load(
                patient_dir / "orig/FLAIR.nii.gz"
            )

            mask = nib.load(
                patient_dir / "wmh.nii.gz"
            )

            image = flair.get_fdata(dtype=np.float32)
            labels = mask.get_fdata(dtype=np.float32)

            if image.shape != labels.shape:
                raise ValueError(f"Shape mismatch: {patient}")

            image = pad_volume(normalize_flair(image))

            target = pad_volume(
                (labels == 1).astype(np.uint8)
            )

            valid = pad_volume(
                (labels != 2).astype(np.uint8)
            )

            volume_idx = len(self.volumes)

            self.volumes.append((image, target, valid))

            for z in range(image.shape[2]):
                self.samples.append((volume_idx, z))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        volume_idx, z = self.samples[idx]

        image, target, valid = self.volumes[volume_idx]

        image = torch.from_numpy(
            image[:, :, z,].astype(np.float32)
        ).unsqueeze(0)

        target = torch.from_numpy(
            target[:, :, z].astype(np.float32)
        ).unsqueeze(0)

        valid = torch.from_numpy(
            valid[:, :, z].astype(np.float32)
        ).unsqueeze(0)

        return image, target, valid
