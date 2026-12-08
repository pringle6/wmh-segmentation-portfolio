import numpy as np
import nibabel as nib
import torch

from pathlib import Path

from src.dataset import normalize_flair, pad_volume
from src.model import UNet2D

def load_model(checkpoint_path, device):

    model = UNet2D().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model

@torch.inference_mode()
def predict_volume(model,
                   image,
                   device,
                   batch_size=8,
                   threshold=0.5):

    x, y, z, = image.shape

    padded = pad_volume(normalize_flair(image))

    slices = np.moveaxis(padded, 2, 0)

    slices = torch.from_numpy(
        np.ascontiguousarray(slices)
    ).unsqueeze(1)

    predictions = []

    for start in range(0, z, batch_size):
        batch = slices[
            start:start + batch_size
        ].to(device)

        logits = model(batch)
        probabilities = torch.sigmoid(logits)

        masks = (
            probabilities >= threshold
        ).to(torch.uint8)

        predictions.append(
            masks.cpu().numpy()
        )

    prediction = np.concatenate(
        predictions, axis=0
    ).squeeze(1)

    prediction = np.moveaxis(
        prediction, 0, 2
    )

    pad_x = (256 - x) // 2
    pad_y = (256 - y) // 2

    prediction = prediction[
        pad_x:pad_x + x,
        pad_y:pad_y + y,
        :
    ]

    assert prediction.shape == image.shape

    return prediction

def predict_patient(
    model,
    flair_path,
    output_path,
    device,
    batch_size=8,
    threshold=0.5,
):

    flair = nib.load(flair_path)

    image = flair.get_fdata(
        dtype=np.float32
    )

    prediction = predict_volume(
        model,
        image,
        device,
        batch_size=batch_size,
        threshold=threshold,
    )

    header = flair.header.copy()
    header.set_data_dtype(np.uint8)

    prediction_nifti = nib.Nifti1Image(
        prediction,
        flair.affine,
        header
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    nib.save(
        prediction_nifti,
        output_path
    )

    return prediction
