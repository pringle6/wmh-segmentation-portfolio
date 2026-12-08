import hashlib
import time
import torch
import pandas as pd

from pathlib import Path
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from src.dataset import WMHDataset2D
from src.model import UNet2D
from src.losses import MaskedBCEDiceLoss

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    total_loss = 0

    for images, targets, valid in tqdm(
        loader, desc="Training", leave=False
    ):

        images = images.to(device)
        targets = targets.to(device)
        valid = valid.to(device)

        optimizer.zero_grad()

        logits = model(images)

        loss = criterion(logits, targets, valid)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)

@torch.no_grad()
def validate(model, loader, criterion, device):

    model.eval()

    total_loss = 0
    intersection = 0
    predicted_voxels = 0
    target_voxels = 0

    for images, targets, valid in loader:

        images = images.to(device)
        targets = targets.to(device)
        valid = valid.to(device)

        logits = model(images)

        loss = criterion(logits, targets, valid)

        total_loss += loss.item() * images.size(0)

        predictions = (
            torch.sigmoid(logits) >= 0.5
        ).float()

        predictions = predictions * valid
        targets = targets * valid

        intersection += (predictions * targets).sum().item()

        predicted_voxels += predictions.sum().item()
        target_voxels += targets.sum().item()

    dice = (
        2 * intersection + 1e-6
    ) / (
        predicted_voxels + target_voxels + 1e-6
    )

    return total_loss / len(loader.dataset), dice

def save_checkpoint(state, path):
    temporary_path = path.with_name(f".{path.name}.tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def train_fold(
    training_dir,
    folds_path,
    output_dir,
    fold=0,
    epochs=100,
    batch_size=8,
    learning_rate=1e-4,
    patience=15,
    seed=42,
    resume=False,
    commit_epoch=None,
):

    if fold not in range(5) or min(epochs, batch_size, patience) < 1:
        raise ValueError("Invalid fold, epoch count, batch size, or patience")

    torch.manual_seed(seed + fold)
    shuffle = torch.Generator().manual_seed(seed + fold)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    folds = pd.read_csv(folds_path)

    if not folds["patient"].is_unique or set(folds["fold"]) != set(range(5)):
        raise ValueError("Expected unique patients assigned to all five folds")

    test_fold = fold
    val_fold = (fold + 1) % 5

    train_patients = folds.loc[
        ~folds["fold"].isin([test_fold, val_fold]),
        "patient"
    ].tolist()

    val_patients = folds.loc[
        folds["fold"] == val_fold,
        "patient"
    ].tolist()

    print("Device:", device)
    print("Training patients:", len(train_patients))
    print("Validation patients:", len(val_patients))

    train_dataset = WMHDataset2D(
        training_dir, train_patients
    )

    val_dataset = WMHDataset2D(
        training_dir, val_patients
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    model = UNet2D().to(device)

    criterion = MaskedBCEDiceLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    output_dir = Path(output_dir) / f"fold_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)

    best_dice = -1.0
    epochs_without_improvement = 0
    history = []

    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best_model.pt"
    history_path = output_dir / "history.csv"
    config = {
        "fold": fold, "epochs": epochs, "batch_size": batch_size,
        "learning_rate": learning_rate, "patience": patience, "seed": seed,
        "folds_sha256": hashlib.sha256(Path(folds_path).read_bytes()).hexdigest(),
    }
    start_epoch = 1
    if resume:
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume requires the original training settings and fold file")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        shuffle.set_state(state["shuffle_state"])
        history = state["history"]
        best_dice = state["best_dice"]
        epochs_without_improvement = state["epochs_without_improvement"]
        start_epoch = state["epoch"] + 1
        if not best_path.exists():
            raise FileNotFoundError(best_path)
    elif any(path.exists() for path in (latest_path, best_path, history_path)):
        raise FileExistsError(f"Existing training results in {output_dir}. Use resume or a new run.")

    if epochs_without_improvement >= patience:
        return pd.DataFrame(history)

    for epoch in range(start_epoch, epochs + 1):

        start = time.perf_counter()

        train_loss = train_one_epoch(
            model, train_loader,
            criterion, optimizer, device
        )

        val_loss, val_dice = validate(
            model, val_loader,
            criterion, device
        )

        elapsed = time.perf_counter() - start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "seconds": elapsed
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | "
            f"Dice: {val_dice:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        checkpoint = {
            "epoch": epoch,
            "fold": fold,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_dice": val_dice,
        }
        improved = val_dice > best_dice
        if improved:
            best_dice = val_dice
            epochs_without_improvement = 0
            save_checkpoint(checkpoint, best_path)
        else:
            epochs_without_improvement += 1

        pd.DataFrame(history).to_csv(history_path.with_suffix(".tmp"), index=False)
        history_path.with_suffix(".tmp").replace(history_path)
        save_checkpoint({
            **checkpoint,
            "config": config,
            "history": history,
            "best_dice": best_dice,
            "epochs_without_improvement": epochs_without_improvement,
            "shuffle_state": shuffle.get_state(),
        }, latest_path)
        if commit_epoch is not None:
            commit_epoch()
        print(f"Epoch {epoch} checkpoint persisted", flush=True)

        if epochs_without_improvement >= patience:
            print("Early stopping triggered")
            break

    return pd.DataFrame(history)