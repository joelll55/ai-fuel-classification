from src.data.dataset import build_dataloaders
from src.losses import CombinedCEDiceLoss
from src.models.unet import UNet
from src.utils import load_config

import torch
import torch.nn as nn

import numpy as np
import argparse
from pathlib import Path
import shutil
import json

CLASS_NAMES = ["Broadleaf", "Conifer", "Heather", "Grassland_Arable", "Other"]

def set_seed(seed: int) -> None:
    """
    Set seed in pytorch.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_class_weights(train_mask: np.ndarray, num_classes: int) -> torch.Tensor:
    """
    Give each category a weight proportionally inverse to how much the category appears in the training dataset.
    i.e. Grassland is 60% of the training data so is is given a lower weight than other less prevalent classes.
    """
    # count coverage of classes in training mask
    class_counts = np.bincount(train_mask.ravel(), minlength=num_classes).astype(np.float64)
    # though unlikely, clamp all classes that don't show up to 1 to avoid division by 0 errors
    counts = np.maximum(class_counts, 1.0)
    # calculate weight vector
    weights = counts.sum() / (num_classes * counts)

    # UPDATE
    # This was doing a good job at dampening the effect of there being too much Grassland
    # however, it also had the side effect of taking the safe option on edges and tanking precision score
    # this aims to dampen the effect of the weighting to reduce this effect
    weights = np.sqrt(weights)

    return torch.tensor(weights, dtype=torch.float32)

def update_confusion_matrix(
    cm: np.ndarray,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int
) -> np.ndarray:
    p = preds.view(-1).cpu().numpy()
    t = targets.view(-1).cpu().numpy()

    valid = (t >= 0) & (t < num_classes)
    idx = t[valid] * num_classes + p[valid]
    cm += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm

def compute_metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    iou = tp / np.maximum(tp + fp + fn, 1e-8)
    f1 = (2 * tp) / np.maximum(2 * tp + fp + fn, 1e-8)
    acc = tp.sum() / np.maximum(cm.sum(), 1e-8)

    return {
        "accuracy": float(acc),
        "macro_f1": float(np.mean(f1)),
        "mean_iou": float(np.mean(iou)),
        "per_class_f1": {CLASS_NAMES[i]: float(f1[i]) for i in range(len(CLASS_NAMES))},
        "per_class_iou": {CLASS_NAMES[i]: float(iou[i]) for i in range(len(CLASS_NAMES))},
    }

def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimiser: torch.optim.Optimizer
) -> float:
    model.train() # set to training mode
    running_loss = 0.0

    for imgs, masks in loader:
        # send data and labels to same device as model
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimiser.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        optimiser.step()

        running_loss += loss.item() * imgs.size(0)

    return running_loss / len(loader.dataset)

@torch.no_grad
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int
) -> tuple[float, dict]:
    model.eval() # set to eval mode
    running_loss = 0.0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    for imgs, masks in loader:
        # send data and labels to same device as model
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(imgs)
        loss = criterion(logits, masks)
        running_loss += loss.item() * imgs.size(0)

        preds = logits.argmax(dim=1)
        cm = update_confusion_matrix(cm, preds, masks, num_classes)

    val_loss = running_loss / len(loader.dataset)
    return val_loss, compute_metrics(cm)

def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net for UK fuel-type segmentation.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml") # argument to specify which config to load
    parser.add_argument("--run", type=str, default="s2_only") # argument to specify which model to run in the config
    args = parser.parse_args()

    config = load_config(args.config)
    train_config = config["training"]
    model_config = config.get("model", {})

    set_seed(train_config.get("seed", 42))

    # configure pytorch to use GPU if available (CUDA only for now)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # build dataloaders ready for training/validation
    train_loader, val_loader, metadata = build_dataloaders(config, run_name=args.run)
    num_classes = model_config.get("num_classes", 5)

    # instantiate UNet instance with config values, and send to GPU if available
    model = UNet(
        in_channels=metadata["in_channels"],
        num_classes=num_classes,
        base_filters=model_config.get("base_filters", 32),
        dropout=model_config.get("dropout", 0.1)
    ).to(device)

    class_weights = compute_class_weights(metadata["train_mask"], num_classes).to(device)
    # UPDATE
    # New loss
    criterion = CombinedCEDiceLoss(weight=class_weights, ce_weight=0.5, dice_weight=0.5)
    # criterion = nn.CrossEntropyLoss(weight=class_weights)

    epochs = train_config.get("epochs", 40)
    lr = train_config.get("learning_rate", 0.001)

    optimiser = torch.optim.AdamW(model.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    out_path = Path("outputs") / args.run
    out_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out_path / "config.yaml")

    print(f"Device: {device} | Run: {args.run} | In channels: {metadata['in_channels']}")
    print(f"Class weights: {[round(w, 2) for w in class_weights.tolist()]}\n")

    best_f1 = -1.0 # tracks f1 score which is a more reliable way to track performance than pure accuracy alone
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, device, optimiser)
        val_loss, metrics = evaluate(model, val_loader, criterion, device, num_classes)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **metrics
        })

        marker = ""
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            marker = " *"
            torch.save(
                {
                    "epoch": epoch,
                    "in_channels": metadata["in_channels"],
                    "num_classes": num_classes,
                    "base_filters": model_config.get("base_filters", 32),
                    "model_state_dict": model.state_dict(),
                    "mean": metadata["mean"],
                    "std": metadata["std"],
                    "val_metrics": metrics,
                },
                out_path / "best_model.pt"
            )

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f} | mIoU: {metrics['mean_iou']:.4f}{marker}"
        )

    with open(out_path / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    best_ckpt = torch.load(out_path / "best_model.pt", weights_only=False)
    print(f"\nBest Macro F1: {best_f1:.4f} (epoch {best_ckpt['epoch']})")
    print("Per-class IoU at best epoch:")
    for name, val in best_ckpt["val_metrics"]["per_class_iou"].items():
        print(f"  {name:<18}: {val:.4f}")


if __name__ == "__main__":
    main()