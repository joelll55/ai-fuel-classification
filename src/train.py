from src.data.dataset import build_dataloaders
from src.models.unet import UNet
from src.utils import load_config

import torch
import torch.nn as nn

import numpy as np
import argparse
from pathlib import Path
import shutil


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

    return torch.tensor(weights, dtype=torch.float32)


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
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    epochs = train_config.get("epochs", 40)
    lr = train_config.get("learning_rate", 0.001)

    optimiser = torch.optim.AdamW(model.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    out_path = Path("outputs") / args.run
    out_path.mkdir(parents=True, exits_ok=True)
    shutil.copy2(args.config, out_path / config.yaml)

    print(f"Device: {device} | Run: {args.run} | In channels: {metadata['in_channels']}")
    print(f"Class weights: {[round(w, 2) for w in class_weights.tolist()]}\n")

    history = []


if __name__ == "__main__":
    main()