from src.data.dataset import build_dataloaders
from src.models.unet import UNet
from src.utils import load_config

import torch
import torch.nn as nn

import numpy as np
import argparse


def set_seed(seed: int) -> None:
    """
    Set seed in pytorch.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net for UK fuel-type segmentation.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml") # argument to specify which config to load
    parser.add_argument("--run", type=str, default="s2_only") # argument to specify which model to run in the config
    args = parser.parse_args

    # load config
    config = load_config(args.config)
    train_config = config["training"]
    model_config = config["model", {}]

    # set the seed in pytorch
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


if __name__ == "__main__":
    main()