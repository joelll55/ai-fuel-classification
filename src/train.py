from src.data.dataset import build_dataloaders
from src.models.unet import UNet
from src.utils import load_config

import torch
import torch.nn as nn

import numpy as np


def set_seed(seed: int) -> None:
    """
    Set seed in pytorch, consistent between models.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main() -> None:
    pass

if __name__ == "__main__":
    main()