from src.utils import load_config
from torch.utils.data import Dataset, DataLoader
import torch
import rasterio
import numpy as np
from pathlib import Path
import argparse


def load_and_stack_rasters(config, modalities) -> np.ndarray:
    """
    Load and stack raster data from the specified modalities.
    """
    rasters = []
    for modality in modalities:
        raster_path = Path(config["paths"][modality])
        with rasterio.open(raster_path) as src:
            array = src.read().astype(np.float32)
            if src.nodata is not None:
                array[array == src.nodata] = np.nan
            rasters.append(array)
    return np.concatenate(rasters, axis=0)

def split_train_val(image: np.ndarray, mask: np.ndarray, val_fraction: float = 0.2, val_location: str = "bottom") -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Split the dataset into training and validation sets.

    Args:
        image (np.ndarray): The image data as a numpy array.
        mask (np.ndarray): The mask data as a numpy array.
        val_fraction (float): The fraction of the dataset to use for validation.
        val_location (str): The location to split the dataset.

    Returns:
        tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]: The training and validation sets.
    """

    _, h, w = image.shape
    val_rows = int(h * val_fraction)
    val_cols = int(w * val_fraction)

    if val_location == "top":
        val_img, train_img = image[:, :val_rows, :], image[:, val_rows:, :]
        val_mask, train_mask = mask[:val_rows, :], mask[val_rows:, :]
    elif val_location == "bottom":
        val_img, train_img = image[:, -val_rows:, :], image[:, :-val_rows, :]
        val_mask, train_mask = mask[-val_rows:, :], mask[:-val_rows, :]
    elif val_location == "left":
        val_img, train_img = image[:, :, :val_cols], image[:, :, val_cols:]
        val_mask, train_mask = mask[:, :val_cols], mask[:, val_cols:]
    elif val_location == "right":
        val_img, train_img = image[:, :, -val_cols:], image[:, :, :-val_cols]
        val_mask, train_mask = mask[:, -val_cols:], mask[:, :-val_cols]
    else:
        raise ValueError(f"Invalid val_location: {val_location}. Must be one of ['top', 'bottom', 'left', 'right'].")

    return (train_img, train_mask), (val_img, val_mask)

def compute_channel_stats(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the mean and standard deviation for each channel in the image.

    Args:
        image (np.ndarray): The image data as a numpy array.

    Returns:
        tuple[np.ndarray, np.ndarray]: The mean and standard deviation for each channel.
    """
    means = np.nanmean(image, axis=(1, 2), keepdims=True)
    stds = np.nanstd(image, axis=(1, 2), keepdims=True)
    stds = np.where(stds < 1e-6, 1.0, stds)  # Avoid division by zero
    return means.astype(np.float32), stds.astype(np.float32)

def normalise_image(image: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """
    Normalise the image using the provided means and standard deviations.

    Args:
        image (np.ndarray): The image data as a numpy array.
        means (np.ndarray): The mean values for each channel.
        stds (np.ndarray): The standard deviation values for each channel.

    Returns:
        np.ndarray: The normalised image.
    """
    return np.nan_to_num((image - means) / stds, nan=0.0, posinf=0.0, neginf=0.0)

class TilePatchDataset(Dataset):
    """
    A PyTorch Dataset class for loading image and label patches from raster data.
    """

    def __init__(
            self, 
            image: np.ndarray, 
            label: np.ndarray, 
            patch_size: int = 64, 
            stride: int = 32, 
            augment: bool = False
        ):
        """
        Initialize the dataset.

        Args:
            image (np.ndarray): The image data as a numpy array.
            label (np.ndarray): The label data as a numpy array.
            patch_size (int): The size of the patches to extract from the raster data.
            stride (int): The stride for extracting patches.
            augment (bool): Whether to apply data augmentation.
        """
        self.image = image
        self.label = label
        self.patch_size = patch_size
        self.stride = stride
        self.augment = augment

        _, h, w = self.image.shape

        self.coords = [
            (r, c)
            for r in range(0, h - self.patch_size + 1, self.stride)
            for c in range(0, w - self.patch_size + 1, self.stride)
        ]

    def __len__(self):
        """
        Return the number of patches in the dataset.

        Returns:
            int: The number of patches.
        """
        return len(self.coords)

    def __getitem__(self, idx):
        """
        Get a patch of image and label data.

        Args:
            idx (int): The index of the patch to retrieve.
        """
        r, c = self.coords[idx]
        p = self.patch_size

        image_patch = self.image[:, r:r+p, c:c+p]
        label_patch = self.label[r:r+p, c:c+p]

        if self.augment:
            # random horizontal flip
            if np.random.rand() > 0.5:
                image_patch = np.flip(image_patch, axis=2)
                label_patch = np.flip(label_patch, axis=1)
            # random vertical flip
            if np.random.rand() > 0.5:
                image_patch = np.flip(image_patch, axis=1)
                label_patch = np.flip(label_patch, axis=0)
            # random 90-degree rotation in 90-degree increments
            k = np.random.randint(0, 4)
            if (k > 0):
                image_patch = np.rot90(image_patch, k=k, axes=(1, 2))
                label_patch = np.rot90(label_patch, k=k, axes=(0, 1))

        image_tensor = torch.from_numpy(image_patch.copy()).float()
        label_tensor = torch.from_numpy(label_patch.copy()).long()
        return image_tensor, label_tensor

def build_dataloaders(config: dict, run_name: str) -> tuple[DataLoader, DataLoader, dict]:
    """
    Build PyTorch DataLoaders for training and validation datasets.

    Args:
        config (dict): The configuration dictionary.
        run_name (str): The name of the current run.

    Returns:
        tuple[DataLoader, DataLoader, dict]: The training and validation DataLoaders, and metadata needed by training loop.
    """
    # load active modalities for the current run
    modalities = config["runs"][run_name]["modalities"]
    active_modalities = [m for m, enabled in modalities.items() if enabled]
    print(f"Active modalities: {active_modalities}")

    # load and stack raster data for the specified modalities
    image = load_and_stack_rasters(config, active_modalities)

    label_path = Path(config["paths"]["labels_out"])
    with rasterio.open(label_path) as src:
        label = src.read(1).astype(np.int64)

    # Split the dataset into training and validation sets
    (train_img, train_mask), (val_img, val_mask) = split_train_val(
        image, label, val_fraction=config["data"]["val_split_fraction"], val_location=config["data"]["val_split_location"]
    )

    # compute channel-wise mean and std then normalise
    means, stds = compute_channel_stats(train_img)
    train_img = normalise_image(train_img, means, stds)
    val_img = normalise_image(val_img, means, stds)

    patch_size = config["data"].get("patch_size", 64)
    batch_size = config["training"].get("batch_size", 16)
    stride = config["data"].get("stride", 32)
    val_stride = patch_size  # for validation, use non-overlapping patches

    train_dataset = TilePatchDataset(train_img, train_mask, patch_size=patch_size, stride=stride, augment=True)
    val_dataset = TilePatchDataset(val_img, val_mask, patch_size=patch_size, stride=val_stride, augment=False)

    # Build DataLoaders for training and validation datasets, num_workers=0 avoids process spawn overhead on Windows
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    metadata = {
        "in_channels": image.shape[0],
        "mean": means.squeeze(),
        "std": stds.squeeze(),
        "train_mask": train_mask
    }

    return train_loader, val_loader, metadata

# test dataloader
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test for TilePatchDataset.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--run", type=str, default="s2_only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_loader, val_loader, meta = build_dataloaders(cfg, run_name=args.run)

    print(f"Run: {args.run} | In channels: {meta['in_channels']}")
    print(f"Train patches: {len(train_loader.dataset)} | Val patches: {len(val_loader.dataset)}")

    imgs, masks = next(iter(train_loader))
    print(f"Train batch | img: {tuple(imgs.shape)} {imgs.dtype} | mask: {tuple(masks.shape)} {masks.dtype}")
    print(f"NaNs in batch: {torch.isnan(imgs).any().item()} | Unique classes: {torch.unique(masks).tolist()}")
