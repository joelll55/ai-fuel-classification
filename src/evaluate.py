import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from sklearn.metrics import confusion_matrix

from src.data.dataset import (
    compute_channel_stats,
    load_and_stack_rasters,
    normalise_image,
    split_train_val,
)
from src.models.unet import UNet  # adjust if your UNet class lives elsewhere
from src.utils import load_config


CLASS_COLORS = [
    "#228B22",  # 0: Broadleaf (forest green)
    "#004d00",  # 1: Conifer (dark green)
    "#8A2BE2",  # 2: Heather (purple)
    "#DAA520",  # 3: Grassland_Arable (goldenrod)
    "#708090",  # 4: Other (slate grey)
]


@torch.no_grad()
def predict_full_strip(
    model: torch.nn.Module,
    val_img: np.ndarray,
    patch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Tile the entire (C, H, W) validation strip, shifting edge tiles inward so no pixels are dropped."""
    model.eval()
    _, h, w = val_img.shape
    num_classes = None
    prob_sum = None
    counts = np.zeros((h, w), dtype=np.float32)

    # Cover the full strip, adding a final tile flush against the bottom/right edges
    rows = list(range(0, h - patch_size + 1, patch_size))
    if rows[-1] != h - patch_size:
        rows.append(h - patch_size)

    cols = list(range(0, w - patch_size + 1, patch_size))
    if cols[-1] != w - patch_size:
        cols.append(w - patch_size)

    for r in rows:
        for c in cols:
            patch = val_img[:, r : r + patch_size, c : c + patch_size]
            x = torch.from_numpy(patch).unsqueeze(0).float().to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            if prob_sum is None:
                num_classes = probs.shape[0]
                prob_sum = np.zeros((num_classes, h, w), dtype=np.float32)

            prob_sum[:, r : r + patch_size, c : c + patch_size] += probs
            counts[r : r + patch_size, c : c + patch_size] += 1.0

    avg_probs = prob_sum / np.maximum(counts, 1.0)
    return avg_probs.argmax(axis=0).astype(np.int64)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    run_name: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true.ravel(), y_pred.ravel(), labels=list(range(len(class_names))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalised Recall")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class (UKCEH)")
    ax.set_title(f"Confusion Matrix — {run_name}")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            pct = cm_norm[i, j] * 100
            count = cm[i, j]
            text_color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{pct:.1f}%\n({count:,})", ha="center", va="center", color=text_color, fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved confusion matrix: {out_path}")
    plt.close(fig)


def plot_error_map(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    run_name: str,
    out_path: Path,
) -> None:
    cmap = mcolors.ListedColormap(CLASS_COLORS[: len(class_names)])
    norm = mcolors.BoundaryNorm(range(len(class_names) + 1), cmap.N)

    errors = (y_true != y_pred).astype(np.uint8)
    err_cmap = mcolors.ListedColormap(["#E8E8E8", "#D62728"])  # grey = correct, red = error
    err_pct = errors.mean() * 100

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), dpi=200, sharex=True, sharey=True)

    axes[0].imshow(y_true, cmap=cmap, norm=norm, interpolation="nearest")
    axes[0].set_title(f"Ground Truth (UKCEH) — {run_name}")

    axes[1].imshow(y_pred, cmap=cmap, norm=norm, interpolation="nearest")
    axes[1].set_title(f"Model Prediction — {run_name}")

    axes[2].imshow(errors, cmap=err_cmap, vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title(f"Error Map (Red = Misclassified | {err_pct:.2f}% of pixels)")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    legend_handles = [
        mpatches.Patch(color=CLASS_COLORS[i], label=name)
        for i, name in enumerate(class_names)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(class_names), frameon=False, bbox_to_anchor=(0.5, 0.01))

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved error map: {out_path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate confusion matrix and error map for a trained run.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--run", type=str, default="multimodal")
    parser.add_argument("--out-dir", type=str, default="outputs/eval")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = cfg["labels"]["class_names"]

    # 1. Load active modalities & apply the exact same train/val split + normalisation
    modalities_cfg = cfg["runs"][args.run]["modalities"]
    active_modalities = [m for m, enabled in modalities_cfg.items() if enabled]
    image = load_and_stack_rasters(cfg, active_modalities)

    with rasterio.open(cfg["paths"]["labels_out"]) as src:
        label = src.read(1).astype(np.int64)

    (train_img, _), (val_img, val_mask) = split_train_val(
        image,
        label,
        val_fraction=cfg["data"]["val_split_fraction"],
        val_location=cfg["data"]["val_split_location"],
    )
    means, stds = compute_channel_stats(train_img)
    val_img = normalise_image(val_img, means, stds)

    # 2. Load best checkpoint
    ckpt_path = Path(cfg["runs"][args.run]["checkpoint_dir"]) / "best_model.pt"
    model = UNet(
        in_channels=image.shape[0],
        num_classes=len(class_names),
        base_filters=cfg["model"].get("base_filters", 32),
        dropout=cfg["model"].get("dropout", 0.1),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)

    # 3. Predict full validation strip
    patch_size = cfg["data"].get("patch_size", 64)
    val_pred = predict_full_strip(model, val_img, patch_size=patch_size, device=device)

    # 4. Save plots
    out_dir = Path(args.out_dir) / args.run
    plot_confusion_matrix(val_mask, val_pred, class_names, args.run, out_dir / "confusion_matrix.png")
    plot_error_map(val_mask, val_pred, class_names, args.run, out_dir / "error_map.png")


if __name__ == "__main__":
    main()