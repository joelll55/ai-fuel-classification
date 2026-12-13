# python -m src.evaluate --runs s2_only multimodal

import argparse
from pathlib import Path
import numpy as np
import rasterio
import torch
from sklearn.metrics import confusion_matrix
import json

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from src.data.dataset import (
    compute_channel_stats,
    load_and_stack_rasters,
    normalise_image,
    split_train_val,
)
from src.models.unet import UNet  # adjust if your UNet class lives elsewhere
from src.utils import load_config

# set plot params to ensure font size is sufficient for report
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
})

CLASS_COLORS = [
    "#228B22",  # 0: Broadleaf (forest green)
    "#004d00",  # 1: Conifer (dark green)
    "#8A2BE2",  # 2: Heather (purple)
    "#DAA520",  # 3: Grassland_Arable (goldenrod)
    "#708090",  # 4: Other (slate grey)
]

# Plotting training loss graphs

def load_history(history_path: Path) -> dict[str, list[float]]:
    """Load history.json whether stored as a list of epoch dicts or a dict of lists."""
    with open(history_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        keys = raw[0].keys()
        return {k: [row[k] for row in raw] for k in keys}
    return raw


def plot_runs(config: dict, run_names: list[str], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2), dpi=300)
    ax_loss, ax_f1 = axes

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for idx, run in enumerate(run_names):
        ckpt_dir = Path(config["runs"][run]["checkpoint_dir"])
        history_path = ckpt_dir / "history.json"
        if not history_path.exists():
            raise FileNotFoundError(f"Missing {history_path}")

        hist = load_history(history_path)
        epochs = hist.get("epoch", list(range(1, len(hist["train_loss"]) + 1)))
        color = colors[idx % len(colors)]

        # Left panel: Train (dashed) vs Val (solid) loss
        ax_loss.plot(epochs, hist["train_loss"], linestyle="--", alpha=0.65, color=color, label=f"{run} (train)")
        ax_loss.plot(epochs, hist["val_loss"], linestyle="-", linewidth=2, color=color, label=f"{run} (val)")

        # Right panel: Validation Macro F1 + best epoch marker
        if "macro_f1" in hist:
            f1 = hist["macro_f1"]
            best_i = max(range(len(f1)), key=lambda i: f1[i])
            ax_f1.plot(epochs, f1, linewidth=2, color=color, label=f"{run} ({f1[best_i]:.3f}, ep {epochs[best_i]})")
            ax_f1.scatter([epochs[best_i]], [f1[best_i]], color=color, zorder=5)

    ax_loss.set_title("Training & Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_f1.set_title("Validation Macro F1")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Macro F1")
    ax_f1.grid(True, alpha=0.3)
    ax_f1.legend()

    fig.tight_layout()
    out_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path / "training_curves.png", bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    plt.show()


# Generating confusion matrix and error maps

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

    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=300)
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
            ax.text(j, i, f"{pct:.1f}%\n({count:,})", ha="center", va="center", color=text_color, fontsize=10)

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

    fig, axes = plt.subplots(3, 1, figsize=(6.3, 5.6), dpi=300, sharex=True, sharey=True)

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
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved error map: {out_path}")
    plt.close(fig)

def evaluate_run(config: dict, run_name: str, label: np.ndarray, device: torch.device, out_dir: Path) -> None:
    modalities_config = config["runs"][run_name]["modalities"]
    active_modalities = [m for m, enabled in modalities_config.items() if enabled]
    image = load_and_stack_rasters(config, active_modalities)
    class_names = config["labels"]["class_names"]

    (train_img, _), (val_img, val_mask) = split_train_val(
        image,
        label,
        val_fraction=config["data"]["val_split_fraction"],
        val_location=config["data"]["val_split_location"],
    )
    means, stds = compute_channel_stats(train_img)
    val_img = normalise_image(val_img, means, stds)

    # load best model checkpoint
    ckpt_path = Path(config["runs"][run_name]["checkpoint_dir"]) / "best_model.pt"
    model = UNet(
        in_channels=image.shape[0],
        num_classes=len(class_names),
        base_filters=config["model"].get("base_filters", 32),
        dropout=config["model"].get("dropout", 0.1),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)

    # predict full validation strip
    patch_size = config["data"].get("patch_size", 64)
    val_pred = predict_full_strip(model, val_img, patch_size=patch_size, device=device)

    # compute metrics
    cm = confusion_matrix(val_mask.ravel(), val_pred.ravel(), labels=list(range(len(class_names))))
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1e-8)
    prec = tp / np.maximum(tp + fp, 1e-8)
    rec = tp / np.maximum(tp + fn, 1e-8)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-8)
    acc = tp.sum() / np.maximum(cm.sum(), 1e-8)

    print(f"Acc: {acc:.4f} | mIoU: {iou.mean():.4f} | Macro F1: {f1.mean():.4f} | Macro P: {prec.mean():.4f} | Macro R: {rec.mean():.4f}")
    for i, name in enumerate(class_names):
        print(f"  {name:<18} IoU={iou[i]:.4f}  F1={f1[i]:.4f}  P={prec[i]:.4f}  R={rec[i]:.4f}")

    # save plots to disk
    out_dir = Path(out_dir) / run_name
    plot_confusion_matrix(val_mask, val_pred, class_names, run_name, out_dir / "confusion_matrix.png")
    plot_error_map(val_mask, val_pred, class_names, run_name, out_dir / "error_map.png")

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate confusion matrix and error map for a trained run.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--runs", nargs="+", default=["s2_only", "multimodal"])
    parser.add_argument("--out-dir", type=str, default="outputs/eval")
    args = parser.parse_args()

    config = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)

    # first plot training curves from history
    plot_runs(config, args.runs, out_dir)

    with rasterio.open(config["paths"]["labels_out"]) as src:
        label = src.read(1).astype(np.int64)

    for run_name in args.runs:
        print(f"\n--- Evaluating: {run_name} ---")
        evaluate_run(config, run_name, label, device, out_dir)


if __name__ == "__main__":
    main()