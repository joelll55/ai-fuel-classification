import rasterio
import numpy as np
from pathlib import Path
import argparse
from src.utils import load_config

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

def build_remap_dict(remap: dict[int, list[int]], default_class: int) -> np.ndarray:
    """
    Build a remap dictionary for raster data.

    Args:
        remap (dict[int, list[int]]): A dictionary where keys are the new class labels and values are lists of old class labels to be remapped.
        default_class (int): The default class label to assign to pixels that do not match any of the old class labels.

    Returns:
        np.ndarray: A 1D array where the index represents the old class label and the value at that index is the new class label.
    """

    # 256 covers every possible uint8 value without needing np.clip
    remap_array = np.full(256, default_class, dtype=np.uint8)
    for new_class_id, ukceh_ids in remap.items():
        for uid in ukceh_ids:
            remap_array[uid] = int(new_class_id)
    return remap_array

def build_pilot_labels(config: dict, tile_id: str = "SJ91") -> np.ndarray:
    """
    Build pilot labels based on the provided configuration and tile ID.

    Args:
        config (dict): Configuration dictionary containing remap information and default class.
        tile_id (str): The tile ID for which to build labels.

    Returns:
        np.ndarray: A 2D array representing the remapped labels for the specified tile.
    """
    ukceh_path = Path(config["paths"]["ukceh"])
    out_path = Path(config["paths"]["labels_out"])
    bbox = config["data"]["tiles"][tile_id]

    # load the remap dictionary and default class from the config
    remap_dict = config["labels"]["remap"]
    default_class = config["labels"]["default_class"]
    
    # build the remap array
    remap_array = build_remap_dict(remap_dict, default_class)

    # read the UKCEH raster data
    with rasterio.open(ukceh_path) as src:
        # read the data within the bounding box, without loading the entire raster into memory
        window = rasterio.windows.from_bounds(*bbox, transform=src.transform)
        window = window.round_offsets().round_lengths()
        data_raw = src.read(1, window=window)

        out_profile = src.profile.copy()
        out_profile.update({
            "driver": "GTiff",
            "height": data_raw.shape[0],
            "width": data_raw.shape[1],
            "transform": src.window_transform(window),
            "dtype": "int8",
            "nodata": None,
            "count": 1,
        })

    labels = remap_array[data_raw]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(labels.astype(np.int8), 1)

    print(f"Saved {labels.shape} labels GeoTIFF to {out_path}\n")
    return labels

def print_split_balance(labels: np.ndarray, config: dict) -> None:
    """
    Print the balance of classes in the labels and the expected number of validation samples.
    Used for debugging and ensuring that the class distribution is as expected.

    Args:
        labels (np.ndarray): A 2D array representing the remapped labels.
        config (dict): Configuration dictionary containing the validation split fraction.
    """
    val_split_fraction = config["data"]["val_split_fraction"]
    val_split_location = config["data"]["val_split_location"]
    class_names = config["labels"]["class_names"]

    val_rows = int(labels.shape[0] * val_split_fraction)
    val_cols = int(labels.shape[1] * val_split_fraction)
    if val_split_location == "top":
        val_split, train_split = labels[:val_rows, :], labels[val_rows:, :]
    elif val_split_location == "bottom":
        val_split, train_split = labels[-val_rows:, :], labels[:-val_rows, :]
    elif val_split_location == "left":
        val_split, train_split = labels[:, :val_cols], labels[:, val_cols:]
    elif val_split_location == "right":
        val_split, train_split = labels[:, -val_cols:], labels[:, :-val_cols]
    else:
        raise ValueError(f"Unsupported val_split_location: {val_split_location}. Must be 'top', 'bottom', 'left', or 'right'.")

    print(f"{'Class':<18} {'Total %':>8} {'Train %':>10} {'Val %':>10}")
    print("-" * 50)
    for class_id, class_name in enumerate(class_names):
        total_percent = (labels == class_id).mean() * 100
        train_percent = (train_split == class_id).mean() * 100
        val_percent = (val_split == class_id).mean() * 100
        print(f"{class_id}: {class_name:<15} {total_percent:>7.2f} {train_percent:>9.2f} {val_percent:>9.2f}")

def save_split_figure(
    labels: np.ndarray,
    config: dict,
    tile_id: str = "SJ91",
    fig_path: Path | None = None,
) -> Path:
    """
    Save a two-panel figure showing (a) the remapped 5-class LCM map with the
    geographic holdout boundary and (b) Train vs. Validation class proportions.
    """
    val_frac = config["data"]["val_split_fraction"]
    val_loc = config["data"]["val_split_location"]
    bbox = config["data"]["tiles"][tile_id]
    raw_names = config["labels"]["class_names"]
    class_names = [name.replace("_", "/") for name in raw_names]

    h, w = labels.shape
    val_rows = int(h * val_frac)
    val_cols = int(w * val_frac)

    if val_loc == "top":
        val_split, train_split = labels[:val_rows, :], labels[val_rows:, :]
    elif val_loc == "bottom":
        val_split, train_split = labels[-val_rows:, :], labels[:-val_rows, :]
    elif val_loc == "left":
        val_split, train_split = labels[:, :val_cols], labels[:, val_cols:]
    elif val_loc == "right":
        val_split, train_split = labels[:, -val_cols:], labels[:, :-val_cols]
    else:
        raise ValueError(f"Unsupported val_split_location: {val_loc}")

    # BNG coordinates in km: [xmin, xmax, ymin, ymax]
    xmin, ymin, xmax, ymax = [coord / 1000.0 for coord in bbox]

    # High-contrast, intuitive palette for [Broadleaf, Conifer, Heather, Grassland/Arable, Other]
    colors = ["#4CAF50", "#1B5E20", "#8E44AD", "#E6C24C", "#BDBDBD"]
    cmap = ListedColormap(colors[: len(class_names)])
    norm = BoundaryNorm(np.arange(len(class_names) + 1) - 0.5, len(class_names))

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # --- Panel (a): Remapped LCM + Spatial Holdout Boundary ---
    ax_map.imshow(
        labels,
        cmap=cmap,
        norm=norm,
        extent=[xmin, xmax, ymin, ymax],
        origin="upper",
        interpolation="nearest",
    )

    train_pct_label = int(round((1.0 - val_frac) * 100))
    val_pct_label = int(round(val_frac * 100))
    badge = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#333333", alpha=0.88)

    if val_loc == "top":
        y_cut = ymax - (val_rows / h) * (ymax - ymin)
        ax_map.axhline(y_cut, color="white", linewidth=2.8)
        ax_map.axhline(y_cut, color="black", linewidth=1.5, linestyle="--")
        ax_map.text((xmin + xmax) / 2, (ymax + y_cut) / 2, f"Validation ({val_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)
        ax_map.text((xmin + xmax) / 2, (ymin + y_cut) / 2, f"Training ({train_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)
    elif val_loc == "bottom":
        y_cut = ymin + (val_rows / h) * (ymax - ymin)
        ax_map.axhline(y_cut, color="white", linewidth=2.8)
        ax_map.axhline(y_cut, color="black", linewidth=1.5, linestyle="--")
        ax_map.text((xmin + xmax) / 2, (ymin + y_cut) / 2, f"Validation ({val_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)
        ax_map.text((xmin + xmax) / 2, (ymax + y_cut) / 2, f"Training ({train_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)
    elif val_loc == "left":
        x_cut = xmin + (val_cols / w) * (xmax - xmin)
        ax_map.axvline(x_cut, color="white", linewidth=2.8)
        ax_map.axvline(x_cut, color="black", linewidth=1.5, linestyle="--")
        ax_map.text((xmin + x_cut) / 2, (ymin + ymax) / 2, f"Val\n({val_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)
        ax_map.text((xmax + x_cut) / 2, (ymin + ymax) / 2, f"Training ({train_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)
    elif val_loc == "right":
        x_cut = xmax - (val_cols / w) * (xmax - xmin)
        ax_map.axvline(x_cut, color="white", linewidth=2.8)
        ax_map.axvline(x_cut, color="black", linewidth=1.5, linestyle="--")
        ax_map.text((xmax + x_cut) / 2, (ymin + ymax) / 2, f"Val\n({val_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)
        ax_map.text((xmin + x_cut) / 2, (ymin + ymax) / 2, f"Training ({train_pct_label}%)",
                    ha="center", va="center", fontsize=9, fontweight="bold", bbox=badge)

    ax_map.set_title(f"(a) {tile_id} Remapped Fuel Classes & Spatial Split", fontsize=10.5, fontweight="bold")
    ax_map.set_xlabel("BNG Easting (km)", fontsize=9.5)
    ax_map.set_ylabel("BNG Northing (km)", fontsize=9.5)

    legend_handles = [
        Patch(facecolor=colors[i], edgecolor="#333333", linewidth=0.6, label=name)
        for i, name in enumerate(class_names)
    ]
    ax_map.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )

    # --- Panel (b): Train vs. Validation Class Proportions ---
    train_pcts = [(train_split == i).mean() * 100 for i in range(len(class_names))]
    val_pcts = [(val_split == i).mean() * 100 for i in range(len(class_names))]

    y = np.arange(len(class_names))
    bar_h = 0.36

    bars_train = ax_bar.barh(y - bar_h / 2, train_pcts, height=bar_h, label="Training", color="#2B6CB0")
    bars_val = ax_bar.barh(y + bar_h / 2, val_pcts, height=bar_h, label="Validation", color="#DD6B20")

    for bars in (bars_train, bars_val):
        for bar in bars:
            width = bar.get_width()
            ax_bar.text(
                width + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                ha="left",
                fontsize=8,
            )

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(class_names, fontsize=9)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Class Proportion (%)", fontsize=9.5)
    ax_bar.set_title("(b) Training vs. Validation Class Balance", fontsize=10.5, fontweight="bold")
    ax_bar.set_xlim(0, max(train_pcts + val_pcts) * 1.22)
    ax_bar.grid(axis="x", linestyle=":", alpha=0.6)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(frameon=False, fontsize=9, loc="lower right")

    plt.tight_layout()

    if fig_path is None:
        fig_path = Path(config["paths"]["labels_out"]).with_name(f"{tile_id}_lcm_split_{val_loc}.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved LCM split figure to {fig_path}")
    return fig_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build pilot labels based on the provided configuration and tile ID.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml", help="Path to the configuration YAML file.")
    args = parser.parse_args()

    config = load_config(args.config)
    labels = build_pilot_labels(config)
    print_split_balance(labels, config)
    save_split_figure(labels, config, fig_path=Path("outputs/LCM_split"))