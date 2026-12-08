import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.utils import load_config


def load_history(history_path: Path) -> dict[str, list[float]]:
    """Load history.json whether stored as a list of epoch dicts or a dict of lists."""
    with open(history_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        keys = raw[0].keys()
        return {k: [row[k] for row in raw] for k in keys}
    return raw


def plot_runs(config: dict, run_names: list[str], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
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
            ax_f1.plot(epochs, f1, linewidth=2, color=color, label=f"{run} (best: {f1[best_i]:.4f} @ ep {epochs[best_i]})")
            ax_f1.scatter([epochs[best_i]], [f1[best_i]], color=color, zorder=5)

    ax_loss.set_title("Training & Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_f1.set_title("Validation Macro F1")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Macro F1")
    ax_f1.grid(True, alpha=0.3)
    ax_f1.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot train/val loss and Macro F1 curves.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--runs", nargs="+", default=["s2_only", "multimodal"])
    parser.add_argument("--out", type=str, default="outputs/plots/training_curves.png")
    args = parser.parse_args()

    config = load_config(args.config)
    plot_runs(config, args.runs, Path(args.out))


if __name__ == "__main__":
    main()