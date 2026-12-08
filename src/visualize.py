"""
Visualization utilities for QC at every pipeline stage.

Generates overlay images showing predictions on raw EM images:
- Cyan circles for 6nm particles
- Yellow circles for 12nm particles
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Optional


# Color scheme
COLORS = {
    "6nm": (0, 255, 255),     # cyan
    "12nm": (255, 255, 0),    # yellow
    "6nm_pred": (0, 200, 200),
    "12nm_pred": (200, 200, 0),
}

RADII = {"6nm": 6, "12nm": 12}


def overlay_annotations(
    image: np.ndarray,
    annotations: Dict[str, np.ndarray],
    title: str = "",
    save_path: Optional[Path] = None,
    predictions: Optional[List[dict]] = None,
    figsize: tuple = (12, 12),
) -> plt.Figure:
    """
    Overlay ground truth annotations (and optional predictions) on image.

    Args:
        image: (H, W) grayscale image
        annotations: {'6nm': Nx2, '12nm': Mx2} pixel coordinates
        title: figure title
        save_path: if provided, save figure here
        predictions: optional list of {'x', 'y', 'class', 'conf'}
        figsize: figure size

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(image, cmap="gray")

    # Ground truth circles (solid)
    for cls, coords in annotations.items():
        if len(coords) == 0:
            continue
        color_rgb = np.array(COLORS[cls]) / 255.0
        radius = RADII[cls]
        for x, y in coords:
            circle = plt.Circle(
                (x, y), radius, fill=False,
                edgecolor=color_rgb, linewidth=1.5,
            )
            ax.add_patch(circle)

    # Predictions (dashed)
    if predictions:
        for det in predictions:
            cls = det["class"]
            color_rgb = np.array(COLORS.get(f"{cls}_pred", COLORS[cls])) / 255.0
            radius = RADII[cls]
            circle = plt.Circle(
                (det["x"], det["y"]), radius, fill=False,
                edgecolor=color_rgb, linewidth=1.0, linestyle="--",
            )
            ax.add_patch(circle)
            # Confidence label
            ax.text(
                det["x"] + radius + 2, det["y"],
                f'{det["conf"]:.2f}',
                color=color_rgb, fontsize=6,
            )

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="none", edgecolor="cyan", label=f'6nm GT ({len(annotations.get("6nm", []))})', linewidth=1.5),
        mpatches.Patch(facecolor="none", edgecolor="yellow", label=f'12nm GT ({len(annotations.get("12nm", []))})', linewidth=1.5),
    ]
    if predictions:
        n_pred_6 = sum(1 for d in predictions if d["class"] == "6nm")
        n_pred_12 = sum(1 for d in predictions if d["class"] == "12nm")
        legend_elements.extend([
            mpatches.Patch(facecolor="none", edgecolor="darkcyan", label=f"6nm pred ({n_pred_6})", linewidth=1.0),
            mpatches.Patch(facecolor="none", edgecolor="goldenrod", label=f"12nm pred ({n_pred_12})", linewidth=1.0),
        ])
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)

    ax.set_title(title, fontsize=10)
    ax.axis("off")

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig
