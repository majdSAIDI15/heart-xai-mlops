"""Charte graphique commune (figures du rapport, de MLflow et du monitoring)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "ink": "#14213D",      # bleu nuit (texte, axes)
    "heart": "#D7263D",    # rouge cardiaque (risque, alertes)
    "teal": "#1B998B",     # sarcelle (référence, OK)
    "amber": "#F4A259",    # ambre (avertissement)
    "slate": "#5C6B7A",    # gris ardoise (secondaire)
    "sky": "#3D7EAA",      # bleu (série secondaire)
    "mist": "#E9EEF3",     # fond doux
    "grid": "#D5DCE3",
}
SERIES = [PALETTE["sky"], PALETTE["heart"], PALETTE["teal"], PALETTE["amber"], PALETTE["slate"], "#7B5EA7"]


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": PALETTE["grid"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
