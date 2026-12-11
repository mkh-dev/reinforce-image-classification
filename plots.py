"""Graphiques pour le rapport, à partir des CSV de logs et de résultats.

Responsable : M4  (sujet section 3.4 : « des graphiques de performance seront générés »)

Usage :
    python plots.py logs/reference_train.csv
    python plots.py logs/lr_1e-3_train.csv logs/lr_3e-4_train.csv logs/lr_1e-4_train.csv
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def learning_curves(csv_paths: list[str], out: str = "figures/learning_curves.png", smooth: int = 5):
    """Récompense moyenne, entropie et nombre de pas moyen par itération, une courbe par fichier."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for p in csv_paths:
        df = pd.read_csv(p)
        label = os.path.basename(p).replace("_train.csv", "")
        for ax, col in zip(axes, ["mean_reward", "entropy", "mean_steps"]):
            ax.plot(df["iteration"], df[col].rolling(smooth, min_periods=1).mean(), label=label)
            ax.set_title(col)
            ax.set_xlabel("itération")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return out


# TODO (M4) : val_accuracy par itération, comparaison avec la baseline, pas <-> accuracy

if __name__ == "__main__":
    print(learning_curves(sys.argv[1:]))
