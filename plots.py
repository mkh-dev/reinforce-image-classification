"""Graphiques pour le rapport, à partir des CSV de logs.

Responsable : M4  (sujet section 3.4 : « des graphiques de performance seront générés »)

Usage :
    python plots.py logs/reference_train.csv
    python plots.py logs/m3_lr_3e-4_train.csv logs/reference_train.csv --out figures/lr.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _label(path: str) -> str:
    return os.path.basename(path).replace("_train.csv", "")


def learning_curves(csv_paths: list[str], out: str = "figures/learning_curves.png", smooth: int = 10,
                    title: str = "Courbes d'apprentissage REINFORCE", labels: list[str] | None = None):
    """Récompense moyenne, entropie, pas moyens et accuracy de validation par itération."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for i, p in enumerate(csv_paths):
        df = pd.read_csv(p)
        lab = labels[i] if labels else _label(p)
        x = df["episodes"] if "episodes" in df else df["iteration"]
        for ax, col in zip(axes[:3], ["mean_reward", "entropy", "mean_steps"]):
            ax.plot(x, df[col].rolling(smooth, min_periods=1).mean(), label=lab)
        val = df.dropna(subset=["val_accuracy"]) if "val_accuracy" in df else None
        if val is not None and len(val):
            axes[3].plot(val["episodes"], val["val_accuracy"], "o-", ms=3, label=lab)
    for ax, t in zip(axes, ["récompense moyenne par épisode", "entropie de la politique",
                            "nombre de pas par épisode", "accuracy de validation (CNN + agent)"]):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("épisodes d'entraînement")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def classifier_curve(log_csv: str = "logs/classifier_train.csv", out: str = "figures/classifier_training.png"):
    """Perte et accuracy du CNN par époque pendant le fine-tuning."""
    df = pd.read_csv(log_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(df["epoch"], df["train_loss"], "o-")
    axes[0].set_title("perte d'entraînement")
    axes[1].plot(df["epoch"], df["train_accuracy"], "o-", label="train (avec augmentation)")
    axes[1].plot(df["epoch"], df["val_accuracy"], "s-", label="validation")
    axes[1].set_title("accuracy")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("époque")
        ax.grid(alpha=0.3)
    fig.suptitle("Fine-tuning du ResNet18 sur Intel Image Classification", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def bar_comparison(df: pd.DataFrame, out: str, title: str, value: str = "accuracy_agent", baseline: float | None = None):
    """Barres : une valeur (accuracy CNN + agent par défaut) par expérience, avec la baseline CNN seul."""
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(df) + 2), 4))
    ax.bar(df["experience"], df[value], color="#2E8B57")
    if baseline is not None:
        ax.axhline(baseline, ls="--", color="#555555", label=f"CNN seul = {baseline:.4f}")
        ax.legend()
    lo = min(df[value].min(), baseline if baseline is not None else 1) - 0.01
    ax.set_ylim(max(0, lo), min(1, df[value].max() + 0.01))
    ax.set_ylabel(value)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="figures/learning_curves.png")
    args = ap.parse_args()
    print(learning_curves(args.csv, args.out))
