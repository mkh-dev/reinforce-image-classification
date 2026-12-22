"""Évaluation sur le jeu de test.

Responsable : M4  (sujet sections 2.3, 3.4, 7)

API (contrat d'interface) :
    evaluate(agent, env, name, n_episodes) -> chemin de results/<nom>_test.csv
    summarize(results_csv)                 -> dict des métriques (CNN seul et CNN + agent)

Format de results/<nom>_test.csv, une ligne par image de test :
    episode, index, label, pred_full, pred_agent, conf_full, conf_agent, steps, total_reward,
    x, y, w, h  (fenêtre finale, en fractions de l'image)

Figures (captures pour le rapport) :
    plot_confusions, plot_steps_vs_accuracy, plot_window_sizes, plot_examples, summary_table
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

RESULT_COLUMNS = ["episode", "index", "label", "pred_full", "pred_agent", "conf_full", "conf_agent",
                  "steps", "total_reward", "x", "y", "w", "h"]
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


def evaluate(agent, env, name: str = "run", n_episodes: int | None = None) -> str:
    """Joue l'agent en mode greedy sur `n_episodes` images (par défaut tout le split).

    pred_full / conf_full : prédiction du CNN sur l'image entière (premier `info` de l'épisode).
    pred_agent / conf_agent : prédiction sur la fenêtre finale choisie par l'agent.
    `info` n'est lu ici que pour les métriques : il n'est jamais transmis à l'agent.
    """
    if n_episodes is None:
        n_episodes = len(env) if hasattr(env, "__len__") else 20
    os.makedirs("results", exist_ok=True)
    path = f"results/{name}_test.csv"
    t0 = time.time()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(RESULT_COLUMNS)
        for ep in range(n_episodes):
            obs, info0 = env.reset()
            info, done, steps, total = info0, False, 0, 0.0
            while not done:
                obs, r, term, trunc, info = env.step(agent.act(obs, greedy=True))
                steps, total, done = steps + 1, total + r, term or trunc
            win = np.asarray(info["window"], dtype=float)
            w.writerow([ep, info0.get("index", ep), info0["label"], info0["pred"], info["pred"],
                        round(info0["conf_true"], 4), round(info["conf_true"], 4), steps, round(total, 4),
                        *[round(v, 4) for v in win]])
    print(f"[{name}] évaluation : {n_episodes} images en {time.time() - t0:.1f} s")
    return path


def _load(results_csv: str):
    import pandas as pd
    return pd.read_csv(results_csv)


def _metrics(y, p) -> dict:
    try:
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
        return {"accuracy": float(accuracy_score(y, p)), "precision": float(pr), "recall": float(rc), "f1": float(f1)}
    except ImportError:  # repli sans scikit-learn
        prec, rec = [], []
        for c in range(len(CLASSES)):
            tp = np.sum((p == c) & (y == c))
            prec.append(tp / max(np.sum(p == c), 1))
            rec.append(tp / max(np.sum(y == c), 1))
        prec, rec = float(np.mean(prec)), float(np.mean(rec))
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"accuracy": float(np.mean(p == y)), "precision": prec, "recall": rec, "f1": f1}


def summarize(results_csv: str) -> dict:
    """Accuracy, précision, rappel et F1 (macro) pour le CNN seul et pour CNN + agent."""
    rows = list(csv.DictReader(open(results_csv)))
    y = np.array([int(r["label"]) for r in rows])
    full = np.array([int(r["pred_full"]) for r in rows])
    agent = np.array([int(r["pred_agent"]) for r in rows])
    return {"n": len(rows),
            "mean_steps": float(np.mean([int(r["steps"]) for r in rows])),
            "mean_reward": float(np.mean([float(r["total_reward"]) for r in rows])),
            "corrected": int(np.sum((full != y) & (agent == y))),
            "broken": int(np.sum((full == y) & (agent != y))),
            "pred_full": _metrics(y, full), "pred_agent": _metrics(y, agent)}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def plot_confusions(results_csv: str, out: str):
    """Matrices de confusion côte à côte : CNN seul / CNN + agent (normalisées par ligne)."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    df = _load(results_csv)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in [(axes[0], "pred_full", "CNN seul (image entière)"),
                           (axes[1], "pred_agent", "CNN + agent REINFORCE")]:
        cm = confusion_matrix(df["label"], df[col], labels=range(len(CLASSES)), normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("classe prédite")
        ax.set_ylabel("vraie classe")
        acc = float((df[col] == df["label"]).mean())
        ax.set_title(f"{title}\naccuracy = {acc:.4f}")
    return _save(fig, out)


def plot_steps_vs_accuracy(results_csv: str, out: str):
    """Lien entre le nombre de pas, la taille de la région finale et l'accuracy (sujet 7)."""
    import matplotlib.pyplot as plt

    df = _load(results_csv)
    df["ok_agent"] = (df["pred_agent"] == df["label"]).astype(float)
    df["ok_full"] = (df["pred_full"] == df["label"]).astype(float)
    g = df.groupby("steps").agg(n=("ok_agent", "size"), acc_agent=("ok_agent", "mean"), acc_full=("ok_full", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.bar(g.index, g["n"], color="#C9D7E8", label="nombre d'images")
    ax.set_xlabel("nombre de pas de l'agent")
    ax.set_ylabel("nombre d'images")
    ax2 = ax.twinx()
    ax2.plot(g.index, g["acc_agent"], "o-", color="#2E8B57", label="accuracy CNN + agent")
    ax2.plot(g.index, g["acc_full"], "s--", color="#7F7F7F", label="accuracy CNN seul")
    ax2.set_ylabel("accuracy")
    ax2.set_ylim(0, 1.02)
    ax2.legend(loc="lower right", fontsize=8)
    ax.set_title("Nombre de pas et accuracy")
    ax = axes[1]
    sizes = df["w"].round(3)
    g2 = df.groupby(sizes).agg(n=("ok_agent", "size"), acc=("ok_agent", "mean"))
    ax.bar([f"{s:.2f}" for s in g2.index], g2["n"], color="#C9D7E8")
    ax.set_xlabel("taille de la fenêtre finale (fraction de l'image)")
    ax.set_ylabel("nombre d'images")
    ax3 = ax.twinx()
    ax3.plot(range(len(g2)), g2["acc"], "o-", color="#2E8B57")
    ax3.set_ylabel("accuracy CNN + agent")
    ax3.set_ylim(0, 1.02)
    ax.set_title("Taille de la région choisie et accuracy")
    return _save(fig, out)


def plot_examples(results_csv: str, images: np.ndarray, out: str, n: int = 6, seed: int = 0):
    """Images que l'agent corrige (ligne 1) et images qu'il dégrade (ligne 2), fenêtre finale en rouge."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    df = _load(results_csv)
    corrected = df[(df.pred_full != df.label) & (df.pred_agent == df.label)]
    broken = df[(df.pred_full == df.label) & (df.pred_agent != df.label)]
    rows = [("corrigée par l'agent", corrected), ("dégradée par l'agent", broken)]
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 5.4))
    for r, (title, sub) in enumerate(rows):
        sub = sub.sample(min(n, len(sub)), random_state=seed) if len(sub) else sub
        for k in range(n):
            ax = axes[r, k]
            ax.axis("off")
            if k >= len(sub):
                continue
            row = sub.iloc[k]
            img = images[int(row["index"])]
            h, w = img.shape[:2]
            ax.imshow(img)
            ax.add_patch(Rectangle((row.x * w, row.y * h), row.w * w, row.h * h, fill=False, ec="#E02020", lw=2.5))
            ax.set_title(f"vraie : {CLASSES[int(row.label)]}\nCNN : {CLASSES[int(row.pred_full)]}"
                         f" → agent : {CLASSES[int(row.pred_agent)]}", fontsize=7.5)
        axes[r, 0].text(-0.15, 0.5, f"{title}\n({len(rows[r][1])} images au total)",
                        transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle("Exemples sur le jeu de test (fenêtre finale de l'agent en rouge)", fontsize=12)
    return _save(fig, out)


def summary_table(summaries: dict, out_csv: str | None = None):
    """{nom: summarize(...)} -> DataFrame trié, une ligne par expérience."""
    import pandas as pd

    rows = []
    for name, s in summaries.items():
        rows.append({"experience": name, "accuracy_cnn": s["pred_full"]["accuracy"],
                     "accuracy_agent": s["pred_agent"]["accuracy"],
                     "gain_points": 100 * (s["pred_agent"]["accuracy"] - s["pred_full"]["accuracy"]),
                     "f1_agent": s["pred_agent"]["f1"], "corrigees": s["corrected"], "degradees": s["broken"],
                     "pas_moyens": s["mean_steps"], "recompense_moy": s["mean_reward"],
                     **{k: v for k, v in s.items() if k in ("train_time_s", "interactions", "converged_at")}})
    df = pd.DataFrame(rows)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df
