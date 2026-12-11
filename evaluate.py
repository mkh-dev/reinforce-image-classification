"""Évaluation sur le jeu de test.

Responsable : M4  (sujet sections 2.3, 3.4, 7)

API (contrat d'interface) :
    evaluate(agent, env, name, n_episodes=None) -> chemin de results/<nom>_test.csv
    summarize(results_csv) -> dict des métriques

Format de results/<nom>_test.csv, une ligne par image de test :
    episode, label, pred_full, pred_agent, conf_full, conf_agent, steps, total_reward
"""
from __future__ import annotations

import csv
import os

import numpy as np

RESULT_COLUMNS = ["episode", "label", "pred_full", "pred_agent", "conf_full", "conf_agent", "steps", "total_reward"]


def evaluate(agent, env, name: str = "run", n_episodes: int = 20) -> str:
    """Joue l'agent en mode greedy et enregistre une ligne par épisode.

    pred_full / conf_full : prédiction du CNN sur l'image entière (premier `info` de l'épisode).
    pred_agent / conf_agent : prédiction sur la fenêtre finale choisie par l'agent.
    `info` n'est lu ici que pour les métriques : il n'est jamais transmis à l'agent.
    """
    os.makedirs("results", exist_ok=True)
    path = f"results/{name}_test.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(RESULT_COLUMNS)
        for ep in range(n_episodes):
            obs, info0 = env.reset()
            info, done, steps, total = info0, False, 0, 0.0
            while not done:
                obs, r, term, trunc, info = env.step(agent.act(obs, greedy=True))
                steps, total, done = steps + 1, total + r, term or trunc
            w.writerow([ep, info0["label"], info0["pred"], info["pred"],
                        round(info0["conf_true"], 4), round(info["conf_true"], 4), steps, round(total, 4)])
    return path


def summarize(results_csv: str) -> dict:
    """Accuracy, précision, rappel et F1 (macro), pour le CNN seul et pour CNN + agent."""
    rows = list(csv.DictReader(open(results_csv)))
    y = np.array([int(r["label"]) for r in rows])
    out = {"n": len(rows), "mean_steps": float(np.mean([int(r["steps"]) for r in rows])),
           "mean_reward": float(np.mean([float(r["total_reward"]) for r in rows]))}
    for key in ("pred_full", "pred_agent"):
        p = np.array([int(r[key]) for r in rows])
        out[key] = _metrics(y, p)
    return out


def _metrics(y, p, n_classes: int = 6) -> dict:
    # TODO (M4) : remplacer par sklearn.metrics (classification_report, confusion_matrix)
    prec, rec = [], []
    for c in range(n_classes):
        tp = np.sum((p == c) & (y == c))
        prec.append(tp / max(np.sum(p == c), 1))
        rec.append(tp / max(np.sum(y == c), 1))
    prec, rec = float(np.mean(prec)), float(np.mean(rec))
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": float(np.mean(p == y)), "precision": prec, "recall": rec, "f1": f1}


# TODO (M4) :
#   - matrices de confusion CNN seul / CNN + agent (figures/)
#   - graphique nombre de pas <-> accuracy (sujet 7, dernier paragraphe)
#   - exemples d'images corrigées / ratées par l'agent
#   - tableau de synthèse de toutes les expériences (results/*.csv)
