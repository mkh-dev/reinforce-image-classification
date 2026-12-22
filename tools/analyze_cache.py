"""Analyse du cache : combien la sélection de région PEUT-elle aider le CNN ? (bornes et heuristiques)

Usage : python tools/analyze_cache.py [dossier_cache] [dossier_splits]
Affiche, sur le jeu de test :
  - l'accuracy du CNN seul (fenêtre 0 = image entière) ;
  - la borne « oracle » : au moins une fenêtre de la grille donne la bonne classe ;
  - des heuristiques sans label : zoomer seulement quand le CNN hésite, sur la fenêtre la plus confiante ;
  - la fusion « image entière + meilleure fenêtre ».
"""
import os
import sys

import numpy as np

cache_dir = sys.argv[1] if len(sys.argv) > 1 else "cache"
splits_dir = sys.argv[2] if len(sys.argv) > 2 else "splits"

for split in ["val", "test"]:
    path = os.path.join(cache_dir, f"{split}.npz")
    if not os.path.exists(path):
        continue
    probs = np.load(path)["probs"].astype(np.float32)                  # (N, W, 6)
    labels = np.array([int(l.rsplit(";", 1)[1]) for l in open(os.path.join(splits_dir, f"{split}.txt"))])[:len(probs)]
    n, w = probs.shape[:2]
    pred = probs.argmax(2)                                              # (N, W)
    full_ok = pred[:, 0] == labels
    conf_full = probs[:, 0].max(1)
    print(f"\n=== {split} : {n} images, {w} fenêtres par image ===")
    print(f"CNN seul (image entière)          : {full_ok.mean():.4f}")
    print(f"Oracle (une fenêtre est correcte)  : {(pred == labels[:, None]).any(1).mean():.4f}")
    print(f"Images ratées par le CNN seul      : {(~full_ok).sum()}  dont récupérables : "
          f"{((~full_ok) & (pred == labels[:, None]).any(1)).sum()}")
    best_w = probs.max(2).argmax(1)                                     # fenêtre la plus confiante
    best_pred = pred[np.arange(n), best_w]
    print(f"Fenêtre la plus confiante, toujours : {(best_pred == labels).mean():.4f}")
    mean_pred = probs.mean(1).argmax(1)
    print(f"Moyenne des 217 fenêtres          : {(mean_pred == labels).mean():.4f}")
    for tau in [0.5, 0.6, 0.7, 0.8, 0.9]:
        unsure = conf_full < tau
        mix = np.where(unsure, best_pred, pred[:, 0])
        fused = (probs[:, 0] + probs[np.arange(n), best_w]).argmax(1)
        mix2 = np.where(unsure, fused, pred[:, 0])
        print(f"  CNN hésite (conf < {tau}) : {unsure.mean():6.1%} des images | acc CNN sur elles "
              f"{full_ok[unsure].mean() if unsure.any() else float('nan'):.3f} | zoom confiant {(mix == labels).mean():.4f}"
              f" | fusion {(mix2 == labels).mean():.4f}")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from env import WindowGrid
    grid = WindowGrid()
    level = np.array([grid.windows[k][0] for k in range(w)])
    for lvl, size in enumerate(grid.sizes):
        m = level == lvl
        print(f"  niveau {lvl} (taille {size:.0%}, {m.sum()} fenêtres) : oracle {(pred[:, m] == labels[:, None]).any(1).mean():.4f}"
              f" | acc moyenne d'une fenêtre {(pred[:, m] == labels[:, None]).mean():.4f}")
