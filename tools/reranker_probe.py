"""Borne supérieure « supervisée » : peut-on reconnaître la bonne fenêtre à partir des sorties du CNN ?

On entraîne, sur le split rl et AVEC les labels, un petit réseau qui prédit pour chaque fenêtre
« le CNN a raison sur cette fenêtre ». Au test, on remplace la prédiction sur l'image entière par celle
de la fenêtre la mieux notée quand son score dépasse celui de l'image entière d'une marge m.

Si même ce modèle supervisé (qui voit beaucoup plus d'information qu'une récompense REINFORCE) ne bat
pas le CNN seul, alors les observations de l'agent ne contiennent pas l'information nécessaire pour
savoir quand recadrer aide : un agent qui valide tout de suite est alors le bon comportement.

Usage : python tools/reranker_probe.py [dossier_cache] [dossier_splits]
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

cache_dir = sys.argv[1] if len(sys.argv) > 1 else "cache"
splits_dir = sys.argv[2] if len(sys.argv) > 2 else "splits"
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)


def load(split):
    z = np.load(os.path.join(cache_dir, f"{split}.npz"))
    probs, feats = z["probs"].astype(np.float32), z["features"]
    labels = np.array([int(l.rsplit(";", 1)[1]) for l in open(os.path.join(splits_dir, f"{split}.txt"))])[:len(probs)]
    full = np.repeat(probs[:, :1], probs.shape[1], 1)
    x = np.concatenate([feats.astype(np.float32), probs, full], -1)       # (N, 217, 512 + 6 + 6)
    y = (probs.argmax(-1) == labels[:, None]).astype(np.float32)          # le CNN a raison sur la fenêtre ?
    return torch.from_numpy(x), torch.from_numpy(y), probs, labels


X, Y, _, _ = load("rl")
Xf, Yf = X.reshape(-1, X.shape[-1]), Y.reshape(-1)
net = nn.Sequential(nn.Linear(X.shape[-1], 256), nn.ReLU(), nn.Linear(256, 1)).to(dev)
opt = torch.optim.Adam(net.parameters(), 1e-3)
for epoch in range(4):
    perm = torch.randperm(len(Xf))
    for i in range(0, len(Xf), 4096):
        b = perm[i:i + 4096]
        loss = nn.functional.binary_cross_entropy_with_logits(net(Xf[b].to(dev)).squeeze(-1), Yf[b].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"époque {epoch + 1} : perte {float(loss):.4f}")
del X, Y, Xf, Yf

rows = []
for split in ["val", "test"]:
    X2, _, probs, labels = load(split)
    with torch.no_grad():
        score = torch.cat([net(X2[i:i + 200].to(dev)).squeeze(-1).cpu() for i in range(0, len(X2), 200)]).numpy()
    pred = probs.argmax(-1)
    base = (pred[:, 0] == labels).mean()
    best = score.argmax(1)
    print(f"\n=== {split} : CNN seul {base:.4f} ===")
    for m in [0.0, 1.0, 2.0, 3.0]:
        use = score[np.arange(len(score)), best] > score[:, 0] + m
        choice = np.where(use, pred[np.arange(len(score)), best], pred[:, 0])
        acc = (choice == labels).mean()
        rows.append((split, m, base, acc, use.mean()))
        print(f"marge {m:.1f} : accuracy {acc:.4f} ({100 * (acc - base):+.2f} points), fenêtre changée sur {100 * use.mean():.1f} % des images")
