"""Données : chargement du dataset Intel Image Classification.

Responsable : M1  (sujet sections 3.2, 4, 5.1, 5.3)

API (contrat d'interface, à ne pas changer sans prévenir l'équipe) :
    CLASSES, LABEL_MAP
    load_split(split, root=..., limit=None, dummy=False) -> (images, labels)
        images : np.ndarray uint8 de forme (N, 150, 150, 3)
        labels : np.ndarray int64 de forme (N,)
"""
from __future__ import annotations

import numpy as np

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
LABEL_MAP = {name: i for i, name in enumerate(CLASSES)}  # sujet 5.3

IMG_SIZE = 150
SEED = 42


def load_split(split: str, root: str = "data/intel", limit: int | None = None, dummy: bool = False):
    """Renvoie les images et les labels d'un split ("train", "val" ou "test")."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split inconnu : {split}")
    if dummy:
        return _dummy_split(split, limit or 64)

    # TODO (M1) :
    #   1. Lire splits/<split>.txt (une ligne par image : chemin_relatif;label).
    #      Ce fichier est créé une seule fois par make_splits() avec SEED = 42.
    #   2. Charger chaque image avec PIL, la convertir en RGB et la redimensionner à 150x150.
    #   3. Empiler en np.uint8 (N, 150, 150, 3) ; labels en np.int64 via LABEL_MAP.
    #   4. Appliquer `limit` (sous-ensemble pour les tests rapides).
    raise NotImplementedError("M1 : implémenter le chargement réel du dataset Intel")


def make_splits(root: str = "data/intel", val_ratio: float = 0.15, seed: int = SEED):
    """Crée splits/train.txt, splits/val.txt, splits/test.txt (à lancer une seule fois).

    seg_train -> 85 % train / 15 % val ; seg_test -> test ; seg_pred est ignoré.
    """
    # TODO (M1)
    raise NotImplementedError


def _dummy_split(split: str, n: int):
    """Version factice (jour 1) : images aléatoires, même format que les vraies."""
    rng = np.random.default_rng(SEED + {"train": 0, "val": 1, "test": 2}[split])
    images = rng.integers(0, 256, size=(n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    labels = rng.integers(0, len(CLASSES), size=n).astype(np.int64)
    return images, labels
