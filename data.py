"""Données : chargement du dataset Intel Image Classification.

Responsable : M1  (sujet sections 3.2, 4, 5.1, 5.3)

Découpage (fixé une fois pour toutes avec SEED = 42, fichiers splits/*.txt) :
    seg_train -> train (65 %) : entraînement du CNN
              -> rl    (20 %) : entraînement de l'agent REINFORCE (images jamais vues par le CNN,
                                sinon le CNN est trop sûr de lui et l'agent n'a rien à apprendre)
              -> val   (15 %) : sélection des modèles et des hyperparamètres
    seg_test  -> test         : évaluation finale, utilisée une seule fois
    seg_pred n'a pas d'étiquettes : il est ignoré.

API (contrat d'interface) :
    CLASSES, LABEL_MAP
    make_splits(root)                       -> écrit splits/{train,rl,val,test}.txt
    load_split(split, root, limit, dummy)   -> images uint8 (N, 150, 150, 3), labels int64 (N,)
    list_split(split, root)                 -> chemins des images, labels (mode « disque »)
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
LABEL_MAP = {name: i for i, name in enumerate(CLASSES)}  # sujet 5.3

IMG_SIZE = 150
SEED = 42
SPLITS = ("train", "rl", "val", "test")
KAGGLE_ROOT = "/kaggle/input/intel-image-classification"


def default_root() -> str:
    """data/intel en local ; sur Kaggle, le dossier du dataset qui contient seg_train."""
    if os.path.isdir(KAGGLE_ROOT):
        return KAGGLE_ROOT
    if os.path.isdir("/kaggle/input"):
        import glob
        hits = sorted(glob.glob("/kaggle/input/**/seg_train", recursive=True), key=len)
        if hits:
            return os.path.dirname(hits[0])
    return "data/intel"


def _class_dir(root: str, name: str) -> str:
    """Trouve le dossier qui contient les 6 sous-dossiers de classes (gère seg_train/seg_train)."""
    for cand in (os.path.join(root, name, name), os.path.join(root, name)):
        if os.path.isdir(cand) and all(os.path.isdir(os.path.join(cand, c)) for c in CLASSES):
            return cand
    raise FileNotFoundError(f"dossier {name} introuvable sous {root}")


def _list_folder(folder: str):
    items = []
    for c in CLASSES:
        d = os.path.join(folder, c)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((os.path.join(d, f), LABEL_MAP[c]))
    return items


def make_splits(root: str | None = None, out_dir: str = "splits", ratios=(0.65, 0.20, 0.15), seed: int = SEED):
    """Crée splits/{train,rl,val,test}.txt (une ligne « chemin;label »), stratifié par classe."""
    root = root or default_root()
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    train_items = _list_folder(_class_dir(root, "seg_train"))
    parts = {"train": [], "rl": [], "val": []}
    for c in range(len(CLASSES)):
        idx = [i for i, (_, y) in enumerate(train_items) if y == c]
        rng.shuffle(idx)
        n_tr, n_rl = int(len(idx) * ratios[0]), int(len(idx) * ratios[1])
        parts["train"] += [train_items[i] for i in idx[:n_tr]]
        parts["rl"] += [train_items[i] for i in idx[n_tr:n_tr + n_rl]]
        parts["val"] += [train_items[i] for i in idx[n_tr + n_rl:]]
    test_items = _list_folder(_class_dir(root, "seg_test"))
    parts["test"] = test_items
    counts = {}
    for name, items in parts.items():
        order = rng.permutation(len(items))         # mélange : un `limit` reste équilibré
        with open(os.path.join(out_dir, f"{name}.txt"), "w") as f:
            for i in order:
                path, y = items[i]
                f.write(f"{os.path.relpath(path, root)};{y}\n")
        counts[name] = len(items)
    return counts


def list_split(split: str, root: str | None = None, limit: int | None = None, splits_dir: str = "splits"):
    root = root or default_root()
    with open(os.path.join(splits_dir, f"{split}.txt")) as f:
        rows = [line.rstrip("\n").rsplit(";", 1) for line in f if line.strip()]
    if limit:
        rows = rows[:limit]
    return [os.path.join(root, p) for p, _ in rows], np.array([int(y) for _, y in rows], dtype=np.int64)


def read_image(path: str) -> np.ndarray:
    """Lit une image en RGB 150 x 150 (quelques images d'Intel ne font pas exactement 150 x 150)."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (IMG_SIZE, IMG_SIZE):
            im = im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_split(split: str, root: str | None = None, limit: int | None = None, dummy: bool = False,
               splits_dir: str = "splits", workers: int = 8):
    """Charge un split en mémoire (sujet 5.1) : images uint8 (N, 150, 150, 3), labels int64 (N,)."""
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split}")
    if dummy:
        return _dummy_split(split, limit or 64)
    paths, labels = list_split(split, root, limit, splits_dir)
    with ThreadPoolExecutor(workers) as ex:
        images = np.stack(list(ex.map(read_image, paths)))
    return images, labels


def _dummy_split(split: str, n: int):
    """Version factice : images aléatoires, même format que les vraies."""
    rng = np.random.default_rng(SEED + SPLITS.index(split))
    images = rng.integers(0, 256, size=(n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    labels = rng.integers(0, len(CLASSES), size=n).astype(np.int64)
    return images, labels


def plot_examples(images, labels, out: str, per_class: int = 4):
    """Grille d'exemples : `per_class` images par classe (capture pour le rapport)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(per_class, len(CLASSES), figsize=(2 * len(CLASSES), 2 * per_class))
    for c, name in enumerate(CLASSES):
        idx = np.where(labels == c)[0][:per_class]
        for r in range(per_class):
            ax = axes[r, c]
            ax.axis("off")
            if r < len(idx):
                ax.imshow(images[idx[r]])
            if r == 0:
                ax.set_title(name, fontsize=11)
    fig.suptitle("Intel Image Classification : exemples par classe", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
