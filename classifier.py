"""Classifieur CNN (gelé) utilisé par l'environnement et l'agent.

Responsable : M1  (sujet sections 2, 2.2, 3.4, 7)

API (contrat d'interface) :
    clf.predict_proba(batch) -> np.ndarray float32 (N, 6)
    clf.features(batch)      -> np.ndarray float32 (N, 512)
    batch : np.ndarray uint8 (N, 224, 224, 3)

Deux implémentations :
    DummyClassifier : version factice (jour 1), sans PyTorch.
    CNNClassifier   : ResNet18 fine-tuné sur Intel, chargé depuis classifier.pt.
"""
from __future__ import annotations

import numpy as np

N_CLASSES = 6
FEAT_DIM = 512


class DummyClassifier:
    """Renvoie des probabilités pseudo-aléatoires mais déterministes pour une même image."""

    def _seed(self, img: np.ndarray) -> int:
        return int(img[::16, ::16].sum()) % 2**32

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        out = []
        for img in batch:
            logits = np.random.default_rng(self._seed(img)).normal(size=N_CLASSES)
            p = np.exp(logits - logits.max())
            out.append(p / p.sum())
        return np.asarray(out, dtype=np.float32)

    def features(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray([np.random.default_rng(self._seed(img)).normal(size=FEAT_DIM) for img in batch],
                          dtype=np.float32)


class CNNClassifier:
    """ResNet18 pré-entraîné ImageNet, dernière couche remplacée par 6 sorties, puis gelé."""

    def __init__(self, weights_path: str = "classifier.pt", device: str | None = None):
        # TODO (M1) :
        #   - import torch, torchvision ; device = "cuda" si disponible
        #   - model = torchvision.models.resnet18() ; model.fc = nn.Linear(512, 6)
        #   - charger weights_path ; model.eval() ; requires_grad = False partout
        #   - garder un "backbone" sans la couche fc pour features()
        raise NotImplementedError("M1 : charger le ResNet18 fine-tuné")

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        # TODO (M1) : normalisation ImageNet, torch.no_grad(), softmax -> numpy (N, 6)
        raise NotImplementedError

    def features(self, batch: np.ndarray) -> np.ndarray:
        # TODO (M1) : sortie de l'avant-dernière couche -> numpy (N, 512)
        raise NotImplementedError


def train_classifier(out_path: str = "classifier.pt"):
    """Fine-tuning du ResNet18 sur le split train, sélection sur val (M1).

    Conseils : 3 à 5 époques, Adam lr=1e-4, augmentation flip horizontal + random crop.
    Sauvegarder aussi la courbe d'entraînement dans figures/ (capture pour le rapport).
    """
    # TODO (M1)
    raise NotImplementedError


def make_classifier(kind: str = "dummy", **kwargs):
    return DummyClassifier() if kind == "dummy" else CNNClassifier(**kwargs)
