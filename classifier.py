"""Classifieur CNN (gelé) utilisé par l'environnement et l'agent.

Responsable : M1  (sujet sections 2, 2.2, 3.4, 7)

API (contrat d'interface) :
    clf.predict_proba(batch) -> np.ndarray float32 (N, 6)
    clf.features(batch)      -> np.ndarray float32 (N, 512)
    batch : np.ndarray uint8 (N, 224, 224, 3)

Implémentations :
    DummyClassifier : version factice, sans PyTorch.
    CNNClassifier   : ResNet18 pré-entraîné ImageNet, fine-tuné sur Intel, puis gelé.

Fonctions :
    train_classifier(...)   : fine-tuning (augmentation flip + random crop), meilleur modèle en validation
    build_window_cache(...) : sorties du CNN (probas + features) pour toutes les fenêtres de la grille,
                              calculées en une passe GPU par image avec roi_align
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

N_CLASSES = 6
FEAT_DIM = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def _resnet18(pretrained: bool):
    import torch.nn as nn
    import torchvision

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(FEAT_DIM, N_CLASSES)
    return model


def _device(device=None):
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class CNNClassifier:
    """ResNet18 fine-tuné, gelé (eval + requires_grad=False)."""

    def __init__(self, weights_path: str = "classifier.pt", device: str | None = None, model=None):
        import torch

        self.torch = torch
        self.device = _device(device)
        self.model = model if model is not None else _resnet18(pretrained=False)
        if model is None:
            self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _prep(self, batch):
        """uint8 (N, H, W, 3) numpy ou tenseur -> float normalisé (N, 3, H, W) sur le device."""
        t = batch if isinstance(batch, self.torch.Tensor) else self.torch.as_tensor(np.asarray(batch))
        t = t.to(self.device).permute(0, 3, 1, 2).float() / 255.0
        return (t - self.mean) / self.std

    def _forward(self, x):
        """x normalisé -> (logits, features 512)."""
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
        feats = self.torch.flatten(m.avgpool(x), 1)
        return m.fc(feats), feats

    def predict_both(self, batch, chunk: int = 256):
        probs, feats = [], []
        with self.torch.no_grad(), self.torch.autocast(self.device if self.device != "cpu" else "cpu",
                                                         enabled=self.device == "cuda"):
            for i in range(0, len(batch), chunk):
                logits, f = self._forward(self._prep(batch[i:i + chunk]))
                probs.append(self.torch.softmax(logits.float(), 1).cpu().numpy())
                feats.append(f.float().cpu().numpy())
        return np.concatenate(probs).astype(np.float32), np.concatenate(feats).astype(np.float32)

    def predict_proba(self, batch) -> np.ndarray:
        return self.predict_both(batch)[0]

    def features(self, batch) -> np.ndarray:
        return self.predict_both(batch)[1]


# ---------------------------------------------------------------------------
# Fine-tuning (M1)
# ---------------------------------------------------------------------------
def train_classifier(train_images, train_labels, val_images, val_labels, out_path: str = "classifier.pt",
                     epochs: int = 4, batch_size: int = 64, lr: float = 1e-4, log_path: str = "logs/classifier_train.csv",
                     device: str | None = None, seed: int = 42):
    """Fine-tune un ResNet18 pré-entraîné ImageNet ; garde le meilleur modèle en validation.

    Augmentation : flip horizontal + random resized crop (échelle 0,35 à 1), pour que le CNN reste
    fiable sur les régions recadrées que l'agent lui montrera.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = _device(device)
    model = _resnet18(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    gen = np.random.default_rng(seed)

    def augment(x):
        """x uint8 (B, 150, 150, 3) -> tenseur normalisé (B, 3, 224, 224) avec random crop + flip."""
        t = torch.as_tensor(x, device=device).permute(0, 3, 1, 2).float() / 255.0
        out = []
        for img in t:
            s = float(np.sqrt(gen.uniform(0.35, 1.0)))
            size = max(32, int(150 * s))
            x0, y0 = gen.integers(0, 150 - size + 1, size=2)
            crop = img[:, y0:y0 + size, x0:x0 + size]
            if gen.random() < 0.5:
                crop = crop.flip(-1)
            out.append(F.interpolate(crop[None], size=224, mode="bilinear", align_corners=False)[0])
        return (torch.stack(out) - mean) / std

    def evaluate(images, labels):
        clf = CNNClassifier(device=device, model=model)
        pred = clf.predict_proba(_resize_batch(images, 224)).argmax(1)
        model.train()
        for p in model.parameters():
            p.requires_grad = True
        return float((pred == labels).mean())

    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    best, t0 = -1.0, time.time()
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_accuracy", "val_accuracy", "time_s"])
        for epoch in range(1, epochs + 1):
            model.train()
            order = gen.permutation(len(train_labels))
            tot, correct, n = 0.0, 0, 0
            for i in range(0, len(order), batch_size):
                idx = order[i:i + batch_size]
                x = augment(train_images[idx])
                y = torch.as_tensor(train_labels[idx], device=device)
                with torch.autocast(device, enabled=device == "cuda"):
                    logits = model(x)
                    loss = nn.functional.cross_entropy(logits, y, label_smoothing=0.05)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += float(loss) * len(idx)
                correct += int((logits.argmax(1) == y).sum())
                n += len(idx)
            sched.step()
            val_acc = evaluate(val_images, val_labels)
            w.writerow([epoch, round(tot / n, 4), round(correct / n, 4), round(val_acc, 4), round(time.time() - t0, 1)])
            f.flush()
            print(f"[CNN] époque {epoch}/{epochs}  loss {tot / n:.4f}  acc train {correct / n:.4f}  acc val {val_acc:.4f}")
            if val_acc > best:
                best = val_acc
                torch.save(model.state_dict(), out_path)
    return out_path, best


def _resize_batch(images: np.ndarray, size: int = 224) -> np.ndarray:
    """Redimensionne un lot d'images uint8 (image entière -> size x size)."""
    from PIL import Image

    return np.stack([np.asarray(Image.fromarray(im).resize((size, size), Image.BILINEAR)) for im in images])


# ---------------------------------------------------------------------------
# Cache des fenêtres (M1)
# ---------------------------------------------------------------------------
def build_window_cache(images: np.ndarray, clf: CNNClassifier, grid, out_path: str | None = None,
                       images_per_batch: int = 4):
    """Sorties du CNN pour chaque (image, fenêtre de la grille).

    Renvoie {"probs": float16 (N, W, 6), "features": float16 (N, W, 512)}. Les fenêtres sont extraites
    et redimensionnées en 224 x 224 directement sur GPU avec torchvision.ops.roi_align.
    """
    import torch
    from torchvision.ops import roi_align

    n, h, w = len(images), images.shape[1], images.shape[2]
    boxes = []
    for k in range(grid.n_windows):
        x0, y0, bw, bh = grid.pixel_box(k, w, h)
        boxes.append([x0, y0, x0 + bw, y0 + bh])
    boxes = torch.tensor(boxes, dtype=torch.float32, device=clf.device)
    n_win = len(boxes)
    probs = np.zeros((n, n_win, N_CLASSES), dtype=np.float16)
    feats = np.zeros((n, n_win, FEAT_DIM), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(clf.device if clf.device != "cpu" else "cpu", enabled=clf.device == "cuda"):
        for i in range(0, n, images_per_batch):
            batch = torch.as_tensor(images[i:i + images_per_batch], device=clf.device).permute(0, 3, 1, 2).float() / 255.0
            rois = torch.cat([torch.cat([torch.full((n_win, 1), j, device=clf.device, dtype=torch.float32), boxes], 1)
                              for j in range(len(batch))])
            crops = roi_align(batch, rois, output_size=(224, 224), spatial_scale=1.0, sampling_ratio=2, aligned=True)
            logits, f = clf._forward((crops - clf.mean) / clf.std)
            p = torch.softmax(logits.float(), 1).view(len(batch), n_win, N_CLASSES)
            probs[i:i + len(batch)] = p.cpu().numpy().astype(np.float16)
            feats[i:i + len(batch)] = f.float().view(len(batch), n_win, FEAT_DIM).cpu().numpy().astype(np.float16)
            if (i // images_per_batch) % 200 == 0:
                print(f"[cache] {i + len(batch)}/{n} images  ({time.time() - t0:.0f} s)")
    cache = {"probs": probs, "features": feats}
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        np.savez(out_path, **cache)
    return cache


def make_classifier(kind: str = "dummy", **kwargs):
    return DummyClassifier() if kind == "dummy" else CNNClassifier(**kwargs)
