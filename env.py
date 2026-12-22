"""Environnement Gymnasium : une fenêtre d'observation qui se déplace sur une image.

Responsable : M2  (sujet sections 5, 5.1 à 5.6)

Un épisode = une image. La fenêtre démarre sur l'image entière ; à chaque pas l'agent la
déplace, la rétrécit ou valide. Le classifieur gelé est appliqué à la fenêtre courante.

API (contrat d'interface) :
    env = make_env(config, split)
    obs, info = env.reset(seed=None)
    obs, reward, terminated, truncated, info = env.step(action)

    obs  : ce que voit l'agent
           - obs_mode="image"    -> np.uint8 (224, 224, 3)      (sujet 5.4)
           - obs_mode="features" -> np.float32 (512,)  (features du CNN gelé pour la fenêtre)
           - include_window=True -> dict {"obs": ..., "window": np.float32 (4,)}
    info : {"pred", "conf_true", "probs", "window", "label", "index", "steps"}
           JAMAIS lu par l'agent : le label ne doit pas guider ses actions (sujet 5.6 B).

Actions (sujet 5.5) :
    action_set="full"      : 0 haut, 1 bas, 2 gauche, 3 droite, 4 rétrécir, 5 valider
    action_set="zoom_only" : 0 rétrécir (centré), 1 valider          (espace d'actions réduit)

Grille des fenêtres
    Les positions et tailles sont discrétisées sur une grille (pas de 5 % de l'image).
    Le nombre de fenêtres possibles par image est donc fini (environ 200), ce qui permet de
    précalculer une fois pour toutes les sorties du CNN pour chaque fenêtre (cache, M1) :
    un pas d'environnement devient une simple lecture de tableau.
"""
from __future__ import annotations

import functools
import math

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # permet de lancer les tests de contrat sans Gymnasium
    gym, spaces, _Base = None, None, object

N_ACTIONS = 6
UP, DOWN, LEFT, RIGHT, SHRINK, SELECT = range(N_ACTIONS)
ACTION_NAMES = ["haut", "bas", "gauche", "droite", "rétrécir", "valider"]
OBS_SIZE = 224
OBS_FP_DIM = 512 + 6 + 6 + 4 + 1   # obs_mode="features_probs"


# ---------------------------------------------------------------------------
# Grille des fenêtres
# ---------------------------------------------------------------------------
class WindowGrid:
    """Ensemble fini des fenêtres possibles et table de transition fenêtre x action -> fenêtre.

    Une fenêtre = (niveau de zoom, x, y) ; sa taille relative est shrink_factor ** niveau.
    x et y sont des multiples de `cell` (fraction de l'image).
    """

    def __init__(self, step_frac: float = 0.10, shrink: float = 0.15, min_size: float = 0.5,
                 cell: float = 0.05, action_set: str = "full"):
        self.step_frac, self.shrink, self.min_size, self.cell = step_frac, shrink, min_size, cell
        self.action_set = action_set
        self.sizes = []
        s = 1.0
        while s >= min_size - 1e-9:
            self.sizes.append(s)
            s *= 1.0 - shrink
        self.windows = []                     # (niveau, cx, cy)
        self._index = {}
        for lvl, size in enumerate(self.sizes):
            m = self.max_cell(size)
            for cy in range(m + 1):
                for cx in range(m + 1):
                    self._index[(lvl, cx, cy)] = len(self.windows)
                    self.windows.append((lvl, cx, cy))
        self.n_windows = len(self.windows)
        self.coords = np.array([self.box(w) for w in range(self.n_windows)], dtype=np.float32)  # x, y, w, h
        actions = [UP, DOWN, LEFT, RIGHT, SHRINK, SELECT] if action_set == "full" else [SHRINK, SELECT]
        self.actions = actions
        self.next = np.array([[self._move(w, a) for a in actions] for w in range(self.n_windows)], dtype=np.int32)

    def max_cell(self, size: float) -> int:
        return int(math.floor((1.0 - size) / self.cell + 1e-9))

    def box(self, w: int):
        """Fenêtre -> (x, y, largeur, hauteur) en fractions de l'image."""
        lvl, cx, cy = self.windows[w]
        s = self.sizes[lvl]
        return (cx * self.cell, cy * self.cell, s, s)

    def _move(self, w: int, action: int) -> int:
        lvl, cx, cy = self.windows[w]
        size = self.sizes[lvl]
        m = self.max_cell(size)
        step = max(1, round(self.step_frac * size / self.cell))
        if action == UP:
            cy = max(0, cy - step)
        elif action == DOWN:
            cy = min(m, cy + step)
        elif action == LEFT:
            cx = max(0, cx - step)
        elif action == RIGHT:
            cx = min(m, cx + step)
        elif action == SHRINK and lvl + 1 < len(self.sizes):
            new = self.sizes[lvl + 1]
            m2 = self.max_cell(new)
            shift = (size - new) / 2 / self.cell                   # rétrécissement centré
            cx = int(min(m2, max(0, round(cx + shift))))
            cy = int(min(m2, max(0, round(cy + shift))))
            lvl += 1
        return self._index[(lvl, cx, cy)]

    def pixel_box(self, w: int, width: int, height: int):
        x, y, s, _ = self.box(w)
        x0, y0 = int(round(x * width)), int(round(y * height))
        return x0, y0, max(1, int(round(s * width))), max(1, int(round(s * height)))


def crop_resize(image: np.ndarray, box, out: int = OBS_SIZE) -> np.ndarray:
    """Découpe la fenêtre (x0, y0, w, h) en pixels et la redimensionne en out x out (uint8)."""
    from PIL import Image

    x0, y0, w, h = box
    patch = image[y0:y0 + h, x0:x0 + w]
    return np.asarray(Image.fromarray(patch).resize((out, out), Image.BILINEAR), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Version factice (jour 1)
# ---------------------------------------------------------------------------
class DummyEnv:
    """Même API que l'environnement réel, observations et récompenses aléatoires."""

    def __init__(self, n_actions: int = N_ACTIONS, max_steps: int = 10, obs_mode: str = "image", seed: int = 42):
        self.n_actions, self.max_steps, self.obs_mode = n_actions, max_steps, obs_mode
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.label = 0

    def _obs(self):
        if self.obs_mode == "features":
            return self.rng.normal(size=512).astype(np.float32)
        return self.rng.integers(0, 256, size=(OBS_SIZE, OBS_SIZE, 3), dtype=np.uint8)

    def _info(self):
        probs = self.rng.dirichlet(np.ones(6)).astype(np.float32)
        return {"pred": int(probs.argmax()), "conf_true": float(probs[self.label]), "probs": probs,
                "window": np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32), "label": self.label,
                "index": 0, "steps": self.t}

    def reset(self, seed: int | None = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.label = int(self.rng.integers(6))
        return self._obs(), self._info()

    def step(self, action: int):
        assert 0 <= action < self.n_actions
        self.t += 1
        terminated = action == self.n_actions - 1
        truncated = self.t >= self.max_steps and not terminated
        reward = float(self.rng.normal(scale=0.1))
        return self._obs(), reward, terminated, truncated, self._info()


# ---------------------------------------------------------------------------
# Environnement réel
# ---------------------------------------------------------------------------
class ImageWindowEnv(_Base):
    """Sélection de région d'image pour aider un classifieur gelé.

    Paramètres principaux (tous réglables depuis la config, sujet section 7) :
        max_steps    : nombre maximal de pas (critère A)
        termination  : "A" (pas max seulement), "B" (patience pas sans amélioration de la
                       confiance du CNN), "C" (patience pas depuis la meilleure confiance ;
                       la décision finale utilise alors la meilleure fenêtre)
        reward       : "delta_conf" | "final" | "delta_conf_penalty" | "gain"
                       "gain" = gain de confiance − pénalité par pas, puis à la fin +1 si l'agent
                       corrige une erreur du CNN seul, −1 s'il casse une bonne prédiction, 0 sinon :
                       valider tout de suite rapporte exactement 0 (on mesure l'apport par rapport au CNN seul)
        obs_mode     : "image" | "features" | "features_probs"
                       "features_probs" = features (512) de la fenêtre + probas du CNN sur la fenêtre (6)
                       + probas du CNN sur l'image entière (6) + position de la fenêtre (4) + pas / max (1)
        hard_frac, hard_conf : à l'entraînement, proportion d'épisodes tirés parmi les images où le CNN
                       hésite (confiance max < hard_conf sur l'image entière, sans utiliser le label)
        step_frac, shrink, min_size : pas de déplacement, facteur de zoom, taille minimale
        action_set   : "full" (6 actions) | "zoom_only" (2 actions)
        use_cache    : lire les sorties du CNN dans le cache précalculé (M1) au lieu de l'appeler
        loading      : "memory" | "disk" | "hybrid" (sujet 5.1, 5.2 ; utile quand use_cache=False)

        improve_signal : ce qui mesure l'amélioration pour les critères B et C (sujet 5.6 B) :
                       "label" = confiance du CNN pour la vraie classe (entraînement uniquement),
                       "max"   = confiance maximale du CNN, sans le label (validation et test).
                       make_env choisit "label" sur les splits d'entraînement et "max" ailleurs.
    Dans tous les cas, le label n'est jamais donné à l'agent dans l'observation.
    """

    metadata = {"render_modes": []}

    def __init__(self, images=None, labels=None, classifier=None, paths=None, cache=None,
                 max_steps=10, termination="A", patience=3, reward="delta_conf_penalty",
                 step_penalty=0.01, step_frac=0.10, shrink=0.15, min_size=0.5, action_set="full",
                 obs_mode="features", include_window=False, use_cache=True, loading="memory",
                 sequential=False, seed=42, hard_frac=0.0, hard_conf=0.9, n_actions=None, kind=None,
                 improve_signal="max"):
        self.images, self.labels, self.clf, self.paths, self.cache = images, labels, classifier, paths, cache
        self.max_steps, self.termination, self.patience = max_steps, termination, patience
        self.reward_kind, self.step_penalty = reward, step_penalty
        assert improve_signal in ("label", "max"), improve_signal
        self.improve_signal = improve_signal
        self.obs_mode, self.include_window = obs_mode, include_window
        self.use_cache = use_cache and cache is not None
        self.loading, self.sequential = loading, sequential
        self.grid = WindowGrid(step_frac, shrink, min_size, action_set=action_set)
        self.n_actions = len(self.grid.actions)
        self.select_action = self.n_actions - 1
        self.n_images = len(labels)
        self.rng = np.random.default_rng(seed)
        self._cursor = -1
        self.hard_frac = hard_frac if (self.use_cache and not sequential) else 0.0
        if self.hard_frac > 0:
            full_conf = np.asarray(cache["probs"][:, 0]).astype(np.float32).max(1)
            self.hard_pool = np.flatnonzero(full_conf < hard_conf)
            if len(self.hard_pool) == 0:
                self.hard_frac = 0.0
        if loading == "hybrid":
            self._load = functools.lru_cache(maxsize=2048)(self._load_from_disk)
        if spaces is not None:
            self.action_space = spaces.Discrete(self.n_actions)
            if obs_mode == "features":
                core = spaces.Box(-np.inf, np.inf, (512,), np.float32)
            elif obs_mode == "features_probs":
                core = spaces.Box(-np.inf, np.inf, (OBS_FP_DIM,), np.float32)
            else:
                core = spaces.Box(0, 255, (OBS_SIZE, OBS_SIZE, 3), np.uint8)
            self.observation_space = (spaces.Dict({"obs": core, "window": spaces.Box(0, 1, (4,), np.float32)})
                                      if include_window else core)

    # -- images ---------------------------------------------------------------
    def _load_from_disk(self, i: int) -> np.ndarray:
        from data import read_image
        return read_image(self.paths[i])

    def _load(self, i: int) -> np.ndarray:  # remplacé par une version mise en cache en mode hybride
        return self._load_from_disk(i)

    def image(self, i: int) -> np.ndarray:
        if self.loading == "memory" and self.images is not None:
            return self.images[i]
        return self._load(i)

    # -- sorties du classifieur pour une fenêtre --------------------------------
    def _window_outputs(self, w: int):
        """(probas (6,), features (512,) ou None, image 224 ou None) pour la fenêtre w de l'image courante."""
        need_image = self.obs_mode == "image"
        if self.use_cache:
            probs = self.cache["probs"][self.idx, w].astype(np.float32)
            feats = self.cache["features"][self.idx, w].astype(np.float32) if self.obs_mode != "image" else None
            img = crop_resize(self._img, self.grid.pixel_box(w, self._img.shape[1], self._img.shape[0])) if need_image else None
            return probs, feats, img
        img = crop_resize(self._img, self.grid.pixel_box(w, self._img.shape[1], self._img.shape[0]))
        probs = self.clf.predict_proba(img[None])[0]
        feats = self.clf.features(img[None])[0] if self.obs_mode != "image" else None
        return probs, feats, img if need_image else None

    def _observe(self, feats, img, probs=None, w=None):
        if self.obs_mode == "features_probs":
            w = self.w if w is None else w
            probs = self.probs if probs is None else probs
            core = np.concatenate([feats, probs, self.full_probs, self.grid.coords[w],
                                   [self.t / self.max_steps]]).astype(np.float32)
        else:
            core = feats if self.obs_mode == "features" else img
        if self.include_window:
            return {"obs": core, "window": self.grid.coords[self.w]}
        return core

    def _signal(self, probs) -> float:
        """Score utilisé par les critères B et C (voir improve_signal)."""
        return float(probs[self.label]) if self.improve_signal == "label" else float(probs.max())

    def _info(self, probs, w):
        return {"pred": int(probs.argmax()), "conf_true": float(probs[self.label]), "probs": probs,
                "window": self.grid.coords[w], "label": self.label, "index": self.idx, "steps": self.t}

    # -- API Gymnasium -----------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "index" in options:
            self.idx = int(options["index"])
        elif self.hard_frac > 0 and self.rng.random() < self.hard_frac:
            self.idx = int(self.rng.choice(self.hard_pool))
        elif self.sequential:
            self._cursor = (self._cursor + 1) % self.n_images
            self.idx = self._cursor
        else:
            self.idx = int(self.rng.integers(self.n_images))
        self.label = int(self.labels[self.idx])
        self._img = self.image(self.idx) if (not self.use_cache or self.obs_mode == "image") else None
        self.w, self.t = 0, 0
        probs, feats, img = self._window_outputs(self.w)
        self.probs, self.full_probs = probs, probs
        self.full_correct = int(probs.argmax()) == self.label
        self.best_conf, self.best_w, self.since_best, self.no_improve = self._signal(probs), 0, 0, 0
        self.history = [0]
        return self._observe(feats, img), self._info(probs, self.w)

    def step(self, action):
        action = int(action)
        assert 0 <= action < self.n_actions, f"action invalide : {action}"
        self.t += 1
        prev_conf = float(self.probs[self.label])
        prev_sig = self._signal(self.probs)
        selected = action == self.select_action
        if not selected:
            self.w = int(self.grid.next[self.w, action])
        self.history.append(self.w)
        probs, feats, img = self._window_outputs(self.w)
        self.probs = probs

        # critères d'arrêt (sujet 5.6)
        cur_sig = self._signal(probs)
        self.no_improve = self.no_improve + 1 if cur_sig <= prev_sig + 1e-6 else 0
        if cur_sig > self.best_conf + 1e-6:
            self.best_conf, self.best_w, self.since_best = cur_sig, self.w, 0
        else:
            self.since_best += 1
        stop_b = self.termination == "B" and self.no_improve >= self.patience
        stop_c = self.termination == "C" and self.since_best >= self.patience
        terminated = selected or stop_b or stop_c
        truncated = (not terminated) and self.t >= self.max_steps
        final_w = self.best_w if (self.termination == "C" and (terminated or truncated) and not selected) else self.w
        if final_w != self.w:
            probs, feats, img = self._window_outputs(final_w)
        done = terminated or truncated

        # récompense : basée sur la performance du classifieur (sujet 2.1)
        delta = float(probs[self.label]) - prev_conf
        correct = int(probs.argmax()) == self.label
        if self.reward_kind == "delta_conf":
            reward = delta
        elif self.reward_kind == "final":
            reward = (1.0 if correct else -1.0) if done else 0.0
        elif self.reward_kind == "gain":
            reward = delta - (0.0 if selected else self.step_penalty)
            if done:
                reward += float(correct) - float(self.full_correct)
        else:  # delta_conf_penalty
            reward = delta - self.step_penalty + ((1.0 if correct else -1.0) if done else 0.0)
        return (self._observe(feats, img, probs, final_w), float(reward), terminated, truncated,
                self._info(probs, final_w))

    def __len__(self):
        return self.n_images


def draw_episode(image: np.ndarray, grid: WindowGrid, history, title: str = "", ax=None):
    """Dessine les fenêtres successives d'un épisode (la dernière en rouge épais)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        _, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.imshow(image)
    h, w = image.shape[:2]
    for k, win in enumerate(history):
        x0, y0, bw, bh = grid.pixel_box(win, w, h)
        last = k == len(history) - 1
        ax.add_patch(Rectangle((x0, y0), bw, bh, fill=False, lw=2.6 if last else 1.0,
                               ec="#E02020" if last else "#FFD34D", alpha=1.0 if last else 0.7))
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return ax


def make_env(config: dict, split: str = "train", cache=None, images=None, labels=None, paths=None,
             classifier=None):
    """Construit l'environnement décrit par la section `env` d'une config.

    Pour l'environnement réel, les données (images / labels / cache) peuvent être passées
    directement (cas du notebook, pour ne pas les recharger à chaque expérience).
    """
    c = dict(config.get("env", {}))
    kind = c.pop("kind", "dummy")
    if kind == "dummy":
        return DummyEnv(n_actions=c.get("n_actions", N_ACTIONS), max_steps=c.get("max_steps", 10),
                        obs_mode=c.get("obs_mode", "image"), seed=config.get("seed", 42))
    c.pop("n_actions", None)
    if labels is None:
        from data import load_split
        images, labels = load_split(split, limit=config.get("data", {}).get("limit"))
    if classifier is None and not (c.get("use_cache", True) and cache is not None):
        from classifier import make_classifier
        classifier = make_classifier(config.get("classifier", {}).get("kind", "cnn"))
    training = split in ("train", "rl")
    c.setdefault("improve_signal", "label" if training else "max")   # sujet 5.6 B
    return ImageWindowEnv(images=images, labels=labels, classifier=classifier, paths=paths, cache=cache,
                          sequential=not training, seed=config.get("seed", 42), **c)
