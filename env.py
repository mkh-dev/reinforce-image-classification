"""Environnement Gymnasium : une fenêtre qui se déplace sur une image.

Responsable : M2  (sujet sections 5, 5.1 à 5.6)

API (contrat d'interface) :
    env = make_env(config, split)
    obs, info = env.reset(seed=None)
    obs, reward, terminated, truncated, info = env.step(action)

    obs  : ce que voit l'agent
           - obs_mode="image"    -> np.uint8 (224, 224, 3)      (sujet 5.4)
           - obs_mode="features" -> np.float32 (512,)
           - include_window=True -> dict {"obs": ..., "window": np.float32 (4,)}
    info : {"pred", "conf_true", "probs", "window", "label"}
           JAMAIS lu par l'agent (le label ne doit pas guider ses actions, sujet 5.6 B).

Actions (sujet 5.5) : 0 haut, 1 bas, 2 gauche, 3 droite, 4 rétrécir, 5 valider.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # permet de lancer les tests de contrat sans Gymnasium
    gym, spaces, _Base = None, None, object

N_ACTIONS = 6
UP, DOWN, LEFT, RIGHT, SHRINK, SELECT = range(N_ACTIONS)
OBS_SIZE = 224


class DummyEnv:
    """Version factice (jour 1) : même API, observations et récompenses aléatoires."""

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
                "window": np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32), "label": self.label}

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.label = int(self.rng.integers(6))
        return self._obs(), self._info()

    def step(self, action: int):
        assert 0 <= action < self.n_actions
        self.t += 1
        terminated = action == SELECT
        truncated = self.t >= self.max_steps and not terminated
        reward = float(self.rng.normal(scale=0.1))
        return self._obs(), reward, terminated, truncated, self._info()


class ImageWindowEnv(_Base):
    """Environnement réel. Un épisode = une image ; la fenêtre démarre sur l'image entière."""

    def __init__(self, images, labels, classifier, max_steps=10, termination="A", patience=3,
                 reward="delta_conf", step_penalty=0.01, step_frac=0.10, shrink=0.15, min_size=0.5,
                 n_actions=N_ACTIONS, obs_mode="image", include_window=False, use_cache=False,
                 loading="memory", seed=42):
        self.images, self.labels, self.clf = images, labels, classifier
        self.max_steps, self.termination, self.patience = max_steps, termination, patience
        self.reward_kind, self.step_penalty = reward, step_penalty
        self.step_frac, self.shrink, self.min_size = step_frac, shrink, min_size
        self.n_actions, self.obs_mode, self.include_window = n_actions, obs_mode, include_window
        self.use_cache, self.loading = use_cache, loading
        self.rng = np.random.default_rng(seed)
        if spaces is not None:
            self.action_space = spaces.Discrete(n_actions)
            # TODO (M2) : observation_space selon obs_mode / include_window

    def reset(self, seed=None, options=None):
        # TODO (M2) :
        #   - tirer une image (self.rng), fenêtre = image entière (x, y, w, h)
        #   - calculer la confiance initiale sur la vraie classe (référence pour la récompense)
        #   - initialiser les compteurs des critères B et C
        raise NotImplementedError("M2")

    def step(self, action):
        # TODO (M2) :
        #   1. appliquer l'action ; la fenêtre reste dans l'image (sujet 5.5)
        #   2. crop + resize 224 -> classifieur (ou lecture du cache si use_cache)
        #   3. récompense selon self.reward_kind :
        #        "delta_conf"         : conf_true(nouvelle) - conf_true(ancienne)
        #        "final"              : 0 pendant l'épisode, +1 / -1 à la fin
        #        "delta_conf_penalty" : delta_conf - step_penalty, +1 / -1 à la fin
        #   4. fin d'épisode (sujet 5.6) : action SELECT, ou critère A / B / C
        #   5. renvoyer obs (sans label !), reward, terminated, truncated, info
        raise NotImplementedError("M2")

    def render_episode(self, path: str):
        """Sauvegarde l'image avec la fenêtre à chaque pas (capture pour le rapport)."""
        # TODO (M2)
        raise NotImplementedError


def make_env(config: dict, split: str = "train"):
    """Construit l'environnement décrit par la section `env` d'une config."""
    c = dict(config.get("env", {}))
    if c.pop("kind", "dummy") == "dummy":
        return DummyEnv(n_actions=c.get("n_actions", N_ACTIONS), max_steps=c.get("max_steps", 10),
                        obs_mode=c.get("obs_mode", "image"), seed=config.get("seed", 42))
    from classifier import make_classifier
    from data import load_split
    images, labels = load_split(split, limit=config.get("data", {}).get("limit"))
    clf = make_classifier(config.get("classifier", {}).get("kind", "cnn"))
    return ImageWindowEnv(images, labels, clf, seed=config.get("seed", 42), **c)
