"""Tests de l'environnement (M2) : bornes de la fenêtre, déterminisme, label absent de l'observation,
cohérence avec et sans cache, critères d'arrêt. Lancer : python -m pytest -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classifier import DummyClassifier  # noqa: E402
from data import load_split  # noqa: E402
from env import SELECT, SHRINK, ImageWindowEnv, WindowGrid, crop_resize  # noqa: E402


def numpy_cache(images, clf, grid):
    """Cache calculé sans GPU (même contenu que classifier.build_window_cache)."""
    probs, feats = [], []
    for img in images:
        crops = np.stack([crop_resize(img, grid.pixel_box(w, 150, 150)) for w in range(grid.n_windows)])
        probs.append(clf.predict_proba(crops))
        feats.append(clf.features(crops))
    return {"probs": np.stack(probs).astype(np.float16), "features": np.stack(feats).astype(np.float16)}


@pytest.fixture(scope="module")
def data():
    images, labels = load_split("test", dummy=True, limit=4)
    grid = WindowGrid()
    return images, labels, numpy_cache(images, DummyClassifier(), grid)


def test_grid_windows_inside_image():
    grid = WindowGrid()
    assert grid.n_windows > 50
    x, y, w, h = grid.coords.T
    assert (x >= 0).all() and (y >= 0).all() and (x + w <= 1 + 1e-6).all() and (y + h <= 1 + 1e-6).all()
    assert w.min() >= 0.5 - 1e-6
    assert (grid.next >= 0).all() and (grid.next < grid.n_windows).all()


def test_grid_shrink_and_moves():
    grid = WindowGrid()
    w = grid.next[0, SHRINK]
    assert grid.coords[w, 2] < 1.0                   # rétrécir réduit la fenêtre
    assert grid.next[0, 0] == 0                      # sur l'image entière, monter ne change rien
    assert grid.next[w, SELECT] == w                 # valider ne bouge pas la fenêtre


def test_smaller_grid_is_prefix_of_cache_grid():
    big, small = WindowGrid(min_size=0.5), WindowGrid(min_size=0.7)
    assert np.allclose(big.coords[:small.n_windows], small.coords)


def test_label_not_in_observation(data):
    images, labels, cache = data
    env = ImageWindowEnv(images, labels, cache=cache, obs_mode="features", include_window=True)
    obs, info = env.reset(seed=0)
    assert set(obs) == {"obs", "window"} and obs["obs"].shape == (512,)
    assert "label" in info  # le label n'est que dans info, lu par l'environnement et l'évaluation


def test_cache_matches_direct_classifier(data):
    images, labels, cache = data
    clf = DummyClassifier()
    a = ImageWindowEnv(images, labels, cache=cache, obs_mode="features", sequential=True)
    b = ImageWindowEnv(images, labels, classifier=clf, use_cache=False, obs_mode="features", sequential=True)
    oa, _ = a.reset()
    ob, _ = b.reset()
    for action in [SHRINK, 1, 3, SHRINK, 0, SELECT]:
        oa, ra, ta, _, ia = a.step(action)
        ob, rb, tb, _, ib = b.step(action)
        assert ia["pred"] == ib["pred"] and abs(ra - rb) < 1e-2
        assert np.allclose(oa, ob, atol=2e-2)
        if ta:
            break


def test_determinism(data):
    images, labels, cache = data
    runs = []
    for _ in range(2):
        env = ImageWindowEnv(images, labels, cache=cache, seed=3)
        env.reset(seed=3)
        runs.append([env.step(a)[1] for a in [SHRINK, 1, 2]])
    assert runs[0] == runs[1]


@pytest.mark.parametrize("termination", ["A", "B", "C"])
def test_episodes_end(data, termination):
    images, labels, cache = data
    env = ImageWindowEnv(images, labels, cache=cache, termination=termination, max_steps=10, patience=2)
    env.reset(seed=1)
    for t in range(10):
        _, _, term, trunc, info = env.step(0)            # « haut » en boucle : jamais de validation
        if term or trunc:
            break
    assert term or trunc
    assert info["steps"] <= 10


def test_zoom_only_action_set(data):
    images, labels, cache = data
    env = ImageWindowEnv(images, labels, cache=cache, action_set="zoom_only")
    assert env.n_actions == 2
    env.reset(seed=0)
    _, _, term, _, _ = env.step(1)
    assert term


def test_rewards(data):
    images, labels, cache = data
    env = ImageWindowEnv(images, labels, cache=cache, reward="final", sequential=True)
    env.reset()
    assert env.step(SHRINK)[1] == 0.0
    r = env.step(SELECT)[1]
    assert r in (1.0, -1.0)


def test_features_probs_observation_and_gain_reward(data):
    images, labels, cache = data
    env = ImageWindowEnv(images, labels, cache=cache, obs_mode="features_probs", reward="gain", seed=0)
    obs, info = env.reset(options={"index": 0})
    assert obs.shape == (512 + 6 + 6 + 4 + 1,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs[512:518], obs[518:524])   # au départ, fenêtre = image entière
    # valider tout de suite = même décision que le CNN seul -> récompense exactement 0
    _, r, term, _, info2 = env.step(SELECT)
    assert term and r == 0.0 and info2["pred"] == info["pred"]


def test_hard_sampling_uses_only_uncertain_images(data):
    images, labels, cache = data
    conf = cache["probs"][:, 0].astype(np.float32).max(1)
    thr = float(np.sort(conf)[1]) + 1e-6       # garde les 2 images les moins sûres
    env = ImageWindowEnv(images, labels, cache=cache, hard_frac=1.0, hard_conf=thr, seed=0)
    seen = {env.reset()[1]["index"] for _ in range(30)}
    assert seen <= set(np.flatnonzero(conf < thr).tolist())


def test_improvement_signal_label_in_training_max_otherwise(data):
    """Sujet 5.6 B : à l'entraînement, B/C mesurent la confiance de la vraie classe ; au test, la
    confiance maximale (le label ne guide pas l'agent). L'observation ne contient jamais le label."""
    from env import make_env
    images, labels, cache = data
    cfg = {"env": {"kind": "real", "termination": "B", "patience": 2, "obs_mode": "features"}}
    train_env = make_env(cfg, "rl", cache=cache, images=images, labels=labels)
    test_env = make_env(cfg, "test", cache=cache, images=images, labels=labels)
    assert train_env.improve_signal == "label" and test_env.improve_signal == "max"
    for env in (train_env, test_env):
        obs, info = env.reset(options={"index": 0})
        probs = info["probs"]
        expected = probs[info["label"]] if env.improve_signal == "label" else probs.max()
        assert env.best_conf == pytest.approx(float(expected))
        o1, *_ = env.step(SHRINK)
        assert np.asarray(o1).shape == np.asarray(obs).shape
    with pytest.raises(AssertionError):
        ImageWindowEnv(images, labels, cache=cache, improve_signal="truth")
