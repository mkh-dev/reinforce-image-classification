"""Tests du contrat d'interface : ils doivent rester verts quand on remplace
les versions factices par les vraies briques.

Lancer : python -m pytest -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import LOG_COLUMNS, RandomAgent  # noqa: E402
from classifier import DummyClassifier  # noqa: E402
from data import CLASSES, LABEL_MAP, load_split  # noqa: E402
from env import DummyEnv  # noqa: E402
from evaluate import RESULT_COLUMNS, evaluate, summarize  # noqa: E402


def test_data_format():
    x, y = load_split("train", dummy=True, limit=8)
    assert x.shape == (8, 150, 150, 3) and x.dtype == np.uint8
    assert y.shape == (8,) and set(y) <= set(range(6))
    assert len(CLASSES) == 6 and LABEL_MAP["street"] == 5


def test_classifier_format():
    batch = np.zeros((3, 224, 224, 3), dtype=np.uint8)
    clf = DummyClassifier()
    p = clf.predict_proba(batch)
    assert p.shape == (3, 6) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert clf.features(batch).shape == (3, 512)


def test_env_api():
    env = DummyEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (224, 224, 3) and obs.dtype == np.uint8
    assert {"pred", "conf_true", "probs", "window", "label"} <= set(info)
    out = env.step(0)
    assert len(out) == 5  # obs, reward, terminated, truncated, info (Gymnasium)


def test_episode_ends():
    env = DummyEnv(max_steps=10)
    env.reset(seed=0)
    for _ in range(10):
        _, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    assert term or trunc


def test_agent_never_needs_info(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env, agent = DummyEnv(), RandomAgent()
    obs, _ = env.reset(seed=0)
    assert 0 <= agent.act(obs) < 6  # act() ne reçoit que obs
    log = agent.train(env, env, {"name": "t", "agent": {"iterations": 2, "batch_episodes": 2}})
    assert open(log).readline().strip().split(",") == LOG_COLUMNS


def test_evaluate_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = evaluate(RandomAgent(), DummyEnv(), "t", n_episodes=5)
    assert open(path).readline().strip().split(",") == RESULT_COLUMNS
    s = summarize(path)
    assert s["n"] == 5 and 0 <= s["pred_agent"]["accuracy"] <= 1
