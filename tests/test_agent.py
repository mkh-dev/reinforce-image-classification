"""Tests de l'agent REINFORCE (M3). Ignorés si PyTorch n'est pas installé."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import torch  # noqa: F401
except Exception:  # PyTorch absent ou mal installé
    pytest.skip("PyTorch indisponible", allow_module_level=True)

from agent import LOG_COLUMNS, ReinforceAgent  # noqa: E402
from env import DummyEnv  # noqa: E402


@pytest.mark.parametrize("arch,obs_mode", [("mlp", "features"), ("cnn", "image")])
def test_act_and_train(tmp_path, monkeypatch, arch, obs_mode):
    monkeypatch.chdir(tmp_path)
    env = DummyEnv(obs_mode=obs_mode, max_steps=5)
    agent = ReinforceAgent(arch=arch, hidden=32)
    obs, _ = env.reset(seed=0)
    assert 0 <= agent.act(obs) < 6 and 0 <= agent.act(obs, greedy=True) < 6
    cfg = {"name": "t", "agent": {"iterations": 3, "batch_episodes": 2, "val_every": 2, "val_episodes": 3}}
    log = agent.train(env, env, cfg)
    assert open(log).readline().strip().split(",") == LOG_COLUMNS
    assert os.path.exists("results/t_policy_best.pt")


def test_save_load_same_policy(tmp_path):
    env = DummyEnv(obs_mode="features")
    obs, _ = env.reset(seed=1)
    a = ReinforceAgent(hidden=16)
    a.act(obs)
    a.save(str(tmp_path / "p.pt"))
    b = ReinforceAgent(hidden=16)
    b.load(str(tmp_path / "p.pt"))
    assert a.act(obs, greedy=True) == b.act(obs, greedy=True)


def test_policy_learns_simple_bandit(tmp_path, monkeypatch):
    """L'action 2 rapporte +1, les autres 0 : REINFORCE doit apprendre à la choisir."""
    monkeypatch.chdir(tmp_path)
    class Bandit:
        def reset(self, seed=None):
            return np.ones(4, dtype=np.float32), {}

        def step(self, a):
            return np.ones(4, dtype=np.float32), float(a == 2), True, False, {}

    agent = ReinforceAgent(hidden=16, lr=0.05, entropy_coef=0.0, normalize_returns=True, seed=0)
    agent.train(Bandit(), None, {"name": "bandit", "agent": {"iterations": 60, "batch_episodes": 16}})
    assert agent.act(np.ones(4, dtype=np.float32), greedy=True) == 2
