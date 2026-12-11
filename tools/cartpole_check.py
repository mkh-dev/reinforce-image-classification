"""Vérification de REINFORCE sur CartPole-v1 avant de l'utiliser sur Intel (M3).

Si l'agent atteint un score moyen proche de 500, l'algorithme est correct :
un éventuel problème sur Intel viendra alors de l'environnement ou de la récompense.

Usage : python tools/cartpole_check.py
Sorties : logs/cartpole_train.csv, figures/cartpole.png (capture pour le rapport)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from agent import ReinforceAgent  # noqa: E402

CONFIG = {"name": "cartpole", "agent": {"iterations": 150, "batch_episodes": 8}}

if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    agent = ReinforceAgent(n_actions=2, arch="mlp", hidden=128, lr=5e-3, gamma=0.99,
                           entropy_coef=0.0, grad_clip=None, seed=0)
    log = agent.train(env, None, CONFIG)
    df = pd.read_csv(log)
    os.makedirs("figures", exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(df["episodes"], df["mean_reward"], alpha=0.4, label="score moyen par itération")
    plt.plot(df["episodes"], df["mean_reward"].rolling(10, min_periods=1).mean(), label="moyenne glissante")
    plt.axhline(500, ls="--", c="grey", lw=1)
    plt.xlabel("épisodes")
    plt.ylabel("score (récompense totale)")
    plt.title("REINFORCE sur CartPole-v1")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/cartpole.png", dpi=150)
    print(f"score moyen des 10 dernières itérations : {df['mean_reward'].tail(10).mean():.1f}")
