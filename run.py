"""Lance une expérience complète à partir d'un fichier de configuration.

Responsable : M3 (utilisé pour toutes les expériences de la section 7 du sujet)

Usage :
    python run.py --config configs/dummy.yaml               # versions factices
    python run.py --config configs/m3_dummy_reinforce.yaml  # agent REINFORCE sur l'environnement factice
    python run.py --config configs/reference.yaml           # vraie expérience (dataset + cache nécessaires)

Pour l'environnement réel, l'agent s'entraîne sur le split « rl », se valide sur « val »
et est évalué sur « test » (images jamais vues, sujet 2.3).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import yaml

from agent import make_agent
from env import make_env
from evaluate import evaluate, summarize

AGENT_SPLITS = {"train": "rl", "val": "val", "test": "test"}


def load_data(config: dict, split: str):
    """Images, labels et cache d'un split pour l'environnement réel."""
    from data import load_split

    limit = config.get("data", {}).get(f"limit_{split}", config.get("data", {}).get("limit"))
    images, labels = load_split(split, limit=limit)
    cache = None
    cache_dir = config.get("data", {}).get("cache_dir", "cache")
    path = os.path.join(cache_dir, f"{split}.npz")
    if config.get("env", {}).get("use_cache", True) and os.path.exists(path):
        z = np.load(path)
        cache = {"probs": z["probs"][:len(labels)], "features": z["features"][:len(labels)]}
    return {"images": images, "labels": labels, "cache": cache}


def build_envs(config: dict, data: dict | None = None):
    """Environnements d'entraînement, de validation et de test. `data` = {split: load_data(...)} déjà chargé."""
    if config.get("env", {}).get("kind", "dummy") == "dummy":
        return [make_env(config, s) for s in ("train", "val", "test")]
    envs = []
    for role, split in AGENT_SPLITS.items():
        d = data[split] if data and split in data else load_data(config, split)
        envs.append(make_env(config, split, cache=d["cache"], images=d["images"], labels=d["labels"]))
    return envs


def run(config: dict, data: dict | None = None) -> dict:
    name = config.get("name", "run")
    train_env, val_env, test_env = build_envs(config, data)
    agent = make_agent(config, n_actions=getattr(train_env, "n_actions", 6))

    t0 = time.time()
    log_path = agent.train(train_env, val_env, config)
    train_time = time.time() - t0
    os.makedirs("results", exist_ok=True)
    agent.save(f"results/{name}_policy.pt")

    n_eval = config.get("eval", {}).get("episodes")
    res_path = evaluate(agent, test_env, name, n_episodes=n_eval)
    summary = summarize(res_path)
    summary["train_time_s"] = round(train_time, 1)
    try:
        import pandas as pd
        log = pd.read_csv(log_path)
        summary["interactions"] = int(log["interactions"].iloc[-1]) if "interactions" in log else None
        val = log.dropna(subset=["val_accuracy"]) if "val_accuracy" in log else None
        if val is not None and len(val):
            best = val["val_accuracy"].max()
            summary["converged_at"] = int(val[val["val_accuracy"] >= best - 0.002]["episodes"].iloc[0])
    except Exception:
        pass
    json.dump(summary, open(f"results/{name}_summary.json", "w"), indent=2)
    print(f"logs : {log_path}\nrésultats : {res_path}")
    return summary


def main(config_path: str):
    config = yaml.safe_load(open(config_path))
    config.setdefault("name", os.path.splitext(os.path.basename(config_path))[0])
    summary = run(config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
