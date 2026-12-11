"""Lance une expérience complète à partir d'un fichier de configuration.

Responsable : M3 (utilisé par M2 et M3 pour leurs expériences, sujet section 7)

Usage :
    python run.py --config configs/dummy.yaml        # vérifie que tout est branché
    python run.py --config configs/reference.yaml    # configuration de référence
"""
from __future__ import annotations

import argparse
import json
import os

import yaml

from agent import make_agent
from env import make_env
from evaluate import evaluate, summarize


def main(config_path: str):
    config = yaml.safe_load(open(config_path))
    name = config.get("name", os.path.splitext(os.path.basename(config_path))[0])
    config["name"] = name

    train_env = make_env(config, "train")
    val_env = make_env(config, "val")
    test_env = make_env(config, "test")
    agent = make_agent(config, n_actions=config.get("env", {}).get("n_actions", 6))

    log_path = agent.train(train_env, val_env, config)
    os.makedirs("results", exist_ok=True)
    agent.save(f"results/{name}_policy.pt")

    res_path = evaluate(agent, test_env, name, n_episodes=config.get("eval", {}).get("episodes", 20))
    summary = summarize(res_path)
    json.dump(summary, open(f"results/{name}_summary.json", "w"), indent=2)
    print(f"logs : {log_path}\nrésultats : {res_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
