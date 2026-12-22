"""Génère configs/reference.yaml et les expériences de la section 7 du sujet.

Chaque expérience = la configuration de référence où l'on change UN seul paramètre
(sauf les variantes d'état : un MLP a besoin d'un vecteur, donc l'architecture change avec l'état).
La référence suit le sujet 5.4 : l'état est l'image 224 x 224 x 3 (uint8) de la fenêtre, sans autre information.

Lancer depuis la racine du dépôt :  python tools/make_configs.py
"""
import os
import re

REFERENCE = """# Configuration de référence. Chaque expérience = une copie de ce fichier
# où l'on change UN seul paramètre (sujet section 7). Fichier généré par tools/make_configs.py.
name: reference
seed: 42
data:
  cache_dir: cache         # sorties du CNN précalculées (classifier.build_window_cache)
  limit_val: 1000          # images de validation utilisées pendant l'entraînement de l'agent
classifier:
  kind: cnn                # dummy | cnn
env:                       # M2
  kind: real               # dummy | real
  action_set: full         # full (6 actions) | zoom_only (2 actions) (sujet 5.5)
  max_steps: 10            # sujet 5.6 A et 7
  termination: A           # A | B | C (sujet 5.6)
  patience: 3              # pour B et C
  reward: gain             # gain | delta_conf | final | delta_conf_penalty
  step_penalty: 0.01       # coût d'un déplacement
  step_frac: 0.10          # pas de déplacement (sujet 7)
  shrink: 0.15
  min_size: 0.5            # taille minimale de la fenêtre (sujet 7)
  obs_mode: image          # image (sujet 5.4) | features | features_probs
  include_window: false
  use_cache: true
  loading: memory          # memory | disk | hybrid (sujet 5.1, 5.2)
  hard_frac: 0.5           # part des épisodes d'entraînement tirés parmi les images où le CNN hésite
  hard_conf: 0.9           # "hésite" = confiance max du CNN < 0.9 sur l'image entière (sans le label)
agent:                     # M3
  kind: reinforce          # random | reinforce
  arch: cnn                # cnn sur l'image | mlp sur un vecteur (sujet 2.3 et 7)
  hidden: 256
  lr: 0.0003
  gamma: 0.9
  entropy_coef: 0.02       # stratégie d'exploration (sujet 7)
  baseline: moving_average
  normalize_returns: true
  iterations: 500
  batch_episodes: 16
  val_every: 25
  val_episodes: 1000
eval:
  episodes: null           # null = tout le jeu de test
"""

# nom -> {clé: nouvelle valeur}
EXPERIMENTS = {
    # agent (M3)
    "m3_lr_1e-3": {"lr": "0.001"},
    "m3_lr_1e-4": {"lr": "0.0001"},
    "m3_gamma_0.5": {"gamma": "0.5"},
    "m3_gamma_0.99": {"gamma": "0.99"},
    "m3_entropy_0": {"entropy_coef": "0.0"},
    "m3_entropy_0.05": {"entropy_coef": "0.05"},
    "m3_iter_250": {"iterations": "250"},
    "m3_iter_1000": {"iterations": "1000"},
    "m3_no_baseline": {"baseline": "none"},
    "m3_no_normalize": {"normalize_returns": "false"},
    "m3_arch_mlp_features_probs": {"arch": "mlp", "obs_mode": "features_probs"},
    # environnement (M2)
    "m2_reward_delta_conf_penalty": {"reward": "delta_conf_penalty"},
    "m2_reward_delta_conf": {"reward": "delta_conf"},
    "m2_reward_final": {"reward": "final"},
    "m2_step_penalty_0": {"step_penalty": "0.0"},
    "m2_obs_features": {"obs_mode": "features", "arch": "mlp"},
    "m2_obs_image_window": {"include_window": "true"},
    "m2_no_hard_sampling": {"hard_frac": "0.0"},
    "m2_termination_B": {"termination": "B"},
    "m2_termination_C": {"termination": "C"},
    "m2_max_steps_5": {"max_steps": "5"},
    "m2_max_steps_20": {"max_steps": "20"},
    "m2_step_0.05": {"step_frac": "0.05"},
    "m2_step_0.20": {"step_frac": "0.20"},
    "m2_min_size_0.7": {"min_size": "0.7"},
    "m2_zoom_only": {"action_set": "zoom_only"},
}


def make(name: str, changes: dict) -> str:
    text = REFERENCE.split("\n", 2)[2]          # sans l'en-tête de la référence
    text = text.replace("name: reference", f"name: {name}")
    for key, value in changes.items():
        text, n = re.subn(rf"^(\s+{key}:\s*)\S+", lambda m: m.group(1) + value, text, flags=re.M)
        assert n == 1, (name, key)
    member = "M3" if name.startswith("m3") else "M2"
    desc = ", ".join(f"{k} = {v}" for k, v in changes.items())
    return f"# Expérience {member} (sujet section 7) : copie de configs/reference.yaml avec {desc}\n" + text


if __name__ == "__main__":
    os.makedirs("configs", exist_ok=True)
    keep = {"reference.yaml", "dummy.yaml", "m3_dummy_reinforce.yaml"}
    for f in os.listdir("configs"):
        if f.startswith(("m2_", "m3_")) and f not in keep:
            os.remove(os.path.join("configs", f))
    open("configs/reference.yaml", "w").write(REFERENCE)
    for name, changes in EXPERIMENTS.items():
        open(f"configs/{name}.yaml", "w").write(make(name, changes))
    print(len(EXPERIMENTS), "expériences + reference.yaml")
