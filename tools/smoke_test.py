"""Test rapide de tout le pipeline sur peu d'images (GPU conseillé, environ 2 minutes).

Vérifie chaque étape du notebook avant le calcul complet.
Usage : python tools/smoke_test.py
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import yaml  # noqa: E402

from data import load_split, make_splits  # noqa: E402

print("splits :", make_splits())
D = {s: dict(zip(["images", "labels"], load_split(s, limit=n)))
     for s, n in [("train", 600), ("rl", 60), ("val", 60), ("test", 60)]}

from classifier import CNNClassifier, _resize_batch, build_window_cache, train_classifier  # noqa: E402

train_classifier(D["train"]["images"], D["train"]["labels"], D["val"]["images"], D["val"]["labels"],
                 out_path="/tmp/smoke_clf.pt", epochs=1, log_path="/tmp/smoke_clf.csv")
clf = CNNClassifier("/tmp/smoke_clf.pt")
print("predict_proba :", clf.predict_proba(_resize_batch(D["test"]["images"][:8])).shape)

from env import ImageWindowEnv, WindowGrid  # noqa: E402

grid = WindowGrid()
C = {s: build_window_cache(D[s]["images"], clf, grid) for s in ["rl", "val", "test"]}
AD = {s: {"images": D[s]["images"], "labels": D[s]["labels"], "cache": C[s]} for s in C}

from run import run  # noqa: E402

for name in ["reference", "m3_arch_mlp_features_probs", "m2_obs_image_window", "m2_zoom_only", "m2_termination_C", "m2_reward_final"]:
    cfg = yaml.safe_load(open(f"configs/{name}.yaml"))
    cfg["name"] = "smoke_" + name
    cfg["agent"].update(iterations=4, batch_episodes=4, val_every=2, val_episodes=20)
    s = run(cfg, AD)
    print(f"{name:20s} acc agent {s['pred_agent']['accuracy']:.3f}  pas {s['mean_steps']:.2f}")

import gymnasium as gym  # noqa: E402

from agent import ReinforceAgent  # noqa: E402

cp = ReinforceAgent(n_actions=2, hidden=32, lr=5e-3, gamma=0.99, entropy_coef=0.0, grad_clip=None)
cp.train(gym.make("CartPole-v1"), None, {"name": "smoke_cartpole", "agent": {"iterations": 3, "batch_episodes": 2}})

agent = ReinforceAgent()
agent.load("results/smoke_reference_policy.pt")
env = ImageWindowEnv(AD["test"]["images"], AD["test"]["labels"], cache=C["test"])
obs, _ = env.reset(options={"index": 0})
print("action après rechargement :", agent.act(obs, greedy=True))

e = ImageWindowEnv(images=D["test"]["images"], labels=D["test"]["labels"], classifier=clf, use_cache=False)
e.reset()
print("environnement sans cache :", e.step(4)[1:4])

from evaluate import plot_confusions, plot_examples, plot_steps_vs_accuracy  # noqa: E402
from plots import learning_curves  # noqa: E402

plot_confusions("results/smoke_reference_test.csv", "/tmp/smoke_conf.png")
plot_steps_vs_accuracy("results/smoke_reference_test.csv", "/tmp/smoke_steps.png")
plot_examples("results/smoke_reference_test.csv", AD["test"]["images"], "/tmp/smoke_ex.png")
learning_curves(["logs/smoke_reference_train.csv", "logs/smoke_m3_arch_mlp_features_probs_train.csv"], "/tmp/smoke_lc.png")

for f in glob.glob("logs/smoke_*") + glob.glob("results/smoke_*"):
    os.remove(f)
print("SMOKE TEST OK")
