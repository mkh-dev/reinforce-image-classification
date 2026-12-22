"""Agent REINFORCE (policy gradient) pour la sélection de régions d'image.

Responsable : M3  (sujet sections 2.1, 2.3, 3.1, 3.3, 3.4, 6, 7)

API (contrat d'interface) :
    agent = make_agent(config, n_actions)
    agent.act(obs, greedy=False) -> int            # reçoit obs SEULEMENT, jamais info
    agent.train(env, val_env, config) -> chemin du CSV de logs
    agent.save(path) ; agent.load(path)

Format des logs (logs/<nom>_train.csv), une ligne par itération :
    iteration, episodes, interactions, mean_reward, loss, entropy, mean_steps, val_accuracy, time_s

Rappel de l'algorithme (Williams, 1992) :
    G_t = r_{t+1} + gamma * G_{t+1}
    L(theta) = - mean_t[ log pi_theta(a_t | s_t) * (G_t - b) ] - beta * mean_t[ H(pi_theta(. | s_t)) ]
    b : baseline (moyenne mobile des retours) qui réduit la variance sans biaiser le gradient.
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

LOG_COLUMNS = ["iteration", "episodes", "interactions", "mean_reward", "loss", "entropy",
               "mean_steps", "val_accuracy", "time_s"]


# ---------------------------------------------------------------------------
# Version factice (jour 1)
# ---------------------------------------------------------------------------
class RandomAgent:
    """Joue au hasard, mais respecte toute l'API. Sert de référence « agent aléatoire »."""

    def __init__(self, n_actions: int = 6, seed: int = 42):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs, greedy: bool = False) -> int:
        return int(self.rng.integers(self.n_actions))

    def train(self, env, val_env, config: dict) -> str:
        name = config.get("name", "run")
        os.makedirs("logs", exist_ok=True)
        path = f"logs/{name}_train.csv"
        a = config.get("agent", {})
        t0, episodes, interactions = time.time(), 0, 0
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(LOG_COLUMNS)
            for it in range(1, a.get("iterations", 5) + 1):
                rewards, steps = [], []
                for _ in range(a.get("batch_episodes", 4)):
                    total, n = _play_episode(env, lambda o: self.act(o))
                    rewards.append(total)
                    steps.append(n)
                episodes += len(rewards)
                interactions += sum(steps)
                w.writerow([it, episodes, interactions, np.mean(rewards), 0.0, np.log(self.n_actions),
                            np.mean(steps), "", round(time.time() - t0, 3)])
        return path

    def save(self, path: str):
        pass

    def load(self, path: str):
        pass


def _play_episode(env, policy):
    obs, _ = env.reset()
    done, total, n = False, 0.0, 0
    while not done:
        obs, r, term, trunc, _ = env.step(policy(obs))
        total, n, done = total + r, n + 1, term or trunc
    return total, n


# ---------------------------------------------------------------------------
# REINFORCE
# ---------------------------------------------------------------------------
def _build_network(arch: str, obs_example, n_actions: int, hidden: int):
    """Construit le réseau de politique à partir d'une observation d'exemple.

    arch="mlp" : vecteur (features du CNN gelé, 512 valeurs) -> Linear -> ReLU -> Linear -> logits
    arch="cnn" : petit CNN directement sur l'image 224x224x3 -> logits
    Si l'observation est un dict {"obs", "window"}, la position de la fenêtre (4 valeurs)
    est concaténée avant la tête de décision.
    """
    import torch
    import torch.nn as nn

    has_window = isinstance(obs_example, dict)
    core = obs_example["obs"] if has_window else obs_example
    extra = 4 if has_window else 0

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            if arch == "mlp":
                in_dim = int(np.prod(np.asarray(core).shape))
                self.body = nn.Flatten()
                body_out = in_dim
            elif arch == "cnn":
                self.body = nn.Sequential(
                    nn.Conv2d(3, 16, kernel_size=8, stride=4), nn.ReLU(),
                    nn.Conv2d(16, 32, kernel_size=4, stride=2), nn.ReLU(),
                    nn.Conv2d(32, 32, kernel_size=3, stride=2), nn.ReLU(),
                    nn.AdaptiveAvgPool2d(4), nn.Flatten())
                body_out = 32 * 4 * 4
            else:
                raise ValueError(f"architecture inconnue : {arch}")
            self.head = nn.Sequential(nn.Linear(body_out + extra, hidden), nn.ReLU(),
                                      nn.Linear(hidden, n_actions))

        def forward(self, x, window=None):
            z = self.body(x)
            if window is not None:
                z = torch.cat([z, window], dim=-1)
            return self.head(z)

    return Policy(), has_window


class ReinforceAgent:
    """REINFORCE avec baseline (moyenne mobile), normalisation des retours et bonus d'entropie."""

    def __init__(self, n_actions: int = 6, arch: str = "mlp", hidden: int = 256, lr: float = 1e-3,
                 gamma: float = 0.9, entropy_coef: float = 0.01, baseline: str = "moving_average",
                 baseline_momentum: float = 0.9, normalize_returns: bool = True,
                 grad_clip: float | None = 1.0, device: str | None = None, seed: int = 42):
        import torch

        self.torch = torch
        self.n_actions, self.arch, self.hidden, self.lr = n_actions, arch, hidden, lr
        self.gamma, self.entropy_coef = gamma, entropy_coef
        self.baseline, self.baseline_momentum = baseline, baseline_momentum
        self.normalize_returns, self.grad_clip = normalize_returns, grad_clip
        # petit MLP : le CPU est plus rapide que le GPU pour un pas à la fois ; le CNN va sur GPU
        self.device = device or ("cuda" if arch == "cnn" and torch.cuda.is_available() else "cpu")
        self.seed = seed
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net, self.optimizer, self.has_window = None, None, False
        self.b = 0.0                  # valeur courante de la baseline
        self._obs_example = None

    # -- préparation des observations ---------------------------------------
    def _ensure_net(self, obs):
        if self.net is None:
            self._obs_example = obs
            self.net, self.has_window = _build_network(self.arch, obs, self.n_actions, self.hidden)
            self.net.to(self.device)
            self.optimizer = self.torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def _tensors(self, obs):
        """Observation -> tenseurs (entrée principale, fenêtre éventuelle), avec une dimension batch."""
        torch = self.torch
        core = obs["obs"] if isinstance(obs, dict) else obs
        x = torch.as_tensor(np.asarray(core), device=self.device)
        if self.arch == "cnn":                          # image uint8 HWC -> float CHW dans [0, 1]
            x = x.float().permute(2, 0, 1) / 255.0
        else:
            x = x.float()
        x = x.unsqueeze(0)
        w = None
        if isinstance(obs, dict):
            w = torch.as_tensor(np.asarray(obs["window"]), dtype=torch.float32, device=self.device).unsqueeze(0)
        return x, w

    def _dist(self, obs):
        self._ensure_net(obs)
        x, w = self._tensors(obs)
        logits = self.net(x, w)
        return self.torch.distributions.Categorical(logits=logits.squeeze(0))

    # -- API ------------------------------------------------------------------
    def act(self, obs, greedy: bool = False) -> int:
        with self.torch.no_grad():
            d = self._dist(obs)
            return int(d.probs.argmax()) if greedy else int(d.sample())

    def train(self, env, val_env, config: dict) -> str:
        torch = self.torch
        a = config.get("agent", {})
        name = config.get("name", "run")
        iterations = a.get("iterations", 500)
        batch_episodes = a.get("batch_episodes", 16)
        val_every = a.get("val_every", 50)
        val_episodes = a.get("val_episodes", 200)

        os.makedirs("logs", exist_ok=True)
        os.makedirs("results", exist_ok=True)
        log_path = f"logs/{name}_train.csv"
        best_path = f"results/{name}_policy_best.pt"
        best_val, episodes, interactions, t0 = -1.0, 0, 0, time.time()

        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(LOG_COLUMNS)
            for it in range(1, iterations + 1):
                log_probs, entropies, returns, ep_rewards, ep_steps = [], [], [], [], []

                # 1. Collecte de trajectoires avec la politique courante (on-policy)
                for _ in range(batch_episodes):
                    obs, _ = env.reset()          # info ignoré : l'agent ne voit jamais le label
                    done, rewards = False, []
                    while not done:
                        d = self._dist(obs)
                        action = d.sample()
                        log_probs.append(d.log_prob(action))
                        entropies.append(d.entropy())
                        obs, r, term, trunc, _ = env.step(int(action))
                        rewards.append(float(r))
                        done = term or trunc
                    # 2. Retours actualisés G_t, calculés depuis la fin de l'épisode
                    g, ep_returns = 0.0, []
                    for r in reversed(rewards):
                        g = r + self.gamma * g
                        ep_returns.append(g)
                    returns.extend(reversed(ep_returns))
                    ep_rewards.append(sum(rewards))
                    ep_steps.append(len(rewards))

                # 3. Avantages : baseline puis normalisation (réduction de variance)
                G = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
                adv = G.clone()
                if self.baseline == "moving_average":
                    adv = adv - self.b
                    m = self.baseline_momentum
                    self.b = m * self.b + (1 - m) * float(G.mean())
                if self.normalize_returns and len(adv) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # 4. Perte du policy gradient + bonus d'entropie (exploration)
                lp, ent = torch.stack(log_probs), torch.stack(entropies)
                loss = -(lp * adv.detach()).mean() - self.entropy_coef * ent.mean()
                self.optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                self.optimizer.step()

                episodes += batch_episodes
                interactions += sum(ep_steps)

                # 5. Validation périodique (sujet 6) et sauvegarde du meilleur modèle
                val_acc = ""
                if val_env is not None and (it % val_every == 0 or it == iterations):
                    val_acc = self.validate(val_env, val_episodes)
                    if val_acc > best_val:
                        best_val = val_acc
                        self.save(best_path)

                writer.writerow([it, episodes, interactions, round(float(np.mean(ep_rewards)), 5),
                                 round(float(loss), 5), round(float(ent.mean()), 5),
                                 round(float(np.mean(ep_steps)), 3), val_acc, round(time.time() - t0, 2)])
                f.flush()
                if it % max(1, iterations // 20) == 0 or it == 1:
                    print(f"[{name}] it {it}/{iterations}  reward {np.mean(ep_rewards):+.3f}  "
                          f"entropy {float(ent.mean()):.3f}  steps {np.mean(ep_steps):.2f}  val {val_acc}")

        if os.path.exists(best_path):     # on garde la politique la meilleure en validation
            self.load(best_path)
        return log_path

    def validate(self, env, n_episodes: int = 200) -> float:
        """Précision du classifieur sur la fenêtre finale, politique en mode greedy.

        `info` n'est lu ici que pour mesurer la précision ; il n'est jamais donné à l'agent.
        """
        correct = 0
        for _ in range(n_episodes):
            obs, info = env.reset()
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(self.act(obs, greedy=True))
                done = term or trunc
            correct += int(info["pred"] == info["label"])
        return round(correct / n_episodes, 4)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.torch.save({"state_dict": self.net.state_dict(), "obs_example": self._obs_example,
                         "baseline_value": self.b,
                         "hparams": {"n_actions": self.n_actions, "arch": self.arch, "hidden": self.hidden,
                                     "lr": self.lr, "gamma": self.gamma, "entropy_coef": self.entropy_coef,
                                     "baseline": self.baseline, "normalize_returns": self.normalize_returns}},
                        path)

    def load(self, path: str):
        ckpt = self.torch.load(path, map_location=self.device, weights_only=False)
        hp = ckpt.get("hparams", {})
        self.n_actions = hp.get("n_actions", self.n_actions)
        self.arch, self.hidden = hp.get("arch", self.arch), hp.get("hidden", self.hidden)
        self.net = None
        self._ensure_net(ckpt["obs_example"])
        self.net.load_state_dict(ckpt["state_dict"])
        self.b = ckpt.get("baseline_value", 0.0)


def make_agent(config: dict, n_actions: int = 6):
    c = dict(config.get("agent", {}))
    kind = c.pop("kind", "random")
    if kind == "random":
        return RandomAgent(n_actions, seed=config.get("seed", 42))
    keys = ["arch", "hidden", "lr", "gamma", "entropy_coef", "baseline", "baseline_momentum",
            "normalize_returns", "grad_clip", "device"]
    return ReinforceAgent(n_actions, seed=config.get("seed", 42), **{k: c[k] for k in keys if k in c})
