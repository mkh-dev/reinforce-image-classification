# Deep Reinforcement Learning for Image Classification — REINFORCE

A deep reinforcement learning agent that **learns where to look in an image** before a CNN classifies it. Instead of feeding the whole picture to the classifier, a lightweight **REINFORCE (policy gradient)** agent moves and shrinks an observation window to find the most informative region, reducing the influence of background, shadows and other distractors.

> Academic project — ECE Paris 2026, *Deep Reinforcement Learning to Improve Image Classification Accuracy* (supervised by Dr Nisrine Zougagh). Group 2 implements the REINFORCE agent; other groups implement DQN and SARSA on the same task.

```mermaid
flowchart LR
    I["Intel image (150x150)"] --> W["Observation window<br/>crop + resize 224x224"]
    W --> C["Frozen CNN<br/>ResNet18"]
    C --> P["Class probabilities"]
    P --> R["Reward<br/>confidence gain, +1/-1 at the end"]
    W -- "state s" --> A["REINFORCE agent<br/>policy pi(a|s)"]
    R -- "reward r (training only)" --> A
    A -- "action: move / shrink / select" --> W
```

## How it works

| | |
|---|---|
| **Dataset** | [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) — ~25k natural scenes, 6 classes (buildings, forest, glacier, mountain, sea, street) |
| **Classifier** | ResNet18 pre-trained on ImageNet, fine-tuned on Intel, then frozen |
| **Environment** | Custom [Gymnasium](https://gymnasium.farama.org/) environment: one episode = one image; state = current window resized to 224×224 |
| **Actions** | up · down · left · right · shrink · select (window always stays inside the image) |
| **Reward** | Gain in classifier confidence on the true class, +1 / −1 on the final decision, small step penalty |
| **Agent** | REINFORCE with moving-average baseline, return normalisation and entropy bonus |
| **Question** | Does *CNN + agent* beat *CNN alone* on unseen test images? |

The label is only used to compute the reward during training — it is never given to the agent as input.

```mermaid
flowchart LR
    X["Window 224x224x3"] --> F["Frozen ResNet18"] --> V["512 features"] --> L1["Linear 512-256 + ReLU"] --> L2["Linear 256-6"] --> S["Softmax pi(a|s)"]
```

### REINFORCE in a nutshell

```
G_t  = r_{t+1} + γ · G_{t+1}
L(θ) = − mean[ log π_θ(a_t | s_t) · (G_t − b) ] − β · mean[ H(π_θ(· | s_t)) ]
```

```mermaid
flowchart LR
    E["1. Play 16 episodes<br/>sample actions from pi"] --> G["2. Discounted returns G_t<br/>baseline + normalisation"]
    G --> Lo["3. Policy-gradient loss<br/>+ entropy bonus"] --> U["4. Adam update<br/>validate every 50 iterations"] --> E
```

Two policy architectures are compared:
- **MLP** on frozen ResNet18 features (512 → 256 → 6), fast and lightweight;
- **small CNN** trained directly on the 224×224 window.

## Repository structure

```
├── data.py              # dataset loading, train/val/test split, label map
├── classifier.py        # frozen CNN: predict_proba(), features()
├── env.py               # Gymnasium environment (window, actions, reward, termination A/B/C)
├── agent.py             # REINFORCE agent: act(), train(), save(), load()
├── run.py               # runs one experiment from a YAML config
├── evaluate.py          # accuracy, precision, recall, F1, reward, steps
├── plots.py             # learning curves
├── tools/
│   └── cartpole_check.py  # sanity check of REINFORCE on CartPole-v1
├── configs/             # one YAML file per experiment
└── tests/               # interface-contract and agent tests
```

## Getting started

```bash
git clone https://github.com/mkh-dev/reinforce-image-classification.git
cd reinforce-image-classification
pip install -r requirements.txt

python -m pytest -q                                   # tests
python tools/cartpole_check.py                        # REINFORCE sanity check on CartPole
python run.py --config configs/m3_dummy_reinforce.yaml  # full pipeline on a dummy environment
python run.py --config configs/reference.yaml         # reference experiment (needs the dataset)
python plots.py logs/reference_train.csv              # learning curves
```

The dataset is not versioned: download it from Kaggle into `data/intel/` (`seg_train`, `seg_test`), or add it to a Kaggle notebook with *Add Data*.

## Experiments

Each experiment is a copy of `configs/reference.yaml` with **one** parameter changed:

| Parameter | Configs |
|---|---|
| Policy architecture (MLP vs CNN) | `m3_arch_cnn` |
| Learning rate | `m3_lr_3e-4`, `m3_lr_1e-4` |
| Discount factor γ | `m3_gamma_0.5`, `m3_gamma_0.99` |
| Exploration (entropy bonus) | `m3_entropy_0`, `m3_entropy_0.05` |
| Number of training episodes | `m3_iter_250`, `m3_iter_1000` |
| Variance reduction | `m3_no_baseline`, `m3_no_normalize` |
| Reward, window size, step size, termination, action space | environment experiments |

Training logs (`logs/<name>_train.csv`) record reward, loss, entropy, steps per episode, validation accuracy, number of interactions and wall-clock time, so convergence speed and computational cost can be compared.

## Results

*To be completed:* CNN alone vs CNN + REINFORCE on the test set (accuracy, precision, recall, F1), learning curves and examples of corrected / missed images.

## Team

| Member | Role | Files |
|---|---|---|
| **Malek** (M3) | REINFORCE agent, training pipeline, agent experiments | `agent.py`, `run.py`, `tools/`, `configs/m3_*`, `tests/test_agent.py` |
| M1 | Data and classifier | `data.py`, `classifier.py` |
| M2 | Gymnasium environment | `env.py`, `tests/` |
| M4 | Evaluation and synthesis | `evaluate.py`, `plots.py` |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow.

## Tech stack

Python · PyTorch · Gymnasium · NumPy · scikit-learn · pandas · Matplotlib
