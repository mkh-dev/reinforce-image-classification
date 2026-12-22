# Deep Reinforcement Learning for Image Classification — REINFORCE

A deep reinforcement learning agent that **learns where to look in an image** before a frozen CNN classifies it. A **REINFORCE (policy gradient)** agent moves and shrinks an observation window over the image; the CNN classifies the region the agent selects. The question: does *CNN + agent* beat *CNN alone*?

**Live demo:** [reinforce-image-classification.streamlit.app](https://reinforce-image-classification.streamlit.app)  
**Report (FR, PDF):** [`docs/rapport/Rapport_Groupe2_REINFORCE.pdf`](docs/rapport/Rapport_Groupe2_REINFORCE.pdf) — method, architecture diagrams, screenshots, all results

> Academic project — ECE Paris 2026, *Deep Reinforcement Learning to Improve Image Classification Accuracy* (supervised by Dr Nisrine Zougagh). Group 2 implements the REINFORCE agent; other groups implement DQN and SARSA on the same task.

**Short answer (3,000 test images):** the fine-tuned ResNet18 alone reaches **93.97 %**. The REINFORCE agent — whose state is the 224 × 224 window image, as the brief asks — learns that the best policy is to **keep the full image**: it matches the CNN exactly (0 images fixed, 0 broken), and 25 of the 26 variants do the same. A dedicated analysis shows why: on 150 × 150 Intel images a crop adds no detail, and nothing in the CNN's outputs tells *when* a crop would help — even a supervised model trained with the labels cannot beat the CNN alone (see [Analysis](#why-the-agent-keeps-the-full-image)).

```mermaid
flowchart LR
    I["Intel image (150x150)"] --> W["Observation window<br/>crop + resize 224x224"]
    W --> C["Frozen CNN<br/>ResNet18 fine-tuned"]
    W -- "state s = window image 224x224x3" --> A["REINFORCE agent<br/>CNN policy pi(a|s)"]
    C --> P["Class probabilities"]
    P --> R["Reward<br/>gain vs CNN alone"]
    R -- "reward r (training only)" --> A
    A -- "action: up / down / left / right / shrink / select" --> W
```

## Method

| | |
|---|---|
| **Dataset** | [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) — 6 classes (buildings, forest, glacier, mountain, sea, street). `seg_train` split into **train 65 %** (CNN), **rl 20 %** (agent, images the CNN never saw), **val 15 %**; `seg_test` (3,000 images) used once for the final evaluation |
| **Classifier** | ResNet18 pre-trained on ImageNet, fine-tuned 4 epochs (AdamW, cosine schedule, mixed precision, random crops 35–100 % so that it can classify regions), then frozen |
| **Window grid** | positions on a 5 % grid, 5 sizes (100, 85, 72, 61, 52 %) → **217 windows per image**. CNN outputs for every window are computed once on GPU (`roi_align`) and cached: an environment step becomes a table lookup |
| **Environment** | Gymnasium env: one episode = one image, starting from the full image. Actions: up, down, left, right (10 % of the window), shrink (−15 %, min 50 %), select. Termination: select, or A (10 steps), B (3 steps without improvement), C (3 steps since the best result, best window kept). For B and C, improvement is measured with the CNN's confidence in the **true class during training** and with its **maximum confidence (no label) at validation / test** (brief 5.6 B) |
| **State** | As in brief 5.4: the current window, cropped and resized to a **224 × 224 × 3 uint8 image**, with no other information. The label is **never** part of the state. (A variant feeding the CNN's features and probabilities to an MLP is tested as an experiment.) |
| **Reward ("gain")** | confidence gain on the true class − 0.01 per move, then **+1 if the agent fixes a CNN error, −1 if it breaks a correct prediction, 0 otherwise**. Selecting at once earns exactly 0: the reward measures the agent's contribution over the CNN alone |
| **Agent** | REINFORCE (Williams, 1992): small CNN policy on the 224 × 224 window (conv 16 → 32 → 32, pooling, dense 256, 6 outputs), batches of 16 episodes, γ = 0.9, moving-average baseline, return normalisation, entropy bonus 0.02, Adam lr 3e-4, gradient clipping, 500 iterations, greedy validation every 25 iterations on 1,000 images, best model kept |

```
G_t  = r_{t+1} + γ · G_{t+1}
L(θ) = − mean[ log π_θ(a_t | s_t) · (G_t − b) ] − β · mean[ H(π_θ(· | s_t)) ]
```

```mermaid
flowchart LR
    E["1. Play 16 episodes<br/>sample a ~ pi(a|s)"] --> G["2. Discounted returns G_t<br/>baseline + normalisation"]
    G --> Lo["3. Policy-gradient loss<br/>+ entropy bonus"] --> U["4. Adam update<br/>greedy validation every 25 it."] --> E
```

The implementation is checked on **CartPole-v1** first (`tools/cartpole_check.py`): the mean score of the last 10 iterations reaches **≈ 490 / 500**, so REINFORCE itself works.

## Results

| Test set (3,000 images) | Accuracy | Macro F1 |
|---|---|---|
| CNN alone (full image) — baseline | **0.9397** | 0.9410 |
| CNN + REINFORCE (reference configuration) | **0.9397** | 0.9410 |
| Images fixed / broken by the agent | 0 / 0 | |

Per-class F1 of the CNN: buildings 0.943 · forest 0.991 · glacier 0.897 · mountain 0.887 · sea 0.974 · street 0.955.

During training the agent first explores (≈ 6 steps per episode, entropy 1.79), then converges in about 40 iterations (≈ 600 episodes) to *select immediately* (1 step, validation accuracy 0.953 = CNN alone). Training takes 91 s on a T4 (9,765 environment interactions).

![Reference learning curves](docs/figures/05_courbes_reference.png)

| | |
|---|---|
| ![Dataset](docs/figures/01_exemples_dataset.png) | ![CNN fine-tuning](docs/figures/02_entrainement_cnn.png) |
| Intel examples (test set) | ResNet18 fine-tuning: val accuracy 0.934 → **0.945** in 4 epochs (1.5 min on a T4) |
| ![Random agent](docs/figures/03_episodes_agent_aleatoire.png) | ![CartPole](docs/figures/04_cartpole.png) |
| Episodes played by a random agent (yellow: successive windows, red: final window) | REINFORCE sanity check on CartPole-v1 |
| ![Confusion matrices](docs/figures/06_matrices_confusion.png) | ![Trajectories](docs/figures/09_trajectoires_agent.png) |
| Confusion matrices, CNN alone vs CNN + agent | Trajectories of the trained agent on test images |

### Section-7 experiments (one parameter changed at a time)

All 26 experiments were trained on the same data, CNN and test set (`docs/results/resultats_experiences.csv`, curves in `docs/figures/10_*` to `20_*`):

| Family | Experiments | Test accuracy | Mean steps |
|---|---|---|---|
| Learning rate | 1e-3 · **3e-4** | 0.9397 | 1.0 |
| Learning rate (slow) | 1e-4 | 0.9397 | 6.1 |
| Discount γ | 0.5 · **0.9** · 0.99 | 0.9397 | 1.0 |
| Exploration (entropy bonus) | 0 · **0.02** · 0.05 | 0.9397 | 1.0 |
| Training length | 250 · **500** · 1000 iterations | 0.9397 | 1.0 |
| Variance reduction | **baseline + normalisation** · no baseline · no normalisation | 0.9397 | 1.0 |
| State and policy | **224 × 224 image + CNN policy** · image + window position · CNN features + probabilities (MLP) · CNN features only (MLP) | 0.9397 | 1.0 |
| Reward | **gain** · Δconfidence − step cost (+1/−1) · final ±1 | 0.9397 | 1.0 |
| Reward without move cost | Δconfidence only · gain without step cost | 0.9397 | 10.0 |
| Termination | **A** · B | 0.9397 | 1.0 |
| Termination C (best window kept) | C | 0.9393 | 3.0 |
| Max steps | 5 · **10** · 20 | 0.9397 | 1.0 |
| Window moves | step 5 % · **10 %** · 20 % · min size 70 % · zoom-only actions | 0.9397 | 1.0 |
| Hard-image sampling | **50 %** · none | 0.9397 | 1.0 |

(**bold** = reference value.) Only one configuration changes test predictions: with **criterion C**, the agent explores ≈ 3 steps and keeps its best window, which breaks 1 correct prediction (0.9393). During training C looks attractive (positive reward) because the best window is chosen with the true label, but at test time the label is not available and the maximum confidence is a worse guide. With a slow learning rate or no move cost the agent moves more, but its final decision stays the CNN's. Training cost with the image state: ≈ 90 s and ≈ 9,700 environment interactions per run (16 s for the MLP variants that read cached CNN features); the cache of CNN outputs makes an environment step ≈ 570× faster than calling the CNN (56,800 vs ≈ 99 steps/s).

![Comparison of experiments](docs/figures/10_comparaison_experiences.png)

### Why the agent keeps the full image

Measured directly from the cache of CNN outputs (`tools/analyze_cache.py`, `tools/reranker_probe.py`), on the test set:

| Strategy | Accuracy |
|---|---|
| CNN alone, full image | **0.9397** |
| **Oracle**: at least one of the 217 windows is correct (needs the label) | 0.9927 |
| Always the most confident window | 0.9240 |
| Mean of the 217 windows | 0.9337 |
| Zoom on the most confident window only when the CNN hesitates (conf < 0.5 … 0.9) | 0.9250 – 0.9380 |
| **Supervised re-ranker** trained *with labels* to recognise correct windows | 0.9343 – 0.9360 |

The potential exists (159 of the 181 CNN errors have a correct window), but it cannot be exploited from what the agent observes: confidence-based rules lose accuracy, and even a supervised model — which receives far more information than a reward signal — does not beat the CNN alone. The Intel images are only 150 × 150: a crop adds no resolution, it only removes context. Given this observation, *select immediately* is the optimal policy, and REINFORCE finds it reliably. A gain would require a setting where regions bring new information (high-resolution images with a low-resolution global view, or a weaker classifier).

## Streamlit demo

**Live demo: https://reinforce-image-classification.streamlit.app**

`app.py` (FR / EN, dark / light theme) is an interactive companion to the report:

- **Demo** — pick one of 12 test images or upload a photo. An animated viewfinder replays the agent's episode (play / pause, speed, scrub bar, clickable film strip, keyboard shortcuts) and compares *CNN alone* with *CNN + agent*. Switch to a **random agent** to see longer trajectories.
- **Region map** — scans 64 windows of the image with the CNN, colours each one by its predicted class, and lets you hover or click a cell to inspect it: this shows directly why cropping rarely helps on 150 × 150 scenes.
- **How it works** — animated MDP loop diagram (state, actions, reward) and the REINFORCE update.
- **Results** — animated comparison of every window-selection strategy against the CNN alone, plus the 20 figures.
- **Experiments** — the 27 configurations, filterable, with their learning curves.
- **Project** — M1–M4 roles and links.

It uses `models/classifier.pt` (ResNet18, float16) and `models/policy.pt` from the notebook.

```bash
streamlit run app.py
```

## Repository structure

```
├── data.py              # M1 · Intel loading, train / rl / val / test split, label map
├── classifier.py        # M1 · ResNet18 fine-tuning, frozen CNN, GPU window cache
├── env.py               # M2 · Gymnasium environment: window, actions, rewards, termination A/B/C
├── agent.py             # M3 · REINFORCE agent (MLP or CNN policy): act, train, validate, save, load
├── run.py               # M3 · one experiment from a YAML config: train → validate → test
├── evaluate.py          # M4 · metrics, confusion matrices, steps vs accuracy, examples, summary table
├── plots.py             # M4 · learning curves, comparisons
├── app.py               # Streamlit demo (FR / EN, dark / light)
├── models/              # trained classifier (float16) and REINFORCE policy
├── docs/                # rapport/ (PDF report + diagrams), figures, results (CSV / JSON), training logs
├── examples/            # 12 test images for the demo
├── configs/             # reference.yaml + 26 one-parameter experiments (tools/make_configs.py)
├── notebooks/           # pipeline_complet.ipynb: the whole project end to end on Kaggle (GPU)
├── tools/               # CartPole check, cache analysis, supervised bound, notebook / config generators
└── tests/               # environment, agent and interface tests (pytest)
```

## Team

| Part | Role | Content | Files |
|---|---|---|---|
| **M1** | Data and classifier | Intel loading, stratified train / rl / val / test split, ResNet18 fine-tuning, baseline, GPU cache of the 217 windows | `data.py`, `classifier.py` |
| **M2** | Gymnasium environment | Window grid and actions, four rewards, state, termination A / B / C, loading modes (memory / disk / hybrid), hard-image sampling, environment tests and experiments | `env.py`, `tests/test_env.py`, `configs/m2_*` |
| **M3** | REINFORCE agent | Policy networks (MLP, CNN), REINFORCE loop with baseline, normalisation and entropy, validation and model selection, pipeline, CartPole check, agent experiments | `agent.py`, `run.py`, `configs/m3_*`, `tests/test_agent.py`, `tools/` |
| **M4** | Evaluation and synthesis | Metrics, confusion matrices, steps vs accuracy, corrected / broken examples, learning curves, summary table | `evaluate.py`, `plots.py` |

## Getting started

```bash
git clone https://github.com/mkh-dev/reinforce-image-classification.git
cd reinforce-image-classification
pip install -r requirements.txt

python -m pytest -q                                      # tests
python tools/cartpole_check.py                           # REINFORCE sanity check on CartPole
python run.py --config configs/m3_dummy_reinforce.yaml   # full pipeline on a dummy environment
streamlit run app.py                                     # demo
```

**Full experiment:** open `notebooks/pipeline_complet.ipynb` on Kaggle, add the dataset *puneet6060/intel-image-classification*, enable GPU and Internet, then *Save & Run All* (≈ 80 min on a T4). It writes every figure, the results and `deliverables.zip` (models, figures, examples for the app).

## Tech stack

Python · PyTorch · torchvision · Gymnasium · NumPy · scikit-learn · pandas · Matplotlib · Streamlit · Kaggle (GPU T4)
