"""Génère notebooks/pipeline_complet.ipynb : le projet complet, exécutable de bout en bout sur Kaggle (GPU).

Usage : python tools/make_notebook.py
"""
import json
import os

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md(r"""
# Apprentissage par renforcement pour améliorer la classification d'images — REINFORCE

**Projet ECE 2026 — Groupe 2** · Sujet de Dr Nisrine Zougagh · Dépôt : https://github.com/mkh-dev/reinforce-image-classification

Ce notebook exécute **tout le projet de bout en bout** et produit toutes les figures du rapport.

| Étape | Contenu | Sections du sujet |
|---|---|---|
| 1 | Données Intel Image Classification, découpage train / rl / val / test | 3.2, 4, 5.1, 5.3 |
| 2 | Fine-tuning du classifieur ResNet18 et **baseline** (CNN seul) | 2, 2.2, 3.4 |
| 3 | Cache des sorties du CNN pour toutes les fenêtres possibles, et potentiel du recadrage | 5.1, 5.2 |
| 4 | Environnement Gymnasium : état, actions, récompense, critères d'arrêt | 5.4, 5.5, 5.6 |
| 5 | Vérification de REINFORCE sur CartPole | 3.1 |
| 6 | Agent REINFORCE de référence : entraînement, validation, évaluation sur le test | 2.1, 3.3, 6 |
| 7 | Expériences de la section 7 (un paramètre à la fois) | 7 |
| 8 | Synthèse | 8 |

**Configuration Kaggle :** ajouter le dataset *puneet6060/intel-image-classification*, activer **GPU** et **Internet**, puis *Run All*.
""")

code(r"""
# Installation et import du code du dépôt
!pip -q install gymnasium
import os, sys
if not os.path.exists('/kaggle/working/repo'):
    !git clone -q https://github.com/mkh-dev/reinforce-image-classification /kaggle/working/repo
%cd /kaggle/working/repo
sys.path.insert(0, '.')

import json, time, glob
import numpy as np, pandas as pd, torch, yaml
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

FIG = 'outputs/figures'
os.makedirs(FIG, exist_ok=True)

def show(name):
    print('FIGURE:', name)
    display(Image(filename=f'{FIG}/{name}'))

T0 = time.time()
print('PyTorch', torch.__version__, '| GPU :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun')
""")

md(r"""
## 1. Données (M1)

**Intel Image Classification** : photos de paysages de 150 × 150 pixels, 6 classes.

Le dossier `seg_train` est découpé en trois parties **disjointes**, stratifiées par classe (graine 42) :

- **train (65 %)** : entraînement du CNN ;
- **rl (20 %)** : entraînement de l'agent. Ce sont des images que le CNN n'a **jamais vues** : sur ses propres images d'entraînement, le CNN est presque toujours sûr de lui, et l'agent n'aurait rien à apprendre ;
- **val (15 %)** : choix des modèles et des hyperparamètres.

`seg_test` sert de **test** : il n'est utilisé qu'une fois, pour l'évaluation finale. `seg_pred` n'a pas d'étiquettes et est ignoré.

Toutes les images sont chargées en mémoire (sujet 5.1). Le dictionnaire classe → indice est fixé dans `data.LABEL_MAP` (sujet 5.3).
""")

code(r"""
from data import CLASSES, LABEL_MAP, make_splits, load_split, plot_examples

counts = make_splits()
DATA = {}
for split in ['train', 'rl', 'val', 'test']:
    t = time.time()
    DATA[split] = dict(zip(['images', 'labels'], load_split(split)))
    print(f"{split:5s} : {len(DATA[split]['labels']):5d} images chargées en {time.time() - t:.1f} s")

table = pd.DataFrame({s: np.bincount(DATA[s]['labels'], minlength=6) for s in DATA}, index=CLASSES)
table.loc['total'] = table.sum()
print('Dictionnaire des classes :', LABEL_MAP)
display(table)
plot_examples(DATA['test']['images'], DATA['test']['labels'], f'{FIG}/01_exemples_dataset.png')
show('01_exemples_dataset.png')
""")

md(r"""
## 2. Classifieur CNN et baseline (M1)

**ResNet18 pré-entraîné sur ImageNet**, dont la dernière couche est remplacée par 6 sorties, puis fine-tuné 4 époques (AdamW, lr = 1e-4, décroissance cosinus, précision mixte).

**Augmentation :** flip horizontal et *random resized crop* (de 35 % à 100 % de l'image). Le CNN apprend ainsi à reconnaître une classe à partir d'une partie de l'image, ce qui est indispensable puisque l'agent va lui montrer des régions recadrées.

Le meilleur modèle en validation est ensuite **gelé**. Son score sur les images entières du test est la **baseline** que l'agent doit battre.
""")

code(r"""
from classifier import CNNClassifier, train_classifier, _resize_batch
from plots import classifier_curve
from sklearn.metrics import classification_report

t = time.time()
path, best_val = train_classifier(DATA['train']['images'], DATA['train']['labels'],
                                  DATA['val']['images'], DATA['val']['labels'], out_path='classifier.pt', epochs=4)
CNN_TIME = time.time() - t
print(f'Fine-tuning terminé en {CNN_TIME / 60:.1f} min, meilleure accuracy de validation = {best_val:.4f}')
classifier_curve('logs/classifier_train.csv', f'{FIG}/02_entrainement_cnn.png')
show('02_entrainement_cnn.png')
""")

code(r"""
clf = CNNClassifier('classifier.pt')
test_full = _resize_batch(DATA['test']['images'], 224)
t = time.time()
base_pred = clf.predict_proba(test_full).argmax(1)
print(f'Inférence sur {len(base_pred)} images en {time.time() - t:.1f} s')
print('BASELINE — CNN seul sur les images entières du test')
print(classification_report(DATA['test']['labels'], base_pred, target_names=CLASSES, digits=4))
BASELINE_ACC = float((base_pred == DATA['test']['labels']).mean())
""")

md(r"""
## 3. Cache des fenêtres (M1)

Les fenêtres sont posées sur une **grille** : positions multiples de 5 % de l'image, 5 tailles (100 %, 85 %, 72 %, 61 %, 52 %). Cela fait **217 fenêtres possibles par image**.

On calcule **une seule fois** les sorties du CNN gelé (probabilités et features de 512 valeurs) pour chaque fenêtre de chaque image. Les 217 recadrages d'une image sont extraits et redimensionnés en 224 × 224 directement sur le GPU (`roi_align`). Ensuite, un pas de l'environnement devient une simple lecture de tableau, ce qui rend l'entraînement de l'agent des dizaines de fois plus rapide.

C'est le mode de chargement **hybride** évoqué en section 5.2 du sujet, appliqué aux sorties du classifieur.
""")

code(r"""
from env import WindowGrid
from classifier import build_window_cache

grid = WindowGrid()
print('fenêtres par image :', grid.n_windows, '| tailles :', [round(s, 3) for s in grid.sizes])
LIMITS = {'rl': None, 'val': 1000, 'test': None}
CACHE = {}
for split, lim in LIMITS.items():
    imgs = DATA[split]['images'][:lim] if lim else DATA[split]['images']
    t = time.time()
    CACHE[split] = build_window_cache(imgs, clf, grid, out_path=f'cache/{split}.npz')
    n = len(imgs) * grid.n_windows
    print(f'{split:5s} : {n:,} fenêtres en {time.time() - t:.0f} s ({n / (time.time() - t):,.0f} fenêtres/s)')

AGENT_DATA = {s: {'images': DATA[s]['images'][:len(CACHE[s]['probs'])],
                  'labels': DATA[s]['labels'][:len(CACHE[s]['probs'])], 'cache': CACHE[s]} for s in CACHE}
cache_full = CACHE['test']['probs'][:, 0].astype(np.float32).argmax(1)
print('Cohérence cache / baseline (fenêtre 0 = image entière) :', float((cache_full == base_pred).mean()))
""")

md(r"""
### Potentiel du recadrage : que peut-on espérer gagner ?

Avant d'entraîner l'agent, on mesure ce que le recadrage **pourrait** apporter, directement à partir du cache :

- **Oracle** : proportion d'images pour lesquelles *au moins une* des 217 fenêtres est bien classée. C'est la limite haute, impossible à atteindre sans connaître le label ;
- **Heuristiques sans apprentissage** : toujours prendre la fenêtre la plus confiante, faire la moyenne des fenêtres, ou zoomer seulement quand le CNN hésite ;
- **Borne supervisée** (`tools/reranker_probe.py`) : un réseau entraîné *avec les labels* à reconnaître les fenêtres bien classées. Il dispose de beaucoup plus d'information que l'agent REINFORCE, qui ne reçoit qu'une récompense.

Si même la borne supervisée ne bat pas le CNN seul, c'est que les sorties du CNN ne permettent pas de savoir *quand* un recadrage aide.
""")

code(r"""
import subprocess
out = subprocess.run(['python', 'tools/analyze_cache.py', 'cache', 'splits'], capture_output=True, text=True).stdout
out += subprocess.run(['python', 'tools/reranker_probe.py', 'cache', 'splits'], capture_output=True, text=True).stdout
print(out)
open('outputs/analyse_potentiel.txt', 'w').write(out)
""")

md(r"""
## 4. Environnement Gymnasium (M2)

| Élément | Choix | Sujet |
|---|---|---|
| Épisode | une image ; la fenêtre démarre sur l'image entière | 5 |
| État | l'image de la fenêtre courante, redimensionnée en 224 × 224 × 3 (uint8), sans autre information ; une variante teste aussi un vecteur (features du CNN + probabilités + position) | 5.4 |
| Actions | haut, bas, gauche, droite (pas de 10 % de la fenêtre), rétrécir (−15 %, taille min. 50 %), valider | 5.5 |
| Récompense (« gain ») | gain de confiance sur la vraie classe − 0,01 par déplacement, puis à la fin **+1 si l'agent corrige une erreur du CNN seul, −1 s'il casse une bonne prédiction, 0 sinon**. Valider tout de suite rapporte exactement 0 : la récompense mesure l'apport de l'agent par rapport au CNN seul | 2.1 |
| Tirage des épisodes | à l'entraînement, la moitié des épisodes est tirée parmi les images où le CNN hésite (confiance < 0,9 sur l'image entière, sans utiliser le label) | 5.1 |
| Fin d'épisode | « valider », ou A : 10 pas max, B : 3 pas sans gain de confiance, C : 3 pas depuis la meilleure confiance | 5.6 |

L'étiquette sert **uniquement** à calculer la récompense. Elle n'est jamais dans l'observation de l'agent (sujet 5.6 B). Pour les critères B et C, l'amélioration est mesurée à l'entraînement avec la confiance du CNN pour la vraie classe, et en validation / test avec la confiance maximale du CNN, sans le label (sujet 5.6 B).

Ci-dessous : des épisodes joués par un agent **aléatoire** (fenêtres successives en jaune, fenêtre finale en rouge), puis la comparaison des modes de chargement des images.
""")

code(r"""
from env import ImageWindowEnv, draw_episode, ACTION_NAMES
from agent import RandomAgent

env = ImageWindowEnv(AGENT_DATA['test']['images'], AGENT_DATA['test']['labels'], cache=CACHE['test'], seed=1)
rand = RandomAgent(seed=3)
fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
for ax in axes:
    obs, info0 = env.reset()
    done, acts, total = False, [], 0.0
    while not done:
        a = rand.act(obs)
        obs, r, term, trunc, info = env.step(a)
        acts.append(ACTION_NAMES[a]); total += r; done = term or trunc
    draw_episode(env.image(env.idx), env.grid, env.history, ax=ax,
                 title=f"vraie : {CLASSES[info['label']]} | prédit : {CLASSES[info['pred']]}\n{len(acts)} pas, récompense {total:+.2f}")
fig.suptitle('Épisodes joués par un agent aléatoire (fenêtre finale en rouge)')
fig.tight_layout(); fig.savefig(f'{FIG}/03_episodes_agent_aleatoire.png', dpi=110); plt.close(fig)
show('03_episodes_agent_aleatoire.png')
""")

code(r"""
# Modes de chargement (sujet 5.1, 5.2) : 200 épisodes aléatoires, CNN appelé à chaque pas
from data import list_split
paths, labels = list_split('test')
rows = []
for mode in ['memory', 'disk', 'hybrid', 'cache']:
    kw = dict(labels=labels[:500], classifier=clf, obs_mode='features', seed=0)
    if mode == 'memory':
        e = ImageWindowEnv(images=DATA['test']['images'][:500], use_cache=False, loading='memory', **kw)
    elif mode == 'cache':
        e = ImageWindowEnv(images=DATA['test']['images'][:500], cache=CACHE['test'], loading='memory', **kw)
    else:
        e = ImageWindowEnv(paths=paths[:500], use_cache=False, loading=mode, **kw)
    t, steps = time.time(), 0
    for _ in range(200):
        obs, _ = e.reset(); done = False
        while not done:
            obs, r, term, trunc, _ = e.step(rand.act(obs)); steps += 1; done = term or trunc
    dt = time.time() - t
    rows.append({'mode': mode, 'pas': steps, 'temps_s': round(dt, 2), 'pas_par_seconde': round(steps / dt)})
LOADING = pd.DataFrame(rows)
display(LOADING)
""")

md(r"""
## 5. Vérification de REINFORCE sur CartPole (M3)

Avant d'utiliser l'agent sur Intel, on vérifie l'implémentation sur un problème classique. Si le score moyen monte vers 500 (le maximum), l'algorithme est correct. Un problème éventuel sur Intel viendrait alors de l'environnement ou de la récompense, pas de REINFORCE.
""")

code(r"""
!python tools/cartpole_check.py
os.replace('figures/cartpole.png', f'{FIG}/04_cartpole.png')
show('04_cartpole.png')
""")

md(r"""
## 6. Agent REINFORCE de référence (M3)

**Politique :** un petit CNN appliqué directement à l'état, c'est-à-dire l'image 224 × 224 × 3 de la fenêtre (sujet 5.4) : 3 convolutions (16, 32 et 32 filtres), puis une couche cachée de 256 neurones et 6 sorties (softmax, une probabilité par action).

**Algorithme REINFORCE (Williams, 1992)**, avec :
- des batchs de 16 épisodes ;
- des retours actualisés G_t avec γ = 0,9 ;
- une baseline par moyenne mobile et la normalisation des retours, pour réduire la variance ;
- un bonus d'entropie de 0,02, pour garder de l'exploration ;
- l'optimiseur Adam (lr = 3e-4), sur 500 itérations, soit 8 000 épisodes.

Une validation est faite toutes les 25 itérations, en mode *greedy*, sur 1 000 images, et on garde le meilleur modèle (sujet 6). L'évaluation finale se fait sur les **3 000 images du test**.
""")

code(r"""
from run import run
from plots import learning_curves

REF = yaml.safe_load(open('configs/reference.yaml'))
SUMMARIES = {}
SUMMARIES['reference'] = run(REF, AGENT_DATA)
s = SUMMARIES['reference']
res = pd.DataFrame({'CNN seul': s['pred_full'], 'CNN + REINFORCE': s['pred_agent']}).T
display(res.style.format('{:.4f}'))
print(f"images corrigées par l'agent : {s['corrected']} | dégradées : {s['broken']} | pas moyens : {s['mean_steps']:.2f}"
      f" | entraînement : {s['train_time_s']:.0f} s | interactions : {s['interactions']:,}")
learning_curves(['logs/reference_train.csv'], f'{FIG}/05_courbes_reference.png', title="Agent REINFORCE de référence")
show('05_courbes_reference.png')
""")

code(r"""
from evaluate import plot_confusions, plot_steps_vs_accuracy, plot_examples
plot_confusions('results/reference_test.csv', f'{FIG}/06_matrices_confusion.png'); show('06_matrices_confusion.png')
plot_steps_vs_accuracy('results/reference_test.csv', f'{FIG}/07_pas_et_accuracy.png'); show('07_pas_et_accuracy.png')
plot_examples('results/reference_test.csv', AGENT_DATA['test']['images'], f'{FIG}/08_exemples_corriges_degrades.png')
show('08_exemples_corriges_degrades.png')
""")

code(r"""
# Trajectoires de l'agent entraîné sur des images du test
from agent import ReinforceAgent
agent = ReinforceAgent(); agent.load('results/reference_policy.pt')
from env import make_env
env = make_env(REF, 'test', cache=CACHE['test'], images=AGENT_DATA['test']['images'], labels=AGENT_DATA['test']['labels'])
df = pd.read_csv('results/reference_test.csv')
picks = list(df[(df.pred_full != df.label) & (df.pred_agent == df.label)]['index'][:3])
picks += [i for i in df[df.steps > 1]['index'] if i not in picks][:6 - len(picks)]
if not picks:                                   # l'agent valide toujours tout de suite : on montre quand même 4 images
    picks = list(df['index'][:4])
fig, axes = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 3.9))
for ax, i in zip(np.atleast_1d(axes), picks):
    obs, info0 = env.reset(options={'index': int(i)}); done, acts = False, []
    while not done:
        a = agent.act(obs, greedy=True)
        obs, r, term, trunc, info = env.step(a); acts.append(ACTION_NAMES[a]); done = term or trunc
    draw_episode(env.image(int(i)), env.grid, env.history, ax=ax,
                 title=f"vraie : {CLASSES[info['label']]}\nCNN seul : {CLASSES[info0['pred']]} → agent : {CLASSES[info['pred']]}\n" + ' › '.join(acts))
fig.suptitle("Trajectoires de l'agent REINFORCE entraîné (jaune : fenêtres successives, rouge : fenêtre finale)")
fig.tight_layout(); fig.savefig(f'{FIG}/09_trajectoires_agent.png', dpi=110); plt.close(fig)
show('09_trajectoires_agent.png')
""")

md(r"""
## 7. Expériences de la section 7 du sujet

Chaque expérience est une copie de `configs/reference.yaml` où l'on change **un seul** paramètre :

- **agent (M3)** : taux d'apprentissage, γ, exploration (bonus d'entropie), nombre d'épisodes, baseline, normalisation, architecture et contenu de l'état (CNN sur l'image, ou MLP sur un vecteur de features du CNN) ;
- **environnement (M2)** : fonction de récompense, coût des déplacements, contenu de l'état, tirage des images difficiles, critère d'arrêt (A, B, C), nombre maximal de pas, pas de déplacement, taille minimale de la fenêtre, espace d'actions réduit.

Toutes les expériences utilisent les mêmes données, le même CNN et le même test : les conditions sont comparables.
""")

code(r"""
configs = sorted(glob.glob('configs/m3_*.yaml') + glob.glob('configs/m2_*.yaml'))
configs = [c for c in configs if 'dummy' not in c]
for k, path in enumerate(configs, 1):
    cfg = yaml.safe_load(open(path))
    t = time.time()
    SUMMARIES[cfg['name']] = run(cfg, AGENT_DATA)
    s = SUMMARIES[cfg['name']]
    print(f"[{k}/{len(configs)}] {cfg['name']:22s} acc agent {s['pred_agent']['accuracy']:.4f} "
          f"(CNN seul {s['pred_full']['accuracy']:.4f})  pas {s['mean_steps']:.2f}  {time.time() - t:.0f} s")
""")

code(r"""
from evaluate import summary_table
from plots import bar_comparison
TABLE = summary_table(SUMMARIES, 'outputs/resultats_experiences.csv').sort_values('accuracy_agent', ascending=False)
display(TABLE.style.format({c: '{:.4f}' for c in ['accuracy_cnn', 'accuracy_agent', 'f1_agent']} |
                           {'gain_points': '{:+.2f}', 'pas_moyens': '{:.2f}', 'recompense_moy': '{:.3f}'}))
bar_comparison(TABLE, f'{FIG}/10_comparaison_experiences.png', 'Accuracy sur le test : CNN + agent, par expérience',
               baseline=float(TABLE['accuracy_cnn'].iloc[0]))
show('10_comparaison_experiences.png')
""")

code(r"""
GROUPS = {
    '11_taux_apprentissage': ['m3_lr_1e-3', 'reference', 'm3_lr_1e-4'],
    '12_gamma': ['m3_gamma_0.5', 'reference', 'm3_gamma_0.99'],
    '13_exploration_entropie': ['m3_entropy_0', 'reference', 'm3_entropy_0.05'],
    '14_reduction_variance': ['reference', 'm3_no_baseline', 'm3_no_normalize'],
    '15_architecture_et_etat': ['reference', 'm2_obs_image_window', 'm3_arch_mlp_features_probs', 'm2_obs_features'],
    '16_recompense': ['reference', 'm2_reward_delta_conf_penalty', 'm2_reward_delta_conf', 'm2_reward_final', 'm2_step_penalty_0'],
    '17_critere_arret': ['reference', 'm2_termination_B', 'm2_termination_C'],
    '18_pas_maximum': ['m2_max_steps_5', 'reference', 'm2_max_steps_20'],
    '19_deplacement_et_taille': ['m2_step_0.05', 'reference', 'm2_step_0.20', 'm2_min_size_0.7', 'm2_zoom_only'],
    '20_tirage_images_difficiles': ['reference', 'm2_no_hard_sampling'],
}
for name, runs in GROUPS.items():
    runs = [r for r in runs if os.path.exists(f'logs/{r}_train.csv')]
    learning_curves([f'logs/{r}_train.csv' for r in runs], f'{FIG}/{name}.png', title=name[3:].replace('_', ' '))
    show(f'{name}.png')
""")

md(r"""
## 8. Synthèse

Le tableau ci-dessous résume le résultat principal : CNN seul contre CNN + agent REINFORCE, pour la configuration de référence et pour la meilleure configuration trouvée en section 7. L'analyse détaillée se trouve dans le README du dépôt.
""")

code(r"""
best = TABLE.iloc[0]
ref = SUMMARIES['reference']
synth = pd.DataFrame([
    {'configuration': 'CNN seul (baseline)', 'accuracy': ref['pred_full']['accuracy'], 'f1': ref['pred_full']['f1']},
    {'configuration': 'CNN + REINFORCE (référence)', 'accuracy': ref['pred_agent']['accuracy'], 'f1': ref['pred_agent']['f1']},
    {'configuration': f"CNN + REINFORCE ({best['experience']})", 'accuracy': best['accuracy_agent'], 'f1': best['f1_agent']},
])
display(synth.style.format({'accuracy': '{:.4f}', 'f1': '{:.4f}'}))
json.dump({'baseline_accuracy': BASELINE_ACC, 'cnn_best_val': best_val, 'cnn_time_s': CNN_TIME,
           'loading': LOADING.to_dict('records'), 'analyse_potentiel': out, 'summaries': SUMMARIES}, open('outputs/resume.json', 'w'), indent=2)
!cp -r logs results outputs/ 2>/dev/null; rm -f outputs/results/*.pt
!cd outputs && zip -qr ../outputs.zip . && cd .. && ls -la outputs.zip
print(f'Durée totale du notebook : {(time.time() - T0) / 60:.1f} min')
""")

md(r"""
### Livrables pour le dépôt et l'application Streamlit

`deliverables.zip` regroupe ce qui est publié dans le dépôt : figures et résultats (`docs/`), classifieur en float16 et politique REINFORCE (`models/`, utilisés par `app.py`), et 12 images de test pour la démonstration (`examples/`).
""")

code(r"""
import shutil, zipfile
from PIL import Image as PILImage
D = 'deliv'; shutil.rmtree(D, ignore_errors=True)
for d in ['models', 'docs/figures', 'docs/results', 'docs/logs', 'examples']:
    os.makedirs(f'{D}/{d}')
sd = torch.load('classifier.pt', map_location='cpu')
torch.save({k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, f'{D}/models/classifier.pt')
shutil.copy('results/reference_policy.pt', f'{D}/models/policy.pt')
for f in glob.glob(f'{FIG}/*.png'):
    shutil.copy(f, f'{D}/docs/figures/')
for f in ['outputs/resume.json', 'outputs/resultats_experiences.csv', 'outputs/analyse_potentiel.txt',
          'results/reference_test.csv'] + glob.glob('results/*_summary.json'):
    shutil.copy(f, f'{D}/docs/results/')
for f in glob.glob('logs/*.csv'):
    shutil.copy(f, f'{D}/docs/logs/')
paths, labels = list_split('test')
for c in range(6):
    for k, i in enumerate(np.flatnonzero(labels == c)[:2]):
        PILImage.open(paths[i]).convert('RGB').save(f'{D}/examples/{CLASSES[c]}_{k + 1}.jpg', quality=92)
with zipfile.ZipFile('deliverables.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f'{D}/**/*', recursive=True):
        if os.path.isfile(p):
            z.write(p, os.path.relpath(p, D))
print('deliverables.zip :', round(os.path.getsize('deliverables.zip') / 1e6, 1), 'Mo')
""")

nb = {"cells": [{**c, "source": c["source"].splitlines(keepends=True)} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    if c["cell_type"] == "markdown":
        c.pop("outputs", None)
        c.pop("execution_count", None)
os.makedirs("notebooks", exist_ok=True)
json.dump(nb, open("notebooks/pipeline_complet.ipynb", "w"), indent=1, ensure_ascii=False)
print("notebooks/pipeline_complet.ipynb :", len(cells), "cellules")
