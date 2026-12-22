"""RL Vision Lab — démonstration interactive du projet (Streamlit).

Un agent REINFORCE apprend où regarder dans une image pour aider un CNN à la classer.
L'interface reprend l'idée d'un viseur d'appareil photo : l'agent cadre, le CNN lit le cadre.

Lancer en local :
    pip install -r requirements.txt
    streamlit run app.py

Fichiers utilisés (produits par notebooks/pipeline_complet.ipynb) :
    models/classifier.pt           ResNet18 fine-tuné (float16 accepté)
    models/policy.pt               politique REINFORCE de référence
    examples/*.jpg                 images du jeu de test
    docs/figures/*.png             figures du rapport
    docs/results/resume.json       métriques de toutes les expériences
    docs/results/resultats_experiences.csv
    docs/results/analyse_potentiel.txt
    docs/logs/*_train.csv          courbes d'apprentissage
Les modèles peuvent aussi être téléchargés depuis CLASSIFIER_URL et POLICY_URL.
"""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import re
import urllib.request

import numpy as np

from data import CLASSES, IMG_SIZE
from env import OBS_FP_DIM, SELECT, WindowGrid, crop_resize

REPO_URL = "https://github.com/mkh-dev/reinforce-image-classification"
DATASET_URL = "https://www.kaggle.com/datasets/puneet6060/intel-image-classification"
MODELS = {"classifier": ("models/classifier.pt", "CLASSIFIER_URL"), "policy": ("models/policy.pt", "POLICY_URL")}
ACTION_GLYPHS = ["↑", "↓", "←", "→", "⤡", "✓"]

# Une couleur par classe, tirée des paysages d'Intel : elle code la classe partout (barres, vignettes).
CLASS_COLORS = {"buildings": "#C8714D", "forest": "#4E9A5B", "glacier": "#8CCDE6",
                "mountain": "#9A927F", "sea": "#2F86B8", "street": "#7D7890"}

# ---------------------------------------------------------------------------
# Textes (français / anglais)
# ---------------------------------------------------------------------------
T = {
    "fr": {
        "question": "Un agent peut-il apprendre où regarder&nbsp;?",
        "lede": "Un agent REINFORCE déplace et resserre un cadre sur la photo ; un ResNet18 gelé classe ce que le cadre "
                "contient. On compare avec le CNN qui voit toute l'image.",
        "lang": "Langue", "theme": "Thème sombre", "steps": "Pas maximum de l'agent",
        "side_note": "Projet ECE 2026 · Groupe 2 · Intel Image Classification, 6 classes.",
        "tabs": ["Démonstration", "Comment ça marche", "Résultats", "Expériences", "Projet"],
        "pick": "Photo du jeu de test", "upload": "Ou envoie ta propre photo de paysage",
        "agent_kind": "Qui tient le viseur", "trained": "Agent REINFORCE entraîné", "random": "Agent au hasard",
        "random_help": "L'agent au hasard montre à quoi ressemble une trajectoire quand le cadre bouge.",
        "no_models": "Modèles introuvables. Place `classifier.pt` et `policy.pt` dans `models/` "
                     "(ils sortent du notebook), ou définis CLASSIFIER_URL et POLICY_URL.",
        "no_examples": "Aucune photo dans `examples/`. Envoie une image pour commencer.",
        "mode_traj": "Trajectoire de l'agent", "mode_map": "Carte des régions",
        "rescan": "↻ Relancer le scan", "agent": "Avec l'agent, cadre choisi", "region": "Ce cadre seul",
        "region_n": "région", "regions": "régions lues",
        "region_same": "Ce cadre donne la même réponse que l'image entière.",
        "region_diff": "Ce cadre seul ferait changer la réponse du CNN.",
        "map_hint": "Chaque case est un cadre de 61 % de l'image, à une position de la grille. Survole une case : le "
                    "viseur s'y place et le CNN la lit. Les flèches du clavier marchent aussi.",
        "keys": "Clavier : <b>espace</b> lecture, <b>← →</b> pas par pas.",
        "scanning": "Le CNN lit les 64 régions de la photo…",
        "replay": "Rejouer la trajectoire", "play": "Lire", "pause": "Pause", "restart": "Recommencer",
        "searching": "L'agent cherche son cadre…", "step": "pas", "frame": "cadre",
        "of_image": "de l'image", "film": "Ce que le CNN a vu à chaque pas",
        "cnn_alone": "CNN seul, image entière", "with_agent": "Avec l'agent, cadre choisi",
        "changed": "L'agent a changé la réponse du CNN.",
        "same": "Le cadre a bougé, la réponse reste la même.",
        "kept": "L'agent valide l'image entière : même réponse que le CNN seul.",
        "replay_decision": "Rejouer la décision", "reading_img": "l'agent lit l'image…",
        "single_hint": "L'agent entraîné valide dès le premier pas : son épisode ne dure qu'un pas. Pour voir la "
                       "fenêtre se déplacer, choisissez « agent aléatoire » au-dessus, ou ouvrez la carte des régions.",
        "to_map": "Voir la carte des régions",
        "probs": "Probabilités par classe", "probs_note": "barre pleine : cadre courant · trait : image entière",
        "actions": ["haut", "bas", "gauche", "droite", "resserrer", "valider"],
        "graph": ["Photo Intel\\n150 × 150", "Cadre\\nrecadré, 224 × 224", "CNN gelé\\nResNet18",
                  "6 probabilités\\n+ 512 features", "Agent REINFORCE\\nπ(a | s)", "Récompense\\n(entraînement)", "état"],
        "loop_hint": "Survole ou clique un bloc pour le détail. Le point jaune suit un pas d'épisode.",
        "loop_action": "action", "loop_state": "état",
        "loop_nodes": {
            "photo": {"label": ("Photo Intel", "150 × 150"), "body": "Une image du jeu de test, jamais vue pendant l'entraînement. Le label n'est jamais montré à l'agent."},
            "frame": {"label": ("Cadre", "recadré en 224 × 224"), "body": "La zone que l'agent regarde, et son état : l'image du cadre en 224 × 224, sans autre information (sujet 5.4). Il part de l'image entière ; chaque action la déplace de 10 % ou la resserre de 15 %."},
            "cnn": {"label": ("CNN gelé", "ResNet18 fine-tuné"), "body": "Classe le cadre en 6 classes. Ses probabilités servent à calculer la récompense et donnent la prédiction finale quand l'agent valide. Il n'apprend plus."},
            "agent": {"label": ("Agent REINFORCE", "π(a | s)"), "body": "Un petit CNN qui regarde l'image du cadre (224 × 224) et choisit la prochaine action : bouger, resserrer ou valider. Il apprend par gradient de politique."},
            "frame_back": {"label": ("", ""), "body": ""},
            "reward": {"label": ("Récompense", "entraînement seulement"), "body": "+1 si l'agent corrige une erreur du CNN, −1 s'il en crée une, 0 sinon, plus le gain de confiance moins 0,01 par déplacement."}},
        "pipeline": "La boucle", "mdp": "Le problème posé comme un MDP",
        "mdp_rows": [
            ("Épisode", "une photo ; le cadre part de l'image entière"),
            ("État", "l'image du cadre redimensionnée en 224 × 224 × 3, sans autre information (sujet 5.4)"),
            ("Actions", "haut, bas, gauche, droite (10 % du cadre), resserrer (−15 %), valider"),
            ("Récompense", "gain de confiance − 0,01 par déplacement, puis +1 si l'agent corrige le CNN, "
                           "−1 s'il le trompe, 0 sinon"),
            ("Fin", "valider, ou 10 pas (critères d'arrêt A, B et C testés)"),
            ("Politique", "petit CNN (3 convolutions) → 256 → 6 + softmax, entraîné par REINFORCE")],
        "reinforce": "REINFORCE en deux lignes",
        "reinforce_txt": "On joue des épisodes complets avec la politique actuelle, puis on rend plus probables les "
                         "actions suivies d'un bon retour. Une baseline (moyenne mobile) et la normalisation des retours "
                         "réduisent la variance ; un bonus d'entropie garde de l'exploration.",
        "why": "Pourquoi un cache",
        "why_txt": "Les cadres possibles sont posés sur une grille : 217 par image. Le CNN les calcule tous une fois sur "
                   "GPU ; un pas d'environnement devient une lecture de tableau, environ 570 fois plus rapide.",
        "answer_title": "La réponse, sur les 3 000 photos du test",
        "answer": "Non, pas sur ces images. L'agent, qui ne voit que l'image du cadre, apprend à valider l'image "
                  "entière : il ne corrige aucune erreur du CNN et n'en ajoute aucune. Seul le critère C change "
                  "une prédiction, en mal.",
        "ledger": [("CNN seul", "accuracy sur l'image entière"), ("CNN + agent", "configuration de référence"),
                   ("Écart", "en points"), ("Erreurs corrigées", "sur 3 000"), ("Erreurs ajoutées", "sur 3 000")],
        "why_title": "Pourquoi l'agent garde l'image entière",
        "why_body": "Pour 99,3 % des photos, au moins un des 217 cadres est bien classé : le potentiel existe. Mais aucune "
                    "règle tirée des sorties du CNN ne sait le trouver, et même un modèle entraîné avec les étiquettes "
                    "reste sous le CNN seul. Les photos font 150 × 150 pixels : recadrer n'ajoute aucun détail, cela "
                    "retire seulement du contexte.",
        "strategies": {"cnn": "CNN seul, image entière", "oracle": "Oracle : un cadre correct existe (triche)",
                       "best": "Toujours le cadre le plus confiant", "mean": "Moyenne des 217 cadres",
                       "zoom": "Zoomer seulement quand le CNN hésite", "probe": "Modèle supervisé qui choisit le cadre"},
        "points": "point(s) par rapport au CNN seul",
        "strategy_desc": {
            "oracle": "Pour chaque photo, on regarde s'il existe au moins un cadre bien classé parmi les 217. Il faut "
                      "connaître la bonne réponse pour le choisir : c'est la limite haute, pas une méthode.",
            "cnn": "Le ResNet18 fine-tuné voit la photo entière. C'est la référence à battre.",
            "probe": "Un réseau entraîné avec les étiquettes apprend à repérer les cadres bien classés. Il a bien plus "
                     "d'information que l'agent, et reste pourtant sous le CNN seul.",
            "zoom": "Quand le CNN hésite (confiance sous un seuil), on prend le cadre le plus confiant. Meilleur seuil "
                    "affiché : même lui ne fait pas mieux que le CNN seul.",
            "mean": "On fait la moyenne des probabilités des 217 cadres. Les petits cadres, moins fiables, tirent le "
                    "score vers le bas.",
            "best": "On garde toujours le cadre où le CNN est le plus sûr de lui. Les cadres serrés sont souvent "
                    "sûrs d'eux… et faux."},
        "acc_axis": "accuracy sur le test",
        "figures": "Figures du rapport", "figure_pick": "Figure",
        "no_results": "Les résultats apparaissent ici une fois le notebook exécuté (dossier docs/).",
        "exp_title": "26 expériences, un paramètre changé à la fois", "family": "Famille",
        "families": {"all": "Toutes", "m3": "Agent", "m2": "Environnement"},
        "exp_cols": ["Expérience", "Accuracy CNN", "Accuracy agent", "Écart", "Pas moyens", "Corrigées", "Ajoutées"],
        "curves": "Courbes d'apprentissage", "metric": "Mesure",
        "metrics": {"mean_reward": "récompense moyenne", "val_accuracy": "accuracy de validation",
                    "entropy": "entropie de la politique", "mean_steps": "pas par épisode", "loss": "perte"},
        "no_logs": "Les courbes apparaissent une fois le notebook exécuté (docs/logs/).",
        "team_title": "Qui fait quoi", "cols": ["Partie", "Rôle", "Contenu", "Fichiers"],
        "team_rows": [
            ("M1", "Données et classifieur", "Chargement d'Intel, découpage train / rl / val / test, fine-tuning du "
             "ResNet18, baseline, cache des 217 cadres", "data.py, classifier.py"),
            ("M2", "Environnement Gymnasium", "Cadre et actions, 4 récompenses, état, critères d'arrêt A / B / C, modes "
             "de chargement, tests, expériences sur l'environnement", "env.py, tests/test_env.py, configs/m2_*"),
            ("M3", "Agent REINFORCE", "Politiques MLP et CNN, boucle REINFORCE, baseline, entropie, validation, "
             "pipeline, expériences sur l'agent", "agent.py, run.py, configs/m3_*, tools/"),
            ("M4", "Évaluation et synthèse", "Métriques, matrices de confusion, figures, tableau de synthèse",
             "evaluate.py, plots.py")],
        "stack": "Outils", "links": "Liens", "code": "Code source sur GitHub", "report": "Rapport (PDF)", "data": "Jeu de données sur Kaggle",
    },
    "en": {
        "question": "Can an agent learn where to look?",
        "lede": "A REINFORCE agent moves and tightens a frame over the photo; a frozen ResNet18 classifies what the frame "
                "holds. We compare it with the CNN that sees the whole image.",
        "lang": "Language", "theme": "Dark theme", "steps": "Agent max steps",
        "side_note": "ECE 2026 project · Group 2 · Intel Image Classification, 6 classes.",
        "tabs": ["Demo", "How it works", "Results", "Experiments", "Project"],
        "pick": "Test-set photo", "upload": "Or upload your own landscape photo",
        "agent_kind": "Who holds the viewfinder", "trained": "Trained REINFORCE agent", "random": "Random agent",
        "random_help": "The random agent shows what a trajectory looks like when the frame moves.",
        "no_models": "Models not found. Put `classifier.pt` and `policy.pt` in `models/` (they come from the "
                     "notebook), or set CLASSIFIER_URL and POLICY_URL.",
        "no_examples": "No photo in `examples/`. Upload an image to start.",
        "mode_traj": "Agent trajectory", "mode_map": "Region map",
        "rescan": "↻ Scan again", "agent": "With the agent, chosen frame", "region": "This frame alone",
        "region_n": "region", "regions": "regions read",
        "region_same": "This frame gives the same answer as the full image.",
        "region_diff": "This frame alone would change the CNN's answer.",
        "map_hint": "Each cell is a frame covering 61% of the image, at one grid position. Hover a cell: the viewfinder "
                    "moves there and the CNN reads it. Arrow keys work too.",
        "keys": "Keyboard: <b>space</b> play, <b>← →</b> step by step.",
        "scanning": "The CNN is reading the 64 regions of the photo…",
        "replay": "Replay the trajectory", "play": "Play", "pause": "Pause", "restart": "Restart",
        "searching": "The agent is looking for its frame…", "step": "step", "frame": "frame",
        "of_image": "of the image", "film": "What the CNN saw at each step",
        "cnn_alone": "CNN alone, full image", "with_agent": "With the agent, chosen frame",
        "changed": "The agent changed the CNN's answer.",
        "same": "The frame moved; the answer stays the same.",
        "kept": "The agent keeps the full image: same answer as the CNN alone.",
        "replay_decision": "Replay the decision", "reading_img": "the agent reads the image…",
        "single_hint": "The trained agent selects on its very first step, so its episode is one step long. To watch "
                       "the frame move, pick “random agent” above, or open the region map.",
        "to_map": "Open the region map",
        "probs": "Probability per class", "probs_note": "solid bar: current frame · tick: full image",
        "actions": ["up", "down", "left", "right", "tighten", "select"],
        "graph": ["Intel photo\\n150 × 150", "Frame\\ncropped, 224 × 224", "Frozen CNN\\nResNet18",
                  "6 probabilities\\n+ 512 features", "REINFORCE agent\\nπ(a | s)", "Reward\\n(training only)", "state"],
        "loop_hint": "Hover or click a block for details. The yellow dot follows one episode step.",
        "loop_action": "action", "loop_state": "state",
        "loop_nodes": {
            "photo": {"label": ("Intel photo", "150 × 150"), "body": "A test image never seen in training. The label is never shown to the agent."},
            "frame": {"label": ("Frame", "cropped to 224 × 224"), "body": "The area the agent looks at, and its state: the frame image at 224 × 224, nothing else (brief 5.4). It starts as the whole image; each action moves it by 10% or tightens it by 15%."},
            "cnn": {"label": ("Frozen CNN", "fine-tuned ResNet18"), "body": "Classifies the frame into 6 classes. Its probabilities give the reward and, when the agent selects, the final prediction. It no longer learns."},
            "agent": {"label": ("REINFORCE agent", "π(a | s)"), "body": "A small CNN that looks at the frame image (224 × 224) and picks the next action: move, tighten or select. It learns by policy gradient."},
            "frame_back": {"label": ("", ""), "body": ""},
            "reward": {"label": ("Reward", "training only"), "body": "+1 if the agent fixes a CNN error, −1 if it creates one, 0 otherwise, plus the confidence gain minus 0.01 per move."}},
        "pipeline": "The loop", "mdp": "The problem as an MDP",
        "mdp_rows": [
            ("Episode", "one photo; the frame starts on the whole image"),
            ("State", "the frame image resized to 224 × 224 × 3, nothing else (project brief 5.4)"),
            ("Actions", "up, down, left, right (10% of the frame), tighten (−15%), select"),
            ("Reward", "confidence gain − 0.01 per move, then +1 if the agent fixes the CNN, −1 if it misleads it, "
                       "0 otherwise"),
            ("End", "select, or 10 steps (termination criteria A, B and C tested)"),
            ("Policy", "small CNN (3 convolutions) → 256 → 6 + softmax, trained with REINFORCE")],
        "reinforce": "REINFORCE in two lines",
        "reinforce_txt": "Whole episodes are played with the current policy, then actions followed by a good return "
                         "become more likely. A moving-average baseline and return normalisation reduce variance; an "
                         "entropy bonus keeps exploring.",
        "why": "Why a cache",
        "why_txt": "Possible frames sit on a grid: 217 per image. The CNN computes them all once on GPU, so an "
                   "environment step becomes a table lookup, about 570 times faster.",
        "answer_title": "The answer, on the 3,000 test photos",
        "answer": "No, not on these images. The agent, which only sees the frame image, learns to select the full "
                  "image: it fixes none of the CNN's errors and adds none. Only criterion C changes a prediction, "
                  "for the worse.",
        "ledger": [("CNN alone", "accuracy on the full image"), ("CNN + agent", "reference configuration"),
                   ("Difference", "in points"), ("Errors fixed", "out of 3,000"), ("Errors added", "out of 3,000")],
        "why_title": "Why the agent keeps the full image",
        "why_body": "For 99.3% of photos, at least one of the 217 frames is classified correctly: the potential is there. "
                    "But no rule based on the CNN's outputs can find it, and even a model trained with the labels stays "
                    "below the CNN alone. The photos are 150 × 150 pixels: cropping adds no detail, it only removes "
                    "context.",
        "strategies": {"cnn": "CNN alone, full image", "oracle": "Oracle: a correct frame exists (cheating)",
                       "best": "Always the most confident frame", "mean": "Mean of the 217 frames",
                       "zoom": "Zoom only when the CNN hesitates", "probe": "Supervised model picking the frame"},
        "points": "point(s) vs the CNN alone",
        "strategy_desc": {
            "oracle": "For each photo, we check whether at least one of the 217 frames is classified correctly. You need "
                      "the right answer to pick it: an upper bound, not a method.",
            "cnn": "The fine-tuned ResNet18 sees the whole photo. This is the baseline to beat.",
            "probe": "A network trained with the labels learns to spot correctly classified frames. It has far more "
                     "information than the agent, yet stays below the CNN alone.",
            "zoom": "When the CNN hesitates (confidence below a threshold), take the most confident frame. Best threshold "
                    "shown: it still does not beat the CNN alone.",
            "mean": "Average the probabilities of the 217 frames. Small, less reliable frames pull the score down.",
            "best": "Always keep the frame where the CNN is most confident. Tight frames are often confident… and "
                    "wrong."},
        "acc_axis": "test accuracy",
        "figures": "Report figures", "figure_pick": "Figure",
        "no_results": "Results appear here once the notebook has run (docs/ folder).",
        "exp_title": "26 experiments, one parameter changed at a time", "family": "Family",
        "families": {"all": "All", "m3": "Agent", "m2": "Environment"},
        "exp_cols": ["Experiment", "CNN accuracy", "Agent accuracy", "Difference", "Mean steps", "Fixed", "Added"],
        "curves": "Learning curves", "metric": "Metric",
        "metrics": {"mean_reward": "mean reward", "val_accuracy": "validation accuracy",
                    "entropy": "policy entropy", "mean_steps": "steps per episode", "loss": "loss"},
        "no_logs": "Curves appear once the notebook has run (docs/logs/).",
        "team_title": "Who does what", "cols": ["Part", "Role", "Content", "Files"],
        "team_rows": [
            ("M1", "Data and classifier", "Intel loading, train / rl / val / test split, ResNet18 fine-tuning, baseline, "
             "cache of the 217 frames", "data.py, classifier.py"),
            ("M2", "Gymnasium environment", "Frame and actions, 4 rewards, state, termination A / B / C, loading modes, "
             "tests, environment experiments", "env.py, tests/test_env.py, configs/m2_*"),
            ("M3", "REINFORCE agent", "MLP and CNN policies, REINFORCE loop, baseline, entropy, validation, pipeline, "
             "agent experiments", "agent.py, run.py, configs/m3_*, tools/"),
            ("M4", "Evaluation and synthesis", "Metrics, confusion matrices, figures, summary table",
             "evaluate.py, plots.py")],
        "stack": "Tools", "links": "Links", "code": "Source code on GitHub", "report": "Report (PDF, French)", "data": "Dataset on Kaggle",
    },
}

# Deux thèmes : « terrain de nuit » (sombre) et « lichen » (clair). Le jaune des repères de mise au point est l'accent.
PALETTES = {
    "dark": {"bg": "#0F1A1F", "surface": "#15242A", "line": "#2A3C42", "ink": "#E4ECEA", "muted": "#8EA29F",
             "focus": "#F2C14E", "focus_ink": "#1A1405", "spruce": "#5FB3A1", "good": "#7CCB8A", "bad": "#EE8A73"},
    "light": {"bg": "#ECF1EF", "surface": "#FFFFFF", "line": "#C9D5D1", "ink": "#122226", "muted": "#566A67",
              "focus": "#B87F00", "focus_ink": "#FFFFFF", "spruce": "#1F6B5E", "good": "#2E7D45", "bad": "#B5452B"},
}


# ---------------------------------------------------------------------------
# Logique (testable sans Streamlit)
# ---------------------------------------------------------------------------
def ensure_model(kind: str) -> str | None:
    """Chemin local du modèle ; le télécharge si une URL est configurée et qu'il manque."""
    path, env_var = MODELS[kind]
    if not os.path.exists(path) and os.environ.get(env_var):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(os.environ[env_var], path)
    return path if os.path.exists(path) else None


def prepare_image(image) -> np.ndarray:
    """PIL.Image ou tableau -> uint8 (150, 150, 3), comme les images d'Intel."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    return np.asarray(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)


def run_agent_on_image(image: np.ndarray, clf, agent, max_steps: int = 10, grid: WindowGrid | None = None,
                       random_seed: int | None = None):
    """Joue l'agent (mode greedy) sur une image, sans label. Renvoie la trajectoire pas à pas.

    Chaque élément : {"window", "box", "probs", "action"} ; le premier est l'image entière.
    Avec random_seed, les actions sont tirées au hasard (agent de comparaison, sans politique).
    """
    grid = grid or WindowGrid()
    rng = np.random.default_rng(random_seed) if random_seed is not None else None
    # même observation qu'à l'entraînement : déduite de la taille d'entrée de la politique
    example = getattr(agent, "_obs_example", None)
    image_state = example is not None and not isinstance(example, dict) and np.asarray(example).ndim == 3
    obs_dim = int(np.asarray(example).size) if example is not None and not isinstance(example, dict) else 512
    w, traj, full = 0, [], None
    for t in range(max_steps + 1):
        crop = crop_resize(image, grid.pixel_box(w, image.shape[1], image.shape[0]))
        probs, feats = (clf.predict_both(crop[None]) if hasattr(clf, "predict_both")
                        else (clf.predict_proba(crop[None]), clf.features(crop[None])))
        full = probs[0] if full is None else full
        step = {"window": w, "box": [float(v) for v in grid.coords[w]], "probs": probs[0], "action": None}
        traj.append(step)
        if t == max_steps:
            break
        if rng is not None:
            # au hasard, mais on ne valide pas avant 3 pas pour que le cadre bouge vraiment
            action = int(rng.integers(len(grid.actions) - (1 if t < 3 else 0)))
        else:
            obs = feats[0]
            if image_state:                             # obs_mode="image" (référence, sujet 5.4)
                obs = crop
            elif obs_dim == OBS_FP_DIM:                 # obs_mode="features_probs"
                obs = np.concatenate([feats[0], probs[0], full, grid.coords[w], [t / 10]]).astype(np.float32)
            action = int(agent.act(obs, greedy=True))
        step["action"] = action
        if action == SELECT:
            break
        w = int(grid.next[w, action])
    return traj


def _hex(h: str, a: int = 255):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (a,)


def render_viewfinder(image: np.ndarray, traj, upto: int, grid: WindowGrid, c: dict, size: int = 560):
    """La photo vue dans un viseur : grille des tiers, cadres précédents en pointillé, cadre courant en repères
    de mise au point (coins), extérieur du cadre assombri."""
    from PIL import Image, ImageDraw

    s = size / image.shape[1]
    big = Image.fromarray(image).resize((size, size), Image.LANCZOS).convert("RGBA")
    x0, y0, bw, bh = [v * s for v in grid.pixel_box(traj[upto]["window"], image.shape[1], image.shape[0])]
    box = [x0, y0, x0 + bw, y0 + bh]

    shade = Image.new("RGBA", big.size, (8, 14, 16, 120))
    ImageDraw.Draw(shade).rectangle(box, fill=(0, 0, 0, 0))
    out = Image.alpha_composite(big, shade)
    d = ImageDraw.Draw(out)

    for k in (1, 2):                                       # grille des tiers, discrète
        p = size * k / 3
        d.line([(p, 0), (p, size)], fill=(255, 255, 255, 38), width=1)
        d.line([(0, p), (size, p)], fill=(255, 255, 255, 38), width=1)

    for st in traj[max(0, upto - 3):upto]:                 # les 3 derniers cadres visités, en pointillé
        a, b, w, h = [v * s for v in grid.pixel_box(st["window"], image.shape[1], image.shape[0])]
        for edge in ([(a, b), (a + w, b)], [(a + w, b), (a + w, b + h)], [(a + w, b + h), (a, b + h)], [(a, b + h), (a, b)]):
            (ax, ay), (bx, by) = edge
            n = int(max(abs(bx - ax), abs(by - ay)) // 9) or 1
            for i in range(0, n, 2):
                d.line([(ax + (bx - ax) * i / n, ay + (by - ay) * i / n),
                        (ax + (bx - ax) * (i + 1) / n, ay + (by - ay) * (i + 1) / n)], fill=(255, 255, 255, 150), width=2)

    L, wd, col = max(18, bw * 0.12), 5, _hex(c["focus"])  # repères de mise au point du cadre courant
    x1, y1 = box[2] - 1, box[3] - 1
    for (px, py, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([(px, py), (px + dx * L, py)], fill=col, width=wd)
        d.line([(px, py), (px, py + dy * L)], fill=col, width=wd)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    d.line([(cx - 7, cy), (cx + 7, cy)], fill=col, width=2)
    d.line([(cx, cy - 7), (cx, cy + 7)], fill=col, width=2)
    return out.convert("RGB")


def to_data_uri(img, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, format=fmt, quality=90)
    else:
        img.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def img_tag(img, cls: str = "", fmt: str = "PNG") -> str:
    """Balise <img> en data URI : rendu immédiat, sans passer par le serveur de médias de Streamlit."""
    from PIL import Image

    if isinstance(img, str):
        uri = "data:image/png;base64," + base64.b64encode(open(img, "rb").read()).decode()
    else:
        pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img, dtype=np.uint8))
        uri = to_data_uri(pil, fmt)
    return f"<img src='{uri}' class='{cls}' alt=''>"


def load_results():
    path = "docs/results/resume.json"
    return json.load(open(path)) if os.path.exists(path) else None


def parse_potential(path: str = "docs/results/analyse_potentiel.txt") -> dict | None:
    """Chiffres du test lus dans la sortie de tools/analyze_cache.py et tools/reranker_probe.py."""
    if not os.path.exists(path):
        return None
    text = open(path, encoding="utf-8").read()
    parts = text.split("=== test")
    if len(parts) < 2:
        return None
    test = parts[1]
    num = lambda pat, s=test: float(re.search(pat, s).group(1))  # noqa: E731
    try:
        out = {"cnn": num(r"CNN seul \(image entière\)\s*:\s*([\d.]+)"),
               "oracle": num(r"Oracle[^:]*:\s*([\d.]+)"),
               "best": num(r"plus confiante, toujours\s*:\s*([\d.]+)"),
               "mean": num(r"Moyenne des 217 fenêtres\s*:\s*([\d.]+)"),
               "zoom": max(float(v) for v in re.findall(r"zoom confiant ([\d.]+)", test))}
        probe = parts[-1] if "marge" in parts[-1] else ""
        vals = [float(v) for v in re.findall(r"marge [\d.]+ : accuracy ([\d.]+)", probe)]
        if vals:
            out["probe"] = max(vals)
        return out
    except (AttributeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Composants HTML animés (iframe Streamlit)
# ---------------------------------------------------------------------------
PLAYER_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Public+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--bg:__BG__;--surface:__SURFACE__;--line:__LINE__;--ink:__INK__;--muted:__MUTED__;--focus:__FOCUS__;--focus-ink:__FOCUSINK__;--spruce:__SPRUCE__;--ease:cubic-bezier(.65,0,.35,1)}
*{box-sizing:border-box}html,body{margin:0;background:transparent;color:var(--ink);font-family:'Public Sans',sans-serif;font-variant-numeric:tabular-nums}
.wrap{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);gap:34px;align-items:start}
@media(max-width:820px){.wrap{grid-template-columns:1fr}.reading{border-left:none!important;padding-left:0!important}}
/* sélecteur de mode */
.modes{display:inline-flex;border:1px solid var(--line);border-radius:6px;padding:3px;gap:3px;margin-bottom:12px;background:var(--surface)}
.modes button{border:0;background:transparent;color:var(--muted);font:600 13px 'Public Sans';padding:8px 14px;border-radius:4px;cursor:pointer;transition:background .25s,color .25s}
.modes button[aria-pressed=true]{background:var(--focus);color:var(--focus-ink)}
.modes button:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
/* viseur */
.vf{background:#050909;border-radius:8px;padding:14px;position:relative;box-shadow:0 18px 40px -24px rgba(0,0,0,.7)}
.stage{position:relative;width:100%;aspect-ratio:1;overflow:hidden;border-radius:3px;background:#000;cursor:crosshair}
.stage img{width:100%;height:100%;display:block;object-fit:cover;transition:transform .9s var(--ease)}
.stage.zoom img{transform:scale(1.04)}
.thirds{position:absolute;inset:0;pointer-events:none;background:
 linear-gradient(to right,transparent 33.2%,rgba(255,255,255,.15) 33.2%,rgba(255,255,255,.15) 33.4%,transparent 33.4%,transparent 66.5%,rgba(255,255,255,.15) 66.5%,rgba(255,255,255,.15) 66.7%,transparent 66.7%),
 linear-gradient(to bottom,transparent 33.2%,rgba(255,255,255,.15) 33.2%,rgba(255,255,255,.15) 33.4%,transparent 33.4%,transparent 66.5%,rgba(255,255,255,.15) 66.5%,rgba(255,255,255,.15) 66.7%,transparent 66.7%)}
.scanline{position:absolute;left:0;right:0;height:2px;top:-4px;background:linear-gradient(90deg,transparent,var(--focus),transparent);opacity:0;pointer-events:none}
.scanning .scanline{animation:scan 1.6s linear infinite;opacity:.9}
@keyframes scan{from{top:-2%}to{top:101%}}
.frame{position:absolute;box-shadow:0 0 0 9999px rgba(6,12,14,.55);transition:left .6s var(--ease),top .6s var(--ease),width .6s var(--ease),height .6s var(--ease);pointer-events:none}
.frame i{position:absolute;width:16%;height:16%;min-width:16px;min-height:16px;border:0 solid var(--focus)}
.frame i:nth-child(1){left:0;top:0;border-width:4px 0 0 4px}.frame i:nth-child(2){right:0;top:0;border-width:4px 4px 0 0}
.frame i:nth-child(3){left:0;bottom:0;border-width:0 0 4px 4px}.frame i:nth-child(4){right:0;bottom:0;border-width:0 4px 4px 0}
.frame b{position:absolute;left:50%;top:50%;width:14px;height:14px;transform:translate(-50%,-50%)}
.frame b:before,.frame b:after{content:"";position:absolute;background:var(--focus)}
.frame b:before{left:0;right:0;top:6px;height:2px}.frame b:after{top:0;bottom:0;left:6px;width:2px}
.frame .tag{position:absolute;left:-4px;top:-30px;background:var(--focus);color:var(--focus-ink);font:700 12px 'Public Sans';padding:3px 8px;border-radius:3px;white-space:nowrap;transition:opacity .3s}
.frame.lock{animation:lock .9s cubic-bezier(.2,.8,.2,1)}
@keyframes lock{0%{transform:scale(1.25);opacity:0}55%{transform:scale(.96);opacity:1}75%{transform:scale(1.02)}100%{transform:scale(1)}}
.ghost{position:absolute;border:2px dashed rgba(255,255,255,.5);pointer-events:none;animation:fade .5s}
@keyframes fade{from{opacity:0}}
.heat{position:absolute;inset:0;pointer-events:none}
.heat div{position:absolute;opacity:0;transition:opacity .35s;mix-blend-mode:normal}
.heat div.on{opacity:.9}
.hud{display:flex;justify-content:space-between;gap:10px;font-size:13px;color:#CFDAD7;padding:10px 2px 0}
.hud .rec{color:#F2C14E;font-weight:600}.hud .rec:before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:#F2C14E;margin-right:6px;vertical-align:1px}
.busy .hud .rec:before{animation:blink 1s steps(2,start) infinite}@keyframes blink{to{visibility:hidden}}
.controls{display:flex;align-items:center;gap:10px;margin-top:12px}
button.ctl{font:600 13px 'Public Sans',sans-serif;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:8px 13px;cursor:pointer;transition:border-color .2s,transform .1s}
button.ctl:hover,button.ctl:focus-visible{border-color:var(--focus);outline:none}button.ctl:active{transform:scale(.97)}
button.primary{background:var(--focus);color:var(--focus-ink);border-color:var(--focus)}
input[type=range]{flex:1;accent-color:var(--focus);cursor:pointer}
.speed{font-size:12px;color:var(--muted);white-space:nowrap}
.film{display:flex;gap:8px;overflow-x:auto;margin-top:12px;padding-bottom:4px;scroll-behavior:smooth}
.film button{padding:0;border:2px solid transparent;background:none;flex:0 0 70px;text-align:center;color:var(--muted);cursor:pointer;border-radius:4px;transition:border-color .25s,transform .2s}
.film button:hover{transform:translateY(-2px)}
.film button img{width:66px;height:66px;object-fit:cover;display:block;border-radius:3px}
.film button span{font:500 11px 'Public Sans';display:block;margin:3px 0 2px}
.film button.cur{border-color:var(--focus)}.film button.cur span{color:var(--ink)}
.label{font-size:13px;color:var(--muted);margin:16px 0 0}
.mapgrid{display:grid;grid-template-columns:minmax(0,230px) minmax(0,1fr);gap:20px;align-items:start}
.map{display:grid;grid-template-columns:repeat(8,1fr);gap:3px;margin-top:12px}
.map button{aspect-ratio:1;border:0;border-radius:3px;cursor:pointer;opacity:.12;transform:scale(.6);transition:opacity .35s,transform .35s var(--ease),outline-color .2s;outline:2px solid transparent;outline-offset:1px}
.map button.on{opacity:1;transform:scale(1)}.map button.sel{outline-color:var(--ink)}
.map button:focus-visible{outline-color:var(--focus)}
.mix{display:flex;height:12px;border-radius:3px;overflow:hidden;margin-top:12px;background:var(--line)}
.mix span{height:100%;transition:width .6s var(--ease)}
.mixlegend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--muted);margin-top:8px}
.mixlegend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:0}
.hint{font-size:12.5px;color:var(--muted);margin-top:10px;line-height:1.5}
.hidden{display:none!important}
.single{margin-top:12px;padding:10px 12px;border-left:3px solid var(--focus);background:var(--surface);border-radius:0 4px 4px 0;font-size:13.5px;line-height:1.45}
.single p{margin:0 0 8px}
.bar .fill{transition:width .9s cubic-bezier(.2,.8,.2,1)}
.chips span.pulse{animation:pulse 1.1s ease-in-out 2}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 transparent}50%{box-shadow:0 0 0 4px var(--focus)}}
/* lecture */
.reading{border-left:2px solid var(--line);padding-left:24px}
.duel{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.duel>div{padding:14px 4px 14px 0}.duel>div+div{padding-left:16px;border-left:1px solid var(--line)}
.who{font-size:13px;color:var(--muted)}
.cls{font:800 30px/1.1 'Bricolage Grotesque',sans-serif;margin-top:4px;display:flex;align-items:center;gap:10px}
.cls i{width:14px;height:14px;border-radius:50%;flex:none;transition:background .4s}
.cls span{display:inline-block}.cls span.pop{animation:pop .45s cubic-bezier(.2,.9,.3,1.4)}
@keyframes pop{0%{transform:translateY(8px);opacity:0}100%{transform:none;opacity:1}}
.conf{font-size:14px;color:var(--muted);margin-top:2px}
.verdict{margin:16px 0 20px;padding:11px 14px;border-left:4px solid var(--focus);background:color-mix(in srgb,var(--focus) 11%,transparent);font-weight:600;font-size:15px;transition:background .4s,border-color .4s}
.verdict.changed{border-left-color:var(--spruce);background:color-mix(in srgb,var(--spruce) 15%,transparent)}
.ph{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:8px}
.ph b{font:700 17px 'Bricolage Grotesque',sans-serif}.ph small{color:var(--muted);font-size:12px;text-align:right}
.bar{display:grid;grid-template-columns:92px 1fr 46px;align-items:center;gap:10px;margin:8px 0;font-size:14px;border-radius:3px;cursor:default}
.track{position:relative;height:12px;border-radius:2px;background:color-mix(in srgb,var(--line) 55%,transparent)}
.fill{position:absolute;left:0;top:0;bottom:0;width:0;border-radius:2px;transition:width .6s var(--ease)}
.tick{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--ink);opacity:.8}
.pct{text-align:right;color:var(--muted)}
.bar.top span:first-child{font-weight:700}.bar:hover .fill{filter:brightness(1.15)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}
.chips span{font-size:12px;padding:3px 9px;border:1px solid var(--line);border-radius:3px;transition:border-color .3s,background .3s}
.chips span.done{background:color-mix(in srgb,var(--focus) 12%,transparent)}.chips span.now{border-color:var(--focus)}
.kbd{font-size:12px;color:var(--muted);margin-top:16px}.kbd b{border:1px solid var(--line);border-radius:3px;padding:0 5px;font-weight:600}
@media (prefers-reduced-motion:reduce){*{transition-duration:.01s!important;animation-duration:.01s!important}}
</style></head><body>
<div class="wrap" id="root">
 <div>
  <div class="modes" role="group"><button id="mTraj" aria-pressed="true">__T_MODE_TRAJ__</button><button id="mMap" aria-pressed="false">__T_MODE_MAP__</button></div>
  <div class="vf"><div class="stage" id="stage"><img src="__IMG__" alt=""><div class="heat" id="heat"></div><div class="thirds"></div><div id="ghosts"></div><div class="scanline"></div>
   <div class="frame" id="frame"><i></i><i></i><i></i><i></i><b></b><span class="tag" id="tag"></span></div></div>
   <div class="hud"><span class="rec" id="hstep"></span><span id="hsize"></span><span id="hact"></span></div></div>
  <div id="pTraj">
   <div class="controls"><button class="ctl primary" id="play"></button><button class="ctl" id="restart" title="__T_RESTART__" aria-label="__T_RESTART__">↺</button>
    <input type="range" id="scrub" min="0" value="0" aria-label="__T_REPLAY__"><button class="ctl speed" id="speed">1×</button></div>
   <div class="single hidden" id="single"><p id="singleTxt"></p><button class="ctl" id="toMap"></button></div>
   <div class="label">__T_FILM__</div><div class="film" id="film"></div>
  </div>
  <div id="pMap" class="hidden"><div class="mapgrid">
   <div class="map" id="map"></div>
   <div><div class="controls" style="margin-top:12px"><button class="ctl primary" id="rescan">__T_RESCAN__</button></div>
    <div class="speed" id="mapcount" style="margin-top:10px"></div>
    <div class="mix" id="mix"></div><div class="mixlegend" id="mixlegend"></div>
    <div class="hint">__T_MAP_HINT__</div></div>
  </div></div>
 </div>
 <div class="reading">
  <div class="duel"><div><div class="who">__T_ALONE__</div><div class="cls"><i id="c0"></i><span id="n0"></span></div><div class="conf" id="p0"></div></div>
   <div><div class="who" id="who1">__T_AGENT__</div><div class="cls"><i id="c1"></i><span id="n1"></span></div><div class="conf" id="p1"></div></div></div>
  <div class="verdict" id="verdict"></div>
  <div class="ph"><b>__T_PROBS__</b><small>__T_NOTE__</small></div><div id="bars"></div>
  <div class="chips" id="chips"></div>
  <div class="kbd">__T_KEYS__</div>
 </div>
</div>
<script>
const D=__DATA__;const S=D.steps,N=S.length,M=D.map;let k=0,timer=null,mode='traj',speed=1,mapTimer=null,sel=-1;
const $=id=>document.getElementById(id),pct=v=>(100*v).toFixed(1)+'%';
const reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const argmax=a=>a.reduce((m,v,i)=>v>a[m]?i:m,0);
$('scrub').max=N-1;
$('bars').innerHTML=D.classes.map((c,i)=>`<div class="bar" id="b${i}"><span>${c}</span><div class="track"><div class="fill" style="background:${D.colors[c]}"></div><div class="tick" style="left:calc(${pct(S[0].probs[i])} - 1px)"></div></div><span class="pct">0 %</span></div>`).join('');
$('film').innerHTML=S.map((s,i)=>`<button data-k="${i}" aria-label="${D.t.step} ${i}"><img src="${s.thumb}" alt=""><span>${i} · ${D.classes[argmax(s.probs)]}</span></button>`).join('');
$('film').onclick=e=>{const b=e.target.closest('button');if(b){stop();show(+b.dataset.k)}};
$('chips').innerHTML=S.filter(s=>s.action!==null).map(s=>`<span>${D.glyphs[s.action]} ${D.actions[s.action]}</span>`).join('');
const f0=argmax(S[0].probs);$('n0').textContent=D.classes[f0];$('c0').style.background=D.colors[D.classes[f0]];$('p0').textContent=pct(S[0].probs[f0]);
function setFrame(box,tag){const fr=$('frame');Object.assign(fr.style,{left:pct(box[0]),top:pct(box[1]),width:pct(box[2]),height:pct(box[3])});$('tag').textContent=tag||'';$('tag').style.opacity=tag?1:0}
function relock(){const fr=$('frame');fr.classList.remove('lock');void fr.offsetWidth;fr.classList.add('lock')}
function reading(probs,who){const a=argmax(probs),cn=D.classes[a],n1=$('n1');
 if(n1.textContent!==cn){n1.textContent=cn;n1.classList.remove('pop');void n1.offsetWidth;n1.classList.add('pop')}
 $('c1').style.background=D.colors[cn];$('p1').textContent=pct(probs[a]);$('who1').textContent=who;
 D.classes.forEach((c,j)=>{const b=$('b'+j);b.querySelector('.fill').style.width=pct(probs[j]);b.querySelector('.pct').textContent=Math.round(100*probs[j])+' %';b.classList.toggle('top',j===a)})}
function show(i){k=i;const s=S[i];setFrame(s.box,`${D.t.step} ${i} · ${D.classes[argmax(s.probs)]}`);
 $('ghosts').innerHTML=S.slice(Math.max(0,i-3),i).map(g=>`<div class="ghost" style="left:${pct(g.box[0])};top:${pct(g.box[1])};width:${pct(g.box[2])};height:${pct(g.box[3])}"></div>`).join('');
 reading(s.probs,D.t.agent);
 $('hstep').textContent=`${D.t.step} ${i} / ${N-1}`;$('hsize').textContent=`${D.t.frame} ${Math.round(100*s.box[2])} % ${D.t.of_image}`;
 $('hact').textContent=s.action!==null?`${D.glyphs[s.action]} ${D.actions[s.action]}`:'';
 [...$('film').children].forEach((b,j)=>b.classList.toggle('cur',j===i));
 const cur=$('film').children[i];if(cur)$('film').scrollLeft=Math.max(0,cur.offsetLeft-$('film').clientWidth/2);
 [...$('chips').children].forEach((c,j)=>{c.classList.toggle('done',j<i);c.classList.toggle('now',j===i)});
 $('scrub').value=i;const changed=argmax(S[N-1].probs)!==f0,v=$('verdict');
 v.textContent=timer&&i<N-1?D.t.searching:(changed?D.t.changed:(N>1?D.t.same:D.t.kept));v.classList.toggle('changed',i===N-1&&changed)}
function playLabel(){return '▶ '+(N<2?D.t.replay_decision:D.t.play)}
function stop(){clearInterval(timer);timer=null;$('root').classList.remove('busy');$('play').textContent=playLabel();if(mode==='traj'&&N>1)show(k)}
function playSingle(){clearTimeout(window.__sg);const fr=$('frame');$('root').classList.add('busy');
 setFrame([0.12,0.12,0.76,0.76],'');$('hact').textContent=D.t.reading_img;$('verdict').textContent=D.t.searching;
 reading(S[0].probs.map(()=>0),D.t.agent);
 window.__sg=setTimeout(()=>{setFrame(S[0].box,`${D.t.step} 0 · ${D.classes[f0]}`);relock();reading(S[0].probs,D.t.agent);
  window.__sg=setTimeout(()=>{show(0);const ch=$('chips').children[0];if(ch){ch.classList.remove('pulse');void ch.offsetWidth;ch.classList.add('pulse')}
   $('root').classList.remove('busy')},reduce?0:1000)},reduce?0:700)}
function play(){if(N<2){playSingle();return}if(k>=N-1)show(0);$('root').classList.add('busy');$('play').textContent='❚❚ '+D.t.pause;show(k);
 timer=setInterval(()=>{if(k>=N-1){stop();return}show(k+1)},(reduce?300:950)/speed)}
$('play').onclick=()=>timer?stop():play();$('restart').onclick=()=>{stop();if(N<2){playSingle();return}show(0);relock();setTimeout(play,500)};
$('speed').onclick=()=>{speed=speed===1?2:speed===2?0.5:1;$('speed').textContent=speed+'×';if(timer){stop();play()}};
$('scrub').oninput=e=>{stop();show(+e.target.value)};
/* carte des régions */
const G=Math.round(Math.sqrt(M.length));
$('map').style.gridTemplateColumns=`repeat(${G},1fr)`;
$('map').innerHTML=M.map((m,i)=>`<button data-i="${i}" aria-label="${D.classes[argmax(m.probs)]} ${Math.round(100*Math.max(...m.probs))} %" style="background:${D.colors[D.classes[argmax(m.probs)]]}"></button>`).join('');
$('heat').innerHTML=M.map(m=>{const c=D.colors[D.classes[argmax(m.probs)]],cx=m.box[0]+m.box[2]/2,cy=m.box[1]+m.box[3]/2,w=0.022;return `<div style="left:${pct(cx-w/2)};top:${pct(cy-w/2)};width:${pct(w)};height:${pct(w)};background:${c};border-radius:50%;box-shadow:0 0 0 1.5px rgba(0,0,0,.45)"></div>`}).join('');
function counts(n){const c={};M.slice(0,n).forEach(m=>{const k=D.classes[argmax(m.probs)];c[k]=(c[k]||0)+1});return c}
function mix(n){const c=counts(n),tot=Math.max(1,n);$('mix').innerHTML=D.classes.map(k=>`<span style="width:${100*(c[k]||0)/tot}%;background:${D.colors[k]}"></span>`).join('');
 $('mixlegend').innerHTML=D.classes.filter(k=>c[k]).sort((a,b)=>c[b]-c[a]).map(k=>`<span><i style="background:${D.colors[k]}"></i>${k} ${c[k]}</span>`).join('');
 $('mapcount').textContent=`${n} / ${M.length} ${D.t.regions}`}
function pick(i){sel=i;const m=M[i];[...$('map').children].forEach((b,j)=>b.classList.toggle('sel',j===i));
 setFrame(m.box,`${D.classes[argmax(m.probs)]} · ${Math.round(100*Math.max(...m.probs))} %`);reading(m.probs,D.t.region);
 $('hstep').textContent=`${D.t.region_n} ${i+1} / ${M.length}`;$('hsize').textContent=`${D.t.frame} ${Math.round(100*m.box[2])} % ${D.t.of_image}`;$('hact').textContent='';
 const a=argmax(m.probs),v=$('verdict');v.textContent=a===f0?D.t.region_same:D.t.region_diff;v.classList.toggle('changed',a!==f0)}
function scan(){clearInterval(mapTimer);let n=0;const cells=[...$('map').children],dots=[...$('heat').children];
 cells.forEach(b=>b.classList.remove('on'));dots.forEach(d=>d.classList.remove('on'));$('root').classList.add('busy');$('stage').classList.add('scanning');
 mapTimer=setInterval(()=>{if(n>=M.length){clearInterval(mapTimer);$('root').classList.remove('busy');$('stage').classList.remove('scanning');pick(sel>=0?sel:0);return}
  cells[n].classList.add('on');dots[n].classList.add('on');pick(n);n++;mix(n)},reduce?10:70)}
$('map').addEventListener('mouseover',e=>{const b=e.target.closest('button');if(b&&!mapTimer_running())pick(+b.dataset.i)});
$('map').onclick=e=>{const b=e.target.closest('button');if(b){clearInterval(mapTimer);finishMap();pick(+b.dataset.i)}};
function mapTimer_running(){return $('root').classList.contains('busy')}
function finishMap(){[...$('map').children].forEach(b=>b.classList.add('on'));[...$('heat').children].forEach(d=>d.classList.add('on'));$('root').classList.remove('busy');$('stage').classList.remove('scanning');mix(M.length)}
$('rescan').onclick=()=>{sel=-1;scan()};
function setMode(m){mode=m;$('mTraj').setAttribute('aria-pressed',m==='traj');$('mMap').setAttribute('aria-pressed',m==='map');
 $('pTraj').classList.toggle('hidden',m!=='traj');$('pMap').classList.toggle('hidden',m!=='map');$('chips').classList.toggle('hidden',m!=='traj');
 $('heat').classList.toggle('hidden',m!=='map');$('ghosts').classList.toggle('hidden',m!=='traj');
 if(m==='map'){clearInterval(timer);timer=null;$('play').textContent=playLabel();scan()}else{clearInterval(mapTimer);finishMap();$('root').classList.remove('busy');$('stage').classList.remove('scanning');relock();show(N-1)}}
$('mTraj').onclick=()=>setMode('traj');$('mMap').onclick=()=>setMode('map');
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;
 if(mode==='traj'){if(e.key===' '){e.preventDefault();timer?stop():play()}if(e.key==='ArrowRight'){stop();show(Math.min(N-1,k+1))}if(e.key==='ArrowLeft'){stop();show(Math.max(0,k-1))}}
 else{const i=sel<0?0:sel;if(e.key==='ArrowRight')pick(Math.min(M.length-1,i+1));if(e.key==='ArrowLeft')pick(Math.max(0,i-1));if(e.key==='ArrowDown')pick(Math.min(M.length-1,i+G));if(e.key==='ArrowUp')pick(Math.max(0,i-G))}});
/* ouverture : mise au point, puis lecture ; si l'agent valide tout de suite, on enchaîne sur le scan des régions */
$('heat').classList.add('hidden');$('play').textContent=playLabel();$('stage').classList.add('zoom');
if(N<2){$('single').classList.remove('hidden');$('singleTxt').textContent=D.t.single_hint;$('toMap').textContent=D.t.to_map+' →';
 $('toMap').onclick=()=>setMode('map');if(!M.length)$('toMap').classList.add('hidden');$('scrub').disabled=true;$('speed').classList.add('hidden')}
setFrame([0.08,0.08,0.84,0.84],'');show(0);relock();
setTimeout(()=>{$('stage').classList.remove('zoom');if(N>1)play();else{playSingle();if(M.length&&D.autoscan)setTimeout(()=>{if(mode==='traj')setMode('map')},2600)}},reduce?0:700);
</script></body></html>"""


def viewfinder_player(image: np.ndarray, traj, grid: WindowGrid, t: dict, c: dict, region_probs=None,
                      autoscan: bool = True) -> str:
    """Viseur animé : trajectoire de l'agent (lecture, pause, vitesse, curseur, pellicule, clavier) et carte des
    régions (le CNN lit chaque cadre de la grille ; survol = le cadre s'y place). Tout tourne dans le navigateur."""
    from PIL import Image

    big = Image.fromarray(image).resize((640, 640), Image.LANCZOS)
    steps = []
    for s in traj:
        crop = crop_resize(image, grid.pixel_box(s["window"], image.shape[1], image.shape[0]))
        steps.append({"box": [round(float(v), 4) for v in s["box"]], "probs": [round(float(p), 4) for p in s["probs"]],
                      "action": s["action"], "thumb": to_data_uri(Image.fromarray(crop).resize((96, 96)), "JPEG")})
    regions = []
    if region_probs is not None:
        for w, p in zip(region_windows(grid), region_probs):
            regions.append({"box": [round(float(v), 4) for v in grid.coords[w]], "probs": [round(float(x), 4) for x in p]})
    data = {"steps": steps, "map": regions, "autoscan": autoscan, "classes": list(CLASSES), "colors": CLASS_COLORS,
            "glyphs": ACTION_GLYPHS, "actions": t["actions"],
            "t": {k: t[k] for k in ("step", "frame", "of_image", "changed", "same", "kept", "play", "pause", "searching",
                                    "agent", "region", "region_n", "regions", "region_same", "region_diff",
                                    "replay_decision", "reading_img", "single_hint", "to_map")}}
    html = PLAYER_HTML
    for key, val in {"__BG__": c["bg"], "__SURFACE__": c["surface"], "__LINE__": c["line"], "__INK__": c["ink"],
                     "__MUTED__": c["muted"], "__FOCUS__": c["focus"], "__FOCUSINK__": c["focus_ink"],
                     "__SPRUCE__": c["spruce"], "__IMG__": to_data_uri(big, "JPEG"), "__T_RESTART__": t["restart"],
                     "__T_REPLAY__": t["replay"], "__T_FILM__": t["film"], "__T_ALONE__": t["cnn_alone"],
                     "__T_AGENT__": t["with_agent"], "__T_PROBS__": t["probs"], "__T_NOTE__": t["probs_note"],
                     "__T_MODE_TRAJ__": t["mode_traj"], "__T_MODE_MAP__": t["mode_map"], "__T_RESCAN__": t["rescan"],
                     "__T_MAP_HINT__": t["map_hint"], "__T_KEYS__": t["keys"]}.items():
        html = html.replace(key, val)
    return html.replace("__DATA__", json.dumps(data, ensure_ascii=False))


def region_windows(grid: WindowGrid) -> list[int]:
    """Les 64 cadres de taille 61 % : une grille 8 × 8 de positions, ordonnée ligne par ligne."""
    coords = np.asarray(grid.coords)
    sizes = sorted(set(np.round(coords[:, 2], 3)))
    level = sizes[1] if len(sizes) > 1 else sizes[0]
    idx = [i for i in range(len(coords)) if round(float(coords[i, 2]), 3) == level]
    return sorted(idx, key=lambda i: (round(float(coords[i, 1]), 3), round(float(coords[i, 0]), 3)))


def region_scan(image: np.ndarray, clf, grid: WindowGrid) -> np.ndarray:
    """Probabilités du CNN pour chaque cadre de region_windows (un seul passage en batch)."""
    crops = np.stack([crop_resize(image, grid.pixel_box(w, image.shape[1], image.shape[0])) for w in region_windows(grid)])
    return clf.predict_proba(crops)


LOOP_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700&family=Public+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--surface:__SURFACE__;--line:__LINE__;--ink:__INK__;--muted:__MUTED__;--focus:__FOCUS__;--focus-ink:__FOCUSINK__}
html,body{margin:0;background:transparent;color:var(--ink);font-family:'Public Sans',sans-serif}
.wrap{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:30px;align-items:center}
@media(max-width:760px){.wrap{grid-template-columns:1fr}}
svg{width:100%;height:auto;display:block;overflow:visible}
.node rect{fill:var(--surface);stroke:var(--line);stroke-width:1.5;rx:4;transition:stroke .25s,fill .25s}
.node text{fill:var(--ink);font:600 13px 'Public Sans',sans-serif;text-anchor:middle;pointer-events:none}
.node text.sub{fill:var(--muted);font-weight:400;font-size:11.5px}
.node{cursor:pointer;outline:none}.node:hover rect,.node:focus-visible rect{stroke:var(--focus)}
.node.on rect{stroke:var(--focus);stroke-width:2.5}
.node.agent rect{fill:var(--focus);stroke:var(--focus)}.node.agent text{fill:var(--focus-ink)}
.edge{fill:none;stroke:var(--muted);stroke-width:1.6;opacity:.7}
.edge.act{stroke:var(--focus);opacity:1}.edge.dash{stroke-dasharray:5 4}
.pulse{fill:var(--focus)}
.panel{border-left:4px solid var(--focus);padding:4px 0 4px 18px;min-height:130px}
.panel h4{font:700 22px 'Bricolage Grotesque',sans-serif;margin:0 0 8px}
.panel p{margin:0;line-height:1.55;color:var(--ink);max-width:46ch}
.panel small{display:block;color:var(--muted);margin-top:12px;font-size:12.5px}
@media (prefers-reduced-motion:reduce){.pulse{display:none}}
</style></head><body><div class="wrap">
<svg viewBox="0 0 720 330" role="img" aria-label="__TITLE__">
 <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="__MUTED__"/></marker>
 <marker id="arf" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="__FOCUS__"/></marker></defs>
 <path class="edge" d="M140,70 L216,70" marker-end="url(#ar)"/>
 <path class="edge" d="M380,70 L456,70" marker-end="url(#ar)"/>
 <path class="edge" d="M360,100 C380,150 430,186 476,194" marker-end="url(#ar)"/>
 <path class="edge dash" d="M660,85 L700,85 L700,293 L614,293" marker-end="url(#ar)"/>
 <path class="edge dash" d="M560,268 L560,244" marker-end="url(#ar)"/>
 <path class="edge act" d="M480,226 C370,236 285,185 292,104" marker-end="url(#arf)"/>
 <path id="loop" d="M75,70 L300,70 L360,100 C380,150 430,186 476,194 L480,226 C370,236 285,185 292,104" fill="none" stroke="none"/>
 <circle class="pulse" r="6"><animateMotion dur="5s" repeatCount="indefinite"><mpath href="#loop"/></animateMotion></circle>
 __NODES__
 <text x="318" y="236" fill="__FOCUS__" font-size="12" font-weight="600" text-anchor="middle" font-family="Public Sans">__ACTION__</text>
 <text x="440" y="150" fill="__MUTED__" font-size="12" font-weight="600" text-anchor="middle" font-family="Public Sans">__STATE__</text>
</svg>
<div class="panel" id="panel" aria-live="polite"></div></div>
<script>
const N=__DATA__;const P=document.getElementById('panel');
function pick(i){document.querySelectorAll('.node').forEach((n,j)=>n.classList.toggle('on',j===i));
 P.innerHTML=`<h4>${N.nodes[i].title}</h4><p>${N.nodes[i].body}</p><small>${N.hint}</small>`}
document.querySelectorAll('.node').forEach((n,i)=>{n.addEventListener('click',()=>pick(i));n.addEventListener('mouseenter',()=>pick(i));
 n.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick(i)}})});
pick(N.start);
</script></body></html>"""

def loop_diagram(t: dict, c: dict) -> str:
    """Schéma de la boucle agent ↔ environnement : un point lumineux suit le trajet, chaque bloc s'explique au survol."""
    nodes = t["loop_nodes"]
    order = ["photo", "frame", "cnn", "agent", "frame_back", "reward"]
    svg = []
    boxes = {"photo": (10, 40, 130, 60), "frame": (220, 40, 160, 60), "cnn": (460, 40, 200, 60),
             "agent": (480, 180, 160, 60), "frame_back": None, "reward": (470, 268, 180, 50)}
    shown = [k for k in order if boxes[k]]
    for i, k in enumerate(shown):
        x, y, w, h = boxes[k]
        title, sub = nodes[k]["label"]
        cls = "node agent" if k == "agent" else "node"
        svg.append(f"<g class='{cls}' tabindex='0' role='button' aria-label='{title}'><rect x='{x}' y='{y}' width='{w}' "
                   f"height='{h}' rx='4'/><text x='{x + w / 2}' y='{y + h / 2 - 3}'>{title}</text>"
                   f"<text class='sub' x='{x + w / 2}' y='{y + h / 2 + 14}'>{sub}</text></g>")
    data = {"nodes": [{"title": nodes[k]["label"][0], "body": nodes[k]["body"]} for k in shown],
            "hint": t["loop_hint"], "start": shown.index("agent")}
    html = LOOP_HTML
    for key, val in {"__SURFACE__": c["surface"], "__LINE__": c["line"], "__INK__": c["ink"], "__MUTED__": c["muted"],
                     "__FOCUS__": c["focus"], "__FOCUSINK__": c["focus_ink"], "__TITLE__": t["pipeline"],
                     "__ACTION__": t["loop_action"], "__STATE__": t["loop_state"], "__NODES__": "".join(svg)}.items():
        html = html.replace(key, val)
    return html.replace("__DATA__", json.dumps(data, ensure_ascii=False))


RESULTS_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=Public+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--surface:__SURFACE__;--line:__LINE__;--ink:__INK__;--muted:__MUTED__;--focus:__FOCUS__;--spruce:__SPRUCE__;--ease:cubic-bezier(.65,0,.35,1)}
*{box-sizing:border-box}html,body{margin:0;background:transparent;color:var(--ink);font-family:'Public Sans',sans-serif;font-variant-numeric:tabular-nums}
.answer{font:700 clamp(22px,2.6vw,31px)/1.25 'Bricolage Grotesque',sans-serif;max-width:30ch;margin:0 0 22px}
.ledger{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));border-top:2px solid var(--ink);border-bottom:1px solid var(--line)}
@media(max-width:760px){.ledger{grid-template-columns:repeat(2,1fr)}.split{grid-template-columns:1fr!important}}
.ledger>div{padding:16px 14px 16px 0}.ledger>div+div{padding-left:14px;border-left:1px solid var(--line)}
.v{font:800 32px 'Bricolage Grotesque',sans-serif}.k{font-weight:600;margin-top:2px}.s{color:var(--muted);font-size:13px}
h3{font:700 24px 'Bricolage Grotesque',sans-serif;margin:34px 0 14px}
.split{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:34px;align-items:start}
.row{display:grid;grid-template-columns:230px 1fr 84px;gap:12px;align-items:center;padding:7px 6px;border-radius:4px;cursor:pointer;transition:background .2s}
.row:hover,.row.sel{background:color-mix(in srgb,var(--focus) 10%,transparent)}
.row .name{font-size:14px}.row .val{text-align:right;font-weight:600;white-space:nowrap}
.track{position:relative;height:20px}
.fill{position:absolute;left:0;top:0;bottom:0;width:0;border-radius:2px;transition:width 1.1s var(--ease)}
.ref{position:absolute;top:-6px;bottom:-6px;width:2px;border-left:2px dashed var(--focus);pointer-events:none}
.axis{display:grid;grid-template-columns:230px 1fr 84px;gap:12px;padding:0 6px;font-size:12px;color:var(--muted)}
.axis div{display:flex;justify-content:space-between}
.detail{border-left:4px solid var(--focus);padding:6px 0 6px 18px;min-height:150px}
.detail b{font:700 19px 'Bricolage Grotesque',sans-serif;display:block;margin-bottom:6px}
.detail p{margin:0;line-height:1.55;max-width:46ch}
.detail .delta{display:inline-block;margin-top:10px;font-weight:700;padding:2px 8px;border-radius:3px}
.pos{color:#1d6b3a;background:#bfe5c9}.neg{color:#7a2a17;background:#f3c9bd}.zero{color:var(--ink);background:color-mix(in srgb,var(--focus) 25%,transparent)}
.why{margin-top:18px;line-height:1.6;max-width:68ch;color:var(--ink)}
@media (prefers-reduced-motion:reduce){*{transition-duration:.01s!important}}
</style></head><body>
<div class="answer">__ANSWER__</div>
<div class="ledger" id="ledger"></div>
<h3>__WHY_TITLE__</h3>
<div class="split"><div><div id="rows"></div><div class="axis"><span></span><div><span>90 %</span><span>95 %</span><span>100 %</span></div><span></span></div></div>
<div class="detail" id="detail" aria-live="polite"></div></div>
<p class="why">__WHY_BODY__</p>
<script>
const D=__DATA__;D.ledger.forEach(l=>{l.fmt=l.kind==='pct'?(x=>x.toFixed(2)+' %'):l.kind==='delta'?(x=>(x>=0?'+':'')+x.toFixed(2)):(x=>Math.round(x).toString())});const lo=.90,hi=1.0,pos=v=>Math.max(0,Math.min(1,(v-lo)/(hi-lo)))*100;
const reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
document.getElementById('ledger').innerHTML=D.ledger.map((l,i)=>`<div><div class="v" id="v${i}">${l.fmt(0)}</div><div class="k">${l.k}</div><div class="s">${l.s}</div></div>`).join('');
document.getElementById('rows').innerHTML=D.rows.map((r,i)=>`<div class="row" data-i="${i}" tabindex="0"><span class="name">${r.name}</span><div class="track"><div class="fill" style="background:${r.color}"></div><div class="ref" style="left:${pos(D.cnn)}%"></div></div><span class="val">${(100*r.acc).toFixed(2)} %</span></div>`).join('');
function detail(i){const r=D.rows[i],d=100*(r.acc-D.cnn),cls=Math.abs(d)<.005?'zero':d>0?'pos':'neg';
 document.querySelectorAll('.row').forEach((x,j)=>x.classList.toggle('sel',j===i));
 document.getElementById('detail').innerHTML=`<b>${r.name}</b><p>${r.desc}</p><span class="delta ${cls}">${d>=0?'+':''}${d.toFixed(2)} ${D.pts}</span>`}
document.querySelectorAll('.row').forEach(x=>{x.addEventListener('mouseenter',()=>detail(+x.dataset.i));x.addEventListener('focus',()=>detail(+x.dataset.i));x.addEventListener('click',()=>detail(+x.dataset.i))});
detail(D.rows.findIndex(r=>r.key==='cnn'));
function run(){D.ledger.forEach((l,i)=>{const el=document.getElementById('v'+i),t0=performance.now(),dur=reduce?1:1200;
  (function tick(t){const p=Math.min(1,(t-t0)/dur),e=1-Math.pow(1-p,3);el.textContent=l.fmt(l.v*e);if(p<1)requestAnimationFrame(tick)})(t0)});
 document.querySelectorAll('.fill').forEach((f,i)=>setTimeout(()=>f.style.width=pos(D.rows[i].acc)+'%',reduce?0:120*i))}
const io=new IntersectionObserver(es=>{if(es.some(e=>e.isIntersecting)){run();io.disconnect()}},{threshold:.2});io.observe(document.body);
</script></body></html>"""


def results_panel(res: dict, pot: dict | None, t: dict, c: dict) -> str:
    """Réponse, chiffres qui s'animent à l'affichage, et barres des stratégies (survol = explication)."""
    ref = res["summaries"]["reference"]
    base, acc = ref["pred_full"]["accuracy"], ref["pred_agent"]["accuracy"]
    ledger = [(100 * base, "pct"), (100 * acc, "pct"), (100 * (acc - base), "delta"), (ref["corrected"], "int"),
              (ref["broken"], "int")]
    order = ["oracle", "cnn", "zoom", "probe", "mean", "best"]
    rows = []
    for k in order:
        if pot and k in pot:
            color = c["focus"] if k == "cnn" else (c["muted"] if k == "oracle" else c["spruce"])
            rows.append({"key": k, "name": t["strategies"][k], "acc": pot[k], "color": color,
                         "desc": t["strategy_desc"][k]})
    data = {"cnn": pot["cnn"] if pot else base, "rows": rows, "pts": t["points"],
            "ledger": [{"v": v, "kind": kind, "k": k, "s": s} for (v, kind), (k, s) in zip(ledger, t["ledger"])]}
    html = RESULTS_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    for key, val in {"__SURFACE__": c["surface"], "__LINE__": c["line"], "__INK__": c["ink"], "__MUTED__": c["muted"],
                     "__FOCUS__": c["focus"], "__SPRUCE__": c["spruce"], "__ANSWER__": t["answer"],
                     "__WHY_TITLE__": t["why_title"], "__WHY_BODY__": t["why_body"]}.items():
        html = html.replace(key, val)
    return html


def hero_viewfinder() -> str:
    """Viseur miniature animé (CSS pur) pour l'en-tête, sur la première photo de glacier des exemples."""
    from PIL import Image

    paths = sorted(glob.glob("examples/glacier_*.jpg")) or sorted(glob.glob("examples/*.jpg"))
    if not paths:
        return ""
    img = img_tag(Image.open(paths[0]).convert("RGB").resize((260, 260)), fmt="JPEG")
    return (f"<div class='hero-vf' aria-hidden='true'>{img}<div class='f'><i></i><i></i><i></i><i></i></div>"
            f"<span class='rec'>REC</span></div>")


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def css(c: dict) -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Public+Sans:wght@400;500;600&display=swap');
:root {{ --bg:{c['bg']}; --surface:{c['surface']}; --line:{c['line']}; --ink:{c['ink']}; --muted:{c['muted']};
        --focus:{c['focus']}; --focus-ink:{c['focus_ink']}; --spruce:{c['spruce']}; }}
.stApp {{ background: var(--bg); color: var(--ink); font-family: 'Public Sans', sans-serif;
         font-variant-numeric: tabular-nums; }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div, .stMarkdown {{ color: var(--ink); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: var(--surface); border-right: 1px solid var(--line); }}
[data-testid="stSidebar"] * {{ color: var(--ink); }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
h1, h2, h3, .display {{ font-family: 'Bricolage Grotesque', sans-serif !important; color: var(--ink) !important;
                       letter-spacing: -0.01em; }}

/* En-tête : la question du projet, posée comme un titre de carnet de terrain */
.masthead {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 28px; align-items: end;
            border-bottom: 2px solid var(--ink); padding-bottom: 18px; margin-bottom: 8px; }}
.masthead .mark {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: .95rem;
                  color: var(--muted); margin-bottom: 6px; }}
.masthead .mark b {{ color: var(--focus); font-weight: 800; }}
.masthead h1 {{ font-size: clamp(2rem, 4.2vw, 3.4rem); line-height: 1.02; margin: 0; font-weight: 800; }}
.masthead p {{ color: var(--muted); max-width: 62ch; margin: 10px 0 0 0; font-size: 1.02rem; line-height: 1.55; }}
.masthead .reticle {{ width: 92px; height: 92px; position: relative; }}
.reticle i {{ position: absolute; width: 26px; height: 26px; border-color: var(--focus); border-style: solid; }}
.reticle i:nth-child(1) {{ top:0; left:0; border-width: 4px 0 0 4px; }}
.reticle i:nth-child(2) {{ top:0; right:0; border-width: 4px 4px 0 0; }}
.reticle i:nth-child(3) {{ bottom:0; left:0; border-width: 0 0 4px 4px; }}
.reticle i:nth-child(4) {{ bottom:0; right:0; border-width: 0 4px 4px 0; }}
.reticle b {{ position: absolute; left: 50%; top: 50%; width: 14px; height: 14px; transform: translate(-50%,-50%);
             border-radius: 50%; border: 2px solid var(--focus); }}

/* Viseur miniature de l'en-tête : le cadre cherche en boucle sur une photo du test */
.hero-vf {{ width: 230px; aspect-ratio: 1; position: relative; border-radius: 6px; overflow: hidden; background: #050909;
           box-shadow: 0 0 0 10px #050909, 0 24px 40px -22px rgba(0,0,0,.8); }}
.hero-vf img {{ width: 100%; height: 100%; object-fit: cover; display: block; animation: heroZoom 9s var(--ease, ease-in-out) infinite; }}
.hero-vf .f {{ position: absolute; box-shadow: 0 0 0 999px rgba(5,9,9,.5); animation: heroScan 9s cubic-bezier(.65,0,.35,1) infinite; }}
.hero-vf .f i {{ position: absolute; width: 18px; height: 18px; border: 0 solid {c['focus']}; }}
.hero-vf .f i:nth-child(1) {{ left:0; top:0; border-width: 3px 0 0 3px; }} .hero-vf .f i:nth-child(2) {{ right:0; top:0; border-width: 3px 3px 0 0; }}
.hero-vf .f i:nth-child(3) {{ left:0; bottom:0; border-width: 0 0 3px 3px; }} .hero-vf .f i:nth-child(4) {{ right:0; bottom:0; border-width: 0 3px 3px 0; }}
.hero-vf .rec {{ position: absolute; left: 10px; bottom: 8px; font-size: 11px; font-weight: 600; color: #F2C14E; }}
.hero-vf .rec:before {{ content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #F2C14E;
                        margin-right: 5px; animation: heroBlink 1s steps(2, start) infinite; }}
@keyframes heroScan {{
  0%, 8%   {{ left: 0%;  top: 0%;  width: 100%; height: 100%; }}
  20%, 28% {{ left: 8%;  top: 8%;  width: 72%;  height: 72%; }}
  40%, 48% {{ left: 28%; top: 14%; width: 61%;  height: 61%; }}
  60%, 68% {{ left: 18%; top: 34%; width: 52%;  height: 52%; }}
  80%, 88% {{ left: 4%;  top: 20%; width: 72%;  height: 72%; }}
  100%     {{ left: 0%;  top: 0%;  width: 100%; height: 100%; }} }}
@keyframes heroZoom {{ 0%, 100% {{ transform: scale(1); }} 50% {{ transform: scale(1.06); }} }}
@keyframes heroBlink {{ to {{ visibility: hidden; }} }}
@media (prefers-reduced-motion: reduce) {{ .hero-vf img, .hero-vf .f, .hero-vf .rec:before {{ animation: none; }} }}

/* Onglets : texte souligné, pas de pastilles */
.stTabs [data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ background: transparent; padding: 10px 0; height: auto; }}
.stTabs [data-baseweb="tab"] p {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.02rem;
                                  font-weight: 600; color: var(--muted); }}
.stTabs [aria-selected="true"] p {{ color: var(--ink) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--focus); height: 3px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* Pellicule de photos à choisir */
.strip-label {{ font-size: .86rem; color: var(--muted); margin: 18px 0 6px 0; }}
.thumb {{ width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 4px; display: block;
         outline: 3px solid transparent; outline-offset: 2px; }}
.thumb.on {{ outline-color: var(--focus); }}
.stButton > button {{ border-radius: 4px; border: 1px solid var(--line); background: var(--surface);
                     color: var(--ink); font-size: .82rem; padding: 2px 6px; min-height: 0; margin-top: 4px; }}
.stButton > button:hover, .stButton > button:focus-visible {{ border-color: var(--focus); color: var(--ink); }}
.stButton > button p {{ font-size: .82rem; }}

/* Viseur */
.viewfinder {{ position: relative; background: #050909; padding: 14px; border-radius: 6px; }}
.viewfinder img {{ width: 100%; display: block; border-radius: 2px; }}
.viewfinder .hud {{ display: flex; justify-content: space-between; font-size: .8rem; color: #CFDAD7;
                   padding: 8px 2px 0 2px; }}
.viewfinder .hud span {{ color: #CFDAD7; }}
.viewfinder .hud .rec {{ color: {c['focus'] if c is PALETTES['dark'] else '#F2C14E'}; font-weight: 600; }}
.film-title {{ font-size: .86rem; color: var(--muted); margin: 14px 0 6px 0; }}
.film {{ display: flex; gap: 8px; overflow-x: auto; padding-bottom: 4px; }}
.film figure {{ margin: 0; flex: 0 0 74px; text-align: center; }}
.film img {{ width: 74px; height: 74px; object-fit: cover; border-radius: 3px; border: 2px solid transparent; display: block; }}
.film figure.cur img {{ border-color: var(--focus); }}
.film figcaption {{ font-size: .74rem; color: var(--muted); margin-top: 3px; }}

/* Lecture des résultats à droite du viseur */
.reading {{ border-left: 2px solid var(--line); padding-left: 22px; }}
.duel {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0; border-top: 1px solid var(--line);
        border-bottom: 1px solid var(--line); }}
.duel > div {{ padding: 14px 4px 14px 0; }}
.duel > div + div {{ padding-left: 16px; border-left: 1px solid var(--line); }}
.duel .who {{ font-size: .82rem; color: var(--muted); }}
.duel .cls {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.9rem; line-height: 1.1;
             margin-top: 4px; display: flex; align-items: center; gap: 10px; }}
.duel .cls i {{ width: 14px; height: 14px; border-radius: 50%; display: inline-block; flex: none; }}
.duel .conf {{ font-size: .9rem; color: var(--muted); margin-top: 2px; }}
.verdict {{ margin: 14px 0 18px 0; padding: 10px 14px; border-left: 4px solid var(--focus);
           background: color-mix(in srgb, var(--focus) 10%, transparent); font-weight: 600; }}
.verdict.changed {{ border-left-color: var(--spruce); background: color-mix(in srgb, var(--spruce) 14%, transparent); }}
.probs-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 6px; }}
.probs-head b {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.05rem; }}
.probs-head small {{ color: var(--muted); }}
.bar {{ display: grid; grid-template-columns: 96px 1fr 46px; align-items: center; gap: 10px; margin: 7px 0; font-size: .9rem; }}
.bar .track {{ position: relative; height: 12px; background: color-mix(in srgb, var(--line) 60%, transparent); border-radius: 2px; }}
.bar .fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 2px; }}
.bar .tick {{ position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--ink); opacity: .8; }}
.bar .pct {{ text-align: right; color: var(--muted); }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
.chips span {{ font-size: .8rem; padding: 2px 9px; border: 1px solid var(--line); border-radius: 3px; color: var(--ink); }}
.chips span.sel {{ border-color: var(--focus); }}

/* Résultats */
.answer {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: clamp(1.4rem, 2.4vw, 2rem); font-weight: 700;
          line-height: 1.25; max-width: 30ch; margin: 6px 0 22px 0; }}
.ledger {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); border-top: 2px solid var(--ink);
          border-bottom: 1px solid var(--line); }}
.ledger > div {{ padding: 14px 14px 14px 0; }}
.ledger > div + div {{ padding-left: 14px; border-left: 1px solid var(--line); }}
.ledger .v {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.9rem; }}
.ledger .k {{ font-weight: 600; margin-top: 2px; }}
.ledger .s {{ color: var(--muted); font-size: .84rem; }}
.prose {{ max-width: 68ch; line-height: 1.6; color: var(--ink); }}

/* Tableaux */
table.nice {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
table.nice th {{ text-align: left; color: var(--muted); font-weight: 600; border-bottom: 2px solid var(--ink); padding: 8px 10px 8px 0; }}
table.nice td {{ border-bottom: 1px solid var(--line); padding: 9px 10px 9px 0; color: var(--ink); vertical-align: top; }}
table.nice td.num {{ text-align: right; }}
table.nice th.num {{ text-align: right; }}
table.nice tr.ref td {{ background: color-mix(in srgb, var(--focus) 9%, transparent); }}
.def dt {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; margin-top: 12px; }}
.def dd {{ margin: 2px 0 0 0; color: var(--ink); line-height: 1.5; }}
.part {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.3rem; color: var(--focus); }}
code {{ color: var(--ink); background: color-mix(in srgb, var(--line) 50%, transparent); }}
.good {{ color: {c['good']} !important; }} .bad {{ color: {c['bad']} !important; }}

/* Contrôles Streamlit */
[data-testid="stRadio"] label:not([data-selected]) > div > div:first-child {{ background: var(--surface) !important;
  border: 1.5px solid var(--muted) !important; }}
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{ background: var(--surface) !important;
        border-color: var(--line) !important; border-radius: 4px !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background: var(--focus) !important; color: var(--focus-ink) !important;
        border: none !important; border-radius: 4px; }}
[data-testid="stFileUploaderDropzone"] button * {{ color: var(--focus-ink) !important; }}
[data-testid="stSlider"] [role="slider"] {{ background: var(--focus) !important; box-shadow: none !important; }}
a, a:visited {{ color: var(--spruce) !important; }}
footer {{ visibility: hidden; }}
[data-testid="stHeaderActionElements"], .masthead h1 a {{ display: none !important; }}
@media (max-width: 900px) {{
  .masthead {{ grid-template-columns: 1fr; }} .masthead .hero-vf {{ display: none; }}
  .reading {{ border-left: none; padding-left: 0; }}
  .ledger {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
</style>"""


def html_table(rows, cols, num_cols=(), row_class=None) -> str:
    head = "".join(f"<th class='{'num' if i in num_cols else ''}'>{h}</th>" for i, h in enumerate(cols))
    body = "".join(
        f"<tr class='{row_class(r) if row_class else ''}'>"
        + "".join(f"<td class='{'num' if i in num_cols else ''}'>{v}</td>" for i, v in enumerate(r)) + "</tr>"
        for r in rows)
    return f"<table class='nice'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def prob_bars(full: np.ndarray, cur: np.ndarray) -> str:
    out = []
    for i, name in enumerate(CLASSES):
        out.append(f"<div class='bar'><span>{name}</span><div class='track'>"
                   f"<div class='fill' style='width:{100 * cur[i]:.1f}%;background:{CLASS_COLORS[name]}'></div>"
                   f"<div class='tick' style='left:calc({100 * full[i]:.1f}% - 1px)'></div></div>"
                   f"<span class='pct'>{100 * cur[i]:.0f} %</span></div>")
    return "".join(out)


def main():
    import pandas as pd
    import streamlit as st
    from PIL import Image

    st.set_page_config(page_title="RL Vision Lab · REINFORCE", page_icon="🎯", layout="wide")
    ss = st.session_state
    ss.setdefault("lang", "fr")
    ss.setdefault("dark", True)
    ss.setdefault("example", 0)

    with st.sidebar:
        ss.lang = {"Français": "fr", "English": "en"}[st.radio(T[ss.lang]["lang"], ["Français", "English"],
                                                               index=0 if ss.lang == "fr" else 1, horizontal=True)]
        ss.dark = st.toggle(T[ss.lang]["theme"], value=ss.dark)
        max_steps = st.slider(T[ss.lang]["steps"], 1, 20, 10)
        st.caption(T[ss.lang]["side_note"])
        st.markdown(f"[GitHub]({REPO_URL})")
    t = T[ss.lang]
    c = PALETTES["dark" if ss.dark else "light"]
    st.markdown(css(c), unsafe_allow_html=True)
    st.markdown(f"<div class='masthead'><div><div class='mark'><b>RL</b> Vision Lab · REINFORCE</div>"
                f"<h1>{t['question']}</h1><p>{t['lede']}</p></div>"
                f"{hero_viewfinder()}</div>", unsafe_allow_html=True)

    tabs = st.tabs(t["tabs"])

    # -- Démonstration ----------------------------------------------------------
    with tabs[0]:
        @st.cache_resource(show_spinner=False)
        def load_models():
            from agent import ReinforceAgent
            from classifier import CNNClassifier

            clf_path, pol_path = ensure_model("classifier"), ensure_model("policy")
            if not clf_path or not pol_path:
                return None, None
            clf = CNNClassifier(clf_path, device="cpu")
            clf.model.float()
            agent = ReinforceAgent(device="cpu")
            agent.load(pol_path)
            return clf, agent

        clf, agent = load_models()
        if clf is None:
            st.warning(t["no_models"])
        else:
            examples = sorted(glob.glob("examples/*.jpg"))
            if examples:
                st.markdown(f"<div class='strip-label'>{t['pick']}</div>", unsafe_allow_html=True)
                cols = st.columns(len(examples))
                for i, path in enumerate(examples):
                    with cols[i]:
                        on = "on" if (i == ss.example and not ss.get("uploaded")) else ""
                        st.markdown(img_tag(Image.open(path).resize((120, 120)), f"thumb {on}", "JPEG"),
                                    unsafe_allow_html=True)
                        label = os.path.basename(path)[:-4].replace("_", " ")
                        st.button(label, key=f"ex{i}", width="stretch",
                                  on_click=lambda i=i: ss.update(example=i, uploaded=False))
            up_col, kind_col = st.columns([1.4, 1])
            with up_col:
                up = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"])
            with kind_col:
                kind = st.radio(t["agent_kind"], [t["trained"], t["random"]], horizontal=True, help=t["random_help"])
            if up is not None:
                ss.uploaded = True
                pil = Image.open(up)
            elif examples:
                ss.uploaded = False
                pil = Image.open(examples[min(ss.example, len(examples) - 1)])
            else:
                st.info(t["no_examples"])
                st.stop()

            image = prepare_image(pil)
            grid = WindowGrid()
            seed = (ss.example * 7 + 3) if kind == t["random"] else None
            traj = run_agent_on_image(image, clf, agent, max_steps=max_steps, grid=grid, random_seed=seed)
            first, last = traj[0]["probs"], traj[-1]["probs"]

            import streamlit.components.v1 as components

            @st.cache_data(show_spinner=False, max_entries=64)
            def scan_regions(key: str, _image):
                return region_scan(_image, clf, grid)

            import hashlib

            with st.spinner(t["scanning"]):
                regions = scan_regions(hashlib.md5(image.tobytes()).hexdigest(), image)
            components.html(viewfinder_player(image, traj, grid, t, c, regions, autoscan=len(traj) == 1),
                            height=1010, scrolling=True)

    # -- Comment ça marche ----------------------------------------------------------
    with tabs[1]:
        st.subheader(t["pipeline"])
        import streamlit.components.v1 as components

        components.html(loop_diagram(t, c), height=380)
        a, b = st.columns([1.1, 1], gap="large")
        with a:
            st.subheader(t["mdp"])
            st.markdown("<dl class='def'>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in t["mdp_rows"]) + "</dl>",
                        unsafe_allow_html=True)
        with b:
            st.subheader(t["reinforce"])
            st.latex(r"G_t = r_{t+1} + \gamma\, G_{t+1}")
            st.latex(r"\mathcal{L}(\theta) = -\,\mathbb{E}\big[\log \pi_\theta(a_t\mid s_t)\,(G_t - b)\big]"
                     r" - \beta\, \mathcal{H}\big(\pi_\theta(\cdot\mid s_t)\big)")
            st.markdown(f"<p class='prose'>{t['reinforce_txt']}</p>", unsafe_allow_html=True)
            st.subheader(t["why"])
            st.markdown(f"<p class='prose'>{t['why_txt']}</p>", unsafe_allow_html=True)

    # -- Résultats ------------------------------------------------------------------
    res = load_results()
    with tabs[2]:
        if not res:
            st.info(t["no_results"])
        else:
            import streamlit.components.v1 as components

            st.subheader(t["answer_title"])
            components.html(results_panel(res, parse_potential(), t, c), height=760, scrolling=True)

        figs = sorted(glob.glob("docs/figures/*.png"))
        if figs:
            st.subheader(t["figures"])
            names = [os.path.basename(f)[:-4] for f in figs]
            pretty = {n: f"{n[:2]} · {n[3:].replace('_', ' ')}" for n in names}
            pick = st.selectbox(t["figure_pick"], names, format_func=pretty.get, index=names.index("05_courbes_reference")
                                if "05_courbes_reference" in names else 0)
            st.markdown(f"<div style='background:#fff;padding:10px;border-radius:4px'>"
                        f"{img_tag(f'docs/figures/{pick}.png', 'thumbfig')}</div>"
                        "<style>.thumbfig{width:100%;display:block}</style>", unsafe_allow_html=True)

    # -- Expériences ------------------------------------------------------------------
    with tabs[3]:
        st.subheader(t["exp_title"])
        table = "docs/results/resultats_experiences.csv"
        if os.path.exists(table):
            df = pd.read_csv(table)
            fams = t["families"]
            fam = st.radio(t["family"], list(fams.values()), horizontal=True)
            key = [k for k, v in fams.items() if v == fam][0]
            if key != "all":
                df = df[df.experience.str.startswith(key + "_") | (df.experience == "reference")]
            rows = [[r.experience, f"{r.accuracy_cnn:.4f}", f"{r.accuracy_agent:.4f}",
                     f"<span class='{'good' if r.gain_points > 0 else 'bad' if r.gain_points < 0 else ''}'>{r.gain_points:+.2f}</span>",
                     f"{r.pas_moyens:.2f}", int(r.corrigees), int(r.degradees)] for r in df.itertuples()]
            st.markdown(html_table(rows, t["exp_cols"], num_cols=(1, 2, 3, 4, 5, 6),
                                   row_class=lambda r: "ref" if r[0] == "reference" else ""), unsafe_allow_html=True)
        else:
            st.info(t["no_results"])
        logs = sorted(glob.glob("docs/logs/*_train.csv"))
        logs = [p for p in logs if not os.path.basename(p).startswith(("cartpole", "classifier"))]
        if logs:
            import altair as alt

            st.subheader(t["curves"])
            names = [os.path.basename(p)[:-10] for p in logs]
            cc1, cc2 = st.columns([2, 1])
            with cc1:
                chosen = st.multiselect("experiences", names, label_visibility="collapsed",
                                        default=[n for n in names if n in ("reference", "m2_step_penalty_0", "m3_entropy_0")])
            with cc2:
                metric = st.selectbox(t["metric"], list(t["metrics"]), format_func=t["metrics"].get,
                                      label_visibility="collapsed")
            frames = []
            for n in chosen:
                d = pd.read_csv(f"docs/logs/{n}_train.csv")
                if metric not in d:
                    continue
                d = d[["episodes", metric]].dropna()
                if metric != "val_accuracy":
                    d[metric] = d[metric].rolling(10, min_periods=1).mean()
                d["experience"] = n
                frames.append(d)
            if frames:
                data = pd.concat(frames)
                palette = [c["focus"], c["spruce"], "#8CCDE6", "#C8714D", "#9A927F", "#7D7890", "#4E9A5B"]
                chart = (alt.Chart(data).mark_line(strokeWidth=2.2)
                         .encode(x=alt.X("episodes:Q", title="épisodes" if ss.lang == "fr" else "episodes"),
                                 y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False), title=t["metrics"][metric]),
                                 color=alt.Color("experience:N", scale=alt.Scale(range=palette)),
                                 tooltip=["experience", "episodes", metric])
                         .properties(height=340).configure(background="transparent").configure_view(stroke=None)
                         .configure_axis(labelColor=c["muted"], titleColor=c["muted"], gridColor=c["line"], domainColor=c["line"])
                         .configure_legend(labelColor=c["ink"], titleColor=c["muted"], orient="bottom"))
                st.altair_chart(chart, width="stretch")
        else:
            st.info(t["no_logs"])

    # -- Projet -------------------------------------------------------------------------
    with tabs[4]:
        st.subheader(t["team_title"])
        rows = [(f"<span class='part'>{p}</span>", f"<b>{r}</b>", ctt, f"<code>{f}</code>") for p, r, ctt, f in t["team_rows"]]
        st.markdown(html_table(rows, t["cols"]), unsafe_allow_html=True)
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader(t["stack"])
            st.markdown("<div class='chips'>" + "".join(f"<span>{s}</span>" for s in
                        ["Python", "PyTorch", "torchvision", "Gymnasium", "NumPy", "scikit-learn", "pandas",
                         "Matplotlib", "Altair", "Streamlit", "Kaggle (GPU T4)"]) + "</div>", unsafe_allow_html=True)
        with b:
            st.subheader(t["links"])
            st.markdown(f"- [{t['code']}]({REPO_URL})\n- [{t['report']}]({REPO_URL}/blob/main/docs/rapport/Rapport_Groupe2_REINFORCE.pdf)"
                        f"\n- [{t['data']}]({DATASET_URL})")


if __name__ == "__main__":
    main()
