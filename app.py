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
        "replay": "Rejouer la trajectoire", "step": "pas", "frame": "cadre",
        "of_image": "de l'image", "film": "Ce que le CNN a vu à chaque pas",
        "cnn_alone": "CNN seul, image entière", "with_agent": "Avec l'agent, cadre choisi",
        "changed": "L'agent a changé la réponse du CNN.",
        "same": "Le cadre a bougé, la réponse reste la même.",
        "kept": "L'agent valide l'image entière : même réponse que le CNN seul.",
        "probs": "Probabilités par classe", "probs_note": "barre pleine : cadre courant · trait : image entière",
        "actions": ["haut", "bas", "gauche", "droite", "resserrer", "valider"],
        "graph": ["Photo Intel\\n150 × 150", "Cadre\\nrecadré, 224 × 224", "CNN gelé\\nResNet18",
                  "6 probabilités\\n+ 512 features", "Agent REINFORCE\\nπ(a | s)", "Récompense\\n(entraînement)", "état"],
        "pipeline": "La boucle", "mdp": "Le problème posé comme un MDP",
        "mdp_rows": [
            ("Épisode", "une photo ; le cadre part de l'image entière"),
            ("État", "features (512) et probabilités du CNN pour le cadre, probabilités sur l'image entière, "
                     "position du cadre, pas écoulés"),
            ("Actions", "haut, bas, gauche, droite (10 % du cadre), resserrer (−15 %), valider"),
            ("Récompense", "gain de confiance − 0,01 par déplacement, puis +1 si l'agent corrige le CNN, "
                           "−1 s'il le trompe, 0 sinon"),
            ("Fin", "valider, ou 10 pas (critères d'arrêt A, B et C testés)"),
            ("Politique", "MLP 529 → 256 → 6 + softmax, entraînée par REINFORCE")],
        "reinforce": "REINFORCE en deux lignes",
        "reinforce_txt": "On joue des épisodes complets avec la politique actuelle, puis on rend plus probables les "
                         "actions suivies d'un bon retour. Une baseline (moyenne mobile) et la normalisation des retours "
                         "réduisent la variance ; un bonus d'entropie garde de l'exploration.",
        "why": "Pourquoi un cache",
        "why_txt": "Les cadres possibles sont posés sur une grille : 217 par image. Le CNN les calcule tous une fois sur "
                   "GPU ; un pas d'environnement devient une lecture de tableau, environ 570 fois plus rapide.",
        "answer_title": "La réponse, sur les 3 000 photos du test",
        "answer": "Non, pas sur ces images. Dans les 27 configurations, l'agent apprend à valider l'image entière : "
                  "il ne corrige aucune erreur du CNN et n'en ajoute aucune.",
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
        "stack": "Outils", "links": "Liens", "code": "Code source sur GitHub", "data": "Jeu de données sur Kaggle",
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
        "replay": "Replay the trajectory", "step": "step", "frame": "frame",
        "of_image": "of the image", "film": "What the CNN saw at each step",
        "cnn_alone": "CNN alone, full image", "with_agent": "With the agent, chosen frame",
        "changed": "The agent changed the CNN's answer.",
        "same": "The frame moved; the answer stays the same.",
        "kept": "The agent keeps the full image: same answer as the CNN alone.",
        "probs": "Probability per class", "probs_note": "solid bar: current frame · tick: full image",
        "actions": ["up", "down", "left", "right", "tighten", "select"],
        "graph": ["Intel photo\\n150 × 150", "Frame\\ncropped, 224 × 224", "Frozen CNN\\nResNet18",
                  "6 probabilities\\n+ 512 features", "REINFORCE agent\\nπ(a | s)", "Reward\\n(training only)", "state"],
        "pipeline": "The loop", "mdp": "The problem as an MDP",
        "mdp_rows": [
            ("Episode", "one photo; the frame starts on the whole image"),
            ("State", "CNN features (512) and probabilities for the frame, probabilities on the full image, frame "
                      "position, elapsed steps"),
            ("Actions", "up, down, left, right (10% of the frame), tighten (−15%), select"),
            ("Reward", "confidence gain − 0.01 per move, then +1 if the agent fixes the CNN, −1 if it misleads it, "
                       "0 otherwise"),
            ("End", "select, or 10 steps (termination criteria A, B and C tested)"),
            ("Policy", "MLP 529 → 256 → 6 + softmax, trained with REINFORCE")],
        "reinforce": "REINFORCE in two lines",
        "reinforce_txt": "Whole episodes are played with the current policy, then actions followed by a good return "
                         "become more likely. A moving-average baseline and return normalisation reduce variance; an "
                         "entropy bonus keeps exploring.",
        "why": "Why a cache",
        "why_txt": "Possible frames sit on a grid: 217 per image. The CNN computes them all once on GPU, so an "
                   "environment step becomes a table lookup, about 570 times faster.",
        "answer_title": "The answer, on the 3,000 test photos",
        "answer": "No, not on these images. In all 27 configurations the agent learns to select the full image: it "
                  "fixes none of the CNN's errors and adds none.",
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
        "stack": "Tools", "links": "Links", "code": "Source code on GitHub", "data": "Dataset on Kaggle",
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
            if obs_dim == OBS_FP_DIM:                   # obs_mode="features_probs" (référence)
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
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{ background: var(--surface) !important;
        border-color: var(--line) !important; border-radius: 4px !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background: var(--focus) !important; color: var(--focus-ink) !important;
        border: none !important; border-radius: 4px; }}
[data-testid="stFileUploaderDropzone"] button * {{ color: var(--focus-ink) !important; }}
[data-testid="stSlider"] [role="slider"] {{ background: var(--focus) !important; box-shadow: none !important; }}
a, a:visited {{ color: var(--spruce) !important; }}
footer {{ visibility: hidden; }}
@media (max-width: 900px) {{
  .masthead {{ grid-template-columns: 1fr; }} .masthead .reticle {{ display: none; }}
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
                f"<div class='reticle' aria-hidden='true'><i></i><i></i><i></i><i></i><b></b></div></div>",
                unsafe_allow_html=True)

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

            left, right = st.columns([1.15, 1], gap="large")
            with left:
                upto = st.slider(t["replay"], 0, len(traj) - 1, len(traj) - 1) if len(traj) > 1 else 0
                cur = traj[upto]
                act = traj[upto]["action"]
                hud_right = (f"{ACTION_GLYPHS[act]} {t['actions'][act]}" if act is not None else "")
                st.markdown(
                    f"<div class='viewfinder'>{img_tag(render_viewfinder(image, traj, upto, grid, c), fmt='JPEG')}"
                    f"<div class='hud'><span class='rec'>● {t['step']} {upto} / {len(traj) - 1}</span>"
                    f"<span>{t['frame']} {cur['box'][2]:.0%} {t['of_image']}</span><span>{hud_right}</span></div></div>",
                    unsafe_allow_html=True)
                film = []
                for k, s_ in enumerate(traj):
                    crop = crop_resize(image, grid.pixel_box(s_["window"], image.shape[1], image.shape[0]))
                    lab = CLASSES[int(s_["probs"].argmax())]
                    film.append(f"<figure class='{'cur' if k == upto else ''}'>{img_tag(Image.fromarray(crop).resize((74, 74)), fmt='JPEG')}"
                                f"<figcaption>{k} · {lab}</figcaption></figure>")
                st.markdown(f"<div class='film-title'>{t['film']}</div><div class='film'>{''.join(film)}</div>",
                            unsafe_allow_html=True)
            with right:
                pf, pa = int(first.argmax()), int(cur["probs"].argmax())
                changed = pf != int(last.argmax())
                verdict = t["changed"] if changed else (t["same"] if len(traj) > 1 else t["kept"])
                duel = "".join(
                    f"<div><div class='who'>{who}</div><div class='cls'><i style='background:{CLASS_COLORS[CLASSES[k]]}'></i>"
                    f"{CLASSES[k]}</div><div class='conf'>{p.max():.1%}</div></div>"
                    for who, k, p in [(t["cnn_alone"], pf, first), (t["with_agent"], pa, cur["probs"])])
                chips = "".join(f"<span class='{'sel' if k == upto - 1 else ''}'>{ACTION_GLYPHS[s_['action']]} "
                                f"{t['actions'][s_['action']]}</span>" for k, s_ in enumerate(traj) if s_["action"] is not None)
                st.markdown(
                    f"<div class='reading'><div class='duel'>{duel}</div>"
                    f"<div class='verdict {'changed' if changed else ''}'>{verdict}</div>"
                    f"<div class='probs-head'><b>{t['probs']}</b><small>{t['probs_note']}</small></div>"
                    f"{prob_bars(first, cur['probs'])}<div class='chips'>{chips}</div></div>",
                    unsafe_allow_html=True)

    # -- Comment ça marche ----------------------------------------------------------
    with tabs[1]:
        st.subheader(t["pipeline"])
        g = t["graph"]
        st.graphviz_chart(f"""
digraph G {{ rankdir=LR; bgcolor="transparent"; pad=0.2; nodesep=0.35;
  node [shape=box, style="filled", fontname="Helvetica", fontsize=12, penwidth=1.2,
        fontcolor="{c['ink']}", color="{c['line']}", fillcolor="{c['surface']}"];
  edge [color="{c['muted']}", fontcolor="{c['muted']}", fontname="Helvetica", fontsize=10];
  img [label="{g[0]}"]; win [label="{g[1]}", color="{c['focus']}", penwidth=2.4];
  cnn [label="{g[2]}"]; probs [label="{g[3]}"];
  agent [label="{g[4]}", fillcolor="{c['focus']}", fontcolor="{c['focus_ink']}", color="{c['focus']}"];
  rew [label="{g[5]}"];
  img -> win; win -> cnn; cnn -> probs; probs -> agent [label="{g[6]}"]; probs -> rew; rew -> agent [style=dashed];
  agent -> win [label="action", color="{c['focus']}", fontcolor="{c['focus']}"]; }}""")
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
            ref = res["summaries"]["reference"]
            base, acc = ref["pred_full"]["accuracy"], ref["pred_agent"]["accuracy"]
            st.subheader(t["answer_title"])
            st.markdown(f"<div class='answer'>{t['answer']}</div>", unsafe_allow_html=True)
            vals = [f"{base:.2%}", f"{acc:.2%}", f"{100 * (acc - base):+.2f}", f"{ref['corrected']}", f"{ref['broken']}"]
            st.markdown("<div class='ledger'>" + "".join(
                f"<div><div class='v'>{v}</div><div class='k'>{k}</div><div class='s'>{s}</div></div>"
                for v, (k, s) in zip(vals, t["ledger"])) + "</div>", unsafe_allow_html=True)

            pot = parse_potential()
            if pot:
                import altair as alt

                st.subheader(t["why_title"])
                order = ["oracle", "cnn", "probe", "zoom", "mean", "best"]
                df = pd.DataFrame([{"key": k, "stratégie": t["strategies"][k], "acc": pot[k]} for k in order if k in pot])
                df["color"] = df["key"].map(lambda k: c["focus"] if k == "cnn" else (c["muted"] if k == "oracle" else c["spruce"]))
                bars = (alt.Chart(df).mark_bar(height=22, clip=True)
                        .encode(y=alt.Y("stratégie:N", sort=list(df["stratégie"]), title=None),
                                x=alt.X("acc:Q", scale=alt.Scale(domain=[0.90, 1.0]), title=t["acc_axis"],
                                        axis=alt.Axis(format="%")),
                                color=alt.Color("color:N", scale=None),
                                tooltip=[alt.Tooltip("stratégie:N"), alt.Tooltip("acc:Q", format=".2%")]))
                labels = bars.mark_text(align="left", dx=6, color=c["ink"]).encode(text=alt.Text("acc:Q", format=".2%"))
                rule = alt.Chart(pd.DataFrame({"x": [pot["cnn"]]})).mark_rule(color=c["focus"], strokeDash=[4, 3]).encode(x="x:Q")
                chart = ((bars + labels + rule).properties(height=250).configure(background="transparent")
                         .configure_view(stroke=None)
                         .configure_axis(labelColor=c["ink"], titleColor=c["muted"], gridColor=c["line"],
                                         domainColor=c["line"], labelFontSize=12, labelLimit=320))
                g1, g2 = st.columns([1.5, 1], gap="large")
                with g1:
                    st.altair_chart(chart, width="stretch")
                with g2:
                    st.markdown(f"<p class='prose'>{t['why_body']}</p>", unsafe_allow_html=True)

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
            st.markdown(f"- [{t['code']}]({REPO_URL})\n- [{t['data']}]({DATASET_URL})")


if __name__ == "__main__":
    main()
