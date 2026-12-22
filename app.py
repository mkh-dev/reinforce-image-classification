"""RL Vision Lab — démonstration interactive du projet (Streamlit).

Un agent REINFORCE apprend où regarder dans une image pour aider un CNN à la classer.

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
    docs/logs/*_train.csv          courbes d'apprentissage
Les modèles peuvent aussi être téléchargés depuis CLASSIFIER_URL et POLICY_URL.
"""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import urllib.request

import numpy as np

from data import CLASSES, IMG_SIZE
from env import OBS_FP_DIM, SELECT, WindowGrid, crop_resize

REPO_URL = "https://github.com/mkh-dev/reinforce-image-classification"
MODELS = {"classifier": ("models/classifier.pt", "CLASSIFIER_URL"), "policy": ("models/policy.pt", "POLICY_URL")}
ACTION_ICONS = ["↑", "↓", "←", "→", "⤡", "✓"]
CLASS_ICONS = {"buildings": "🏢", "forest": "🌲", "glacier": "🧊", "mountain": "⛰️", "sea": "🌊", "street": "🛣️"}

# ---------------------------------------------------------------------------
# Textes (français / anglais)
# ---------------------------------------------------------------------------
T = {
    "fr": {
        "tagline": "Un agent d'apprentissage par renforcement apprend <b>où regarder</b> dans une image pour aider un CNN à mieux la classer.",
        "lang": "Langue", "theme": "Mode sombre", "steps": "Pas maximum de l'agent",
        "tabs": ["🎯 Démonstration", "🧠 Fonctionnement", "📊 Résultats", "🧪 Expériences", "👥 Projet"],
        "pick": "Choisis une image du jeu de test", "upload": "…ou envoie ta propre photo de paysage",
        "use": "Choisir", "no_models": "Modèles introuvables : place `classifier.pt` et `policy.pt` dans `models/` "
        "(sorties du notebook) ou définis CLASSIFIER_URL et POLICY_URL.",
        "no_examples": "Aucun exemple dans `examples/` : envoie une image.",
        "cnn_alone": "CNN seul", "cnn_agent": "CNN + agent", "full_image": "image entière",
        "final_window": "fenêtre finale", "confidence": "confiance", "step": "Pas", "replay": "Rejouer la trajectoire",
        "what_cnn_sees": "Ce que voit le CNN", "trajectory": "Trajectoire", "probs": "Probabilités du CNN",
        "changed": "L'agent a changé la décision", "same": "Même décision, confiance modifiée",
        "kept": "L'agent garde l'image entière : même décision que le CNN seul",
        "window": "fenêtre", "of_image": "de l'image",
        "actions": ["haut", "bas", "gauche", "droite", "rétrécir", "valider"],
        "how_title": "Comment l'agent apprend", "pipeline": "Chaîne complète",
        "mdp": "Le problème vu comme un MDP", "mdp_rows": [
            ("Épisode", "une image ; la fenêtre démarre sur l'image entière"),
            ("État", "features (512) et probabilités du CNN pour la fenêtre, probabilités sur l'image entière, position de la fenêtre, pas écoulés"),
            ("Actions", "haut, bas, gauche, droite (10 %), rétrécir (−15 %), valider"),
            ("Récompense", "gain de confiance − 0,01 par déplacement, puis +1 si l'agent corrige le CNN, −1 s'il le casse, 0 sinon"),
            ("Fin", "valider, ou 10 pas maximum (critères A, B, C testés)"),
            ("Politique", "MLP 529 → 256 → 6 + softmax, entraîné par REINFORCE")],
        "reinforce": "L'algorithme REINFORCE", "reinforce_txt":
            "On joue des épisodes complets avec la politique actuelle, puis on rend plus probables les actions suivies "
            "d'un bon retour. La baseline (moyenne mobile) et la normalisation réduisent la variance, le bonus d'entropie "
            "garde de l'exploration.",
        "why": "Pourquoi un cache ?", "why_txt":
            "Les fenêtres sont posées sur une grille (217 fenêtres par image). Les sorties du CNN sont calculées une "
            "seule fois sur GPU : un pas d'environnement devient une lecture de tableau, et l'entraînement est des "
            "dizaines de fois plus rapide.",
        "results_title": "Résultats sur les 3 000 images de test", "no_results":
            "Les résultats apparaîtront ici après l'exécution du notebook (docs/results/).",
        "baseline": "CNN seul (baseline)", "agent_ref": "CNN + REINFORCE", "gain": "Gain", "corrected": "Images corrigées",
        "broken": "Images dégradées", "best": "Meilleure configuration", "figures": "Figures du rapport",
        "exp_title": "Explorer les expériences (section 7 du sujet)", "family": "Famille", "agent_fam": "Agent (M3)",
        "env_fam": "Environnement (M2)", "all": "Toutes", "compare": "Comparer les courbes d'apprentissage",
        "metric": "Mesure", "no_logs": "Courbes disponibles après l'exécution du notebook (docs/logs/).",
        "team_title": "Organisation du projet", "team_rows": [
            ("M1", "Données et classifieur", "Chargement d'Intel, découpage train / rl / val / test, fine-tuning du ResNet18, baseline, cache des fenêtres", "data.py, classifier.py"),
            ("M2", "Environnement Gymnasium", "Fenêtre et actions, 4 récompenses, état, critères d'arrêt A/B/C, modes de chargement, tests, expériences environnement", "env.py, tests/test_env.py, configs/m2_*"),
            ("M3", "Agent REINFORCE", "Politique (MLP et CNN), boucle REINFORCE, baseline, entropie, validation, pipeline, expériences agent", "agent.py, run.py, configs/m3_*, tools/"),
            ("M4", "Évaluation et synthèse", "Métriques, matrices de confusion, figures, tableau de synthèse, état de l'art", "evaluate.py, plots.py")],
        "cols": ["Partie", "Rôle", "Contenu", "Fichiers"], "stack": "Technologies", "links": "Liens",
    },
    "en": {
        "tagline": "A reinforcement learning agent learns <b>where to look</b> in an image to help a CNN classify it better.",
        "lang": "Language", "theme": "Dark mode", "steps": "Agent max steps",
        "tabs": ["🎯 Demo", "🧠 How it works", "📊 Results", "🧪 Experiments", "👥 Project"],
        "pick": "Pick a test-set image", "upload": "…or upload your own landscape photo",
        "use": "Select", "no_models": "Models not found: put `classifier.pt` and `policy.pt` in `models/` "
        "(notebook outputs) or set CLASSIFIER_URL and POLICY_URL.",
        "no_examples": "No example in `examples/`: upload an image.",
        "cnn_alone": "CNN alone", "cnn_agent": "CNN + agent", "full_image": "full image",
        "final_window": "final window", "confidence": "confidence", "step": "Step", "replay": "Replay the trajectory",
        "what_cnn_sees": "What the CNN sees", "trajectory": "Trajectory", "probs": "CNN probabilities",
        "changed": "The agent changed the decision", "same": "Same decision, different confidence",
        "kept": "The agent keeps the full image: same decision as the CNN alone",
        "window": "window", "of_image": "of the image",
        "actions": ["up", "down", "left", "right", "shrink", "select"],
        "how_title": "How the agent learns", "pipeline": "Full pipeline",
        "mdp": "The problem as an MDP", "mdp_rows": [
            ("Episode", "one image; the window starts on the whole image"),
            ("State", "CNN features (512) and probabilities for the window, probabilities on the full image, window position, elapsed steps"),
            ("Actions", "up, down, left, right (10%), shrink (−15%), select"),
            ("Reward", "confidence gain − 0.01 per move, then +1 if the agent fixes the CNN, −1 if it breaks it, 0 otherwise"),
            ("End", "select, or 10 steps max (criteria A, B, C tested)"),
            ("Policy", "MLP 529 → 256 → 6 + softmax, trained with REINFORCE")],
        "reinforce": "The REINFORCE algorithm", "reinforce_txt":
            "Whole episodes are played with the current policy, then actions followed by a good return are made more "
            "likely. A moving-average baseline and return normalisation reduce variance; an entropy bonus keeps exploring.",
        "why": "Why a cache?", "why_txt":
            "Windows live on a grid (217 per image). CNN outputs are computed once on GPU, so an environment step is "
            "a table lookup and training is tens of times faster.",
        "results_title": "Results on the 3,000 test images", "no_results":
            "Results will appear here once the notebook has run (docs/results/).",
        "baseline": "CNN alone (baseline)", "agent_ref": "CNN + REINFORCE", "gain": "Gain", "corrected": "Images fixed",
        "broken": "Images broken", "best": "Best configuration", "figures": "Report figures",
        "exp_title": "Explore the experiments (section 7 of the brief)", "family": "Family", "agent_fam": "Agent (M3)",
        "env_fam": "Environment (M2)", "all": "All", "compare": "Compare learning curves",
        "metric": "Metric", "no_logs": "Curves available once the notebook has run (docs/logs/).",
        "team_title": "Project organisation", "team_rows": [
            ("M1", "Data and classifier", "Intel loading, train / rl / val / test split, ResNet18 fine-tuning, baseline, window cache", "data.py, classifier.py"),
            ("M2", "Gymnasium environment", "Window and actions, 4 rewards, state, termination A/B/C, loading modes, tests, environment experiments", "env.py, tests/test_env.py, configs/m2_*"),
            ("M3", "REINFORCE agent", "Policy (MLP and CNN), REINFORCE loop, baseline, entropy, validation, pipeline, agent experiments", "agent.py, run.py, configs/m3_*, tools/"),
            ("M4", "Evaluation and synthesis", "Metrics, confusion matrices, figures, summary table, state of the art", "evaluate.py, plots.py")],
        "cols": ["Part", "Role", "Content", "Files"], "stack": "Tech stack", "links": "Links",
    },
}

PALETTES = {
    "dark": {"bg": "#0B1020", "bg2": "#121A30", "card": "rgba(255,255,255,0.05)", "border": "rgba(255,255,255,0.10)",
             "text": "#E8ECF7", "muted": "#98A2BF", "accent": "#7C5CFF", "accent2": "#22D3EE", "good": "#34D399",
             "bad": "#F87171", "full": "#64748B"},
    "light": {"bg": "#F6F7FB", "bg2": "#FFFFFF", "card": "#FFFFFF", "border": "rgba(15,23,42,0.10)",
              "text": "#0F172A", "muted": "#5B6478", "accent": "#5B3DF5", "accent2": "#0891B2", "good": "#059669",
              "bad": "#DC2626", "full": "#94A3B8"},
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


def run_agent_on_image(image: np.ndarray, clf, agent, max_steps: int = 10, grid: WindowGrid | None = None):
    """Joue l'agent (mode greedy) sur une image, sans label. Renvoie la trajectoire pas à pas.

    Chaque élément : {"window", "box", "probs", "action"} ; le premier est l'image entière.
    """
    grid = grid or WindowGrid()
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
        obs = feats[0]
        if obs_dim == OBS_FP_DIM:                   # obs_mode="features_probs" (référence)
            obs = np.concatenate([feats[0], probs[0], full, grid.coords[w], [t / 10]]).astype(np.float32)
        action = int(agent.act(obs, greedy=True))
        step["action"] = action
        if action == SELECT:
            break
        w = int(grid.next[w, action])
    return traj


def render_trajectory(image: np.ndarray, traj, upto: int, grid: WindowGrid, colors: dict, size: int = 420):
    """Image agrandie avec les fenêtres successives jusqu'au pas `upto` (la dernière en couleur d'accent)."""
    from PIL import Image, ImageDraw

    scale = size / image.shape[1]
    big = Image.fromarray(image).resize((size, size), Image.LANCZOS).convert("RGBA")
    over = Image.new("RGBA", big.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    hexrgb = lambda h, a: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (a,)  # noqa: E731
    cur = traj[upto]["window"]
    x0, y0, bw, bh = grid.pixel_box(cur, image.shape[1], image.shape[0])
    shade = Image.new("RGBA", big.size, (0, 0, 0, 110))
    ImageDraw.Draw(shade).rectangle([x0 * scale, y0 * scale, (x0 + bw) * scale, (y0 + bh) * scale], fill=(0, 0, 0, 0))
    over = Image.alpha_composite(over, shade)
    d = ImageDraw.Draw(over)
    for k, s in enumerate(traj[:upto + 1]):
        x0, y0, bw, bh = grid.pixel_box(s["window"], image.shape[1], image.shape[0])
        last = k == upto
        d.rectangle([x0 * scale, y0 * scale, (x0 + bw) * scale - 1, (y0 + bh) * scale - 1],
                    outline=hexrgb(colors["accent2"] if last else "#FFD34D", 255 if last else 150), width=4 if last else 2)
    return Image.alpha_composite(big, over).convert("RGB")


def to_data_uri(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def html_image(img, caption: str | None = None, target=None) -> None:
    """Affiche une image en HTML (data URI) : rendu immédiat, sans passer par le serveur de médias."""
    from PIL import Image

    if isinstance(img, str):
        uri = "data:image/png;base64," + base64.b64encode(open(img, "rb").read()).decode()
    else:
        uri = to_data_uri(img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img, dtype=np.uint8)))
    cap = f"<div style='text-align:center;font-size:.8rem;opacity:.7;margin-top:4px'>{caption}</div>" if caption else ""
    import streamlit as st

    (target or st).markdown(f"<img src='{uri}' style='width:100%;border-radius:14px;display:block'>{cap}",
                            unsafe_allow_html=True)


def load_results():
    path = "docs/results/resume.json"
    return json.load(open(path)) if os.path.exists(path) else None


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def css(c: dict) -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=JetBrains+Mono&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, {c['accent']}22, transparent 60%),
          radial-gradient(900px 500px at 110% 10%, {c['accent2']}1f, transparent 60%), {c['bg']}; color: {c['text']}; }}
[data-testid="stSidebar"] {{ background: {c['bg2']}; border-right: 1px solid {c['border']}; }}
[data-testid="stSidebar"] *, .stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stMarkdown, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{ color: {c['text']} !important; }}
[data-testid="stHeader"] {{ background: transparent; }}
.hero {{ padding: 28px 32px; border-radius: 22px; border: 1px solid {c['border']};
        background: linear-gradient(135deg, {c['accent']}33, {c['accent2']}22); margin-bottom: 18px; }}
.hero h1 {{ font-size: 2.3rem; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -0.02em;
           background: linear-gradient(90deg, {c['accent']}, {c['accent2']}); -webkit-background-clip: text;
           -webkit-text-fill-color: transparent; }}
.hero p {{ font-size: 1.05rem; color: {c['muted']} !important; margin: 0; }}
.chip {{ display: inline-block; padding: 4px 11px; margin: 3px 4px 3px 0; border-radius: 999px; font-size: .82rem;
        border: 1px solid {c['border']}; background: {c['card']}; color: {c['text']}; }}
.chip.on {{ background: {c['accent']}; color: white !important; border-color: {c['accent']}; }}
.card {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 18px; padding: 18px 20px;
        box-shadow: 0 8px 30px rgba(0,0,0,0.08); height: 100%; }}
.card .label {{ color: {c['muted']} !important; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
.card .value {{ font-size: 1.7rem; font-weight: 800; margin: 4px 0; }}
.card .sub {{ color: {c['muted']} !important; font-size: .9rem; }}
.good {{ color: {c['good']} !important; }} .bad {{ color: {c['bad']} !important; }}
.verdict {{ padding: 10px 14px; border-radius: 12px; font-weight: 600; margin-top: 10px;
           background: {c['accent']}1a; border: 1px solid {c['accent']}55; }}
.bar {{ display: flex; align-items: center; gap: 8px; margin: 5px 0; font-size: .88rem; }}
.bar .name {{ width: 110px; }} .bar .track {{ flex: 1; height: 10px; border-radius: 6px; background: {c['border']};
           position: relative; overflow: hidden; }}
.bar .full {{ position: absolute; height: 100%; background: {c['full']}; opacity: .55; }}
.bar .agent {{ position: absolute; height: 5px; top: 2.5px; background: linear-gradient(90deg, {c['accent']}, {c['accent2']}); }}
.bar .pct {{ width: 48px; text-align: right; font-family: 'JetBrains Mono', monospace; color: {c['muted']} !important; }}
table.nice {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
table.nice th {{ text-align: left; color: {c['muted']}; font-weight: 600; border-bottom: 1px solid {c['border']}; padding: 8px; }}
table.nice td {{ border-bottom: 1px solid {c['border']}; padding: 8px; color: {c['text']}; vertical-align: top; }}
code, .mono {{ font-family: 'JetBrains Mono', monospace; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background: {c['card']}; border-radius: 12px; padding: 8px 14px; border: 1px solid {c['border']}; }}
.stTabs [aria-selected="true"] {{ background: {c['accent']} !important; }}
.stTabs [aria-selected="true"] p {{ color: white !important; }}
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{ background: {c['card']} !important;
           border-color: {c['border']} !important; }}
.stButton > button {{ border-radius: 12px; border: 1px solid {c['border']}; background: {c['card']}; color: {c['text']}; }}
.stButton > button:hover {{ border-color: {c['accent']}; color: {c['accent']}; }}
[data-testid="stFileUploaderDropzone"] button {{ background: {c['accent']} !important; color: white !important;
        border: none !important; border-radius: 10px; }}
[data-testid="stFileUploaderDropzone"] button * {{ color: white !important; }}
[data-testid="stCheckbox"] label div[role="checkbox"], label[data-baseweb="checkbox"] > div:first-child {{
        background-color: {c['border']}; }}
img.thumb {{ border-radius: 12px; width: 100%; }}
footer {{ visibility: hidden; }}
</style>"""


def html_table(rows, cols) -> str:
    head = "".join(f"<th>{h}</th>" for h in cols)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
    return f"<table class='nice'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def prob_bars(full: np.ndarray, agent: np.ndarray) -> str:
    out = []
    for i, name in enumerate(CLASSES):
        out.append(f"<div class='bar'><span class='name'>{CLASS_ICONS[name]} {name}</span><div class='track'>"
                   f"<div class='full' style='width:{100 * full[i]:.1f}%'></div>"
                   f"<div class='agent' style='width:{100 * agent[i]:.1f}%'></div></div>"
                   f"<span class='pct'>{100 * agent[i]:.0f}%</span></div>")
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
        st.markdown("### 🎯 RL Vision Lab")
        ss.lang = {"Français": "fr", "English": "en"}[st.radio(T[ss.lang]["lang"], ["Français", "English"],
                                                               index=0 if ss.lang == "fr" else 1, horizontal=True)]
        ss.dark = st.toggle(T[ss.lang]["theme"], value=ss.dark)
        max_steps = st.slider(T[ss.lang]["steps"], 1, 20, 10)
        st.markdown(f"<span class='chip'>PyTorch</span><span class='chip'>Gymnasium</span>"
                    f"<span class='chip'>REINFORCE</span><span class='chip'>ResNet18</span>", unsafe_allow_html=True)
        st.markdown(f"[GitHub]({REPO_URL})")
    t = T[ss.lang]
    c = PALETTES["dark" if ss.dark else "light"]
    st.markdown(css(c), unsafe_allow_html=True)
    st.markdown(f"<div class='hero'><h1>RL Vision Lab</h1><p>{t['tagline']}</p></div>", unsafe_allow_html=True)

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
                st.markdown(f"**{t['pick']}**")
                cols = st.columns(min(8, len(examples)))
                for i, path in enumerate(examples[:8]):
                    with cols[i]:
                        st.markdown(f"<img class='thumb' src='{to_data_uri(Image.open(path))}'>", unsafe_allow_html=True)
                        if st.button(t["use"], key=f"ex{i}", width="stretch"):
                            ss.example = i
                            ss.pop("upload_img", None)
            up = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"])
            if up is not None:
                pil = Image.open(up)
            elif examples:
                pil = Image.open(examples[min(ss.example, len(examples) - 1)])
            else:
                st.info(t["no_examples"])
                st.stop()

            image = prepare_image(pil)
            grid = WindowGrid()
            traj = run_agent_on_image(image, clf, agent, max_steps=max_steps, grid=grid)
            first, last = traj[0]["probs"], traj[-1]["probs"]
            upto = st.slider(t["replay"], 0, len(traj) - 1, len(traj) - 1) if len(traj) > 1 else 0
            cur = traj[upto]

            left, mid, right = st.columns([1.25, 0.8, 1.1])
            with left:
                html_image(render_trajectory(image, traj, upto, grid, c))
                chips = "".join(f"<span class='chip {'on' if k < upto else ''}'>{ACTION_ICONS[s['action']]} "
                                f"{t['actions'][s['action']]}</span>" for k, s in enumerate(traj) if s["action"] is not None)
                st.markdown(f"**{t['trajectory']}** &nbsp; {chips}", unsafe_allow_html=True)
            with mid:
                crop = crop_resize(image, grid.pixel_box(cur["window"], image.shape[1], image.shape[0]))
                st.markdown(f"**{t['what_cnn_sees']}** · {t['step']} {upto}")
                html_image(crop)
                st.markdown(f"<span class='chip'>{t['window']} {cur['box'][2]:.0%} {t['of_image']}</span>",
                            unsafe_allow_html=True)
            with right:
                pf, pa = int(first.argmax()), int(cur["probs"].argmax())
                a, b = st.columns(2)
                a.markdown(f"<div class='card'><div class='label'>{t['cnn_alone']}</div><div class='value'>"
                           f"{CLASS_ICONS[CLASSES[pf]]} {CLASSES[pf]}</div><div class='sub'>{first.max():.1%} "
                           f"{t['confidence']}</div></div>", unsafe_allow_html=True)
                b.markdown(f"<div class='card'><div class='label'>{t['cnn_agent']}</div><div class='value'>"
                           f"{CLASS_ICONS[CLASSES[pa]]} {CLASSES[pa]}</div><div class='sub'>{cur['probs'].max():.1%} "
                           f"{t['confidence']}</div></div>", unsafe_allow_html=True)
                verdict = (t["changed"] if pf != int(last.argmax()) else
                           t["same"] if len(traj) > 1 else t["kept"])
                st.markdown(f"<div class='verdict'>{verdict}</div>", unsafe_allow_html=True)
                st.markdown(f"**{t['probs']}** <span class='chip'>▬ {t['full_image']}</span>"
                            f"<span class='chip'>▬ {t['step']} {upto}</span>", unsafe_allow_html=True)
                st.markdown(prob_bars(first, cur["probs"]), unsafe_allow_html=True)

    # -- Fonctionnement -------------------------------------------------------------
    with tabs[1]:
        st.subheader(t["pipeline"])
        st.graphviz_chart(f"""
digraph G {{ rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica",
  fontcolor="{c['text']}", color="{c['border']}", fillcolor="{c['bg2']}"]; edge [color="{c['muted']}", fontcolor="{c['muted']}", fontname="Helvetica"];
  img [label="Intel image\\n150×150"]; win [label="Window\\ncrop + 224×224"]; cnn [label="Frozen CNN\\nResNet18"];
  probs [label="6 class\\nprobabilities"]; agent [label="REINFORCE agent\\nπ(a|s)", fillcolor="{c['accent']}", fontcolor="white"];
  rew [label="Reward\\n(training only)"];
  img -> win -> cnn -> probs; cnn -> agent [label="features"]; probs -> rew; rew -> agent [style=dashed];
  agent -> win [label="action"]; }}""")
        a, b = st.columns(2)
        with a:
            st.subheader(t["mdp"])
            st.markdown(html_table(t["mdp_rows"], ["", ""]), unsafe_allow_html=True)
        with b:
            st.subheader(t["reinforce"])
            st.latex(r"G_t = r_{t+1} + \gamma\, G_{t+1}")
            st.latex(r"\mathcal{L}(\theta) = -\,\mathbb{E}\big[\log \pi_\theta(a_t\mid s_t)\,(G_t - b)\big]"
                     r" - \beta\, \mathcal{H}\big(\pi_\theta(\cdot\mid s_t)\big)")
            st.markdown(t["reinforce_txt"])
            st.subheader(t["why"])
            st.markdown(t["why_txt"])

    # -- Résultats ------------------------------------------------------------------
    res = load_results()
    with tabs[2]:
        st.subheader(t["results_title"])
        if not res:
            st.info(t["no_results"])
        else:
            ref = res["summaries"]["reference"]
            best_name, best = max(res["summaries"].items(), key=lambda kv: kv[1]["pred_agent"]["accuracy"])
            base, acc = ref["pred_full"]["accuracy"], ref["pred_agent"]["accuracy"]
            k = st.columns(5)
            cards = [(t["baseline"], f"{base:.2%}", "accuracy", ""),
                     (t["agent_ref"], f"{acc:.2%}", "accuracy", ""),
                     (t["gain"], f"{100 * (acc - base):+.2f} pts", "", "good" if acc >= base else "bad"),
                     (t["corrected"], f"{ref['corrected']}", f"/ {ref['n']}", "good"),
                     (t["broken"], f"{ref['broken']}", f"/ {ref['n']}", "bad")]
            for col, (lab, val, sub, cls) in zip(k, cards):
                col.markdown(f"<div class='card'><div class='label'>{lab}</div><div class='value {cls}'>{val}</div>"
                             f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)
            st.markdown(f"<div class='verdict'>{t['best']} : <b>{best_name}</b> — "
                        f"{best['pred_agent']['accuracy']:.2%}</div>", unsafe_allow_html=True)
        figs = sorted(glob.glob("docs/figures/*.png"))
        if figs:
            st.subheader(t["figures"])
            for i in range(0, len(figs), 2):
                cols = st.columns(2)
                for col, f in zip(cols, figs[i:i + 2]):
                    html_image(f, caption=os.path.basename(f)[:-4].replace("_", " "), target=col)

    # -- Expériences ------------------------------------------------------------------
    with tabs[3]:
        st.subheader(t["exp_title"])
        table = "docs/results/resultats_experiences.csv"
        if os.path.exists(table):
            df = pd.read_csv(table)
            fam = st.radio(t["family"], [t["all"], t["agent_fam"], t["env_fam"]], horizontal=True)
            if fam == t["agent_fam"]:
                df = df[df.experience.str.startswith("m3_") | (df.experience == "reference")]
            elif fam == t["env_fam"]:
                df = df[df.experience.str.startswith("m2_") | (df.experience == "reference")]
            df = df.sort_values("accuracy_agent", ascending=False)
            show = df[["experience", "accuracy_cnn", "accuracy_agent", "gain_points", "pas_moyens", "corrigees", "degradees"]]
            fmt = show.copy()
            for col in ["accuracy_cnn", "accuracy_agent"]:
                fmt[col] = fmt[col].map(lambda v: f"{v:.4f}")
            fmt["gain_points"] = fmt["gain_points"].map(lambda v: f"<span class='{'good' if v >= 0 else 'bad'}'>{v:+.2f}</span>")
            fmt["pas_moyens"] = fmt["pas_moyens"].map(lambda v: f"{v:.2f}")
            st.markdown(html_table(fmt.values.tolist(), list(fmt.columns)), unsafe_allow_html=True)
        else:
            st.info(t["no_results"])
        logs = sorted(glob.glob("docs/logs/*_train.csv"))
        if logs:
            import altair as alt

            st.subheader(t["compare"])
            names = [os.path.basename(p)[:-10] for p in logs]
            chosen = st.multiselect("experiences", names, label_visibility="collapsed", default=[n for n in names if n in ("reference", "m3_no_baseline", "m3_entropy_0")])
            metric = st.selectbox(t["metric"], ["mean_reward", "val_accuracy", "entropy", "mean_steps", "loss"])
            frames = []
            for n in chosen:
                d = pd.read_csv(f"docs/logs/{n}_train.csv")[["episodes", metric]].dropna()
                if metric != "val_accuracy":
                    d[metric] = d[metric].rolling(10, min_periods=1).mean()
                d["experience"] = n
                frames.append(d)
            if frames:
                data = pd.concat(frames)
                chart = (alt.Chart(data).mark_line(strokeWidth=2.5)
                         .encode(x=alt.X("episodes:Q"), y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False)),
                                 color=alt.Color("experience:N"), tooltip=["experience", "episodes", metric])
                         .properties(height=360).configure(background="transparent")
                         .configure_axis(labelColor=c["muted"], titleColor=c["muted"], gridColor=c["border"])
                         .configure_legend(labelColor=c["text"], titleColor=c["muted"]))
                st.altair_chart(chart, width="stretch")
        else:
            st.info(t["no_logs"])

    # -- Projet -------------------------------------------------------------------------
    with tabs[4]:
        st.subheader(t["team_title"])
        rows = [(f"<b>{p}</b>", r, ctt, f"<span class='mono'>{f}</span>") for p, r, ctt, f in t["team_rows"]]
        st.markdown(html_table(rows, t["cols"]), unsafe_allow_html=True)
        st.subheader(t["stack"])
        st.markdown("".join(f"<span class='chip'>{s}</span>" for s in
                            ["Python", "PyTorch", "torchvision", "Gymnasium", "NumPy", "scikit-learn", "pandas",
                             "Matplotlib", "Streamlit", "Kaggle GPU"]), unsafe_allow_html=True)
        st.subheader(t["links"])
        st.markdown(f"- [GitHub]({REPO_URL})\n- [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)")


if __name__ == "__main__":
    main()
