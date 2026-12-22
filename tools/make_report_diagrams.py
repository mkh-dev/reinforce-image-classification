import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, MUTED, FOCUS, LINE, SPRUCE = "#14232A", "#5B6E6B", "#D9A227", "#9DB0AC", "#2C7A6B"

def box(ax, x, y, w, h, title, sub="", fill="#FFFFFF", edge=LINE, tc=INK, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2 + (0.12 if sub else 0), title, ha="center", va="center", fontsize=10.5, weight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=8.5, color=tc if tc != INK else MUTED)

def arrow(ax, p, q, color=MUTED, ls="-", text=None, rad=0.0, tx=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.5, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        x, y = tx or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.15)
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5, color=color, style="italic")

def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
    box(ax, 0.1, 2.6, 1.7, 0.9, "Photo Intel", "150 × 150, 6 classes")
    box(ax, 2.5, 2.6, 1.9, 0.9, "Fenêtre", "recadrage → 224 × 224", edge=FOCUS, lw=2.4)
    box(ax, 5.1, 2.6, 2.0, 0.9, "CNN gelé", "ResNet18 fine-tuné")
    box(ax, 7.8, 2.6, 2.0, 0.9, "Sortie du CNN", "6 probas + 512 features")
    box(ax, 5.1, 0.5, 2.0, 0.9, "Agent REINFORCE", "politique π(a | s)", fill=FOCUS, edge=FOCUS)
    box(ax, 7.8, 0.5, 2.0, 0.9, "Récompense", "entraînement seulement")
    arrow(ax, (1.8, 3.05), (2.5, 3.05)); arrow(ax, (4.4, 3.05), (5.1, 3.05)); arrow(ax, (7.1, 3.05), (7.8, 3.05))
    arrow(ax, (8.4, 2.6), (6.6, 1.4), text="état s", tx=(7.75, 2.05))
    arrow(ax, (8.8, 2.6), (8.8, 1.4), ls="--", text="label (train)", tx=(9.45, 2.0))
    arrow(ax, (7.8, 0.95), (7.1, 0.95), ls="--", text="r", tx=(7.45, 1.12))
    arrow(ax, (5.1, 0.95), (3.45, 2.6), color=FOCUS, text="action a (6 possibles)", rad=-0.25, tx=(3.4, 1.3))
    ax.text(0.1, 0.15, "Un épisode = une photo. À « valider », le CNN classe la fenêtre choisie : c'est la prédiction finale.",
            fontsize=9, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def fig_network(path):
    fig, ax = plt.subplots(figsize=(10, 3.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
    parts = [("features", "512", 0.1), ("probas fenêtre", "6", 1.75), ("probas image", "6", 3.4), ("position", "4", 5.05), ("pas", "1", 6.7)]
    for name, n, x in parts:
        box(ax, x, 2.2, 1.5, 0.75, name, n)
        arrow(ax, (x + 0.75, 2.2), (3.6, 1.55))
    box(ax, 2.6, 0.75, 2.0, 0.75, "Entrée 529", "concaténation")
    box(ax, 5.3, 0.75, 1.6, 0.75, "Dense 256", "ReLU")
    box(ax, 7.6, 0.75, 2.2, 0.75, "Dense 6 + softmax", "π(a | s)", fill=FOCUS, edge=FOCUS)
    arrow(ax, (4.6, 1.12), (5.3, 1.12)); arrow(ax, (6.9, 1.12), (7.6, 1.12))
    ax.text(7.6, 0.35, "haut · bas · gauche · droite · resserrer · valider", fontsize=8.5, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def fig_loop(path):
    fig, ax = plt.subplots(figsize=(13, 2.9)); ax.set_xlim(0, 13); ax.set_ylim(0, 2.9); ax.axis("off")
    steps = [("1. Jouer 16 épisodes", "a ~ π(a | s), sur images rl"), ("2. Retours G_t", "γ = 0,9, baseline, normalisation"),
             ("3. Perte REINFORCE", "−log π · (G − b) − β·H"), ("4. Mise à jour Adam", "lr 3e-4, gradient écrêté"),
             ("5. Validation", "toutes les 25 itér., 1 000 images")]
    for i, (t, s) in enumerate(steps):
        box(ax, 0.1 + i * 2.6, 1.5, 2.3, 0.95, t, s, edge=FOCUS if i == 4 else LINE)
        if i < 4:
            arrow(ax, (2.4 + i * 2.6, 1.97), (2.7 + i * 2.6, 1.97))
    arrow(ax, (11.5, 1.5), (1.25, 1.5), rad=-0.12, text="on recommence : 500 itérations, on garde la politique la mieux validée", tx=(6.4, 0.55))
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def fig_potential(path):
    rows = [("Oracle : un cadre correct existe", .9927, "#9DB0AC"), ("CNN seul, image entière", .9397, FOCUS),
            ("Zoom seulement quand le CNN hésite", .9380, SPRUCE), ("Modèle supervisé qui choisit le cadre", .9360, SPRUCE),
            ("Moyenne des 217 cadres", .9337, SPRUCE), ("Toujours le cadre le plus confiant", .9240, SPRUCE)]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    for i, (n, v, c) in enumerate(rows[::-1]):
        ax.barh(i, v - .90, left=.90, color=c, height=.6)
        ax.text(v + .001, i, f"{100*v:.2f} %", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
    ax.axvline(.9397, color=FOCUS, ls="--", lw=1.2); ax.set_xlim(.90, 1.005)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{100*x:.0f} %"))
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_xlabel("accuracy sur le test (3 000 images)", fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    fig_architecture("docs/rapport/a1_architecture.png"); fig_network("docs/rapport/a2_reseau.png")
    fig_loop("docs/rapport/a3_boucle.png"); fig_potential("docs/rapport/a4_potentiel.png")
