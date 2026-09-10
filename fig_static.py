"""Figures that only depend on data/KG (no training results):
   fig_kg.pdf          - AMKG knowledge graph visualization
   fig_cooc.pdf        - label co-occurrence / PMI heatmap on ChestMNIST train split
   fig_labeldist.pdf   - per-class frequency + multi-label cardinality histogram
"""
from paths import DATA_DIR, FIG_DIR
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import networkx as nx

from kg_data import (FINDINGS, ANATOMY, CATEGORIES, LOCATED_IN,
                     ASSOCIATED_WITH, BELONGS_TO, build_graph)

FIG = FIG_DIR
import os; os.makedirs(FIG, exist_ok=True)

d = np.load(DATA_DIR / "chestmnist.npz")
Ytr = d["train_labels"]
g = build_graph(Ytr)
plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8})

# ---------------------------------------------------------------- fig: KG ----
G = nx.Graph()
for f in FINDINGS: G.add_node(f, kind="finding")
for a in ANATOMY:  G.add_node(a, kind="anatomy")
for c in CATEGORIES: G.add_node(c, kind="category")
for f, a in LOCATED_IN: G.add_edge(f, a, rel="located_in")
for f1, f2 in ASSOCIATED_WITH: G.add_edge(f1, f2, rel="associated_with")
for f, c in BELONGS_TO: G.add_edge(f, c, rel="belongs_to")
pmi = g["pmi"].clip(0); thr = g["stats"]["pmi_threshold"]
for i in range(14):
    for j in range(i + 1, 14):
        if pmi[i, j] > thr:
            G.add_edge(FINDINGS[i], FINDINGS[j], rel="co_occurs", w=pmi[i, j])

fig, ax = plt.subplots(figsize=(9.2, 7.0))
# shells: categories outer-top, anatomy middle, findings inner
pos = {}
ang = np.linspace(0, 2 * np.pi, 14, endpoint=False)
for k, f in enumerate(FINDINGS): pos[f] = 1.00 * np.array([np.cos(ang[k]), np.sin(ang[k])])
ang2 = np.linspace(0, 2 * np.pi, 8, endpoint=False) + 0.2
for k, a in enumerate(ANATOMY): pos[a] = 1.75 * np.array([np.cos(ang2[k]), np.sin(ang2[k])])
ang3 = np.linspace(0, 2 * np.pi, 4, endpoint=False) + 0.5
for k, c in enumerate(CATEGORIES): pos[c] = 2.45 * np.array([np.cos(ang3[k]), np.sin(ang3[k])])

colors = {"finding": "#4C9BD6", "anatomy": "#F2A154", "category": "#7BC47F"}
for rel, style, col, lw in [("located_in", "solid", "#888888", 1.0),
                            ("belongs_to", "dashed", "#B07CC6", 1.0),
                            ("associated_with", "solid", "#D6604D", 1.6),
                            ("co_occurs", "solid", "#4393C3", 0.0)]:
    edges = [(u, v) for u, v, dd in G.edges(data=True) if dd["rel"] == rel]
    if rel == "co_occurs":
        widths = [0.6 + 1.8 * G[u][v]["w"] / pmi.max() for u, v in edges]
        nx.draw_networkx_edges(G, pos, edgelist=edges, ax=ax, width=widths,
                               edge_color=col, alpha=0.55, style=style)
    else:
        nx.draw_networkx_edges(G, pos, edgelist=edges, ax=ax, width=lw,
                               edge_color=col, alpha=0.75, style=style)
for kind, col in colors.items():
    nodes = [n for n, dd in G.nodes(data=True) if dd["kind"] == kind]
    size = {"finding": 620, "anatomy": 900, "category": 1150}[kind]
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=col,
                           node_size=size, ax=ax, edgecolors="white", linewidths=1.2)
labels = {n: n.replace("_", "\n") for n in G.nodes}
nx.draw_networkx_labels(G, pos, labels=labels, font_size=7.4, ax=ax)

handles = [mpatches.Patch(color=colors["finding"], label="Finding (label node, 14)"),
           mpatches.Patch(color=colors["anatomy"], label="Anatomical structure (8)"),
           mpatches.Patch(color=colors["category"], label="Clinical category (4)"),
           Line2D([0], [0], color="#888888", lw=1.2, label="located_in (19)"),
           Line2D([0], [0], color="#B07CC6", lw=1.2, ls="--", label="belongs_to (14)"),
           Line2D([0], [0], color="#D6604D", lw=1.6, label="associated_with (12)"),
           Line2D([0], [0], color="#4393C3", lw=1.6, alpha=0.6, label="co_occurs, PMI (54)")]
ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=True, edgecolor="#cccccc")
ax.set_axis_off(); fig.tight_layout()
fig.savefig(f"{FIG}/fig_kg.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------ fig: cooc ------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
J = g["cooc_joint"]
im0 = axes[0].imshow(J, cmap="YlGnBu")
axes[0].set_title("(a) Joint label co-occurrence  $P(y_i=1, y_j=1)$", fontsize=10)
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
im1 = axes[1].imshow(g["pmi"], cmap="RdBu_r", vmin=-1.3, vmax=1.3)
axes[1].set_title("(b) Pointwise mutual information  PMI$(i,j)$", fontsize=10)
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
short = ["Atelect.", "Cardio.", "Effus.", "Infiltr.", "Mass", "Nodule", "Pneum.",
         "PneuX.", "Consol.", "Edema", "Emphy.", "Fibro.", "P.T.", "Hernia"]
for ax in axes:
    ax.set_xticks(range(14)); ax.set_yticks(range(14))
    ax.set_xticklabels(short, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticklabels(short, fontsize=7.5)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_cooc.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------- fig: label dist -----
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
freq = Ytr.mean(axis=0)
order = np.argsort(-freq)
axes[0].bar(range(14), freq[order], color="#4C9BD6", edgecolor="white")
axes[0].set_xticks(range(14))
axes[0].set_xticklabels([short[i] for i in order], rotation=45, ha="right", fontsize=8)
axes[0].set_ylabel("Prevalence in training split")
axes[0].set_title("(a) Per-finding prevalence (ChestMNIST train, $N$=78,468)", fontsize=10)
axes[0].grid(axis="y", alpha=0.3)
card = Ytr.sum(axis=1)
vals, counts = np.unique(card, return_counts=True)
axes[1].bar(vals, counts / len(card), color="#F2A154", edgecolor="white")
axes[1].set_xlabel("Number of positive findings per image (label cardinality)")
axes[1].set_ylabel("Fraction of images")
axes[1].set_title("(b) Multi-label cardinality distribution", fontsize=10)
axes[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_labeldist.pdf", bbox_inches="tight"); plt.close(fig)

print("static figures done")
