"""Architecture diagram of AKG-Net (fig_framework.pdf)."""
from paths import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(figsize=(12.6, 6.4))
ax.set_xlim(0, 126); ax.set_ylim(0, 64); ax.axis("off")


def box(x, y, w, h, text, fc="#EAF2FB", ec="#2C6FB2", fs=9.5, lw=1.3, style="round,pad=0.35", tc="black"):
    b = FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, zorder=3)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=4, color=tc)
    return (x, y, w, h)


def arrow(p1, p2, color="#444444", lw=1.5, style="-|>", ls="solid", shrink=0):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=13,
                        color=color, lw=lw, linestyle=ls, zorder=2, shrinkA=shrink, shrinkB=shrink)
    ax.add_patch(a)


def right(b): return (b[0] + b[2], b[1] + b[3] / 2)
def left(b):  return (b[0], b[1] + b[3] / 2)
def top(b):   return (b[0] + b[2] / 2, b[1] + b[3])
def bottom(b):return (b[0] + b[2] / 2, b[1])


# ---------------- input ----------------
binp = box(2, 26, 13, 12, "Chest\nradiograph\n$\\mathbf{X}\\in\\mathbb{R}^{H\\times W}$",
           fc="#F5F5F5", ec="#666666")

# ---------------- visual pathway ----------------
bcnn = box(21, 26, 15, 12, "CNN visual encoder\n$\\phi(\\cdot)$\n(conv blocks)",
           fc="#EAF2FB", ec="#2C6FB2")
bfeat = box(42, 33.5, 16, 8, "Global feature\n$\\mathbf{v}=\\mathrm{GAP}(\\mathbf{S})$",
            fc="#EAF2FB", ec="#2C6FB2", fs=9)
bsmap = box(42, 22.0, 16, 8, "Spatial map\n$\\mathbf{S}\\in\\mathbb{R}^{7\\times 7\\times d}$",
            fc="#EAF2FB", ec="#2C6FB2", fs=9)

# ---------------- knowledge pathway ----------------
bkg = box(21, 4, 15, 12, "AMKG\n26 nodes, 4 relations\n(curated + PMI)",
          fc="#FDF3E7", ec="#C77C1E")
bgcn = box(42, 6, 16, 8, "2-layer GCN + residual\n(spectral init $\\mathbf{E}^{(0)}$)",
           fc="#FDF3E7", ec="#C77C1E", fs=9)
bz = box(64, 6, 15, 8, "Label embeddings\n$\\mathbf{Z}_L\\in\\mathbb{R}^{14\\times d}$",
         fc="#FDF3E7", ec="#C77C1E", fs=9)

# ---------------- branches ----------------
bglobal = box(64, 33.5, 17, 8, "Global classifier\n$s_c^{g}=\\tau\\langle\\tilde{\\mathbf{z}}_c,\\tilde{\\mathbf{v}}\\rangle+b_c$",
              fc="#EFEAF7", ec="#6A3FA0", fs=9)
battn = box(64, 19.5, 17, 11,
            "Knowledge-guided\nspatial attention\n$\\mathbf{A}=\\mathrm{softmax}(\\mathbf{S}\\mathbf{Z}_L^{\\top}/\\sqrt{d})$",
            fc="#EFEAF7", ec="#6A3FA0", fs=8.6)
bfuse = box(88, 25, 13, 10, "Gated fusion\n$\\mathbf{s}=\\alpha\\mathbf{s}^{g}+(1-\\alpha)\\mathbf{s}^{a}$",
            fc="#E8F6EC", ec="#2E8540", fs=9)
bout = box(107, 25, 16, 10, "$\\hat{y}_c=\\sigma(s_c)$\n14 thoracic findings",
           fc="#F5F5F5", ec="#666666", fs=9.5)

# ---------------- losses ----------------
bloss = box(88, 4, 35, 12,
            "Objective:  $\\mathcal{L}=\\mathcal{L}_{\\mathrm{BCE}}+\\lambda_1\\mathcal{L}_{\\mathrm{aux}}+\\lambda_2\\,\\mathrm{tr}(\\mathbf{Z}_L^{\\top}\\mathbf{L}\\mathbf{Z}_L)$",
            fc="#FFF", ec="#999999", fs=9.5, lw=1.0)

# ---------------- arrows ----------------
arrow(right(binp), left(bcnn))
arrow(right(bcnn), (42, 37.5)); arrow(right(bcnn), (42, 26))
arrow(right(bfeat), left(bglobal))
arrow(right(bsmap), left(battn))
arrow(right(bkg), left(bgcn)); arrow(right(bgcn), left(bz))
arrow(top(bz), (71.5, 19.5 - 0.2), ls="solid")                    # Z -> attention
arrow((71.5, 14), (72.5, 33.5), ls="solid")                       # Z -> global
arrow(right(bglobal), (88, 33.5 - 3.7))
arrow(right(battn), (88, 25 + 3.0))
arrow(right(bfuse), left(bout))
arrow(bottom(bfuse), top(bloss), color="#999999", lw=1.0, ls="dashed")

# pathway labels
ax.text(28.5, 40.3, "Visual pathway", fontsize=10, color="#2C6FB2", weight="bold")
ax.text(28.5, 17.3, "Knowledge pathway", fontsize=10, color="#C77C1E", weight="bold")
ax.text(95, 38.5, "Prediction", fontsize=10, color="#2E8540", weight="bold")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_framework.pdf", bbox_inches="tight")
print("framework fig done")
