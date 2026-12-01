"""Fig. 1 of the manuscript, drawn from a real internal-test window and the seed-0 model.
Usage: python code/make_architecture_figure.py results/architecture_example.npz figures/fig_architecture.pdf
Set SCF_STYLE=springer for the Springer version (sans-serif lettering)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch

FS = 8                                   # the single font size used in every figure of the paper
import os
if os.environ.get("SCF_STYLE", "ieee") == "springer":    # Springer: Arial/Helvetica lettering (Liberation Sans = Arial metrics)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                         "mathtext.bf": "Liberation Sans:bold", "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans", "mathtext.fallback": "stixsans"})
else:                                                    # IEEE: Times-like serif
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix"})
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "pdf.fonttype": 42})
E = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/architecture_example.npz")
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/fig_architecture.pdf"
K_BLUE, K_ORANGE, K_GRAY, K_FILL = "#2a78d6", "#eb6834", "#d6d5cf", "#f2f2f0"
SENS = ["HR", "SBP", "DBP", "MAP", "RR", "SpO$_2$", "T"]
W, H = 7.16, 4.25
fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off")   # inch coordinates


def box(x, y, w, h, text, fill=K_FILL, edge="black", lw=0.6):
    ov.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=lw, zorder=2))
    ov.text(x + w / 2, y + h / 2, text, ha="center", va="center", zorder=3, linespacing=1.25)


def arrow(x1, y1, x2, y2, color="black", lw=0.6):
    ov.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=4))


def heat(x, y, w, h, M, mask, outline, ocolor, ylabels):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    cm = matplotlib.colormaps["Blues"].copy(); cm.set_bad("#e6e6e3")
    ax.imshow(np.ma.masked_where(mask, M).T, cmap=cm, vmin=-0.2, vmax=1.2, aspect="auto", interpolation="nearest")
    for (t, j) in zip(*np.where(outline)):
        ax.add_patch(Rectangle((t - .5, j - .5), 1, 1, fill=False, ec=ocolor, lw=1.1))
    ax.set_xticks([0, 11]); ax.set_xticklabels(["$t-11$", "$t$"])
    ax.set_yticks(range(7)); ax.set_yticklabels(SENS if ylabels else [""] * 7)
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    return ax


INK, SUB, BLUE_D, GRAY = "#1f1f1e", "#55554f", "#1c5cab", "#9a998f"


def panel(x, y, w, h, title):
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#fbfaf7",
                                ec="#d9d8d2", lw=0.7, zorder=0))
    ov.text(x + 0.07, y + h - 0.06, title, weight="bold", va="top", color=INK)


def rnode(x, y, w, h, text, fc, ec, lw=0.8):
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.05", fc=fc, ec=ec, lw=lw, zorder=2))
    ov.text(x + w / 2, y + h / 2, text, ha="center", va="center", zorder=3, linespacing=1.2, color=INK)


def farrow(x1, y1, x2, y2, color, lw):
    ov.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=3))


TOP = 2.22                     # bottom of the upper row
# ------------------------------------------------------------------ (a) federated topology
panel(0.04, TOP, 3.5, H - TOP - 0.04, "(a) Federated topology")
deg = set(E["deg"].tolist()); hosp = E["hosp"]; sizes = E["sizes"]
sx, sw, sy, sh = 1.79, 1.34, 3.5, 0.38
rnode(sx - sw / 2, sy, sw, sh, "Server\nconsensus $\\tau$, weights $\\omega_k$", "#fdf3ee", K_ORANGE)
cxs = np.linspace(0.58, 3.0, 5); cw, ch, cyb = 0.44, 0.6, 2.72
for k, cx in enumerate(cxs):
    d = k in deg
    ov.add_patch(FancyBboxPatch((cx - cw / 2, cyb), cw, ch, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc="#fdecec" if d else "#eef4fc", ec=K_ORANGE if d else K_BLUE, lw=0.9, zorder=2))
    ov.add_patch(Rectangle((cx - 0.09, cyb + 0.38), 0.18, 0.16, fc="white", ec=SUB, lw=0.5, zorder=3))
    ov.text(cx, cyb + 0.46, "+", ha="center", va="center", weight="bold", color=K_ORANGE if d else K_BLUE, zorder=4)
    ov.text(cx, cyb + 0.25, f"$C_{k + 1}$", ha="center", va="center", zorder=4, color=INK)
    ov.text(cx, cyb + 0.09, f"{hosp[k]} h.", ha="center", va="center", zorder=4, color=SUB)
    xs_ = sx - 0.36 + 0.18 * k
    farrow(cx - 0.05, cyb + ch, xs_ - 0.03, sy, K_BLUE, 0.7)
    farrow(xs_ + 0.03, sy, cx + 0.05, cyb + ch, GRAY, 0.6)
ov.text(0.13, 3.7, "$\\uparrow$ $\\tau^T_k,\\tau^S_k,\\phi_k,\\Delta_k$", color=BLUE_D, va="center")
ov.text(2.6, 3.7, "$\\downarrow$ $\\theta,\\tau$", color=SUB, va="center")
ov.text(1.79, 2.46, "h. = hospitals, each assigned whole to one client (non-IID);\n"
        "orange = degraded sensors ($\\rho=4$);\nonly $2d+1$ scalars + update per round",
        ha="center", va="center", color=SUB, linespacing=1.15)

# ------------------------------------------------------------------ (c) aggregation weights (seed 0)
panel(3.62, TOP, 3.5, H - TOP - 0.04, "(c) Aggregation weights, seed 0")
share = sizes / sizes.sum(); fin = E["w"][-1]
axb = fig.add_axes([4.15 / W, 2.78 / H, 2.85 / W, 0.95 / H])
axb.set_facecolor("none")
x = np.arange(5)
axb.bar(x - 0.19, share, 0.36, color=K_GRAY, label="data share (FedAvg)")
axb.bar(x + 0.19, fin, 0.36, color=[K_ORANGE if k in deg else K_BLUE for k in range(5)], label=r"$\omega_k$, round 30")
axb.set_xticks(x); axb.set_xticklabels([f"$C_{k + 1}$" for k in range(5)])
axb.set_ylabel("aggregation weight"); axb.set_ylim(0, 0.27)
for s_ in ("top", "right"):
    axb.spines[s_].set_visible(False)
for s_ in ("left", "bottom"):
    axb.spines[s_].set_linewidth(0.5); axb.spines[s_].set_color("#8a897f")
axb.tick_params(length=2, pad=1.5)
axb.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.32), handlelength=1.0, columnspacing=1.0)
ov.text(5.37, 2.36, r"$c_k=e^{-\kappa\max(0,\,\phi_k-\phi_0)}$,   $\omega_k^t\propto(1-\gamma)\,\omega_k^{t-1}+\gamma\,n_k c_k$",
        ha="center", va="center", color=SUB)

# ------------------------------------------------------------------ (b) client pipeline
panel(0.04, 0.03, 7.08, TOP - 0.12, "(b) Client-side self-correction and prediction")
X, Xf, Of, mat, flag, Xc = (E[k] for k in ("X", "Xf", "Of", "mat", "flag", "Xc"))
miss = Of == 0
yb, hb = 0.32, 1.12           # heatmap y and height
yc = yb + hb / 2              # centre line of the pipeline
heat(0.62, yb, 0.62, hb, Xf, miss, mat, K_ORANGE, True)
ov.text(0.93, yb + hb + 0.1, r"$\widetilde{\mathbf{X}}$", ha="center")
bw, bh = 0.78, 0.5
bx = [1.42, 2.38, 3.34, 4.30]
labels = ["Two-view\nmasking", "Reconstruction\n" + r"$\hat{\mathbf{X}}=\mathbf{B}+\boldsymbol{\delta}$",
          "Residual test\n" + r"$r^V>\tau^V$", "Selective\nreplacement"]
arrow(1.25, yc, bx[0], yc)
for i, (x0, t) in enumerate(zip(bx, labels)):
    box(x0, yc - bh / 2, bw, bh, t)
    if i < 3:
        arrow(x0 + bw, yc, bx[i + 1], yc)
arrow(bx[2] + bw / 2, yc + bh / 2 + 0.36, bx[2] + bw / 2, yc + bh / 2)
ov.text(bx[2] + bw / 2, yc + bh / 2 + 0.45, r"$\boldsymbol{\tau}^T,\ \boldsymbol{\tau}^S$ from server", ha="center")
heat(5.27, yb, 0.62, hb, Xc, np.zeros_like(miss), flag, "black", False)
ov.text(5.58, yb + hb + 0.1, r"$\bar{\mathbf{X}}$", ha="center")
arrow(bx[3] + bw, yc, 5.26, yc)
box(6.12, yc - 0.25, 0.5, 0.5, "$P$")
arrow(5.9, yc, 6.12, yc)
box(6.02, 0.03, 0.7, 0.26, r"$\mathbf{O}$, NEWS2")
arrow(6.37, 0.29, 6.37, yc - 0.25)
arrow(6.62, yc, 6.86, yc)
ov.text(6.98, yc, r"$\hat{p}$", ha="center", va="center")
arrow(6.37, yc + 0.25, 6.37, yc + 0.62)
ov.text(6.37, yc + 0.7, r"$\Delta_k,\ \phi_k$ to server", ha="center")
fig.savefig(OUT)
print("saved", OUT)
