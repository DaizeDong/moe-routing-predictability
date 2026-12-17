"""Redraw the README images: the teaser (assets/teaser.png, Figure 1 at 1600 px), the quick-start
thumbnail (assets/fig03_ceiling.png) and the GitHub social preview (assets/social_preview.png, 1280 x 640). Run from the repository root: python figures/make_assets.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
import make_all as M  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

res = ROOT / "results"
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
M.apply_style()

class S:
    def __call__(self, fig, name):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        dpi = 1600 / (bb.width + 0.2)
        fig.savefig(ASSETS / "teaser.png", bbox_inches="tight", facecolor="white", dpi=dpi)
        plt.close(fig)
M.fig_hero(res, S())


def thumb(fig, name):
    fig.savefig(ASSETS / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)


M.fig_ceiling(res, thumb)

# Social preview, 1280 x 640.
Ns = [1, 2, 4, 8, 16, 32, 64]
rho = pd.read_csv(res / "models" / "all_models_rho.csv")
s = M.summary_all(res)
chat = s[s.chat == 1].model
allv = np.array([rho[rho.model == m].set_index("N").loc[Ns, "rho"].values for m in chat])
med = np.median(allv, axis=0)
fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
fig.patch.set_facecolor("white")
fig.text(0.05, 0.88, "How Predictable Is\nExpert Routing\nin MoE Models?", fontsize=38, color=M.INK, va="top",
         fontweight="bold", linespacing=1.15)
fig.text(0.05, 0.42, "≈90% next token, ≈18% at 64 tokens,\n16 chat MoE models", fontsize=22, color=M.VIOLET, va="top",
         linespacing=1.3)
fig.text(0.05, 0.22, "Code, results and trained predictors", fontsize=16, color=M.MUTED, va="top")
fig.text(0.05, 0.14, "github.com/DaizeDong/moe-routing-predictability", fontsize=16, color=M.INK, va="top")
ax = fig.add_axes([0.64, 0.2, 0.32, 0.64])
for v in allv:
    ax.plot(Ns, v, color="#D1D5DB", lw=1.2)
ax.plot(Ns, med, color=M.VIOLET, lw=3.5, marker="o", ms=7)
ax.text(1.15, med[0] + 0.03, f"{med[0]:.2f}", fontsize=15, color=M.INK)
ax.text(64, med[-1] + 0.05, f"{med[-1]:.2f}", fontsize=15, color=M.INK, ha="center")
ax.set_xscale("log", base=2)
ax.set_xticks([1, 4, 16, 64])
ax.set_xticklabels(["1", "4", "16", "64"], fontsize=14)
ax.minorticks_off()
ax.set_ylim(0, 1.05)
ax.set_yticks([0, 0.5, 1])
ax.set_yticklabels(["0", "0.5", "1"], fontsize=14)
ax.set_xlabel("Steps Ahead N", fontsize=15)
ax.set_ylabel("Ceiling ρ(N)", fontsize=15)
fig.savefig(ASSETS / "social_preview.png", dpi=100, facecolor="white")
