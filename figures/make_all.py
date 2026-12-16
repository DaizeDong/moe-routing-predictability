"""Redraw the main figures of "How Predictable Is Expert Routing in MoE Models?" from results/.

Every figure of the paper, named by its number (written as SVG and PDF, plus PNG with --png):
  fig01_hero          (a) forking schematic, (b) median ceiling and return lift against steps ahead
  fig02_fork          forking a decoding state into eight sampled branches (no data)
  fig03_ceiling       ceiling rho(N) against steps ahead for each of the sixteen chat MoE models
  fig04_overview      ceiling at N = 1 and 64, routing memory tau and linear captured share per model
  fig05_experts       (a) return lift, (b) branch agreement, (c) experts used in a 64-token window
  fig06_captured      routing variance split by the best predictor at N = 1, 2, 4 and 16
  fig07_models_kappa  captured share of the best predictor per checkpoint
  fig08_ablation      change in captured share from data, architecture and signal changes
  fig09_signals       captured share lost at N = 1 when one signal family is dropped
  fig10_ladder        (a) information ladder at N = 16, (b) continuation averaging
  fig11_stages        (a) captured share per training stage, (b) predictor transfer across stages
  fig12_models_cache  modeled decode time saved per checkpoint
  fig13_cache         modeled decode time per step under LRU, LFU and prediction-driven eviction

Models are ordered by lab as in Table 1 of the paper and colored by lab.

Usage (from the repository root):
  python figures/make_all.py [--only fig03_ceiling ...] [--png [DIR]] [--results results] [--out figures/out]

--png alone writes PNG previews next to the SVG and PDF files. Runs on CPU in about ten seconds.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ---------------------------------------------------------------- style
FULL_W = 6.8
HALF_W = 3.3
CORAL = "#E4572E"         # deployable predictors
VIOLET = "#7C5CDB"        # information from later steps and oracles
VIOLET_LIGHT = "#C4B5FD"  # predictable part a predictor misses
TEAL = "#0F9D8A"
SAND = "#C9B79C"
GRAY = "#7A7A7A"

# Lab colors and Table 1 order of the paper. Further models of one lab are dashed, then dotted.
LAB_COLOR = {
    "Ai2": "#F0529C", "DeepSeek": "#4D6BFE", "AMD": "#ED1C24", "Moonshot AI": "#1F2430",
    "inclusionAI": "#00A6A6", "OpenAI": "#10A37F", "Thinking Machines": "#9A7B4F", "Qwen": "#8B5CF6",
    "Z.ai": "#D97706", "Xiaomi": "#FF6900",
}
LINE = {0: "-", 1: "--", 2: ":"}
HATCH = {0: "", 1: "////", 2: "...."}
INK = "#1F2430"
MUTED = "#6B7280"
GRID = "#E5E7EB"


def lab_styles(summary):
    """{official model name: (color, line style, hatch)} in Table 1 order, from all_models_summary.csv."""
    out, seen = {}, {}
    for r in summary.itertuples():
        v = min(seen.get(r.lab, 0), 2)
        seen[r.lab] = v + 1
        out[r.model] = (LAB_COLOR[r.lab], LINE[v], HATCH[v])
    return out


def wrap2(name):
    """Break a model name at the hyphen nearest its middle."""
    cuts = [i for i, ch in enumerate(name) if ch == "-"]
    if not cuts:
        return name
    i = min(cuts, key=lambda c: abs(c - len(name) / 2))
    return name[:i + 1] + "\n" + name[i + 1:]


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.3, "lines.markersize": 4,
        "legend.frameon": False, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_label(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="right", va="bottom")


# ---------------------------------------------------------------- Title Case pass
SMALL = {"a", "an", "the", "and", "but", "or", "nor", "for", "so", "yet",
         "of", "in", "on", "at", "to", "by", "up", "via", "with", "from", "into", "as", "per", "vs"}


def _cap_word(w, first, last):
    core = re.sub(r"^[^A-Za-z]+|[^A-Za-z0-9@]+$", "", w)
    if not core or len(core) == 1 or re.search(r"\d", core) or core[1:] != core[1:].lower():
        return w
    if "-" in w:
        return "-".join(_cap_word(p, True, True) for p in w.split("-"))
    if core.lower() in SMALL and not (first or last):
        return w.replace(core, core.lower(), 1)
    return w.replace(core, core[0].upper() + core[1:], 1)


def title_case(s):
    if not s or not re.search(r"[A-Za-z]{2}", s):
        return s
    tokens = re.split(r"(\s+)", s)
    words = [i for i, t in enumerate(tokens) if t.strip() and re.search(r"[A-Za-z]", t)]
    out = list(tokens)
    for n, i in enumerate(words):
        first = n == 0 or tokens[i - 2].endswith(":") if i >= 2 else n == 0
        out[i] = _cap_word(tokens[i], first, n == len(words) - 1)
    return "".join(out)


def title_case_figure(fig):
    def fix(t):
        t.set_text(title_case(t.get_text()))

    for ax in fig.axes:
        fix(ax.xaxis.label)
        fix(ax.yaxis.label)
        fix(ax.title)
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels()
            new = [title_case(t.get_text()) for t in labels]
            if labels and new != [t.get_text() for t in labels]:
                axis.set_ticks(axis.get_ticklocs())
                axis.set_ticklabels(new, fontsize=labels[0].get_fontsize())
        for t in ax.texts:
            fix(t)
        leg = ax.get_legend()
        if leg:
            fix(leg.get_title())
            for t in leg.get_texts():
                fix(t)
    for t in fig.texts:
        # Long footnotes are paper captions; the blog states them in prose instead.
        if len(t.get_text()) > 80:
            t.set_visible(False)
        else:
            fix(t)


# ---------------------------------------------------------------- shared
# The five fully analyzed checkpoints: results key and official name, in Table 1 order.
MODELS = [("Instella-SFT", "Instella-MoE-16B-A3B-SFT"), ("Instella-Think", "Instella-MoE-16B-A3B-Think"),
          ("Moonlight-Instruct", "Moonlight-16B-A3B-Instruct"),
          ("Qwen3-Instruct-2507", "Qwen3-30B-A3B-Instruct-2507"), ("Qwen3-Thinking-2507", "Qwen3-30B-A3B-Thinking-2507")]


def summary_all(res):
    return pd.read_csv(res / "models" / "all_models_summary.csv")
K = "kappa_over_rho_matched"


class Saver:
    def __init__(self, out, png):
        self.out, self.png = out, png

    def __call__(self, fig, name):
        for ext in ("svg", "pdf"):
            fig.savefig(self.out / f"{name}.{ext}", bbox_inches="tight", transparent=True)
        if self.png:
            fig.savefig(self.png / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=200)
        plt.close(fig)
        print("wrote", name)


def rho_all(res):
    rho = pd.read_csv(res / "ceiling" / "rho.csv", dtype={"layer": str})
    return rho[(rho.cohort == "horizon_complete") & (rho.layer == "all")]


def memory_all(res):
    mem = pd.read_csv(res / "ceiling" / "memory.csv", dtype={"layer": str})
    return mem[(mem.layer == "all") & (mem.fit == "including_N0") & (mem.estimator == "jackknife")].set_index("model")


# ---------------------------------------------------------------- figures
def fig_fork(res, save):
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.6))
    t0, T = 10, 26
    ax.plot(np.arange(t0 + 1), np.zeros(t0 + 1), color=CORAL, lw=2.2)
    ax.text(t0 / 2, 0.25, "Shared History\n(Prompt + Tokens up to Step t)",
            ha="center", va="bottom", color=CORAL, fontsize=8)
    ax.scatter([t0], [0], color=CORAL, zorder=5, s=25)
    ax.text(t0 - 0.3, -0.25, "Fork Point at Step t", ha="right", va="top", fontsize=8)
    for _ in range(8):
        steps = np.arange(t0, T + 1)
        walk = np.concatenate([[0], np.cumsum(rng.normal(0, 0.2, len(steps) - 1))])
        ax.plot(steps, walk, color=VIOLET, lw=1.0, alpha=0.85)
    xN = t0 + 6
    ax.plot([xN, xN], [-1.6, 1.8], color=GRAY, ls="--", lw=0.8)
    ax.text(xN, 1.9, "Step t+N: Compare the Experts Each Branch Selects",
            fontsize=8, va="bottom", ha="center")
    ax.text(T + 0.4, 0, "8 Sampled\nBranches", fontsize=8, va="center", color=VIOLET)
    ax.text((T + 4) / 2, -2.2,
            "Agreement Across Branches = Fixed by the Past (Ceiling ρ).   "
            "Disagreement = Decided by Future Sampling.",
            fontsize=8, color=GRAY, ha="center")
    ax.set_xlim(-0.5, T + 4.5)
    ax.set_ylim(-2.5, 2.4)
    ax.axis("off")
    save(fig, "fig02_fork")


def fig_ceiling(res, save):
    s = summary_all(res)
    sty = lab_styles(s)
    tau = s.set_index("model").tau
    rho = pd.read_csv(res / "models" / "all_models_rho.csv")
    Ns = [1, 2, 4, 8, 16, 32, 64]
    fig, ax = plt.subplots(figsize=(FULL_W, 3.4))
    for name in s.model:
        d = rho[rho.model == name].set_index("N")
        if d.empty:
            continue
        c, ls, _ = sty[name]
        ax.plot(Ns, d.loc[Ns, "rho"], color=c, ls=ls, marker="o", ms=2.4, lw=1.2,
                label=f"{name} (τ = {tau[name]:.1f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_xlabel("Steps Ahead N")
    ax.set_ylabel("Ceiling ρ(N)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.3,
              title="Model (Routing Memory τ, Steps)", title_fontsize=6.8)
    save(fig, "fig03_ceiling")


def fig_captured(res, save):
    rho = rho_all(res)
    Ns = [1, 2, 4, 16]
    rho_mean = {n: rho[rho.N.astype(str) == str(n)].rho.mean() for n in Ns}

    # Best predictor per lead on the five fully analyzed checkpoints, as in the paper's figure script.
    # N = 1, 2, 4: results/predictors/head_scores.csv, model == macro_mean, predictor == head,
    # kappa_over_rho_matched with 95% interval. N = 16: the linear predictor leads, the mean over the
    # five checkpoints of capture in results/predictors/linear_stack_scores.csv (predictor stack_all).
    kappa = {1: (0.5530, 0.5460, 0.5582), 2: (0.3856, 0.3756, 0.3925), 4: (0.2634, 0.2529, 0.2706), 16: (0.3455, 0.327, 0.359)}
    r2 = {1: 0.5085, 2: 0.3298, 4: 0.1975, 16: 0.1514}

    cap = np.array([r2[n] for n in Ns])
    rh = np.array([rho_mean[n] for n in Ns])
    unc = rh - cap
    irr = 1 - rh

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    x = np.arange(len(Ns))
    w = 0.62
    ax.bar(x, cap, w, color=CORAL, label="Explained by the Best Predictor (R²)")
    ax.bar(x, unc, w, bottom=cap, color=VIOLET_LIGHT, label="Predictable Part It Misses (ρ − R²)")
    ax.bar(x, irr, w, bottom=rh, color="#D9D9D9", label="No Predictor Can Explain (1 − ρ)")
    for i, n in enumerate(Ns):
        k, lo, hi = kappa[n]
        ax.text(i, 1.02, f"κ = {k:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i, cap[i] / 2, f"{cap[i]:.2f}", ha="center", va="center", color="white", fontsize=8)
        ax.text(i, cap[i] + unc[i] / 2, f"{unc[i]:.2f}", ha="center", va="center", fontsize=8)
        ax.text(i, rh[i] + irr[i] / 2, f"{irr[i]:.2f}", ha="center", va="center", fontsize=8, color=GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {n}" for n in Ns])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Share of Routing Variance")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=7.5)
    title_case_figure(fig)
    save(fig, "fig06_captured")
    print("  rho_mean", {n: round(rho_mean[n], 4) for n in Ns})
    print("  kappa*rho_mean", [round(kappa[n][0] * rho_mean[n], 4) for n in Ns])


def fig_ladder(res, save):
    d = pd.read_csv(res / "ladder" / "ladder_scores.csv")
    d = d[(d.model == "macro5") & (d.scope == "gt4") & (d.N == 16)].set_index("stage").recall_k * 100
    rungs = [("1", "Features at t\n(Deployable)"), ("2", "+ True Token\nat t+N"),
             ("4_all_full", "+ Earlier\nLayers' States\nat t+N"), ("5_full", "+ Target\nLayer's Input\nat t+N")]
    s = pd.read_csv(res / "predictors" / "head_scores.csv")
    s = s[s.model == "macro_mean"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL_W, 3.0), gridspec_kw={"width_ratios": [1.4, 1]})
    for i, (st, lab) in enumerate(rungs):
        v = float(d.loc[st])
        ax.bar(i, v, 0.6, color=CORAL if i == 0 else VIOLET_LIGHT, edgecolor=CORAL if i == 0 else VIOLET, lw=0.8)
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([l for _, l in rungs], fontsize=7)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Recall 16 Steps Ahead (%)")
    ax.set_title("Information Ladder", fontsize=8.5)
    panel_label(ax, "a", dx=0.0, dy=1.06)
    w = 0.36
    for j, (pred, col, lab) in enumerate([("head", CORAL, "Deployable Predictor"), ("merged_4", VIOLET, "Predictor and Four Other Branches")]):
        for i, n in enumerate([1, 16]):
            r = s[(s.N == n) & (s.predictor == pred)].iloc[0]
            v, lo, hi = r[K], r[K + "_lo95"], r[K + "_hi95"]
            x = i + (j - 0.5) * w
            bx.bar(x, v, w, color=col, label=lab if i == 0 else None)
            bx.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="black", capsize=2, lw=0.8)
            bx.text(x, hi + 0.03, f"{v:.2f}", ha="center", fontsize=8)
    bx.set_xticks([0, 1])
    bx.set_xticklabels(["N = 1", "N = 16"])
    bx.set_ylim(0, 1.25)
    bx.set_ylabel("Captured Share κ")
    bx.set_title("Continuation Averaging", fontsize=8.5)
    bx.legend(fontsize=6.8, loc="upper right")
    panel_label(bx, "b", dx=0.0, dy=1.06)
    fig.tight_layout(w_pad=2)
    save(fig, "fig10_ladder")


def fig_cache(res, save):
    c = pd.read_csv(res / "cache" / "net_speedup.csv")
    c = c[(c.model == "macro5") & (c.condition == "clean") & (c.cache_over_k == 4) & (c["head"] == "N1")]
    links = [("mi250x_host25", "25 GB/s"), ("mi250x_xgmi50", "50 GB/s"), ("mi250x_xgmi200", "200 GB/s")]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.9))
    for ax, B, L in zip(axs, (1, 8), "ab"):
        w = 0.26
        top = 0
        for i, (p, lab) in enumerate(links):
            r = c[(c.batch == B) & (c.profile == p)].iloc[0]
            vals = [("LRU", r.lru_ms, "#BFBFBF"), ("LFU", r.lfu_ms, GRAY), ("Prediction-Driven", r.batch_step_ms, CORAL)]
            for j, (nm, v, col) in enumerate(vals):
                ax.bar(i + (j - 1) * w, v, w, color=col, label=nm if i == 0 else None)
                top = max(top, v)
            best = min(r.lru_ms, r.lfu_ms)
            ax.text(i + w, r.batch_step_ms + 0.02 * top, f"−{100 * (best - r.batch_step_ms) / best:.0f}%", ha="center", fontsize=7.5, color=CORAL)
        ax.set_xticks(range(3))
        ax.set_xticklabels([l for _, l in links])
        ax.set_xlabel("Link Speed for Loading Experts")
        ax.set_ylabel("Modeled Decode Time per Step (ms)")
        ax.set_title(f"Batch Size {B}", fontsize=8.5)
        ax.set_ylim(0, top * 1.15)
        panel_label(ax, L, dx=0.0, dy=1.06)
    axs[0].legend(fontsize=7, loc="upper right", title="Eviction Policy", title_fontsize=7)
    fig.tight_layout(w_pad=2)
    save(fig, "fig13_cache")


def fig_ablation(res, save):
    P = res / "predictors"

    def tri(df, n):
        r = df[df.N == n].iloc[0]
        return float(r[K]), float(r[K + "_lo95"]), float(r[K + "_hi95"])

    a = pd.read_csv(P / "training_budget_deltas.csv")
    a = a[(a.model == "macro") & (a.arch == "tf1")]
    b = pd.read_csv(P / "data_curve_deltas.csv")
    b = b[(b.model == "macro") & (b.arch == "tf1") & (b.effect == "adjacent_data")]
    ar = pd.read_csv(P / "architecture_deltas.csv")
    ar = ar[ar.model == "macro"]
    # Best predictor per lead: head_scores.csv (macro_mean, head) at N = 1 and the linear predictor at N = 16.
    frozen = {1: 0.5530, 16: 0.3455}
    # Absolute kappa from the exploratory tables; paired intervals not available. Source rows:
    #   denoise_ensemble_macro.csv      model == macro, kappa_over_rho (N=1 validation_stream, N=16 equal_all)
    #   linear_nonlinear_merge_macro.csv model == macro_model_mean, predictor == linear_nonlinear, capture
    #   attention_signals_macro.csv     model == macro, kappa_over_rho (N=1 fixed_best_merge, N=16 fixed_tf1_merge)
    #   distilled_students.csv          model == macro, name == mlp8, kappa_over_rho_matched
    point = {
        "Output Averaging": {1: 0.5755, 16: 0.3527},
        "Linear + Nonlinear Merge": {1: 0.57621, 16: 0.35511},
        "Attention-Head Signals": {1: 0.5620, 16: 0.3050},
        "Distilled Width-8 Student": {1: 0.2323, 16: 0.2707},
    }
    rows = [
        ("Training Budget", "More Updates on 400 Sequences", lambda n: tri(a[a.effect == "extra_updates"], n)),
        ("Training Budget", "Data 400 → 1,400 (Same Updates)", lambda n: tri(a[a.effect == "extra_data_equal_updates"], n)),
        ("Training Budget", "Data 7k → 14k (Fixed Budget)", lambda n: tri(b[b.candidate == "14k_equal"], n)),
        ("Training Budget", "Data 14k → 18.9k (Fixed Budget)", lambda n: tri(b[b.candidate == "max_equal"], n)),
        ("Architecture", "Architecture Search", lambda n: tri(ar, n)),
    ] + [("Signals and Ensembling" if "Student" not in k else "Cheaper Predictor", k, (lambda k: lambda n: (point[k][n] - frozen[n], None, None))(k))
         for k in point]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    gcol = {"Training Budget": VIOLET, "Architecture": TEAL, "Signals and Ensembling": CORAL, "Cheaper Predictor": SAND}
    for ax, n, L in zip(axs, (1, 16), "ab"):
        for yi, (g, lab, f) in zip(y, rows):
            v, lo, hi = f(n)
            if lo is None:
                ax.plot(v, yi, "o", mfc="white", mec=gcol[g], ms=5)
            else:
                ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="o", color=gcol[g], ms=5, capsize=2, lw=1)
            lab_v = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
            ax.text(v, yi - 0.38, lab_v, fontsize=6.3, ha="center", va="top", color=gcol[g])
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-0.9, len(rows) - 0.5)
        ax.set_xlabel("Change in Captured Share κ")
        ax.set_title(f"N = {n} (Best Predictor κ = {frozen[n]:.2f})", fontsize=8.5)
        panel_label(ax, L, dx=0.0, dy=1.04)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([lab for _, lab, _ in rows], fontsize=7.5)
    for g, col in gcol.items():
        axs[1].plot([], [], "o", color=col, label=g)
    axs[1].plot([], [], "o", mfc="white", mec="black", label="Point Estimate Only")
    fig.legend(*axs[1].get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig08_ablation")


def best_rows(res):
    """Best predictor per checkpoint and lead: trained heads at N = 1, 2, 4 and the linear predictor at N = 16."""
    s = pd.read_csv(res / "predictors" / "head_scores.csv")
    s = s[s.predictor == "head"]
    lin = pd.read_csv(res / "predictors" / "linear_stack_scores.csv").set_index(["model", "N"])
    out = {}
    for key, _ in MODELS:
        r = s[s.model == key].set_index("N")
        vals = [(r.loc[n, K], r.loc[n, K + "_lo95"], r.loc[n, K + "_hi95"]) for n in (1, 2, 4)]
        q = lin.loc[(key, 16)]
        out[key] = vals + [(q.capture, q.capture_low, q.capture_high)]
    return out


def fig_models_kappa(res, save):
    sty = lab_styles(summary_all(res))
    best = best_rows(res)
    Ns = [1, 2, 4, 16]
    alphas = [1.0, 0.72, 0.5, 0.32]
    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    w = 0.8 / len(Ns)
    for i, (key, name) in enumerate(MODELS):
        c, _, h = sty[name]
        for j, (v, lo, hi) in enumerate(best[key]):
            xx = i + (j - (len(Ns) - 1) / 2) * w
            ax.bar(xx, v, w * 0.92, color=c, alpha=alphas[j], hatch=h, edgecolor="white", lw=0.5, zorder=2)
            ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=1.5, lw=0.6, zorder=3)
            ax.text(xx, hi + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_ylim(0, 0.75)
    ax.set_yticks([0, 0.3, 0.6])
    ax.set_ylabel("Captured Share κ")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([wrap2(name) for _, name in MODELS], fontsize=7.5, linespacing=1.1)
    ax.tick_params(axis="x", length=0)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=INK, alpha=a) for a in alphas], [f"N = {n}" for n in Ns], loc="lower right",
              bbox_to_anchor=(1.0, 1.0), ncol=4, fontsize=7.5, handlelength=1.0)
    ygrid(ax)
    fig.tight_layout()
    save(fig, "fig07_models_kappa")


def fig_models_cache(res, save):
    sty = lab_styles(summary_all(res))
    d = pd.read_csv(res / "cache" / "net_speedup.csv")
    d = d[(d.condition == "clean") & (d.cache_over_k == 4) & (d.batch == 1) & (d.profile == "mi250x_host25")]
    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    w = 0.36
    for i, (key, name) in enumerate(MODELS):
        c, _, h = sty[name]
        for j, (hd, a) in enumerate([("N1", 1.0), ("H16", 0.5)]):
            r = d[(d.model == key) & (d["head"] == hd)].iloc[0]
            v, lo, hi = r.saved_vs_best_pct, r.saved_vs_best_pct_lo, r.saved_vs_best_pct_hi
            xx = i + (j - 0.5) * w
            ax.bar(xx, v, w * 0.92, color=c, alpha=a, hatch=h, edgecolor="white", lw=0.5, zorder=2)
            ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=2, lw=0.7, zorder=3)
            ax.text(xx, hi + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 10, 20])
    ax.set_ylabel("Modeled Decode Time Saved (%)")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([wrap2(name) for _, name in MODELS], fontsize=7.5, linespacing=1.1)
    ax.tick_params(axis="x", length=0)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=INK, alpha=a) for a in (1.0, 0.5)], ["Next-Step Predictor", "16-Step Predictor"],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=7.5, handlelength=1.2)
    ygrid(ax)
    fig.tight_layout()
    save(fig, "fig12_models_cache")


def chat_models(res):
    s = summary_all(res)
    return s[s.chat == 1]


def fig_hero(res, save):
    from matplotlib.colors import to_rgb
    from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
    from matplotlib.path import Path as MPath

    Ns = [1, 2, 4, 8, 16, 32, 64]
    rho = pd.read_csv(res / "models" / "all_models_rho.csv")
    rho_all = np.array([rho[rho.model == m].set_index("N").loc[Ns, "rho"].values for m in chat_models(res).model])
    ec = pd.read_csv(res / "models" / "expert_consistency.csv")
    ec = ec[ec.metric == "trunk_lift"]
    lift_all = np.array([g.set_index("N").loc[Ns, "value"].values for _, g in ec.groupby("model")
                         if set(Ns) <= set(g.N)])

    def tint(c, a):
        return tuple(1 - a * (1 - np.array(to_rgb(c))))

    fig = plt.figure(figsize=(7.0, 2.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[4.0, 2.06], hspace=0.22, wspace=0.26,
                          left=0.005, right=0.99, bottom=0.14, top=0.9)
    axa = fig.add_subplot(gs[:, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_l = fig.add_subplot(gs[1, 1], sharex=ax_r)

    # (a) Schematic: four branches select the same experts at t+1 and different ones at t+64. Illustrative only.
    E, cs, cg = 6, 1.35, 0.3
    row_w = E * (cs + cg) - cg
    col_x = [16.8, 30.2]
    row_c = [13.2, 9.8, 6.4, 3.0]
    picks = [[{1, 4}] * 4, [{0, 4}, {2, 5}, {1, 3}, {3, 5}]]
    empty = tint(INK, 0.10)
    yc = np.mean(row_c)
    toks, tw, tg, th = ["The", "cat", "sat", "on"], 2.7, 0.35, 1.9
    for i, wd in enumerate(toks):
        x = i * (tw + tg)
        axa.add_patch(FancyBboxPatch((x, yc - th / 2), tw, th, boxstyle="round,pad=0,rounding_size=0.3",
                                     fc="white", ec=INK, lw=0.8, zorder=3))
        axa.text(x + tw / 2, yc - 0.05, wd, ha="center", va="center", fontsize=8, color=INK, zorder=4)
    past_end = len(toks) * (tw + tg) - tg
    fork = (past_end + 1.4, yc)
    axa.plot([past_end, fork[0]], [yc, yc], color=INK, lw=1.2, zorder=2)
    axa.scatter([fork[0]], [yc], s=22, color=INK, edgecolor="white", lw=0.8, zorder=5)
    axa.text(past_end - tw / 2, yc - th / 2 - 0.45, "Step t", ha="center", va="top", fontsize=7, color=INK)
    axa.text(past_end / 2, yc + th / 2 + 0.5, "Shared Past", ha="center", va="bottom", fontsize=8.5, color=INK)
    axa.text(fork[0] + 0.6, row_c[-1], "Sampled Branches", ha="right", va="center", fontsize=7, color=MUTED)
    for y in row_c:
        (x0, y0), (x1, y1) = fork, (col_x[0] - 0.3, y)
        dx = (x1 - x0) * 0.55
        path = MPath([(x0, y0), (x0 + dx, y0), (x1 - dx, y1), (x1, y1)],
                     [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        axa.add_patch(PathPatch(path, fc="none", ec=VIOLET, lw=1.0, zorder=2))
        axa.plot([col_x[0] + row_w + 0.35, col_x[1] - 0.35], [y, y], color=VIOLET, lw=1.0, ls=(0, (1.5, 2.0)))
    top, bot = row_c[0] + cs / 2, row_c[-1] - cs / 2
    notes = [("Same Experts", "All 4 Branches Agree"), ("Different Experts", "No Common Expert")]
    for x0, rows, lab, (n1, n2) in zip(col_x, picks, ["t+1", "t+64"], notes):
        xm = x0 + row_w / 2
        axa.text(xm, top + 0.4, lab, ha="center", va="bottom", fontsize=8.5, color=INK)
        for y, sel in zip(row_c, rows):
            for e in range(E):
                axa.add_patch(Rectangle((x0 + e * (cs + cg), y - cs / 2), cs, cs, lw=0, zorder=3,
                                        fc=VIOLET if e in sel else empty))
        axa.text(xm, bot - 0.5, n1, ha="center", va="top", fontsize=8, color=INK)
        axa.text(xm, bot - 1.85, n2, ha="center", va="top", fontsize=7, color=MUTED)
    for i, (fc, lab) in enumerate([(VIOLET, "Selected Expert"), (empty, "Unselected Expert")]):
        yy = top + 2.5 - i * 1.75
        axa.add_patch(Rectangle((0, yy - cs / 2), cs, cs, lw=0, fc=fc, zorder=3))
        axa.text(cs + 0.5, yy - 0.05, lab, ha="left", va="center", fontsize=7, color=INK)
    axa.set_xlim(-0.1, col_x[1] + row_w + 0.1)
    axa.set_ylim(bot - 3.0, top + 3.9)
    axa.set_aspect("equal", adjustable="datalim")
    axa.axis("off")
    axa.set_title("(a)", fontsize=9, pad=4)

    # (b) Thin gray lines are single models, the colored line is the median over models.
    for ax, allv, col in ((ax_r, rho_all, VIOLET), (ax_l, lift_all, TEAL)):
        for v in allv:
            ax.plot(Ns, v, color=tint(INK, 0.22), lw=0.7, zorder=2)
        ax.plot(Ns, np.median(allv, axis=0), color=col, lw=1.8, marker="o", ms=3.2, zorder=4)
        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ygrid(ax)
    med = np.median(rho_all, axis=0)
    ax_r.set_ylim(0, 1.06)
    ax_r.set_yticks([0, 0.5, 1])
    ax_r.set_yticklabels(["0", "0.5", "1"])
    ax_r.set_ylabel("Ceiling ρ(N)")
    ax_r.text(Ns[0] * 1.12, med[0] + 0.02, f"{med[0]:.2f}", fontsize=7, color=INK, ha="left", va="bottom")
    plt.setp(ax_r.get_xticklabels(), visible=False)
    ax_l.set_yscale("log", base=2)
    ax_l.set_yticks([1, 4, 16])
    ax_l.set_yticklabels(["1×", "4×", "16×"])
    ax_l.minorticks_off()
    ax_l.set_ylim(0.8, 32)
    ax_l.axhline(1, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax_l.set_ylabel("Return Lift")
    ax_l.set_xticks([1, 4, 16, 64])
    ax_l.set_xticklabels(["1", "4", "16", "64"])
    ax_l.set_xlim(0.85, 75)
    ax_l.set_xlabel("Steps Ahead N")
    fig.align_ylabels([ax_r, ax_l])
    ax_r.set_title("(b)", fontsize=9, pad=4)
    save(fig, "fig01_hero")


def fig_experts(res, save):
    from matplotlib.lines import Line2D

    chat = chat_models(res)
    sty = lab_styles(summary_all(res))
    ec = pd.read_csv(res / "models" / "expert_consistency.csv")
    names = list(chat.model)
    fig = plt.figure(figsize=(FULL_W, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.5, wspace=0.32)
    axa, axb, axc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    for name in names:
        d = ec[ec.model == name]
        c, ls, _ = sty[name]
        kw = dict(color=c, ls=ls, marker="o", ms=2.4, lw=1.2, zorder=3)
        a = d[d.metric == "trunk_lift"].sort_values("N")
        if len(a):
            axa.plot(a.N.astype(int), a.value, **kw)
        b = d[d.metric == "branch_all8_union_fraction"].sort_values("N")
        axb.plot(b.N.astype(int), b.value, **kw)
    for ax in (axa, axb):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64])
        ax.set_xticklabels(["1", "4", "16", "64"])
        ax.minorticks_off()
        ax.set_xlim(0.85, 75)
        ax.set_xlabel("Steps Ahead N")
        ygrid(ax)
    axa.set_yscale("log", base=2)
    axa.set_yticks([1, 4, 16])
    axa.set_yticklabels(["1×", "4×", "16×"])
    axa.minorticks_off()
    axa.set_ylim(0.9, 28)
    axa.axhline(1, color=MUTED, lw=0.8, ls=":", zorder=2)
    axa.set_ylabel("Times More Likely than Chance")
    axa.set_title("(a)  An Expert Stays Selected", fontsize=9)
    axb.set_ylim(0, 1)
    axb.set_ylabel("Share Picked by All 8")
    axb.set_title("(b)  Sampled Branches Agree", fontsize=9)
    for i, name in enumerate(names):
        c, _, h = sty[name]
        v = ec[(ec.model == name) & (ec.metric == "window64_working_set_fraction")].value
        if len(v):
            axc.bar(i, v.iloc[0], 0.74, color=c, hatch=h, edgecolor="white", lw=0.5, zorder=2)
            axc.text(i, v.iloc[0] + 0.02, f"{v.iloc[0]:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    axc.set_ylim(0, 1.12)
    axc.set_yticks([0, 0.5, 1])
    axc.set_xlim(-0.6, len(names) - 0.4)
    axc.set_xticks(range(len(names)))
    axc.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
    axc.tick_params(axis="x", length=0)
    axc.set_ylabel("Share of Experts Used")
    axc.set_title("(c)  Experts Used in a 64-Token Window", fontsize=9)
    handles = [Line2D([], [], color=sty[n][0], ls=sty[n][1], marker="o", ms=2.4, lw=1.2) for n in names]
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.835),
               handlelength=2.2, columnspacing=1.0, labelspacing=0.25)
    fig.subplots_adjust(top=0.79, left=0.1, right=0.98)
    save(fig, "fig05_experts")


def fig_signals(res, save):
    d = pd.read_csv(res / "predictors" / "signal_family_drops.csv")
    d = d[d.N == 1]
    names = list(dict.fromkeys(d.model))
    fams = [("next_token", "Next-Token Distribution", "#5B6B82"), ("hidden", "Hidden States", "#B8C2D1"),
            ("attention", "Attention", INK)]
    fig, ax = plt.subplots(figsize=(FULL_W, 3.8))
    w = 0.27
    for j, (fam, lab, c) in enumerate(fams):
        vals = [float(d[(d.model == m) & (d.family == fam)].captured_share_lost.iloc[0]) for m in names]
        ax.bar(np.arange(len(names)) + (j - 1) * w, vals, w * 0.92, color=c, label=lab, zorder=2)
    ax.axhline(0, color=INK, lw=0.6, zorder=3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor", fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel("Captured Share Lost")
    ax.set_ylim(-0.003, 0.105)
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.1])
    ygrid(ax)
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7.5, ncol=3, handlelength=1.2)
    fig.tight_layout()
    save(fig, "fig09_signals")


def fig_stages(res, save):
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    rep = pd.read_csv(res / "models" / "post_training_representative.csv").set_index("model")
    tr = pd.read_csv(res / "models" / "post_training_transfer.csv")
    families = [
        ("AMD", "Instella-MoE-16B-A3B", [("Instella-Pretrain", "Pretrain"), ("Instella-Midtrain", "Midtrain"),
                                         ("Instella-Base", "Base"), ("Instella-SFT", "SFT"), ("Instella-DPO", "DPO"),
                                         ("Instella-Think", "Think")]),
        ("Moonshot AI", "Moonlight-16B-A3B", [("Moonlight-Base", "Base"), ("Moonlight-Instruct", "Instruct")]),
        ("Qwen", "Qwen3-30B-A3B", [("Qwen3-Base", "Base"), ("Qwen3-Instruct-2507", "Instruct-2507"),
                                   ("Qwen3-Thinking-2507", "Thinking-2507")]),
    ]
    ramp_end = {"Moonshot AI": "#3A4458"}
    fig = plt.figure(figsize=(FULL_W, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.3], width_ratios=[6, 2, 3], hspace=0.7, wspace=1.0)
    ax = fig.add_subplot(gs[0, :])
    x0, ticks, labels = 0, [], []
    for lab, fam, stages in families:
        c = LAB_COLOR[lab]
        xs = np.arange(len(stages)) + x0
        k = [rep.loc[s, "kappa"] for s, _ in stages]
        lo = [rep.loc[s, "ci_low"] for s, _ in stages]
        hi = [rep.loc[s, "ci_high"] for s, _ in stages]
        ax.bar(xs, k, 0.74, color=c, edgecolor="white", lw=0.5, zorder=2)
        ax.errorbar(xs, k, yerr=[np.subtract(k, lo), np.subtract(hi, k)], color=MUTED if lab == "Moonshot AI" else INK,
                    capsize=2, lw=0.7, ls="none", zorder=3)
        for xx, v, h in zip(xs, k, hi):
            ax.text(xx, h + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.text(xs.mean(), 1.1, fam, ha="center", va="bottom", fontsize=8, color=INK)
        ticks += list(xs)
        labels += [l for _, l in stages]
        x0 += len(stages) + 0.8
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=35, ha="right", rotation_mode="anchor", fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Captured Share κ")
    ax.set_title("(a)  Captured Share by Training Stage", fontsize=9, pad=10)
    hm = []
    for j, (lab, fam, stages) in enumerate(families):
        bx = fig.add_subplot(gs[1, j])
        hm.append(bx)
        keys = [s for s, _ in stages]
        mat = np.full((len(keys), len(keys)), np.nan)
        for a, s in enumerate(keys):
            for b, t in enumerate(keys):
                r = tr[(tr.source == s) & (tr.target == t)]
                if len(r):
                    mat[a, b] = float(r.kappa.iloc[0])
        end = ramp_end.get(lab, LAB_COLOR[lab])
        cmap = LinearSegmentedColormap.from_list(lab, [tuple(0.97 + 0.03 * v for v in to_rgb(end)), end])
        cmap.set_under(GRID)
        bx.imshow(np.where(mat < 0, -1, mat), cmap=cmap, vmin=0, vmax=1)
        for a in range(len(keys)):
            for b in range(len(keys)):
                v = mat[a, b]
                bx.text(b, a, "<0" if v < 0 else f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.6 else INK)
        short = [l for _, l in stages]
        bx.set_xticks(range(len(keys)))
        bx.set_xticklabels(short, rotation=40, ha="right", rotation_mode="anchor", fontsize=7)
        bx.set_yticks(range(len(keys)))
        bx.set_yticklabels(short, fontsize=7)
        bx.tick_params(length=0)
        bx.spines[:].set_visible(False)
        bx.set_anchor("N")
        bx.set_title(fam, fontsize=8, color=INK, pad=4)
        if j == 0:
            bx.set_ylabel("Stage Trained On")
    fig.canvas.draw()
    top = max(b.get_position().y1 for b in hm)
    xc = (hm[0].get_position().x0 + hm[-1].get_position().x1) / 2
    fig.text(xc, top + 0.04, "(b)  Predictor Transfer Across Stages", ha="center", va="bottom", fontsize=9, color=INK)
    r = fig.canvas.get_renderer()
    low = min(b.get_tightbbox(r).transformed(fig.transFigure.inverted()).y0 for b in hm)
    fig.text(xc, low - 0.015, "Stage Tested On", ha="center", va="top", fontsize=9, color=INK)
    save(fig, "fig11_stages")


def fig_overview(res, save):
    s = summary_all(res)
    sty = lab_styles(s)
    rows = list(s.itertuples())
    fig, axs = plt.subplots(1, 4, figsize=(FULL_W * 1.15, 4.8), sharey=True)
    y = np.arange(len(rows))[::-1]
    panels = [("rho1", "Ceiling ρ(1)", (0.7, 1.05), "{:.2f}"), ("rho64", "Ceiling ρ(64)", (0, 0.45), "{:.2f}"),
              ("tau", "Routing Memory\nτ (Steps)", (0, 18), "{:.1f}"),
              ("linear_capture_N1", "Linear Captured Share\nκ (N = 1)", (0, 0.7), "{:.2f}")]
    for ax, (col, title, lim, fmt) in zip(axs, panels):
        for yi, r in zip(y, rows):
            v = getattr(r, col)
            c = sty[r.model][0]
            ax.plot(v, yi, "o", color=c, ms=4.5)
            ax.text(v + 0.03 * (lim[1] - lim[0]), yi, fmt.format(v), va="center", fontsize=6.3, color=c)
        ax.set_xlim(*lim)
        ax.set_title(title, fontsize=8)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([r.model for r in rows], fontsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig04_overview")


FIGURES = {
    "fig01_hero": fig_hero, "fig02_fork": fig_fork, "fig03_ceiling": fig_ceiling, "fig04_overview": fig_overview,
    "fig05_experts": fig_experts, "fig06_captured": fig_captured, "fig07_models_kappa": fig_models_kappa,
    "fig08_ablation": fig_ablation, "fig09_signals": fig_signals, "fig10_ladder": fig_ladder,
    "fig11_stages": fig_stages, "fig12_models_cache": fig_models_cache, "fig13_cache": fig_cache,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="aggregated results directory (default: results)")
    ap.add_argument("--out", default="figures/out", help="output directory for SVG and PDF (default: figures/out)")
    ap.add_argument("--png", nargs="?", const="", default=None,
                    help="also write PNG previews, into DIR if given, else into the --out directory")
    ap.add_argument("--only", nargs="*", choices=list(FIGURES), help="draw only these figures")
    args = ap.parse_args()
    res = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    png = None if args.png is None else Path(args.png or args.out)
    if png:
        png.mkdir(parents=True, exist_ok=True)
    apply_style()
    plt.rcParams["legend.facecolor"] = "none"
    save = Saver(out, png)
    for name in args.only or FIGURES:
        FIGURES[name](res, save)


if __name__ == "__main__":
    main()
