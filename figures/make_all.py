"""Redraw the main figures of "How Predictable Is Expert Routing in MoE Models?" from results/.

Figures (written as SVG and PDF):
  fig_fork      forking a decoding state into eight sampled branches (no data)
  fig_ceiling   ceiling rho(N) against steps ahead for each of the sixteen MoE models
  fig_overview  ceiling at N = 1 and 64, routing memory tau and linear captured share for every model
  fig_captured  routing variance split by the best predictor at N = 1, 2, 4 and 16
  fig_ladder    (a) information ladder at N = 16, (b) deployable predictor against continuation averaging
  fig_ablation  change in captured share from data, architecture and signal changes at N = 1 and 16
  fig_models    (a) captured share of the best predictor per checkpoint, (b) cache savings per checkpoint
  fig_cache     modeled decode time per step under LRU, LFU and prediction-driven eviction

Models are ordered by lab as in Table 1 of the paper and colored by lab. The figures of the
paper add a teaser, expert recurrence, signal-family and training-stage panels that are drawn
from the research tables and are not redrawn here.

Usage (from the repository root):
  python figures/make_all.py [--results results] [--out figures/out] [--png PREVIEW_DIR]

Runs on CPU in a few seconds.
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
# from 论文/figures/style.py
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


def lab_styles(summary):
    """{official model name: (color, line style)} in Table 1 order, from all_models_summary.csv."""
    out, seen = {}, {}
    for r in summary.itertuples():
        v = seen.get(r.lab, 0)
        seen[r.lab] = v + 1
        out[r.model] = (LAB_COLOR[r.lab], LINE[min(v, 2)])
    return out


# from 论文/figures/style.py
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


# from 论文/figures/style.py
def panel_label(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="right", va="bottom")


# ---------------------------------------------------------------- Title Case pass
# from blog/figures/make_blog_figs.py (used for fig_captured, whose source script is lower case)
SMALL = {"a", "an", "the", "and", "but", "or", "nor", "for", "so", "yet",
         "of", "in", "on", "at", "to", "by", "up", "via", "with", "from", "into", "as", "per", "vs"}


# from blog/figures/make_blog_figs.py
def _cap_word(w, first, last):
    core = re.sub(r"^[^A-Za-z]+|[^A-Za-z0-9@]+$", "", w)
    if not core or len(core) == 1 or re.search(r"\d", core) or core[1:] != core[1:].lower():
        return w
    if "-" in w:
        return "-".join(_cap_word(p, True, True) for p in w.split("-"))
    if core.lower() in SMALL and not (first or last):
        return w.replace(core, core.lower(), 1)
    return w.replace(core, core[0].upper() + core[1:], 1)


# from blog/figures/make_blog_figs.py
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


# from blog/figures/make_blog_figs.py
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
            fig.savefig(self.png / f"{name}.png", bbox_inches="tight", transparent=True, dpi=110)
        plt.close(fig)
        print("wrote", name)


def rho_all(res):
    rho = pd.read_csv(res / "ceiling" / "rho.csv", dtype={"layer": str})
    return rho[(rho.cohort == "horizon_complete") & (rho.layer == "all")]


def memory_all(res):
    mem = pd.read_csv(res / "ceiling" / "memory.csv", dtype={"layer": str})
    return mem[(mem.layer == "all") & (mem.fit == "including_N0") & (mem.estimator == "jackknife")].set_index("model")


# ---------------------------------------------------------------- figures
# from blog/figures/make_fork.py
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
    save(fig, "fig_fork")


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
        c, ls = sty[name]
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
    save(fig, "fig_ceiling")


# from 论文/figures/make_captured.py (Title Case pass from blog/figures/make_blog_figs.py)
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
    save(fig, "fig_captured")
    print("  rho_mean", {n: round(rho_mean[n], 4) for n in Ns})
    print("  kappa*rho_mean", [round(kappa[n][0] * rho_mean[n], 4) for n in Ns])


# from blog/figures/make_blog_custom.py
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
    save(fig, "fig_ladder")


# from blog/figures/make_blog_custom.py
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
    save(fig, "fig_cache")


# from blog/figures/make_blog_custom.py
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
    save(fig, "fig_ablation")


# from blog/figures/make_model_compare.py
def fig_models(res, save):
    sty = lab_styles(summary_all(res))
    models = [(key, name, sty[name][0], sty[name][1]) for key, name in MODELS]
    s = pd.read_csv(res / "predictors" / "head_scores.csv")
    s = s[s.predictor == "head"]
    d = pd.read_csv(res / "cache" / "net_speedup.csv")
    d = d[(d.condition == "clean") & (d.cache_over_k == 4) & (d.batch == 1) & (d.profile == "mi250x_host25")]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL_W, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    Ns = [1, 2, 4, 16]
    # The best predictor is the best of the four at each lead: the trained heads at N = 1, 2 and 4,
    # and the linear predictor (linear_stack_scores.csv, stack_all) at N = 16.
    lin = pd.read_csv(res / "predictors" / "linear_stack_scores.csv").set_index(["model", "N"])
    for m, lab, c, ls in models:
        r = s[s.model == m].set_index("N").loc[Ns[:-1]]
        q = lin.loc[(m, 16)]
        v = list(r.kappa_over_rho_matched) + [q.capture]
        lo = list(r.kappa_over_rho_matched_lo95) + [q.capture_low]
        hi = list(r.kappa_over_rho_matched_hi95) + [q.capture_high]
        ax.plot(range(len(Ns)), v, color=c, ls=ls, marker="o", ms=3, label=lab)
        ax.fill_between(range(len(Ns)), lo, hi, color=c, alpha=0.15, lw=0)
    ax.set_xticks(range(len(Ns)))
    ax.set_xticklabels([f"N = {n}" for n in Ns])
    ax.set_ylabel("Captured Share κ")
    ax.set_ylim(0, 0.7)
    ax.set_title("Best Predictor per Checkpoint", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="upper right")
    panel_label(ax, "a", dx=0.0, dy=1.08)

    w = 0.4
    x = np.arange(len(models))
    for j, (h, col, nm) in enumerate([("N1", CORAL, "Next-Step Predictor"), ("H16", VIOLET, "16-Step Predictor")]):
        for i, (m, lab, _, _) in enumerate(models):
            r = d[(d.model == m) & (d["head"] == h)].iloc[0]
            v, lo, hi = r.saved_vs_best_pct, r.saved_vs_best_pct_lo, r.saved_vs_best_pct_hi
            xx = i + (j - 0.5) * w
            bx.bar(xx, v, w, color=col, label=nm if i == 0 else None)
            bx.errorbar(xx, v, yerr=[[v - lo], [hi - v]], color="black", capsize=2, lw=0.8)
            bx.text(xx, hi + 0.4, f"{v:.1f}", ha="center", fontsize=5.8)
    bx.set_xticks(x)
    bx.set_xticklabels([lab for _, lab, _, _ in models], fontsize=6.5, rotation=30, ha="right")
    bx.set_ylabel("Modeled Decode Time Saved (%)")
    bx.set_ylim(0, 24)
    bx.set_title("Cache Savings per Checkpoint (B = 1, 25 GB/s)", fontsize=8.5)
    bx.legend(fontsize=7, loc="upper left")
    panel_label(bx, "b", dx=0.0, dy=1.08)
    fig.tight_layout(w_pad=2)
    save(fig, "fig_models")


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
    save(fig, "fig_overview")


FIGURES = {"fig_fork": fig_fork, "fig_ceiling": fig_ceiling,  "fig_captured": fig_captured, "fig_ladder": fig_ladder,
           "fig_ablation": fig_ablation, "fig_models": fig_models, "fig_overview": fig_overview, "fig_cache": fig_cache}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="aggregated results directory (default: results)")
    ap.add_argument("--out", default="figures/out", help="output directory for SVG and PDF (default: figures/out)")
    ap.add_argument("--png", default=None, help="optional directory for PNG previews")
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES), help="draw only these figures")
    args = ap.parse_args()
    res = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    png = Path(args.png) if args.png else None
    if png:
        png.mkdir(parents=True, exist_ok=True)
    apply_style()
    plt.rcParams["legend.facecolor"] = "none"
    save = Saver(out, png)
    for name in args.only or FIGURES:
        FIGURES[name](res, save)


if __name__ == "__main__":
    main()
