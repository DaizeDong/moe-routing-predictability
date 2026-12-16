"""Print Table 2 of the paper and the medians over the sixteen chat MoE models.

Usage:
  python -m moerp.summary              # plain text
  python -m moerp.summary --markdown   # the Markdown table in README.md

Reads results/models/all_models_summary.csv (change with --results). CPU only, no download.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT = Path(__file__).resolve().parents[1] / "results"
HEADER = ["Model", "Lab", "Total / Active (B)", "ρ(1)", "ρ(64)", "τ (Steps)", "Linear κ (N = 1)",
          "Linear Recall (N = 1)"]
PLAIN = ["Model", "Lab", "Total/Active (B)", "rho(1)", "rho(64)", "tau", "Linear kappa", "Linear recall"]


def rows(df):
    for r in df.itertuples():
        yield [r.model, r.lab, f"{r.total_params_b:.3g} / {r.active_params_b:.3g}", f"{r.rho1:.2f}", f"{r.rho64:.2f}",
               f"{r.tau:.1f}", f"{r.linear_capture_N1:.2f}", f"{r.linear_recall_N1:.2f}"]


def median_line(name, v):
    v = v.sort_values().reset_index(drop=True)
    n = len(v)
    text = f"{name}: median {v.median():.3f}, range {v.iloc[0]:.3f} to {v.iloc[-1]:.3f}"
    if n % 2 == 0:
        text += f" (middle values {v.iloc[n // 2 - 1]:.3f} and {v.iloc[n // 2]:.3f})"
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT, help="results folder (default: the repository's results/)")
    ap.add_argument("--markdown", action="store_true", help="print the table as Markdown")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv(args.results / "models" / "all_models_summary.csv")
    chat, other = df[df.chat == 1], df[df.chat == 0]

    if args.markdown:
        print("| " + " | ".join(HEADER) + " |")
        print("|" + "|".join(["---"] * 2 + ["---:"] * (len(HEADER) - 2)) + "|")
        for r in rows(chat):
            print("| " + " | ".join(r) + " |")
        print("| *Non-chat, earlier collection* |" + " |" * (len(HEADER) - 1))
        for r in rows(other):
            print("| " + " | ".join(r) + " |")
    else:
        table = [PLAIN] + list(rows(chat)) + [["(non-chat, earlier collection)"] + [""] * (len(HEADER) - 1)] \
            + list(rows(other))
        width = [max(len(r[i]) for r in table) for i in range(len(HEADER))]
        for r in table:
            print("  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))))
        print()
        print(f"Over the {len(chat)} MoE chat models:")
        print("  " + median_line("rho(1)", chat.rho1))
        print("  " + median_line("rho(64)", chat.rho64))
        print("  " + median_line("tau", chat.tau))


if __name__ == "__main__":
    main()
