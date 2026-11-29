"""
b_opt_pareto_sweep.py
=====================
Generates the two figures the training deck needs for the bracketing-optimal
(b-optimal) module. Run it from inside examples/b_optimal/ so the model files
import cleanly.

    cd examples/b_optimal
    python b_opt_pareto_sweep.py                  # film coater, default
    python b_opt_pareto_sweep.py --model cstr     # the two-CSTR case
    python b_opt_pareto_sweep.py --model both

WHAT IT PRODUCES
----------------
    b_opt_fig1_<model>.png   sweeping output_weight at fixed n_exp.
                             Top row: chosen points in INPUT space.
                             Bottom row: the same points in OUTPUT space.
                             One column per weight, 5 weights:
                             0.0, 0.25, 0.5, 0.75, 1.0.

    b_opt_fig2_<model>.png   the bracketing frontier, one curve per budget,
                             on HULL-COVERAGE axes: the share of the whole
                             candidate pool's convex hull the chosen runs
                             enclose, in input and in output space.

HOW DESIGNS ARE SCORED
----------------------
With designer.bracketing_coverage(), against the WHOLE pool, so the curves
are comparable across budgets. An earlier version plotted the criterion's own
two terms, f_in and f_out. Those cannot be compared across budgets -- one
scales with the number of runs, the other does not -- and the figure it drew
appeared to show more runs buying LESS output coverage.

Budgets are even (b_opt refuses odd ones) and per model: the CSTR, with six
input factors, cannot go below eight runs.

WHAT IT NEEDS
-------------
An MINLP solver. bonmin, from `idaes get-extensions`, with
`export PATH="$HOME/.idaes/bin:$PATH"`. b_opt is a binary subset-selection
problem, so an NLP solver such as ipopt or pounce will NOT do.

RUNTIME
-------
Each (n_exp, weight) pair is one bonmin solve. Figure 1 is 5 solves; figure 2
is 5 weights x len(N_EXP_LIST) solves. On the film coater with a 36-candidate
pool that is a few minutes; the CSTR pool is larger, so budget more. Reduce
N_CANDIDATES first if you want a quick look.

Values printed to stdout are the ones to quote on a slide -- the script writes
a small summary table alongside each figure.
"""

import argparse
import os
import sys
import traceback
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# ── Lilly Soft Pink palette, so the figures drop straight into the deck ────
RED = "#E1251B"
BLACK = "#212121"
BROWN = "#521207"
BLUE = "#0F3A85"
GREEN = "#144B2D"
GOLD = "#B8860B"
STONE = "#B9C4CE"
PINK = "#FBCFC8"

WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]     # 2 extremes + 3 intermediate
# Budgets per model. Even only, and no lower than max(phi + 1, n_resp + 2):
# 4 for the coater (3 inputs, 2 outputs), 8 for the CSTR (6 inputs, 3 outputs).
N_EXP_LIST = {"film": [4, 6, 8, 10, 12], "cstr": [8, 10, 12]}   # figure 2
N_EXP_FIG1 = {"film": 6, "cstr": 8}                            # figure 1
# Per-model sampling budgets. These are SAMPLED counts, not feasible ones:
# the coater keeps most of what it samples, but the CSTR's three quality
# constraints (xC2, xA2, T2) admit only about 0.5% of the box, which is why
# scenario_2_cstr.py itself samples 15000.
N_CANDIDATES = {"film": 36, "cstr": 15000}
SEED = 0


# ══════════════════════════════════════════════════════════════════════════
# Model plumbing — reuses the helpers already in the scenario scripts
# ══════════════════════════════════════════════════════════════════════════
def _import_quietly(module_name):
    """Import a scenario module without running its own demo.

    The scenario scripts have no `if __name__ == "__main__":` guard, so a
    plain import executes the whole demo (several solves and a pile of PNGs)
    before we get control. Redirecting stdout keeps the console readable; the
    solves still happen, which costs a minute or so on first import.
    """
    import contextlib, io, importlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod = importlib.import_module(module_name)
    return mod


def load_model(name):
    """Return (build_candidate_grid, make_designer, design_b_opt,
    input_labels, output_labels)."""
    if name == "film":
        sc = _import_quietly("scenario_1_film_coating")
        return (sc.build_candidate_grid, sc.make_designer, sc.design_b_opt,
                ["T_in", "M_coat", "Q_air"], ["T_exh", "RH_exh"])
    if name == "cstr":
        sc = _import_quietly("scenario_2_cstr")
        return (sc.build_candidate_grid, sc.make_designer, sc.design_b_opt,
                ["A0", "ratio", "q0", "V1", "V2", "T0"], ["xC2", "xA2", "T2"])
    raise SystemExit(f"unknown model '{name}' — use film or cstr")


def run_case(sc, TIC, n_exp, weight):
    """One bonmin solve. Returns (indices, coverage dict, seconds)."""
    build_grid, make_designer, design_b_opt, _, _ = sc
    t0 = time.time()
    d = make_designer(TIC, verbose=0)
    idx = design_b_opt(d, n_exp=n_exp, output_weight=weight, verbose=0)
    return idx, d.bracketing_coverage(idx), time.time() - t0


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — sweeping output_weight at a fixed n_exp
# ══════════════════════════════════════════════════════════════════════════
def figure_1(sc, model, TIC):
    build_grid, make_designer, design_b_opt, in_lab, out_lab = sc
    n_fig1 = N_EXP_FIG1[model]

    d0 = make_designer(TIC, verbose=0)
    Y = np.asarray(d0.response).reshape(len(TIC), -1)

    results = []
    print(f"\n--- figure 1: n_exp = {n_fig1}, sweeping output_weight ---")
    for w in WEIGHTS:
        idx, cov, secs = run_case(sc, TIC, n_fig1, w)
        results.append({"w": w, "idx": idx, **cov})
        print(f"  weight {w:4.2f}   input {cov['input_hull']:5.1f}%"
              f"   output {cov['output_hull']:5.1f}%   VIF {cov['max_vif']:6.2f}"
              f"   chosen {sorted(idx.tolist())}   [{secs:.1f}s]")

    fig, axes = plt.subplots(2, len(WEIGHTS), figsize=(3.1 * len(WEIGHTS), 6.4))
    fig.patch.set_facecolor("white")

    # normalise inputs to [-1, 1] for a fair 2-D view; plot the first two axes
    lb, ub = TIC.min(axis=0), TIC.max(axis=0)
    U = 2.0 * (TIC - lb) / (ub - lb) - 1.0

    for col, res in enumerate(results):
        idx = res["idx"]

        ax = axes[0, col]
        ax.scatter(U[:, 0], U[:, 1], s=26, facecolor="white",
                   edgecolor=STONE, linewidth=1.1, zorder=2)
        ax.scatter(U[idx, 0], U[idx, 1], s=115, facecolor=RED,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_title(f"output_weight = {res['w']:.2f}", fontsize=12,
                     fontweight="bold", color=BLACK, pad=9)
        if col == 0:
            ax.set_ylabel(f"INPUT space\n{in_lab[1]} (scaled)",
                          fontsize=11, color=BLACK)
        ax.set_xlabel(f"{in_lab[0]} (scaled)", fontsize=10, color=BLACK)

        ax = axes[1, col]
        ax.scatter(Y[:, 0], Y[:, 1], s=26, facecolor="white",
                   edgecolor=STONE, linewidth=1.1, zorder=2)
        ax.scatter(Y[idx, 0], Y[idx, 1], s=115, facecolor=BLUE,
                   edgecolor="white", linewidth=1.5, zorder=3)
        if col == 0:
            ax.set_ylabel(f"OUTPUT space\n{out_lab[1]}", fontsize=11, color=BLACK)
        ax.set_xlabel(out_lab[0], fontsize=10, color=BLACK)

    for ax in axes.ravel():
        ax.tick_params(labelsize=9, colors=BLACK, length=0)
        for sp in ax.spines.values():
            sp.set_color(STONE)

    fig.suptitle(
        f"b-optimal: input-space coverage (0) to output-space coverage (1)"
        f"   —   {model}, n_exp = {n_fig1}",
        fontsize=14, fontweight="bold", color=BLACK, y=0.99)
    plt.tight_layout()
    fig.subplots_adjust(top=0.88)
    out = os.path.abspath(f"b_opt_fig1_{model}.png")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  WROTE {out}  ({os.path.getsize(out)} bytes)")
    return results


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — the bracketing frontier, one curve per budget
# ══════════════════════════════════════════════════════════════════════════
def _efficient(points):
    """The non-dominated subset, maximising both coordinates."""
    keep = [p for p in points
            if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in points)]
    return sorted(set(keep))


def figure_2(sc, model, TIC):
    # Colour is never the only cue: each budget also has its own marker and
    # line style, so the curves stay separable for any colour vision.
    style = [(BLACK, "o", "-"), (RED, "s", "--"), (BLUE, "^", "-."),
             (GOLD, "D", ":"), (BROWN, "v", (0, (5, 2, 1, 2)))]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    summary = []
    print("\n--- figure 2: the bracketing frontier per budget ---")
    for k, n_exp in enumerate(N_EXP_LIST[model]):
        pts = set()
        for w in WEIGHTS:
            idx, cov, secs = run_case(sc, TIC, n_exp, w)
            pts.add((round(cov["input_hull"], 4), round(cov["output_hull"], 4)))
            summary.append((n_exp, w, cov["input_hull"], cov["output_hull"],
                            cov["max_vif"]))
            print(f"  n_exp {n_exp:2d}  weight {w:4.2f}   input "
                  f"{cov['input_hull']:5.1f}%   output {cov['output_hull']:5.1f}%"
                  f"   VIF {cov['max_vif']:6.2f}   [{secs:.1f}s]")
        front = _efficient(sorted(pts))
        col, mk, ls = style[k % len(style)]
        ax.plot([p[0] for p in front], [p[1] for p in front], marker=mk,
                linestyle=ls, color=col, linewidth=2.0, markersize=8,
                markerfacecolor="white", markeredgewidth=1.8,
                label=f"n_exp = {n_exp}")

    ax.set_xlabel("input-space coverage   (% of the candidate pool's convex hull)",
                  fontsize=12, color=BLACK)
    ax.set_ylabel("output-space coverage   (% of the pool's response hull)",
                  fontsize=12, color=BLACK)
    ax.set_title(f"More runs push the bracketing frontier out — {model}",
                 fontsize=14, fontweight="bold", color=BLACK, pad=12)
    ax.tick_params(labelsize=10, colors=BLACK)
    for sp in ax.spines.values():
        sp.set_color(STONE)
    ax.grid(True, color=STONE, alpha=0.35, linewidth=0.6)
    ax.legend(frameon=False, fontsize=11.5, title="experiments",
              title_fontsize=11.5)

    plt.tight_layout()
    out = os.path.abspath(f"b_opt_fig2_{model}.png")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  WROTE {out}  ({os.path.getsize(out)} bytes)")

    print("\n  summary table (quote these on the slide)")
    print("  n_exp  weight   input %   output %   max VIF")
    for n_exp, w, fi, fo, vif in summary:
        print(f"  {n_exp:5d}  {w:6.2f}  {fi:8.1f}  {fo:9.1f}  {vif:8.2f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="film", choices=["film", "cstr", "both"])
    ap.add_argument("--n-candidates", type=int, default=None,
                    help="sampled candidates; defaults per model "
                         "(film 36, cstr 15000 -- the CSTR keeps ~0.5%)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fig", default="both", choices=["1", "2", "both"])
    args, _unknown = ap.parse_known_args()

    models = ["film", "cstr"] if args.model == "both" else [args.model]

    for model in models:
        sc = load_model(model)
        build_grid = sc[0]
        n_samp = args.n_candidates or N_CANDIDATES[model]
        if model == "cstr" and n_samp >= 5000:
            print(f"  sampling {n_samp} candidates and rejecting on the three"
                  f" quality constraints -- this takes a minute")
        TIC = build_grid(n_samp, args.seed)
        print(f"\n{'=' * 70}\n  {model}: {len(TIC)} feasible candidates "
              f"(sampled {n_samp}, seed {args.seed})\n{'=' * 70}")
        needed = max(max(N_EXP_LIST[model]), N_EXP_FIG1[model]) + 2
        if len(TIC) < needed:
            print(f"  ONLY {len(TIC)} feasible candidates but {needed} are needed.")
            print(f"  Nothing will be drawn. Re-run with a larger pool, e.g.")
            print(f"      python b_opt_pareto_sweep.py --model {model} "
                  f"--n-candidates {n_samp * 4}")
            continue
        try:
            if args.fig in ("1", "both"):
                figure_1(sc, model, TIC)
            if args.fig in ("2", "both"):
                figure_2(sc, model, TIC)
        except Exception:
            print(f"\n  FAILED while drawing {model} — traceback follows.")
            print("  Most likely: bonmin is not on PATH. Check with")
            print("      python -c \"from pyomo.environ import SolverFactory; "
                  "print(SolverFactory('bonmin').available())\"")
            traceback.print_exc()


# Runs both as a script and under Spyder/IPython %runfile, where argv may carry
# extras and __name__ is not always "__main__".
if __name__ == "__main__" or "get_ipython" in dir():
    print(f"working directory: {os.getcwd()}")
    main()
