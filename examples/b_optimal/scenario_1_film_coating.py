"""
scenario_1_film_coating.py
============================
Demonstrates b_opt_criterion (bracketing-optimal design) on the tablet
film-coating case study from Chen, Paulavicius & Adjiman (2018), AIChE J.
64:3944-3957 -- the paper's MOTIVATING EXAMPLE and first case study.

Model: film_coating_model.py, a thermodynamic model of the coater that
predicts (T_air,out, %RH_out) from (T_air,in, M_coat, Q_air). It reproduces
the paper's Table 3 to about 1 degC and a few % RH.

pydex departs from the paper on purpose
---------------------------------------
The paper scores input coverage with the UNCENTRED second moment of the
scaled inputs. pydex uses the CENTRED covariance, which is what classical
D-optimality actually is for a first-order model with an intercept. On this
coater the difference is large: the uncentred form returns small, compact
designs because the feasible region cuts off the corners of the input box,
and the determinant buys balance about the box centre at the cost of extent.
The figures below are therefore NOT a reproduction of the paper's.

How designs are judged
----------------------
Every figure scores designs with designer.bracketing_coverage(): the share of
the whole candidate pool's convex hull that the selected runs enclose, in the
input space and in the output space, plus the largest variance inflation
factor (VIF) among the input factors -- the usual confounding diagnostic.
Those are the quantities a bracketing study is judged on, and unlike the
criterion values they are comparable across different numbers of runs.

Figures
-------
  Figure 2 -- the two extremes at four runs: pure input bracketing against
              pure output coverage
  Figure 3 -- the four-run frontier, swept over output_weight
  Figure 4 -- the frontier as the budget grows from 4 to 12 runs
  Figure 5 -- a compromise design (output_weight = 0.5) at four and at six
              runs, side by side

Budgets are even: a bracketing design tests every factor at both its high and
its low, which an odd number of runs cannot balance. b_opt_criterion refuses
odd budgets.

All designs are produced with:
    designer.design_experiment("B-optimal", n_exp=..., solver="bonmin",
                               output_weight=...)
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

# ── model import ─────────────────────────────────────────────────────────────
# Add THIS SCRIPT's directory to sys.path so the model file is found
# regardless of the working directory. Do NOT use sys.path.insert(0, ".") --
# that prepends the *working* directory ahead of the script's own, so a file
# of the same name in the cwd silently shadows the real model: wrong physics,
# no error. Same pattern as examples/ode/case_2_no_ift_no_collocation.py.
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

from film_coating_model import (pred_exhaust, dewpoint_for_inlet_RH,
                                saturation_operating_limit)
from pydex.core.designer import Designer

# Figures are written to the WORKING directory, so the destination is the
# caller's choice (cd wherever you want them). Deliberately not pinned to
# _script_dir: that would drop generated PNGs inside the repository.
OUT_DIR = "."


# Inlet and solution assumptions taken from Chen et al. (2018), bilevel.dat.gms:
#   Rel_Humid_in = 15   (relative humidity AT the inlet temperature, not a
#                        fixed dew point -- absolute humidity therefore rises
#                        steeply as the inlet is heated)
#   x_w          = 0.8  (water fraction of the coating solution -> 20% solids)
#   HLF          = 0    (no heat loss)
# With these, this model reproduces the paper's Table 3 to about 1 degC and a
# few % RH; see the validation block at the foot of film_coating_model.py.
PAPER_RH_IN_PCT = 15.0
PAPER_SOLIDS_PCT = 20.0
PAPER_HLF = 0.0


def simulate(ti_controls, model_parameters):
    """designer.simulate() contract. model_parameters is unused -- the
    coater is a fixed deterministic model, not something being fitted."""
    T_in, M_coat, Q_air = ti_controls
    T_dp = dewpoint_for_inlet_RH(T_in, PAPER_RH_IN_PCT)
    T_exh, RH_exh, _, _ = pred_exhaust(
        T_dp_in_C=T_dp, T_in_C=T_in, Fair_in_CFM=Q_air, SolnFR_in_gpm=M_coat,
        Solids_in_soln_pcnt=PAPER_SOLIDS_PCT, HLF=PAPER_HLF)
    return np.array([T_exh, RH_exh])


def build_candidate_grid(n_cand, seed):
    """Sample candidates over the paper's own ranges (motivating example,
    p.3945): T_air,in in [20,85] C, M_coat in [10,80] g/min, Q_air in
    [150,450] ft^3/min. Filtered to physically feasible (RH_exh <= 100)."""
    rng = np.random.default_rng(seed)
    T_in = rng.uniform(20, 85, n_cand)
    M_coat = rng.uniform(10, 80, n_cand)
    Q_air = rng.uniform(150, 450, n_cand)
    TIC = np.column_stack([T_in, M_coat, Q_air])
    # The paper's Saturation_op_lim, not merely RH <= 100. It keeps the water
    # added by the solution to 60% of what the inlet air could still absorb --
    # an OPERATING limit, since a coater run at saturation does not dry
    # tablets. Filtering on RH <= 100 alone admits conditions the paper
    # excludes and gives a visibly different feasible output region.
    feas = np.array([
        saturation_operating_limit(r[0], r[2], r[1],
                                   x_w=1.0 - PAPER_SOLIDS_PCT / 100.0,
                                   RH_in_pct=PAPER_RH_IN_PCT) <= 1.0
        for r in TIC])
    return TIC[feas]


def make_designer(TIC, verbose=0):
    d = Designer()
    d.simulate = simulate
    d.model_parameters = np.array([1.0])   # dummy -- no fitted parameters
    d.model_parameter_names = ["dummy"]
    d.ti_controls_names = ["T_in", "M_coat", "Q_air"]
    d.response_names = ["T_exh", "RH_exh"]
    d.ti_controls_candidates = TIC
    d.error_cov = np.eye(2)
    d.initialize(verbose=verbose)
    d.simulate_candidates()                # populates d.response for b_opt
    return d


def design_b_opt(d, n_exp, output_weight, verbose=0):
    N = d.n_c
    e0 = np.ones((N, 1)) / N
    d.design_experiment("B-optimal", n_exp=n_exp, solver="bonmin",
                        output_weight=output_weight, e0=e0)
    idx = np.where(np.asarray(d.efforts).ravel() > 1e-6)[0]
    return idx


def hull_outline(pts):
    """Closed outline of a 2-D point set, for drawing."""
    h = ConvexHull(pts)
    v = np.append(h.vertices, h.vertices[0])
    return pts[v, 0], pts[v, 1]


# ---------------------------------------------------------------------
# Setup: a moderately sized fixed candidate pool used for every figure
# ---------------------------------------------------------------------
N_CAND = 40
SEED = 7
TIC = build_candidate_grid(N_CAND, SEED)
N = TIC.shape[0]
print(f"Film-coating candidate pool: {N} feasible candidates (of {N_CAND} sampled)")
d = make_designer(TIC)
Y = np.asarray(d.response, dtype=float).reshape(N, -1)   # (N, 2): [T_exh, RH_exh]

# =========================================================================
# FIGURE 2 -- the two extremes at four runs
#
# output_weight = 0 asks only for well-bracketed inputs; output_weight = 1
# asks only for spread in the outputs. They pull in different directions,
# and the confounding diagnostic says what the output-only design gives up.
# =========================================================================
print("\n" + "=" * 70)
print("FIGURE 2: pure input bracketing against pure output coverage, 4 runs")
print("=" * 70)

idx_input = design_b_opt(d, n_exp=4, output_weight=0.0)
idx_output = design_b_opt(d, n_exp=4, output_weight=1.0)
cov_input = d.bracketing_coverage(idx_input)
cov_output = d.bracketing_coverage(idx_output)

print(f"{'':28}{'input hull':>12}{'output hull':>13}{'max VIF':>10}")
for label, cov in (("output_weight = 0 (inputs)", cov_input),
                   ("output_weight = 1 (outputs)", cov_output)):
    print(f"{label:28}{cov['input_hull']:11.1f}%{cov['output_hull']:12.1f}%"
          f"{cov['max_vif']:10.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
for ax, idx, cov, title in (
        (axes[0], idx_input, cov_input, "output_weight = 0  (inputs only)"),
        (axes[1], idx_output, cov_output, "output_weight = 1  (outputs only)")):
    ax.plot(*hull_outline(Y), color="0.55", lw=1.0, ls="--",
            label="whole candidate pool")
    ax.scatter(Y[:, 0], Y[:, 1], color="0.75", s=12, zorder=1)
    ax.fill(*hull_outline(Y[idx]), color="#0072B2", alpha=0.22, zorder=2)
    ax.scatter(Y[idx, 0], Y[idx, 1], color="#0072B2", s=60, zorder=3,
               edgecolors="k", linewidths=0.6, label="selected runs")
    ax.set_title(f"{title}\noutput hull {cov['output_hull']:.0f}%, "
                 f"max VIF {cov['max_vif']:.2f}", fontsize=10)
    ax.set_xlabel(r"$T_{air,out}$ [°C]")
    ax.grid(alpha=0.25, linewidth=0.5)
axes[0].set_ylabel("%RH_out [%]")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Four runs: the two objectives pull in different directions", fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/coater_figure2_extremes.png", dpi=150)
print("Saved coater_figure2_extremes.png")


# =========================================================================
# FIGURE 3 -- the four-run frontier, swept over output_weight
# =========================================================================
print("\n" + "=" * 70)
print("FIGURE 3: the four-run frontier")
print("=" * 70)

weights = np.round(np.arange(0.0, 1.0001, 0.1), 2)
fig3 = {}
for w in weights:
    idx = design_b_opt(d, n_exp=4, output_weight=float(w))
    key = tuple(sorted(idx.tolist()))
    if key not in fig3:
        fig3[key] = dict(cov=d.bracketing_coverage(idx), weights=[])
    fig3[key]["weights"].append(float(w))
for key, rec in fig3.items():
    c = rec["cov"]
    print(f"  output_weight {min(rec['weights']):.1f}-{max(rec['weights']):.1f}  "
          f"input {c['input_hull']:5.1f}%  output {c['output_hull']:5.1f}%  "
          f"VIF {c['max_vif']:.2f}  design {list(key)}")

fig, ax = plt.subplots(figsize=(6.4, 5.0))
pts = sorted((r["cov"]["input_hull"], r["cov"]["output_hull"], r["weights"])
             for r in fig3.values())
ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="black",
        ms=8, markerfacecolor="white", markeredgewidth=1.6)
for x, y, ws in pts:
    lab = f"w = {min(ws):.1f}" if min(ws) == max(ws) else f"w = {min(ws):.1f}-{max(ws):.1f}"
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8)
ax.set_xlabel("input-space coverage  (% of the pool's hull)")
ax.set_ylabel("output-space coverage  (% of the pool's hull)")
ax.set_title("Four-run frontier: each point is one design;\n"
             "a range of weights can return the same design", fontsize=10)
ax.grid(alpha=0.3, linewidth=0.5)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/coater_figure3_frontier_4runs.png", dpi=150)
print("Saved coater_figure3_frontier_4runs.png")


# =========================================================================
# FIGURE 4 -- the frontier as the budget grows
#
# Coverage is measured against the WHOLE pool, so the curves are comparable
# across budgets. The ellipsoid criterion values are not: the input term is a
# covariance whose scale depends on n_exp, and comparing them across budgets
# is what produced the misleading claim this figure replaces.
# =========================================================================
print("\n" + "=" * 70)
print("FIGURE 4: the frontier as the budget grows")
print("=" * 70)

BUDGETS = (4, 6, 8, 10, 12)
SWEEP = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
# Okabe-Ito: colourblind-safe, opening with black / vermillion / blue
STYLE = {4: ("black", "o", "-"), 6: ("#D55E00", "s", "--"),
         8: ("#0072B2", "^", "-."), 10: ("#E69F00", "D", ":"),
         12: ("#009E73", "v", (0, (5, 2, 1, 2)))}


def efficient(points):
    """The non-dominated subset, maximising both coordinates."""
    keep = [p for p in points
            if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in points)]
    return sorted(set(keep))


fig, ax = plt.subplots(figsize=(8.2, 6.0))
n_dominated = 0
print(f"{'runs':>5}{'best input':>12}{'best output':>13}")
for n_exp in BUDGETS:
    pts = set()
    for w in SWEEP:
        c = d.bracketing_coverage(design_b_opt(d, n_exp=n_exp, output_weight=w))
        pts.add((round(c["input_hull"], 3), round(c["output_hull"], 3)))
    pts = sorted(pts)
    front = efficient(pts)
    n_dominated += len(pts) - len(front)
    print(f"{n_exp:5d}{max(p[0] for p in pts):11.1f}%{max(p[1] for p in pts):12.1f}%")
    col, mk, ls = STYLE[n_exp]
    ax.plot([p[0] for p in front], [p[1] for p in front], marker=mk, linestyle=ls,
            color=col, lw=1.9, ms=7, markerfacecolor="white", markeredgewidth=1.7,
            label=f"n_exp = {n_exp}")
    dominated = [p for p in pts if p not in front]
    if dominated:
        ax.plot([p[0] for p in dominated], [p[1] for p in dominated], mk,
                color=col, ms=5, alpha=0.35, linestyle="none")

ax.set_xlim(0, 100)
ax.axhline(100, color="0.6", lw=0.8, ls=":")
ax.set_xlabel("input-space coverage  (% of the candidate pool's convex hull)")
ax.set_ylabel("output-space coverage  (% of the pool's response hull)")
ax.set_title("More runs push the bracketing frontier out -- until it saturates",
             fontsize=11, loc="left")
ax.grid(alpha=0.3, linewidth=0.5)
ax.legend(fontsize=9, title="experiments", title_fontsize=9, loc="lower right")
if n_dominated:
    ax.annotate(f"faint markers: {n_dominated} weight settings that returned a "
                "design dominated in hull terms --\nthe criterion optimises "
                "ellipsoid proxies, the plot judges hulls",
                xy=(0.27, 0.04), xycoords="axes fraction", va="bottom",
                fontsize=7.5, color="0.35")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/coater_figure4_frontier_by_budget.png", dpi=150)
print("Saved coater_figure4_frontier_by_budget.png")


# =========================================================================
# FIGURE 5 -- a compromise design at four and at six runs
#
# At four runs the input and output terms agree over half the weight range,
# so output_weight = 0.5 returns the same design as output_weight = 0: there
# is no trade to make. At six runs they differ. Side by side, that is the
# point: a compromise only exists once there are enough runs to have one.
# =========================================================================
print("\n" + "=" * 70)
print("FIGURE 5: a compromise design (output_weight = 0.5) at 4 and at 6 runs")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
for ax, n_exp in zip(axes, (4, 6)):
    idx = design_b_opt(d, n_exp=n_exp, output_weight=0.5)
    same_as_inputs = (sorted(idx.tolist())
                      == sorted(design_b_opt(d, n_exp=n_exp, output_weight=0.0).tolist()))
    c = d.bracketing_coverage(idx)
    print(f"  {n_exp} runs: input {c['input_hull']:.1f}%  output "
          f"{c['output_hull']:.1f}%  VIF {c['max_vif']:.2f}  "
          f"{'(same design as output_weight = 0)' if same_as_inputs else ''}")
    ax.plot(*hull_outline(Y), color="0.55", lw=1.0, ls="--",
            label="whole candidate pool")
    ax.scatter(Y[:, 0], Y[:, 1], color="0.75", s=12, zorder=1)
    ax.fill(*hull_outline(Y[idx]), color="#D55E00", alpha=0.22, zorder=2)
    ax.scatter(Y[idx, 0], Y[idx, 1], color="#D55E00", s=60, zorder=3,
               edgecolors="k", linewidths=0.6, label="selected runs")
    note = "\nsame design as output_weight = 0" if same_as_inputs else ""
    ax.set_title(f"{n_exp} runs:  output hull {c['output_hull']:.0f}%, "
                 f"max VIF {c['max_vif']:.2f}{note}", fontsize=10)
    ax.set_xlabel(r"$T_{air,out}$ [°C]")
    ax.grid(alpha=0.25, linewidth=0.5)
axes[0].set_ylabel("%RH_out [%]")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("A compromise needs enough runs to compromise with  (output_weight = 0.5)",
             fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/coater_figure5_compromise.png", dpi=150)
print("Saved coater_figure5_compromise.png")

print("\nDone. Film-coating scenario complete.")
