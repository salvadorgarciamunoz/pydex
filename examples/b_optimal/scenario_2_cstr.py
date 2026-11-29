"""
scenario_2_cstr.py
====================
Demonstrates b_opt_criterion (Bracketing-optimal design) on the second
case study from Chen, Paulavicius & Adjiman (2018), AIChE J. 64:3944-3957:
two continuously stirred tank reactors (CSTRs) in series.

Model: cstr_model.py -- a reproduction of the paper's two-CSTR-in-series
kinetic/energy model, transcribed from the GAMS source published with the
paper (reactor_code/reactor.dat.gms, reactor.eqn.gms; see the paper's Data
Statement). Same 6 inputs, same 3 outputs, same bounds, same constraints
([A]0, [A]0/[D]0, q0, V1, V2, T0 -> xC2 <= 0.002, xA2 <= 0.02, T2 <= 85 C)
as the paper -- this time with the paper's actual numbers, not
representative placeholders.

pydex scores input coverage with the CENTRED covariance of the inputs --
classical D-optimality for a first-order model with an intercept -- where the
paper uses the uncentred second moment. See scenario_1_film_coating.py for
why; the figures below are therefore not a reproduction of the paper's.

Figures
-------
  Figure 8 -- the output hull of an eight-run design against the whole
              feasible output region
  Figure 9 -- the bracketing frontier at 8, 10 and 12 runs, scored with
              designer.bracketing_coverage() against the whole pool, so the
              curves are comparable across budgets

Eight runs is the smallest budget this reactor allows. With six input
factors the centred input covariance needs at least seven runs to span them,
and budgets must be even -- a bracketing design tests every factor at both its
high and its low, which an odd number cannot balance.

All designs are produced with:
    designer.design_experiment("B-optimal", n_exp=..., solver="bonmin",
                               output_weight=...)
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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

from cstr_model import simulate_cstr, feasible, BOUNDS, BOUND_ORDER
from pydex.core.designer import Designer

# Figures are written to the WORKING directory, so the destination is the
# caller's choice (cd wherever you want them). Deliberately not pinned to
# _script_dir: that would drop generated PNGs inside the repository.
OUT_DIR = "."


def simulate(ti_controls, model_parameters):
    return simulate_cstr(ti_controls)


def build_candidate_grid(n_cand, seed):
    rng = np.random.default_rng(seed)
    samples = np.column_stack([rng.uniform(*BOUNDS[k], n_cand) for k in BOUND_ORDER])
    feas = np.array([feasible(s) for s in samples])
    return samples[feas]


def make_designer(TIC, verbose=0):
    d = Designer()
    d.simulate = simulate
    d.model_parameters = np.array([1.0])
    d.model_parameter_names = ["dummy"]
    d.ti_controls_names = ["A0", "ratio", "q0", "V1", "V2", "T0"]
    d.response_names = ["xC2", "xA2", "T2"]
    d.ti_controls_candidates = TIC
    d.error_cov = np.eye(3)
    d.initialize(verbose=verbose)
    d.simulate_candidates()
    return d


def design_b_opt(d, n_exp, output_weight, verbose=0):
    N = d.n_c
    e0 = np.ones((N, 1)) / N
    d.design_experiment("B-optimal", n_exp=n_exp, solver="bonmin",
                        output_weight=output_weight, e0=e0)
    return np.where(np.asarray(d.efforts).ravel() > 1e-6)[0]


def convex_hull_volume_3d(pts):
    if len(pts) < 4:
        return 0.0
    try:
        return ConvexHull(pts).volume
    except Exception:
        return 0.0


# ---------------------------------------------------------------------
# NOTE: with phi=6 input factors (vs. phi=3 for the coater), the binary
# subset-selection MINLP is substantially harder combinatorially --
# individual bonmin solves on a 246-candidate pool took minutes rather
# than seconds. Scaled down accordingly for a tractable demonstration.
N_CAND = 15000
SEED = 3
TIC = build_candidate_grid(N_CAND, SEED)
N = TIC.shape[0]
print(f"CSTR candidate pool: {N} feasible candidates (of {N_CAND} sampled)")
d = make_designer(TIC)
Y = np.asarray(d.response, dtype=float).reshape(N, -1)   # (N, 3): [xC2, xA2, T2]
print("6 inputs:", BOUND_ORDER)
print("3 outputs: xC2, xA2, T2")

# =========================================================================
# FIGURE 8 -- convex hull formed by an 8-experiment design's output points
# vs the total feasible output region
# =========================================================================
print("\n" + "=" * 70)
print("FIGURE 8: convex hull, 8-experiment design vs. total feasible region")
print("=" * 70)

idx8 = design_b_opt(d, n_exp=8, output_weight=0.7)
cov8 = d.bracketing_coverage(idx8)
print(f"8-experiment design (output_weight=0.7): {sorted(idx8.tolist())}")
print(f"  input hull {cov8['input_hull']:.1f}%  output hull "
      f"{cov8['output_hull']:.1f}%  max VIF {cov8['max_vif']:.2f}")
for i in idx8:
    print(f"  xC2={Y[i,0]:.5f}  xA2={Y[i,1]:.5f}  T2={Y[i,2]:.2f}")

fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(Y[:, 1], Y[:, 0], Y[:, 2], color="gray", alpha=0.12, s=8,
           label="all feasible candidates")
pts8 = Y[idx8][:, [1, 0, 2]]   # reorder to (xA2, xC2, T2) matching paper's axis convention
ax.scatter(pts8[:, 0], pts8[:, 1], pts8[:, 2], color="C0", s=60, label="8-experiment design")
try:
    hull = ConvexHull(pts8)
    for simplex in hull.simplices:
        tri = Poly3DCollection([pts8[simplex]], alpha=0.15, facecolor="C0", edgecolor="C0")
        ax.add_collection3d(tri)
except Exception as e:
    print(f"  (hull rendering skipped: {e})")
ax.set_xlabel(r"$x_{A2}$")
ax.set_ylabel(r"$x_{C2}$")
ax.set_zlabel(r"$T_2$ [°C]")
ax.set_title("Figure 8 analogue: convex hull (8-experiment design) vs.\ntotal feasible output region")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/cstr_figure8_convex_hull.png", dpi=150)
print("Saved cstr_figure8_convex_hull.png")


# =========================================================================
# FIGURE 9 -- the bracketing frontier at 8, 10 and 12 runs
#
# Scored against the WHOLE pool, so the curves can be compared across
# budgets. The previous version normalised each budget against its own best
# design, which made every curve reach 1.0 and hid what a larger budget buys.
# =========================================================================
print("\n" + "=" * 70)
print("FIGURE 9: the bracketing frontier at 8, 10 and 12 runs")
print("=" * 70)

BUDGETS = (8, 10, 12)
SWEEP = (0.0, 0.25, 0.5, 0.75, 1.0)
STYLE = {8: ("black", "o", "-"), 10: ("#D55E00", "s", "--"),
         12: ("#0072B2", "^", "-.")}


def efficient(points):
    keep = [p for p in points
            if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in points)]
    return sorted(set(keep))


fig, ax = plt.subplots(figsize=(7.4, 5.6))
for n_exp in BUDGETS:
    pts = set()
    for w in SWEEP:
        idx = design_b_opt(d, n_exp=n_exp, output_weight=w)
        c = d.bracketing_coverage(idx)
        pts.add((round(c["input_hull"], 4), round(c["output_hull"], 4)))
        print(f"  n_exp={n_exp:2d} w={w:4.2f}  input {c['input_hull']:6.2f}%  "
              f"output {c['output_hull']:6.2f}%  VIF {c['max_vif']:.2f}")
    front = efficient(sorted(pts))
    col, mk, ls = STYLE[n_exp]
    ax.plot([p[0] for p in front], [p[1] for p in front], marker=mk,
            linestyle=ls, color=col, lw=1.9, ms=7, markerfacecolor="white",
            markeredgewidth=1.7, label=f"n_exp = {n_exp}")

ax.set_xlabel("input-space coverage  (% of the pool's convex hull)")
ax.set_ylabel("output-space coverage  (% of the pool's response hull)")
ax.set_title("Two CSTRs in series: the bracketing frontier by budget",
             fontsize=11, loc="left")
ax.grid(alpha=0.3, linewidth=0.5)
ax.legend(fontsize=9, title="experiments", title_fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/cstr_figure9_frontier_by_budget.png", dpi=150)
print("Saved cstr_figure9_frontier_by_budget.png")

print("\nDone. CSTR scenario complete.")
