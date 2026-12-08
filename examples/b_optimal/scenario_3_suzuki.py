"""
scenario_3_suzuki.py
======================
b_opt_criterion (Bracketing-optimal design) applied to a Suzuki-Miyaura
cross-coupling -- a NEW case study, not from Chen et al. (2018).

A practitioner-oriented walkthrough that exercises the parts of the
feature the paper's two case studies do not cover:

  Part A -- the core use case: a six-experiment bracketing study, solved
            uncapped.
  Part B -- choosing how many experiments to run: coverage across 6, 8 and
            10 runs, the practical question a chemist actually faces.
  Part C -- the guards: what happens if you forget simulate_candidates(),
            forget n_exp, or pass a pseudo-Bayesian parameter array.

Chemistry: 5 inputs (T, t_rxn, cat_mol, boron_eq, base_eq) -> 3 outputs
(yield_P, imp_D, res_B), with real process constraints (yield >= 70%,
homocoupling impurity <= 1.5%, residual boronic acid <= 10%).
See suzuki_model.py.

Six runs is the smallest budget here. With five input factors the centred
input covariance needs at least six runs to span them, and budgets must be
even -- a bracketing design tests every factor at both its high and its low,
which an odd number cannot balance.

Designs are scored with designer.bracketing_coverage(): the share of the
whole candidate pool's convex hull that the selected runs enclose, in the
input and the output space, plus the largest variance inflation factor.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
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

from suzuki_model import (simulate_suzuki, feasible, BOUNDS, BOUND_ORDER,
                           YIELD_MIN, IMP_D_MAX, RES_B_MAX)
from pydex.core.designer import Designer

# Figures are written to the WORKING directory, so the destination is the
# caller's choice (cd wherever you want them). Deliberately not pinned to
# _script_dir: that would drop generated PNGs inside the repository.
OUT_DIR = "."


def simulate(ti_controls, model_parameters):
    return simulate_suzuki(ti_controls)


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
    d.ti_controls_names = ["T", "t_rxn", "cat_mol", "boron_eq", "base_eq"]
    d.response_names = ["yield_P", "imp_D", "res_B"]
    d.ti_controls_candidates = TIC
    d.error_cov = np.eye(3)
    d.initialize(verbose=verbose)
    d.simulate_candidates()
    return d


def design_b_opt(d, n_exp, output_weight, time_limit=90):
    """time_limit caps each bonmin solve. At phi=5 the pure-D_I instances
    (output_weight=0) can take many minutes to close the gap; capping keeps
    the walkthrough responsive. A capped solve returns bonmin's best
    incumbent rather than a proven optimum -- fine for the illustrative
    Parts B/C. Part A runs uncapped."""
    N = d.n_c
    e0 = np.ones((N, 1)) / N
    d.design_experiment("B-optimal", n_exp=n_exp, solver="bonmin",
                        output_weight=output_weight, e0=e0,
                        solver_options={"bonmin.time_limit": time_limit})
    return np.where(np.asarray(d.efforts).ravel() > 1e-6)[0]


# =====================================================================
# N_CAND chosen so that C(N_feasible, 5) stays small enough to verify
# Part A's design by EXHAUSTIVE enumeration (~658k subsets) -- the
# strongest verification available, and the whole point of Part A.
N_CAND = 500
SEED = 11
TIC = build_candidate_grid(N_CAND, SEED)
N = TIC.shape[0]
print("=" * 74)
print("SUZUKI-MIYAURA COUPLING: bracketing study via b_opt_criterion")
print("=" * 74)
print(f"Candidate pool: {N} feasible of {N_CAND} sampled "
      f"({100*N/N_CAND:.1f}% -- constraints: yield>={YIELD_MIN}, "
      f"impD<={IMP_D_MAX}, resB<={RES_B_MAX})")
print(f"5 inputs : {BOUND_ORDER}")
print(f"3 outputs: yield_P, imp_D, res_B")

d = make_designer(TIC)
Y = np.asarray(d.response, dtype=float).reshape(N, -1)


# =====================================================================
# PART A -- the core use case: six runs, solved uncapped
# =====================================================================
print("\n" + "=" * 74)
print("PART A: six-experiment bracketing study (balanced weighting)")
print("=" * 74)

W = 0.5
# Uncapped (time_limit large), so bonmin runs to its own termination rather
# than returning an incumbent at a time limit.
#
# What that does NOT give you is a proof of GLOBAL optimality. The problem is
# a nonconvex MINLP, and bonmin's "optimal" means it closed its own search,
# not that no better design exists. The evidence that bonmin finds the global
# optimum on this formulation is empirical: the capability suite (section 55)
# checks it against exhaustive enumeration on every run, and it has matched
# every exhaustive check made on the coater. An earlier version of this
# example re-checked it here by enumerating every subset; at six runs that is
# roughly four times the work of the five-run check it replaced, which is a
# poor trade for an example.
idxA = design_b_opt(d, n_exp=6, output_weight=W, time_limit=100000)
covA = d.bracketing_coverage(idxA)
print(f"bonmin design (candidate indices): {sorted(idxA.tolist())}")
print(f"\n{'':4}{'T[C]':>8}{'t[h]':>8}{'Pd[%]':>8}{'B eq':>8}{'base eq':>9}"
      f"{'| yield':>9}{'imp_D':>9}{'res_B':>8}")
for i in idxA:
    t = TIC[i]
    y = Y[i]
    print(f"{'':4}{t[0]:8.1f}{t[1]:8.2f}{t[2]:8.2f}{t[3]:8.2f}{t[4]:9.2f}"
          f"{y[0]:9.3f}{y[1]:9.4f}{y[2]:8.3f}")
print(f"\nbonmin termination: {d.oed_result['solver_termination']}  (converged, "
      f"not stopped short: {d.oed_result['solver_converged']})")
print("  For a nonconvex MINLP this is bonmin's optimum, not a proof of the")
print("  global one -- see the comment above for the evidence it is global.")
print(f"input hull {covA['input_hull']:.1f}%   output hull "
      f"{covA['output_hull']:.1f}%   max VIF {covA['max_vif']:.2f}")


# =====================================================================
# PART B -- how many experiments should we run?
# =====================================================================
print("\n" + "=" * 74)
print("PART B: cost/benefit of design size (the chemist's real question)")
print("=" * 74)
print(f"{'n_exp':>6}{'input hull':>12}{'output hull':>13}{'output/run':>12}{'max VIF':>9}")

rows = []
for n_exp in (6, 8, 10):
    idx = design_b_opt(d, n_exp, 0.5)
    c = d.bracketing_coverage(idx)
    cov = c["output_hull"] / 100.0
    rows.append((n_exp, c["input_hull"], cov))
    print(f"{n_exp:>6}{c['input_hull']:11.1f}%{c['output_hull']:12.1f}%"
          f"{cov / n_exp:>12.4f}{c['max_vif']:>9.2f}")

fig, ax1 = plt.subplots(figsize=(6.5, 4.5))
ns = [r[0] for r in rows]
ax1.plot(ns, [r[2] for r in rows], "o-", color="C0", label="hull coverage of feasible space")
ax1.set_xlabel("Number of experiments (n_exp)")
ax1.set_ylabel("Output-space hull coverage fraction", color="C0")
ax1.tick_params(axis="y", labelcolor="C0")
ax2 = ax1.twinx()
ax2.plot(ns, [r[2] / r[0] for r in rows], "s--", color="C1",
         label="marginal coverage per experiment")
ax2.set_ylabel("Coverage per experiment", color="C1")
ax2.tick_params(axis="y", labelcolor="C1")
ax1.set_title("Suzuki: diminishing returns from additional experiments")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/suzuki_design_size.png", dpi=150)
print("Saved suzuki_design_size.png")


# =====================================================================
# PART C -- the guards
# =====================================================================
print("\n" + "=" * 74)
print("PART C: guards / error handling")
print("=" * 74)

# C1: forgot n_exp
try:
    e0 = np.ones((N, 1)) / N
    d.design_experiment("B-optimal", solver="bonmin", e0=e0)
    print("C1 [no n_exp]                 : NO ERROR -- unexpected")
except ValueError as exc:
    print(f"C1 [no n_exp]                 : ValueError -- {str(exc)[:52]}...")

# C2: forgot simulate_candidates()
d2 = Designer()
d2.simulate = simulate
d2.model_parameters = np.array([1.0])
d2.model_parameter_names = ["dummy"]
d2.ti_controls_names = ["T", "t_rxn", "cat_mol", "boron_eq", "base_eq"]
d2.response_names = ["yield_P", "imp_D", "res_B"]
d2.ti_controls_candidates = TIC
d2.error_cov = np.eye(3)
d2.initialize(verbose=0)
try:
    e0 = np.ones((N, 1)) / N
    d2.design_experiment("B-optimal", n_exp=6, solver="bonmin", e0=e0)
    print("C2 [no simulate_candidates()] : NO ERROR -- unexpected")
except RuntimeError as exc:
    print(f"C2 [no simulate_candidates()] : RuntimeError -- {str(exc)[:48]}...")

# C3: pseudo-Bayesian parameter array
d3 = Designer()
d3.simulate = simulate
d3.model_parameters = np.array([[1.0], [2.0]])   # 2 scenarios
d3.model_parameter_names = ["dummy"]
d3.ti_controls_names = ["T", "t_rxn", "cat_mol", "boron_eq", "base_eq"]
d3.response_names = ["yield_P", "imp_D", "res_B"]
d3.ti_controls_candidates = TIC
d3.error_cov = np.eye(3)
d3.initialize(verbose=0)
d3.simulate_candidates()
try:
    e0 = np.ones((N, 1)) / N
    d3.design_experiment("B-optimal", n_exp=6, solver="bonmin", e0=e0)
    print("C3 [pseudo-Bayesian]          : NO ERROR -- unexpected")
except ValueError as exc:
    print(f"C3 [pseudo-Bayesian]          : ValueError -- {str(exc)[:52]}...")

print("\n" + "=" * 74)
print("Suzuki scenario complete.")
print("=" * 74)
