# pydex — Python Design of Experiments

An open-source Python package for optimal experiment design, essential to
a modeller's toolbelt. If you develop a model of any kind, you will relate
to the challenges of estimating its parameters. This tool helps design
maximally informative experiments for collecting data to calibrate your
model.

## Fork Notice

This is a fork of [pydex](https://github.com/KennedyPutraKusumo/pydex)
by Kennedy Putra Kusumo et al., originally described in:

> Kusumo, K.P., Kuriyan, K., Vaidyaraman, S., García-Muñoz, S., Shah, N.
> & Chachuat, B. (2022). Risk mitigation in model-based experiment
> design: a continuous-effort approach to optimal campaigns.
> *Computers & Chemical Engineering*, 159, 107680.
> https://doi.org/10.1016/j.compchemeng.2022.107680

### Changes in this fork

- **V-optimal MBDoE**: design for prediction accuracy at a user-specified
  operating condition `dw` (`design_v_optimal()`). `dw` can be set directly,
  or found by process optimisation (`find_optimal_operating_point()`)
- **Process optimisation**: an optional constrained nonlinear optimisation of
  the operating point, solved by scipy SLSQP — no extra solver is needed
- **Pyomo-centric solver**: cvxpy removed; the pydex OED problem is now
  formulated and solved entirely via Pyomo, giving access to any solver
  Pyomo knows about (IPOPT, GLPK, Gurobi, CPLEX, Bonmin, SHOT, GAMS/BARON,
  …) through `design_experiment(solver=..., solver_options={...})`.
  IPOPT is the default.
- **Parallel IFT sensitivity evaluation**: when a `pyomo_model_fn` is
  provided, sensitivities are computed via the Implicit Function Theorem
  (IFT) using the Pyomo NLP Jacobian; parallelised over candidates (local
  designs) or scenarios (pseudo-Bayesian designs) via `joblib` loky workers
- **Pyomo.DAE support**: full DAE models can serve as both the simulator
  and the IFT sensitivity source; signature-2 multi-output models
  supported
- **regularize_fim fix**: `regularize_fim=True` now correctly adds ε·I
  to the symbolic FIM expression in the Pyomo solve (previously the flag
  was stored but had no computational effect on the native solve path)
- **Ds-optimal design**: design for a chosen SUBSET of the parameters
  (`designer.interest_parameters`, set BY NAME) while marginalising the
  rest, via the Schur complement of the nuisance block. Works on models
  whose FIM is singular in a direction you do not care about, where
  D-optimality cannot proceed
- **Estimability analysis**: `run_estimability()` ranks parameters from
  most to least estimable (Yao/McAuley orthogonalisation via pivoted QR)
  and reports which are mutually correlated, hence interchangeable
- **Structural-singularity gate**: `design_experiment()` refuses a
  rank-deficient FIM by default and names the parameters responsible,
  rather than returning a plausible number from a floored Cholesky
  factor. Override with `allow_singular_fim=True`; Ds-optimality is exempt
- **Comprehensive test suite**: 62 sections / 315 assertions covering all
  design criteria, both sensitivity paths (FD and IFT), parallel
  correctness, prior FIM, save/load, visualisation, and more
- **Per-parameter finite-difference step**: the FD step is sized from each
  parameter's own nominal magnitude (1% by default, floored at `1e-8`),
  not a flat constant shared by every parameter. Before 0.3.0 the default
  was a flat `base_step=2`, which silently produced badly wrong
  sensitivities for any parameter with nominal magnitude well below 1 — a
  rate constant of 0.02 was perturbed by 100x its own value, far outside
  the linear regime Richardson extrapolation assumes, with the error
  growing along the trajectory. Nothing warned; the numbers were simply
  wrong, and only for the small-magnitude parameters, which made the
  pattern look like a structural problem with the model rather than a
  step-size problem. The same scaling applies to `set_prior_experiments()`
  and the V-optimal `W` matrix. Passing an explicit `base_step` restores
  the old unconditional behaviour and puts the scaling in your hands; run
  with `verbose >= 2` to see the resolved per-parameter step
- **Improved documentation**: Google-style docstrings throughout
  `designer.py`, rendered to HTML with Sphinx (see `docs/`)

A full list of changes, including the twelve bugs fixed in this fork and
which test section guards each, is in [CHANGELOG.md](https://github.com/salvadorgarciamunoz/pydex/blob/main/CHANGELOG.md).

---

## Installation

This fork is published on PyPI as **`pydexrf`**:

```bash
pip install pydexrf
```

It still imports as `pydex`:

```python
from pydex.core.designer import Designer
```

> **Note:** `pip install pydex` installs Kennedy Putra Kusumo's *original*
> package, not this fork. Because both import as `pydex`, they cannot be
> installed in the same environment — run `pip uninstall pydex` before
> installing `pydexrf`.

The development version installs straight from GitHub:

```bash
pip install git+https://github.com/salvadorgarciamunoz/pydex.git
```

---

## Quick Start

Worked examples using the current API live in the
[`examples/` folder on GitHub](https://github.com/salvadorgarciamunoz/pydex/tree/main/examples);
`pip install pydexrf` installs the library only. Good starting points:

- [`examples/jupyter/pydex_quickstart.ipynb`](https://github.com/salvadorgarciamunoz/pydex/blob/main/examples/jupyter/pydex_quickstart.ipynb)
  — introductory notebook on basic features
- [`examples/ode/case_1.py`](https://github.com/salvadorgarciamunoz/pydex/blob/main/examples/ode/case_1.py) — the simplest
  D-optimal design (first-order reaction, single parameter), with exact IFT
  sensitivities
- [`examples/ode/case_3_ift.py`](https://github.com/salvadorgarciamunoz/pydex/blob/main/examples/ode/case_3_ift.py) — a larger
  D-optimal design (nine-parameter reaction network) showcasing the IFT
  speed-up

[`examples/README.md`](https://github.com/salvadorgarciamunoz/pydex/blob/main/examples/README.md) indexes all of them and
explains the `_no_ift` / `_no_ift_no_collocation` naming scheme, which
lets you compare sensitivity methods on an otherwise identical problem.

## Reading the design

`design_experiment()` prints a report and the `plot_*` methods draw
pictures, but the design itself is available as data. It **returns** the
full result, so the usual idiom is:

```python
result = designer.design_experiment("D-optimal", solver="ipopt")

result["criterion_value"]     # the criterion, in its natural form
result["criterion_sense"]     # "maximise" or "minimise": which way is better
result["optimal_efforts"]     # the design itself, (n_c, n_spt)

designer.get_optimal_candidates_table()   # a tidy DataFrame to hand to a lab
```

**The design is `designer.efforts`**, shape `(n_c, n_spt)`: one row per
candidate in the order you enumerated them, one column per sampling time
(or per schedule with `n_spt=k`, or a single column for a fixed grid or a
static model). Entries are **fractions of your experimental budget**, not
numbers of runs, and they sum to 1. A zero is the design telling you not
to run that candidate — on a typical problem most entries are zero.

| what you want | where it is |
|---|---|
| the design | `designer.efforts` |
| just the supported candidates | `designer.get_optimal_candidates(tol=1e-4)` |
| a protocol to hand over | `designer.get_optimal_candidates_table()` → DataFrame |
| the criterion value | `result["criterion_value"]` |
| everything, as a dict | `designer.oed_result` (what `load_oed_result()` reads back) |
| whole runs for a budget | `designer.apportion(n)`, and `designer.apportionments` |
| the information matrix | `designer.fim` |
| the sensitivities | `designer.sensitivities`, `(n_c, n_spt, n_m_r, n_mp)` |

There is **no public `designer.criterion_value`**; read it from the result
dict, or call `compute_criterion_value()` to score a design under a
criterion of your choosing.

Two things worth knowing:

- **`apportion()` returns a ragged object array** when supported candidates
  carry effort at different numbers of sampling times. Total it with
  `int(np.nansum(a)) for a in app`, never `astype(int)` on the whole thing.
  `designer.rounding_efficiency` is only computed when it would be
  reported — at `verbose=0` it stays `None` unless you pass
  `compute_actual_efficiency=True`.
- **`print_optimal_candidates()` changes the design.** It goes through
  `get_optimal_candidates()`, which zeroes efforts below `tol` and
  renormalises what remains, so capture any value you intend to quote
  *before* printing. This does not arise if you only read the table or the
  result dict.

Full detail: [Reading the design](https://salvadorgarciamunoz.github.io/pydex/reading_the_design.html).

## Documentation

Built docs: **https://salvadorgarciamunoz.github.io/pydex/**

The API reference is built from the in-source docstrings with Sphinx. To
build it yourself instead of using the hosted copy above:

```bash
pip install sphinx sphinx-rtd-theme
python -m sphinx -b html docs/source docs/build/html
```

Then open `docs/build/html/index.html`.

---

## Features

1. Simple, intuitive syntax — easy to get started, powerful enough for
   complex problems.
2. Continuous and exact (discrete) experimental designs via Adams
   apportionment.
3. **Design criteria** — see [Design Criteria](#design-criteria) below for
   the complete list; this is not just D/A/E/V.
4. **Estimability analysis and FIM diagnostics** — `run_estimability()`
   and `diagnose_fim_structure()`, usually the first things worth running
   on a new model, before choosing a criterion at all.
5. **Sequential / prior-informed design** — `set_prior_fim()` /
   `set_prior_experiments()` register information from experiments already
   run (an external covariance matrix, or raw conditions at arbitrary
   points), so a new design accounts for what you already know rather than
   starting from zero.
6. OED problem formulated entirely in Pyomo — any solver accessible
   through Pyomo can be used, with IPOPT as the default.
7. Pyomo.DAE support: DAE models as simulator and IFT sensitivity source.
8. Parallel sensitivity evaluation via `joblib` loky workers.
9. Convenient built-in visualisation via matplotlib.
10. Supports virtually any model written as a Python function, including
    ODE models solved via scipy or Pyomo.DAE.

---

## Design Criteria

Criteria are passed to `design_experiment()` by name:
`designer.design_experiment("D-optimal", solver="ipopt")`. Names are matched
ignoring case, hyphens and spaces, so `"d-optimal"` works too, and an unknown
name raises and lists the valid ones. The method form,
`designer.d_opt_criterion`, is still accepted; criteria without a name in the
table below are passed that way. CVaR-D is the exception — see its row below. Full details, including
failure modes and when to prefer one criterion over another, are in the
`Designer` class docstring (`pydex/core/designer.py`) and rendered in the
[API reference](https://salvadorgarciamunoz.github.io/pydex/).

| Criterion | Pass as | What it optimises |
|---|---|---|
| D-optimal | `"D-optimal"` | `det(FIM)` — the default; invariant to reparameterisation |
| A-optimal | `"A-optimal"` | `trace(FIM⁻¹)` — total parameter variance |
| E-optimal | `"E-optimal"` | smallest eigenvalue of the FIM — the worst-determined direction |
| **Ds-optimal** | `"Ds-optimal"` | D-optimality on a chosen SUBSET of parameters (`interest_parameters`, set by name), marginalising the rest via the Schur complement — works even when a nuisance parameter is unidentifiable |
| V-optimal | `"V-optimal"` | prediction variance at the operating condition(s) `dw` you specify — see [V-optimal MBDoE](#v-optimal-mbdoe) below |
| I-optimal | `"I-optimal"` | prediction variance AVERAGED over a region of operating conditions — V-optimality over a region instead of at a point; see [I-optimal MBDoE](#i-optimal-mbdoe) below |
| vdi | `designer.vdi_criterion` | prediction variance aggregated over the whole operating-point grid, rather than one `dw` — distinct from V-optimal only when there are fewer measured responses than parameters |
| CVaR-D (risk-averse) | `designer.cvar_d_opt_criterion` | average D-criterion over the worst `(1-beta)` fraction of parameter scenarios, via `solve_cvar_problem()` rather than `design_experiment()` |
| **B-optimal (bracketing)** | `"B-optimal"` | NOT parameter-precision at all: brackets the operating space. Weighted sum of input-space D-optimality on the scaled input factors (centred) and output-space coverage of the predicted responses, traded off by `output_weight`. Needs an MINLP solver, an exact and even `n_exp`, and `simulate_candidates()` first — see below |

`b_opt_criterion` is the odd one out and worth reading the row twice: it does
not involve the Fisher information matrix, does not use sensitivities, and does
not try to determine parameters. It answers the regulator's question in a
bracketing study — which experiments span the operating space — and is posed as
binary subset selection over a pre-evaluated candidate pool. Builds on Chen,
Paulavičius, Adjiman & García-Muñoz (2018), *AIChE J.* 64(11):3944–3957, with
one deliberate departure: the input term is the *centred* covariance of the
inputs, which is classical D-optimality for a first-order model with an
intercept, where the paper uses the uncentred second moment.
`designer.bracketing_coverage()` scores any selection by how much of the
candidate pool's convex hull it encloses in input and output space, plus the
largest VIF — the measures a bracketing study is judged on, and comparable
across budgets where the criterion values are not. Worked examples in
`examples/b_optimal/`; the reachability limitation of the weighted-sum
formulation is recorded in `CHANGELOG.md` under 0.4.0.

**What this table deliberately omits.** The prediction-variance criteria
(`dg`, `di`, `ag`, `ai`, `eg`, `ei`) are real and correctly implemented, but are
only ever evaluated on a fixed effort vector — none has completed an actual
`design_experiment()` optimisation, unlike `vdi_criterion`, which has. They are
labelled experimental, outside pydex's stability promise (see the stability
page in the documentation). `u_opt_criterion` was removed in 1.0. The omission
is intentional and should stay until that changes:
this list has previously been wrong in both directions, and the check is
`grep "_opt_criterion" pydex/core/designer.py` against the capability suite,
not what a previous pass wrote here.

**Pseudo-Bayesian designs** are not a separate criterion but a mode:
supply `model_parameters` as a scenario array (shape `(n_scenarios, n_mp)`)
instead of a single vector, and pass `pseudo_bayesian_type=0` (average
information, cheaper, native Pyomo solve) or `=1` (average criterion, more
faithful for non-linear criteria, falls back to SLSQP) to
`design_experiment()`. Applies to D, Ds, A, and E.

---

## Sampling Times — `n_spt` is the only control

For a dynamic model, `n_spt` decides what one unit of the effort budget buys.
There is no flag that switches sampling-time optimisation on or off.

| What you want | How to ask | Effort allocated per |
|---|---|---|
| Choose conditions **and** which times to measure | omit `n_spt` (default) | measurement: one (candidate, time) cell |
| Exactly `k` samples per run, optimiser chooses which `k` | `n_spt=k` | run of `k` samples: one (candidate, schedule) |
| Measure every listed time on every run | `n_spt=<number of listed times>` | one whole experiment |

```python
designer.design_experiment("D-optimal", solver="ipopt")
# optimised: the design picks which of the listed times to measure

designer.design_experiment("D-optimal", n_spt=2, solver="ipopt")
# exactly two samples per run; the optimiser picks the best pair

designer.design_experiment("D-optimal", n_spt=designer.n_spt,
                           solver="ipopt")
# fixed grid: every listed time measured on every run
```

The first and third are different design problems. With sampling times
optimised an uninformative time costs nothing, since it receives zero effort;
on a fixed grid you pay for it regardless.

- **Criterion values are not comparable across `n_spt` settings.** A fixed
  grid rescales the FIM by `1/n_spt`, shifting a log-det criterion by exactly
  `n_mp*ln(n_spt)`. Compare designs, not criterion values.
- **Unknown keywords to `design_experiment()` raise.** Rejected by name:
  `optimize_sampling_times`, `fixed_sampling_grid`, `package`, `optimizer`.
  Note `design_experiment()` has never had a `verbose` parameter, though
  `initialize(verbose=...)` does.
- **Candidate sampling grids must be common to every candidate**; a ragged
  grid raises at `initialize()`. Prior experiments are exempt —
  `set_prior_experiments()` accepts ragged NaN-padded schedules.

The report states the case in force rather than printing a boolean, e.g.
`FIXED -- all 11 listed time(s) measured on every run; effort allocated per
experiment`.

---

## Dependencies

### Core (installed automatically)

| Package        | Purpose                                              |
|----------------|------------------------------------------------------|
| numpy          | Array operations                                     |
| scipy          | ODE integration, optimisation fallback               |
| pandas         | Estimability tables returned by `run_estimability()` |
| matplotlib     | Visualisation                                        |
| numdifftools   | Numerical finite-difference sensitivities            |
| pyomo          | OED problem formulation, DAE modelling, IFT Jacobian |
| joblib         | Parallel sensitivity evaluation                      |
| dill           | Saving objects with weak references                  |

### Solvers

Because the OED problem is formulated entirely in Pyomo, solver
requirements depend on what you are solving.

**Standard continuous designs** (D/A/E/V-optimal, pseudo-Bayesian, CVaR)
require an NLP solver accessible through Pyomo. IPOPT is the default and
is recommended; the solver executable must be on your `PATH`:

```python
designer.design_experiment(
    criterion      = "D-optimal",
    solver         = "ipopt",
    solver_options = {"linear_solver": "ma57", "tol": 1e-8},
)
```

Any other NLP solver registered with Pyomo's `SolverFactory`
(e.g. `bonmin`, `glpk`, `cplex`) can be used by passing
`solver=<solver_name>`.

[POUNCE](https://github.com/jkitchin/pounce) is a pure-Rust port of IPOPT
whose default build requires no Fortran, HSL or system BLAS. It speaks the
AMPL NL/SOL protocol, so Pyomo drives it the same way it drives IPOPT:

```bash
pip install pyomo-pounce
```

```python
import pyomo_pounce          # registers the 'pounce' solver
designer.design_experiment("D-optimal", solver="pounce")
```

POUNCE covers both solver call sites. `solver=` handles the design
formulation; for the IFT sensitivity path the collocation NLP is solved inside
your own `pyomo_model_fn`, so change the `SolverFactory` call there instead.
On `examples/ode/case_1.py` with both driven by POUNCE 0.9.0, the D-optimal
criterion matched IPOPT to 3.6e-15 relative on the same support. IPOPT
remains the reference configuration, being what the capability suite runs
against.

> For best IPOPT performance, configure it with the HSL linear solvers
> (`MA27`, `MA57`), which require a separate licence from
> [HSL](https://licences.stfc.ac.uk/product/coin-hsl). The open-source
> `MUMPS` solver works as a fallback and is what a stock IPOPT build
> uses. Scripts that request `linear_solver: ma57` will need that value
> changed to `mumps` if HSL is not installed.

**V-optimal operating-point optimisation** (`find_optimal_operating_point()`,
the optional search for `dw`) is solved by
`scipy.optimize.minimize(method="SLSQP")` and needs no solver of its own.
`process_objective` and `process_constraints` are opaque Python callables
rather than algebraic expressions, and Pyomo's NL writer cannot serialise a
callable for IPOPT or any other shelled-out solver. It therefore takes
no `solver` argument, and passing one raises. This is unrelated to
`design_experiment(solver=...)`, which does choose the solver for the
criterion optimisation. `solver_options` is forwarded to
SLSQP, which honours `ftol`, `maxiter` and `disp`.

**Sparsity-enforcing MINLP designs** (`min_effort > 0`) require a MINLP
solver. BARON via GAMS is recommended:

```python
designer.design_experiment(
    criterion  = "D-optimal",
    solver     = "gams",
    min_effort = 0.05,
)
```

---

## API Overview

### Basic D-optimal design

```python
from pydex.core.designer import Designer
import numpy as np

designer = Designer()
designer.simulate               = my_simulate_fn   # callable(tic, mp) -> array
designer.model_parameters       = np.array([...])
designer.ti_controls_candidates = candidate_grid

designer.initialize(verbose=1)
designer.eval_sensitivities()

designer.design_experiment(
    criterion      = "D-optimal",
    solver         = "ipopt",
    solver_options = {"linear_solver": "ma57", "tol": 1e-8},
)
designer.print_optimal_candidates()
designer.apportion(n_exp=10)
```

### Pyomo.DAE model with automatic IFT and parallelisation

When `pyomo_model_fn` is provided, `use_pyomo_ift` and `n_jobs` are
auto-set at `initialize()` — no manual configuration needed:

```python
designer.simulate         = my_simulate_fn      # for predictions
designer.pyomo_model_fn   = my_build_model_fn   # for IFT Jacobian
designer.model_parameters = np.array([...])
designer.initialize(verbose=1)
# use_pyomo_ift=True and n_jobs=-1 set automatically

designer.design_experiment(
    criterion            = "D-optimal",
    solver               = "ipopt",
    solver_options       = {"linear_solver": "ma57"},
    pseudo_bayesian_type = 0,   # for pseudo-Bayesian designs
)
```

### Pseudo-Bayesian design

```python
scenarios = np.column_stack([
    np.random.uniform(lb, ub, N),  # one column per uncertain parameter
    ...
])
designer.model_parameters = scenarios   # shape (N_scenarios, n_mp)

designer.design_experiment(
    criterion            = "D-optimal",
    solver               = "ipopt",
    solver_options       = {"linear_solver": "ma57"},
    pseudo_bayesian_type = 0,   # 0 = average FIM; 1 = average criterion
)
```

### Measurement error

```python
designer.response_names = ["conc", "temp", "yield"]    # one per MEASURED response
designer.error_variance = {
    "conc":  {"rel_sd": 0.05, "abs_sd": 0.5},    # 5% relative, 0.5-unit floor
    "temp":  {"abs_sd": 0.2},                    # constant standard deviation
    "yield": 0.01,                               # a bare number is a VARIANCE
}
```

The keys are matched **by name** against `response_names`, exactly, so the order
of the dict is irrelevant and an unknown name or a missing measured response
raises. That is the point: `error_cov` is a matrix indexed by *position*, and a
mis-ordered one on a multi-response model silently changes every design.
`error_cov` still works unchanged; setting both raises.

A measurement of a response predicted at `y` has variance

    variance = (rel_sd * y)**2 + abs_sd**2

(the two-component error model of Rocke & Lorenzato, 1995), and the weight in the
FIM is its reciprocal, evaluated once per (candidate, sampling time) at the
*nominal* prediction. This matters because most analytics have substantially
relative error: under a constant variance a late, small reading carries the same
weight as an early, large one, and since choosing *when to measure* is what pydex
is for, that weighting decides the answer. `examples/error_model/` shows the
second sampling time of a first-order decay moving from 2.0 to as late as 7.0.

Choosing the numbers — both are **one standard deviation**:

- `"±10%"` quoted as a 95% interval is `rel_sd = 0.05`, not 0.10.
- `abs_sd` is the instrument's absolute precision near zero (baseline, blank
  variability). It is **not** the limit of quantification: LOQ is conventionally
  about 10σ, so divide it by ten. It must be > 0, because without a floor a
  response predicted near zero gets an unbounded weight and the design chases it.
  pydex warns when one response's weights span more than 1e6 across the grid.
  The design is sensitive to it, so do not guess.

Limits worth knowing. The entries are diagonal: correlated errors still need
`error_cov`. pydex computes the weighted-least-squares information matrix, not
the full Gaussian FIM, which carries an extra term when the variance depends on
the parameters; it is neglected deliberately (about `2·CV²` of the information:
0.5% at 5% CV, 2% at 10%). With the exact-IFT path you get exact `∂y/∂θ`
combined with a weight from a nominal prediction. `eval_sensitivities()` must
run with `store_predictions=True`, the default, because the predictions are what
the weights are built from; `go_error_cov` cannot be combined with
`error_variance`, since the goal-oriented grid has its own predictions and so
gets its own weights.

### Sequential design (accounting for prior experiments)

Register what you already know before designing the next round — either a
FIM/covariance from an external estimation tool (Case A), or the raw
conditions of experiments already run, from which pydex computes the FIM
itself (Case B):

```python
# Case A: you already have a parameter covariance matrix
sigma_theta = np.diag([0.01, 500.0, 0.005, 300.0]) ** 2
fim_raw     = np.linalg.inv(sigma_theta)
designer.set_prior_fim(
    fim              = fim_raw * np.outer(theta_est, theta_est),  # pydex's normalisation
    model_parameters = theta_est,
)

# Case B: you have the raw conditions instead, pydex computes the FIM
designer.set_prior_experiments(
    ti_controls      = np.array([[55.0, 65.0, 1.0], [60.0, 70.0, 1.5]]),
    sampling_times   = np.array([[0.25, 0.5, 1.0], [0.25, 0.75, 1.0]]),
    model_parameters = theta_est,
    n_repeats        = np.array([2, 1]),   # optional; defaults to 1 each
)

designer.design_experiment(criterion="D-optimal", solver="ipopt")
# the prior FIM is added to the candidate FIM automatically, and is
# rescaled if designer.model_parameters is updated between rounds
```

`designer.clear_prior()` removes registered prior information.

---

## V-optimal MBDoE

V-optimal design minimises model prediction variance at specific operating
conditions `dw`, rather than parameter uncertainty as D/A-optimal designs do.

The V-optimal design needs only `dw`. It can come from anywhere — a plant
nominal point, a set point someone has chosen, or an optimisation:

```python
designer.dw_tic = np.array([[45.7, 80.1, 2.0]])   # condition(s) to predict well at
designer.dw_spt = np.array([t_final])             # the time(s) that matter
designer.design_v_optimal(solver="ipopt")
```

pydex can also find `dw` for you by optimising a process objective, which the
worked example does:

**Finding `dw` by process optimisation (optional):** solve a
constrained nonlinear programme over the operating space. This uses scipy SLSQP: the
objective and constraints are ordinary Python functions.

**The V-optimal design:** choose experiments that minimise
`J_V = trace(W FIM⁻¹ Wᵀ)` where `W` is the scaled sensitivity matrix
evaluated at `dw`.

```python
# finding dw by process optimisation (optional)
designer.process_objective   = my_objective    # callable(tic, tvc, mp) -> float
designer.process_constraints = my_constraints  # callable(tic, tvc, mp) -> list
designer.dw_sense            = "maximize"
designer.dw_bounds_tic       = [(lb, ub), ...]

designer.find_optimal_operating_point(
    init_guess     = np.array([[60.0, 70.0, 1.0]]),
    n_starts       = 3,
)

# the V-optimal design — find_optimal_operating_point() has set designer.dw_tic
designer.dw_spt = np.array([t_final])
designer.design_v_optimal(
    solver         = "ipopt",
    solver_options = {"linear_solver": "ma57"},
)
```

See `examples/v_optimal/` for a complete worked example with a
three-reaction batch reactor system.

> Shahmohammadi, A. & McAuley, K.B. (2019). Sequential model-based A- and
> V-optimal design of experiments for building fundamental models of
> pharmaceutical production processes. *Computers & Chemical Engineering*,
> 129, 106504. https://doi.org/10.1016/j.compchemeng.2019.06.029

---

## I-optimal MBDoE

I-optimal design is V-optimal design over a region instead of at a point: it
minimises the prediction variance averaged over a region of operating
conditions. There is no operating point to find — you state the region directly.

```python
designer.set_prediction_region(
    bounds = [(45.0, 70.0), (50.0, 80.0)],   # one (low, high) per control
    times  = np.array([t_final]),            # required on a dynamic model
)
designer.design_experiment("I-optimal", solver="ipopt")
# or, equivalently: designer.design_i_optimal(solver="ipopt")
```

`set_prediction_region()` places quadrature points over the region —
Gauss-Legendre up to four controls, Sobol above — and refines them until the
average stops changing. Three rules a user will meet:

- `bounds` is required. It is not taken from the candidate grid, because the
  region you need predictions over is your decision.
- A region reaching outside the candidates is refused: it asks the model to
  predict where nothing will be measured. The test is against the candidates'
  convex hull, not just each control's range, so an irregular candidate set —
  a constrained feasible region, say — is held to its actual shape.
  `allow_extrapolation=True` turns the refusal into a warning.
- On a dynamic model, `times` is required.

The criterion value is an average over the region: comparable between designs
for the same region, but not across regions or with a D-optimal value. See
`examples/i_optimal/` for the D- and I-optimal designs of one quadratic surface
side by side.

---

## Examples

The `examples/` folder is organised by topic. `examples/README.md`
documents every subfolder and is the complete list; the sections below cover
the ones most people start with.

### `examples/ode/` — ODE/DAE design scripts

Three reaction systems of increasing complexity. For each case, a
companion `*_model.py` module defines the model (`simulate` +
`build_pyomo_model`) and the driver script runs the design. The filename
suffixes select the sensitivity / integration path:

- plain `case_N.py` — exact IFT sensitivities via Pyomo collocation +
  IPOPT (PyomoNLP)
- `*_no_ift.py` — finite-difference sensitivities over the same
  collocation model (`pyomo_model_fn` not assigned)
- `*_no_ift_no_collocation.py` — finite differences over the Pyomo
  Simulator (scipy/vode) forward integration; also demonstrates the
  safety check that blocks IFT on a non-discretised model

**Case 1 — first-order reaction** (`dCA/dt = −k·CA`, single parameter):
`case_1.py`, `case_1_no_ift.py`, `case_1_no_ift_no_collocation.py`.

**Case 2 — A→B with Arrhenius kinetics** (four parameters `[θ₀, θ₁, α, ν]`,
controls `[CA0, T]`, responses `[CA, CB]`): `case_2.py`,
`case_2_no_ift.py`, `case_2_no_ift_no_collocation.py`.

**Case 3 — Michaelis–Menten-style network** (nine parameters, controls
`[CA0, T, τ]`, responses `[CA, CB]`):

- `case_3.py` — scipy / finite-difference baseline (slow; ~350 s
  sensitivity analysis)
- `case_3_ift.py` — exact IFT sensitivities via collocation + IPOPT
  (~5–15 s; roughly 20–70× faster)

### `examples/vle/` — steady-state VLE, and comparing criteria

A binary vapour-liquid equilibrium problem, static and nonlinear in its two
van Laar parameters.

- `van_laar_model.py` / `van_laar_design.py` — the model and a D-optimal
  design over 7 compositions x 3 temperatures
- `van_laar_criteria.py` — D- vs A- vs E-optimal on the same problem, then
  pseudo-Bayesian D-optimal in both aggregation types, with a figure of the
  resulting parameter confidence regions

`examples/README.md` documents both runners in full.

### `examples/first_order/` — the simplest possible design problem

First-order reaction `A -> B`, `dA/dt = -k*A`, so `A(t) = A0*exp(-k*t)`. The
decision variable is the sampling time and the parameters are `[k, A0]`. Each
script runs a local D-optimal design and two pseudo-Bayesian designs, the
first with uncertainty in `k` alone and the second in both parameters.

- `first_order_design.py` — exact IFT sensitivities via Pyomo collocation,
  and the minimal `build_pyomo_model()` a user has to supply for that path
- `first_order_design_no_ift.py` — finite-difference sensitivities over the
  analytic solution

This is the right place to start if you want to see the whole workflow with
nothing else going on: the analytic D-optimal answer for one parameter is
`t* = 1/k`, so you can check the design by hand. Note both scripts use 200
scenarios for their pseudo-Bayesian runs, which is generous for a
demonstration and slow on a single core; drop `N_scr` if you just want to see
the shape of the thing.

Both scripts are self-contained rather than split into a `*_model.py` and a
runner. They are also the model the capability suite exercises most heavily,
so if you change either, check sections 19-28, 30, 33, 41-44, 52 and 60.

### `examples/v_optimal/` — V-optimal MBDoE

V-optimal design on the three-reaction batch reactor. The scripts find
`dw` by process optimisation, maximising yield subject to quality and
safety constraints, then design the V-optimal experiment and compare
it against A- and D-optimal designs to quantify the prediction-accuracy
benefit at that operating point. Unlike `examples/ode/`, each script is
self-contained rather than split into a `*_model.py` and a driver.

- `v_optimal_design.py` — exact IFT sensitivities via Pyomo collocation
- `v_optimal_design_no_ift.py` — finite-difference sensitivities

Guarded by capability-suite sections 59 and 60.

### `examples/i_optimal/` — I-optimal design

A full quadratic in two factors, designed D-optimally and then I-optimally with
the same designer, the two calls side by side. Both select the same 3² factorial
and differ only in weighting: I-optimal moves effort from the corners to the
centre, lowering the average prediction variance by 21.4%, while D-optimal wins
on log det FIM. Writes a figure of where each design puts its effort.

- `quadratic_surface.py`

### `examples/b_optimal/` — bracketing-optimal design

Worked scenarios for `b_opt_criterion`, which asks a different question from
every other criterion here: not which experiments best determine the
parameters, but which best bracket the operating space. Not sensitivity-based,
and it never touches the FIM. Two objectives are combined by weighted sum via
`output_weight` — input-space D-optimality on the scaled input factors at 0,
output-space coverage of the predicted responses at 1.

- `scenario_1_film_coating.py` — a tablet film coater, 3 inputs to 2 outputs
- `scenario_2_cstr.py` — two CSTRs in series, 6 inputs to 3 outputs
- `scenario_3_suzuki.py` — a Suzuki-Miyaura coupling, 5 inputs to 3 critical
  quality attributes
- `b_opt_pareto_sweep.py` — a sweep utility over the coater and CSTR models

Needs an MINLP solver (`solver="bonmin"`), an exact and even `n_exp`, and
`simulate_candidates()` called first — b_opt is the only criterion that reads
`designer.response`. Both requirements raise rather than failing quietly.
Figures are written to the working directory, so choose where you run from.
`examples/README.md` documents the guards, the `n_exp` bound and the
per-model sampling defaults in full.

### `examples/sequential/` — designing the next round

Extending a campaign that has already been run: a Suzuki-Miyaura coupling
with six kinetic parameters, four experiments already executed, and the
question of what to run next. The model is integrated with a plain
Runge-Kutta loop, which also demonstrates that pydex does not care how you
solve your model.

- `suzuki_kinetics.py` — the model, three competing reactions
- `suzuki_sequential.py` — fit, audit, design six more, refit, compare
- `noise_and_estimability.py` — the same exercise over twelve sets of
  measurements, to see which conclusions survive the noise

The step worth dwelling on is the audit: `run_estimability()` is usually run
over a candidate grid *before* designing, but pointing it at the conditions
already executed audits the data in hand instead. `set_prior_experiments()`
then hands pydex the completed runs, and the design targets what is still
loose. Needs an NLP solver only — `solver="pounce"` works with nothing beyond
pip, and nothing is written to disk.

### `examples/error_model/` — when relative measurement error moves the design

- `relative_error_ab_reaction.py` — the teaching example, and the one to read first.
  The A→B reaction designed four times: constant error, a 1.5% relative error with a
  floor, a mixed model, and a tighter floor. Under a relative model measurements move
  later and dilute experiments stop being wasteful — a constant-variance assumption
  biases a design toward high concentration as an artefact of the weighting.
- `relative_error_design.py` — a minimal single-response check. A first-order decay
  where the second sampling time moves later as `abs_sd` shrinks
  (2.0 → 2.8 → 4.4 → 7.0), which is why `abs_sd` is not a number to guess. Ends by
  showing a misspelt response name refused rather than guessed.

### `examples/jupyter/` — introductory notebooks

All three notebooks use the current API.

- `pydex_quickstart.ipynb` — introductory D-optimal design for a
  steady-state system, fitting an order-1 polynomial response-surface
  model in two control variables
- `pydex_quickstart_with_names.ipynb` — the same design with the labelling
  attributes set, so the design table and the control plot carry your own
  names for the controls
- `pydex_ode_model.ipynb` — D-optimal design for an ODE model: a batch
  reactor with an `A→νB` reaction, integrated via scipy

### `examples/ASL Elimination/` — IFT ASL-elimination demos

Demonstration and diagnostic scripts for the AMPL Solver Library (ASL)
variable-elimination behaviour encountered in the IFT sensitivity path:

- `asl_elimination_demo.py`
- `diagnose_asl_elimination.py`
- `pydex_ift_asl_guide.docx` — accompanying guide

---

## Testing

There are two tiers.

**`tests/` — fast, solver-free regression tests.** These stub out pydex's
plotting and logging modules and import `designer.py` directly, so they
need no IPOPT and run in seconds. This is what CI runs on every push:

```bash
mkdir -p _flat && cp pydex/core/designer.py _flat/designer.py
PYTHONPATH="$PWD/_flat" pytest -q tests/
```

**`testing_scripts/` — end-to-end tests that need solvers.** They are
deliberately *not* run in CI: they need IPOPT, an MINLP solver, and
PyNumero's compiled ASL extension, and take far longer than a CI budget
allows. Run the capability suite locally before tagging a release.

This folder used to double as a home for larger worked examples. It no
longer does -- everything demonstrative has moved to `examples/`, and what
remains is the capability suite, the smoke test and `coverage_audit.py`.

`testing_scripts/smoke_test_designer.py` sits between the two tiers: it
needs only IPOPT, runs in seconds, and checks Ds-optimality resolution by
name, the A-optimality singular-FIM fix, Ds succeeding where D-optimal
cannot, and the `regularize_fim` path.

- **`pydex_full_capability_test.py`** — the comprehensive capability
  suite: 62 sections and 315 assertions built on the three-reaction batch model
  (A→B desired, A→I impurity, A→D decomposition), run in sequence and
  gated by a single pass/fail check. Coverage includes: setup and
  initialisation; candidate-grid helpers; sensitivity analysis,
  visualisation, and diagnosis; D-, A-, E-, and V-optimal designs;
  sampling-time optimisation; pseudo-Bayesian designs (types 0 and 1);
  CVaR D-optimal and the CVaR bi-objective Pareto frontier;
  continuous→exact apportionment (Adams method); prior FIM (from external
  covariance and from prior experiments); save/load of OED results and of
  full designer state; the complete visualisation suite;
  sparsity-enforcing MINLP designs (BARON via GAMS); both sensitivity
  paths (finite-difference and Pyomo IFT) with sequential-vs-parallel
  correctness checks; FD-vs-IFT and DAE-vs-analytical agreement;
  signature-2 multi-output models; the `regularize_fim` path;
  normalisation toggling; discrete (`n_exp`) designs; and IFT
  sampling-time optimisation.

  ```bash
  python testing_scripts/pydex_full_capability_test.py
  ```

  > The MINLP section requires GAMS/BARON; if those are unavailable that
  > section is the only part that will not run.

---

Do you have a question, suggestion, or feature request? Feel free to open
an issue on [GitHub](https://github.com/salvadorgarciamunoz/pydex/issues).
</file_text>