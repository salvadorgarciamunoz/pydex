# Changelog

All notable changes to this fork are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.3] - 2026-12-14

### Fixed

- **PyPI credits both authors, for good.** An author entry with an email is
  shown in a separate "Author email" field, so whenever one author has an
  email and the other does not, PyPI mislabels the credit. Both authors are now
  listed by name only, and the contact address is on the maintainer, Salvador
  Garcia-Munoz (sal.garcia@lilly.com).

## [1.0.2] - 2026-12-14

Tagged on GitHub but not published to PyPI: its metadata still mixed an author
with an email and one without. Superseded by 1.0.3.

### Fixed

- **PyPI credits both authors.** Kennedy Putra Kusumo had an email in the
  package metadata and Salvador Garcia-Munoz did not, so PyPI showed only the
  latter as author and listed Kennedy under "Author email". Both are now
  listed as authors, by name, and Salvador Garcia-Munoz as maintainer.

## [1.0.1] - 2026-12-14

### Fixed

- **The README's links work on PyPI.** PyPI shows the README as the project
  description but resolves relative links against its own site, so the links
  to the changelog and the examples index led nowhere, and the Quick Start
  named example files that `pip install pydexrf` does not install. All now link
  to the repository on GitHub, and the Quick Start says the examples live
  there.

## [1.0.0] - 2026-12-11

The first release published on PyPI, as **`pydexrf`**; it still imports as
`pydex`. From here on pydex follows semantic versioning, and the stability page
in the documentation says what that covers.

**Upgrading from 0.11.** The fourteen names that warned in 0.11 are gone (see
Removed); if your code raised no `FutureWarning` under 0.11, nothing here
affects it. Uninstall the original `pydex` package before installing `pydexrf`.

### Removed

- **Unused methods, deprecated in 0.11**: `simulate_optimal_candidates`,
  `solve_cvar_problem_alt`, `u_opt_criterion`, `plot_prediction_variance`,
  `save_responses`, `load_atomics`, `start_logging` and `stop_logging`.
- **The public aliases of six internal helpers, deprecated in 0.11**:
  `create_grid`, `detect_sensitivity_analysis_function`, `eval_pim_for_v_opt`,
  `eval_pim`, `eval_atom_fims` and `create_result_dir`. Four live on as private
  methods that pydex uses; `_detect_sensitivity_analysis_function` and
  `_eval_atom_fims`, which only the aliases called, are gone too.

### Changed

- **Published on PyPI as `pydexrf`**, as agreed with the original author:
  `pydex` on PyPI is his original package. It still imports as `pydex`, so the
  two cannot be installed together. The README and the installation page say
  how to install it and what to uninstall first.
- **Dependency floors raised to what Python 3.12 can actually install**,
  read from PyPI: numpy 1.26.0, scipy 1.11.2, pandas 2.1.1, matplotlib 3.7.3,
  pyomo 6.7.0, numdifftools 0.9.42, joblib 1.4.0, dill 0.3.8. The old floors
  (numpy 1.21, pandas 1.3, ...) had no Python 3.12 builds at all.
- **Packaging metadata**: the SPDX licence form with Kennedy's LICENSE file,
  URLs for this fork, its documentation and its changelog, and a link to the
  original project. The `ipopt` extra, which installed `cyipopt` for an
  operating-point path removed in 0.8.0, is gone, and so is the `setup.py` stub.

### Added

- **`publish.yml`**: publishing a GitHub release builds the package, checks
  it, refuses if the tag does not match the version, and uploads it to PyPI
  by trusted publishing. Pre-releases are never uploaded. CI gains a
  `package` job that builds, checks and installs the wheel on every push.

## [0.11.0] - 2026-12-09

**Upgrading.** Re-run any sequential design that redesigned after changing
`model_parameters` (or candidate values) on the same designer: before this
release it silently reused the old FIMs and returned the old design (see
Fixed). Two changes alter what existing scripts see: criterion values are
reported in their natural form — A-, V- and I-optimal values change sign, and
`compute_criterion_value()` changes sign for D, Ds and E — and printing a design
no longer changes it. Names deprecated here warn with a `FutureWarning` and
will be removed in 1.0; the new stability page lists them.

### Added

- **`testing_scripts/run_examples.py`**: runs every example once, each in a
  scratch directory outside the repository, and reports its outcome, runtime,
  pydex's own warnings, and any docstring number its output never prints.
  CI does not run the examples; this does.

- **A stability page** in the documentation: what pydex promises from 1.0,
  what it does not (printed reports, plots, underscored and undocumented
  names, the last digits of numerical results), the experimental features, the
  deprecation policy and the deprecations due in 1.0. A test keeps its lists
  identical to what the code labels and warns about. The six problem sizes
  (`n_c`, `n_spt`, `n_tic`, `n_mp`, `n_r`, `n_m_r`) are now documented.

- **`dw_objective_values`, `prior_fim` and `fd_num_steps`**: public names for
  values and an option the examples could only reach through private
  attributes. The first two are read-only: the process objective at each
  operating point `find_optimal_operating_point()` found, and the prior
  information matrix. `fd_num_steps` sets the Richardson-extrapolation steps for
  finite-difference sensitivities (default 5), wherever pydex takes them.

### Deprecated

- **Eight unused public methods warn that they will be removed in pydex 1.0**:
  `simulate_optimal_candidates`, `solve_cvar_problem_alt`, `u_opt_criterion`,
  `plot_prediction_variance`, `save_responses`, `load_atomics`, `start_logging`
  and `stop_logging`. Nothing in pydex, its examples or its tests uses them, and
  `u_opt_criterion` is untested and not a standard criterion. The warning is a
  `FutureWarning`, because a `DeprecationWarning` from a criterion called inside
  `design_experiment()` would be hidden.
- **Six internal helpers are now private**: `create_grid`,
  `detect_sensitivity_analysis_function`, `eval_pim_for_v_opt`, `eval_pim`,
  `eval_atom_fims` and `create_result_dir` became `_create_grid` and so on. Their
  public names remain until pydex 1.0 as aliases that warn and forward.
  `create_grid` overlaps `enumerate_candidates`, the documented way to build a
  candidate grid.

### Removed

- **Eighteen attributes that were set but never read**: `F`,
  `bayesian_pe_samples`, `cand_cost`, `cost`, `do_sensitivity_analysis`,
  `mp_covar`, `n_exp`, `normalized_sensitivity`, `opt_eff`, `opt_spt`,
  `opt_spt_combs`, `opt_tic`, `opt_tvc`, `p_var`, `run_no`, `scr_criterion_val`,
  `spt_binary` and `spt_cost`. None was documented. Assigning one now raises,
  like a renamed attribute, rather than being silently accepted. (`n_exp` the
  argument of `design_experiment()` and `apportion()` is unaffected.)
- **A second, dead definition of `eval_fim`**: `Designer` defined it twice, the
  second silently replacing the first. The code was identical; the dead copy is
  gone.

### Fixed

- **A redesign after changing the parameters or candidates used the old
  problem.** `design_experiment()` reused its cached atomic FIMs whenever their
  count still matched, without checking whether they were computed for the
  current parameters and candidates. So the sequential-design workflow — fit,
  update `model_parameters`, redesign — silently returned the OLD design, and
  `initialize()` did not help. Measured on the van Laar example: candidates 3
  and 9 at 16.782682 instead of 6 and 12 at 16.081178. Changed candidate
  values at the same count were affected the same way. Both the local and the
  pseudo-Bayesian paths now recompute after such a change, and only then.
  **Results can change**: capability-suite section 12, a sequential design at
  updated parameters, gave 32.8910 in the full suite and 32.1177 when run
  after section 11 alone — both computed with FIMs from earlier parameters. It
  now gives 33.0832 alone, after section 11, or after the full chain.
- **A pseudo-Bayesian design that recomputed its scenario FIMs could fail with
  a ValueError.** A response left over from an earlier evaluation was stacked
  onto the first scenario's, so the scenario responses came out ragged. Each
  scenario now starts from its own. The stale-cache reuse above had kept the
  capability suite's CVaR section from ever reaching this path.
- **Examples:** `van_laar_criteria.py` still described the old sign convention
  and a rounding efficiency the read-only reports had moved (98.50% → 98.51%);
  `van_laar_design.py` quoted a redesign it never ran, and now runs it; and
  `diagnose_asl_elimination.py` could not find its model unless copied beside
  it. All found by the new examples sweep.

- **"Reading the design" still warned that printing changes the design**,
  after reports had been made read-only. The section is gone.

- **`set_prediction_region()` checks the region against the candidates'
  convex hull.** It checked each control's range separately, so a region
  inside the candidates' bounding box but outside an irregular candidate set
  was accepted: candidates filling a disk passed the square around it,
  corners and all. Every corner of the region must now be a weighted average
  of candidates, tested by a small linear program. A full factorial grid is
  unaffected, since its hull is its bounding box. `allow_extrapolation=True`
  still turns the refusal into a warning.
- **`dw_spt` on a static model.** A static model has no time axis, yet
  V-optimal and I-optimal design refused to run without `dw_spt` -- and then
  silently collapsed whatever was supplied to a single placeholder. It is no
  longer needed there, and more than one entry raises instead of being
  dropped.

- **The documentation no longer says candidate names appear in the reports.**
  The class docstring and `examples/README.md` said `candidate_names` labelled
  the reports' candidate column; nothing ever read it there. It labels
  `plot_predictions()` titles and is returned by `diagnose_sensitivity()`. The
  docs now say so, and how to map a report's candidate N to its name:
  `candidate_names[N - 1]`.

- **Saving works in Jupyter notebooks, interactive sessions and `python -c`.**
  The result directory was named after the running script, read from
  `__main__.__file__`, which does not exist there — so `save_state()`,
  `write_oed_result()`, `save_sensitivities=True` and every plot saved with
  `write=True` raised `AttributeError`. Without a script file the directory
  is now `pydex_result/`.
- **`find_optimal_operating_point()` chooses `dw` only from starts that
  converged to a feasible point.** It kept whichever start had the best
  objective, without checking SLSQP's success flag or the constraints, so a
  failed start that stopped outside the constraints could win on the objective
  it reached by violating them. If no start qualifies, the best is kept with a
  `RuntimeWarning` saying why.
- **`save_state()`'s docstring described the whole designer** — sensitivities,
  the design and `simulate` — none of which it saves. It now says it saves the
  problem definition and the error model, and points to the tools that save
  the rest.
- **Stale solver claims removed.** The README and `installation.rst` still
  said the operating-point search used PyNumero and `cyipopt`, removed in
  0.8.0, and recommended `pip install pydex[ipopt]`. The `Designer` docstring's
  worked example passed `solver=` to `find_optimal_operating_point()`, which
  raises. The V-optimal examples said the search used IPOPT; it is SLSQP.

### Changed

- **Experimental features are labelled.** The prediction-variance criteria (dg,
  di, ag, ai, eg, ei, vdi) and `reset_pvar_logdet_mode()`, and CVaR design
  (`solve_cvar_problem()`, `cvar_d_opt_criterion`, its three plots and `beta`),
  open their docstrings with the same sentence: they are outside pydex's
  stability promise and may change or be removed without a deprecation period.
  The criteria are tested only at fixed efforts, and `di` does not converge in
  capability-suite section 29; CVaR has no reference value or example.

- **Criterion values are reported in their natural form — a breaking change.**
  The reported value was the negated optimiser objective. That reads
  naturally for a maximised criterion (D: log det FIM) but not for a
  minimised one: A, V, I, ag, ai, eg and ei reported NEGATIVE variances
  (capability-suite section 13 printed `V-optimal J_V: -0.0010`), while dg, di
  and vdi reported the opposite of their natural value. Now
  `oed_result["criterion_value"]` and `compute_criterion_value()` give each
  criterion's natural quantity — log det FIM for D and Ds, the smallest
  eigenvalue for E (higher is better); trace(FIM⁻¹) for A, the prediction
  variance for V and I, and the prediction-variance criteria in their own
  terms (lower is better). A new `oed_result["criterion_sense"]` says which.
  Values for D, Ds, E and B are unchanged. Every naturally minimised criterion
  changes sign. A, V, I, ag, ai, eg and ei become positive. dg, di and vdi
  are built on log-determinants of prediction variance (dg on the plain
  determinant when its blocks are well-conditioned), so their natural values
  are negative whenever the variances are small; lower is better.
  **`compute_criterion_value()` changes sign for D, Ds and E**, which it used to
  return in minimised form (−log det FIM): the same design no longer scores
  +16.78 in the report and −16.78 from `compute_criterion_value()`. Results
  saved before this change are converted when loaded. The optimiser, every
  design, and the CVaR solvers are unaffected.
- **Looking at a design no longer changes it.** `get_optimal_candidates()`
  trimmed efforts below its tolerance to zero and renormalised the rest in
  place, on `designer.efforts`, and every report, effort plot, the design
  table and `apportion()` go through it. So printing a design altered it:
  a criterion value computed after printing could differ from one computed
  before (by 0.78% in capability-suite section 13). Reports still show the
  trimmed design, and `apportion()` rounds it as before, but
  `designer.efforts` now stays exactly as solved. `apportion()`'s efficiency
  is therefore measured against the solved design rather than its trimmed
  copy. The CVaR solvers, which seed each iteration from the trimmed design,
  still trim deliberately, so their results are unchanged.
- **V-optimal design is no longer described as a two-stage workflow.** A
  V-optimal design needs only the operating point `dw`, which can be set
  directly; finding it by process optimisation is optional. Docstrings, the
  README, the documentation, the examples and the capability suite now say
  so, and the examples' printed headings read "FINDING dw BY PROCESS
  OPTIMISATION" and "V-OPTIMAL DESIGN AT dw".

## [0.10.0] - 2026-11-30

### Changed

- **BREAKING: `b_opt_criterion` scores input coverage with the CENTRED
  covariance of the scaled inputs.** It used the uncentred second moment
  `sum_i b_i u_i u_i^T`, as Chen et al. (2018) define it. For a first-order
  model with an intercept the information matrix is `[1,U]^T [1,U]`, whose
  determinant is `n * det(centred scatter)` by the Schur complement; the
  uncentred form is D-optimality for a model forced through the centre of the
  scaled box, with no intercept. Designs change wherever the feasible region
  is truncated.

  It mattered in practice. On the film coater at four runs and
  `output_weight = 0`, measured against exhaustive enumeration, the uncentred
  form covered 18.6% of the output space and the centred form 63.2%, with
  less confounding (max VIF 1.36 against 1.60). The uncentred form also did
  not enforce two-sided testing: a factor held at one extreme scored as
  highly as one tested at both. Against the true hull-coverage Pareto
  frontier at four runs, the centred form reaches 3 of the 4 Pareto-optimal
  designs and the uncentred form 1. On an already balanced pool the two
  agree — capability-suite section 55's designs are unchanged.

  The reporting path `_b_opt_criterion()` is centred in lockstep.

- **BREAKING: `b_opt_criterion` requires an even `n_exp`.** A bracketing
  design tests every factor at both its high and its low, which an odd
  number of runs cannot balance.

- **The `b_opt` rank guard is `n_exp >= max(phi + 1, n_resp + 2)`**, since a
  centred covariance loses one rank to its mean. Measured sufficient on the
  input side: the coater solves at four runs at every weight. With the even
  rule, the smallest budget is 4 for the coater, 6 for the Suzuki coupling and
  8 for the CSTR.

### Added

- **I-optimal design: minimise prediction variance averaged over a region.**
  `designer.set_prediction_region(bounds, times=...)` resolves a region into
  Gauss-Legendre quadrature (Sobol above four controls) over the prediction
  locations, refining the node count until the moment matrix stops changing;
  `designer.design_i_optimal()` then designs for it. There is no second
  formula: I-optimality is the V-optimal `trace(W FIM^-1 W^T)` with
  normalised quadrature weights, now settable directly as
  `designer.dw_weights`, which turn a total into an average. `bounds` is
  required, a region wider than the candidate grid is refused unless
  `allow_extrapolation=True`, and `times` has no default on a dynamic model.
  Responses are summed at each location before the average is taken. On a
  full quadratic in two factors the I-optimal design lowers the average
  prediction variance by 21.4% against D-optimal, which wins on log det FIM
  by 0.608.

- **Criteria by name.** `design_experiment("D-optimal")` works alongside the
  callable form, for D, Ds, A, E, V, I and B. Names are normalised on case,
  hyphens, spaces and suffixes; an unknown name raises and lists the valid
  ones. `compute_criterion_value()` accepts the same forms.
  `i_opt_criterion` is an alias of `v_opt_criterion`, so every criterion can
  be passed the same way. Every example now passes its criterion by name.

- **Examples:** `examples/i_optimal/quadratic_surface.py`, the D-optimal and
  I-optimal designs of one quadratic surface side by side, with a figure of
  where each puts its effort; and `examples/error_model/relative_error_ab_reaction.py`,
  the A→B reaction under four error models, showing a constant-variance
  assumption biasing a design toward high concentration.

- **`designer.bracketing_coverage(selected)`**: the share of the whole
  candidate pool's convex hull a selection encloses, in input and in output
  space, with the largest pairwise input correlation and VIF. These are the
  measures a bracketing study is judged on and, unlike the criterion values,
  are comparable across budgets. Accepts indices, a boolean mask or an
  effort vector.

### Fixed

- **A design solve now acts on how the solver ended.** Pyomo reports the
  reason a solver stopped, and pydex used it coarsely: it accepted
  `feasible` as success without a word, and for anything else printed one
  line and returned the variable values as a design -- even after
  `infeasible` or `error`. The scipy SLSQP path warned about an unconverged
  solve only at `verbose >= 1`, so at the default it was silent. Every solve
  path now goes through one policy: a converged solve (`optimal`,
  `globallyOptimal`, `locallyOptimal`) is accepted silently; one that
  stopped short (`feasible`, `maxTimeLimit`, `maxIterations` and the like)
  returns its best design with a `RuntimeWarning`; one that failed
  (`infeasible`, `unbounded`, `error` and the like) raises. The outcome is
  recorded in `oed_result` as `solver_termination` and `solver_converged`.

  It mattered: an A-optimal design solved by BARON with a 10% minimum
  effort stopped early at J_A = 173, a single-temperature design, where a
  feasible design with J_A = 1.06 existed -- and nothing was reported.
  The `b_opt` failure message also stated the rank bound from before the
  input covariance was centred; it now says `max(phi + 1, n_resp + 2)`.

- **`design_experiment(criterion=designer.v_opt_criterion)` raised even with
  `dw_tic` and `dw_spt` set**, telling the user to assign what they had just
  assigned: the guard ran before the criterion could build its W matrix.
  `design_experiment()` now builds W itself when the prediction locations
  are set, and refuses only when they genuinely are not.

- **V- and I-optimal designs refuse a pseudo-Bayesian parameter set
  clearly.** Prediction criteria have no pseudo-Bayesian form; a 2-D
  `model_parameters` used to fail with a numpy shape error deep inside the
  W matrix, and now raises `NotImplementedError` naming the alternatives.

- **`examples/v_optimal/` runs again.** Both scripts had failed at their first
  call since 0.8.0, which made Stage 1 refuse the `solver=` argument they
  passed. The IFT script also solved its 10%-minimum-effort designs with
  BARON, which stopped early on the A-optimal comparison (J_A = 173 where a
  feasible J_A = 1.06 existed); it now uses Bonmin. The no-IFT script counted
  one operating point twice, doubling J_V. Both now give V 0.000998,
  A 0.001424 (1.43x), D 0.001575-0.001580 (1.58x).

- **`examples/b_optimal/` no longer plots quantities that cannot be compared
  across budgets.** The frontier-family figures plotted the criterion's own
  two terms, one of which scales with the number of runs and one of which
  does not, and appeared to show a larger budget buying less output
  coverage. They now plot hull coverage against the whole pool. All three
  scenarios and the sweep utility use `bracketing_coverage()` and carry no
  hand-rolled scorer; four separate copies of the uncentred objective had
  been recomputing it by hand.

- **`scenario_3_suzuki.py` ran again.** With five input factors its
  design-size sweep started below the old rank guard and failed on its first
  budget, independently of this change.

## [0.9.0] - 2026-11-11

### Added

- **`designer.error_variance`: a name-keyed, per-response measurement error
  model.** `error_cov` is a matrix indexed by position and never checked
  against `response_names`, so a mis-ordered covariance on a multi-response
  model silently changed every design. `error_variance` is keyed by response
  name, matched exactly, so order cannot be wrong by construction: an unknown
  name, a missing measured response, `abs_sd <= 0` or setting both
  `error_variance` and `error_cov` all raise.

  Each entry is a bare number (a variance, as `error_cov`) or
  `{"abs_sd": ..., "rel_sd": ...}`, both **standard deviations**. A
  measurement predicted at `y` has variance `(rel_sd * y)**2 + abs_sd**2` (the
  two-component model of Rocke & Lorenzato, 1995) and the FIM weight is its
  reciprocal, evaluated once per (candidate, sampling time) at the nominal
  prediction. With every `rel_sd` zero the result is bit-identical to the
  equivalent `error_cov`. With any `rel_sd > 0`, `error_cov` and `error_fim`
  are `None` and the weights are built from predictions at every consumer: the
  FIM, `set_prior_experiments()` (at the prior conditions' predictions),
  `_eval_W_matrix()` (at the `dw` predictions), `run_estimability()` and
  `diagnose_sensitivity()`. This is the weighted-least-squares information
  matrix, not the full Gaussian FIM; the neglected term is about `2*CV**2`.

  `oed_result` records `error_variance`, `error_cov` and
  `error_cov_defaulted`. `save_state()` now writes the error specification
  after the original ten entries; a state saved before this still loads, and
  an older loader ignores the extras. Until now a saved state never recorded
  the weighting it was computed under.

  See `examples/error_model/`, and the choice of numbers in the class
  docstring: `"+/-10%"` quoted as a 95% interval is `rel_sd = 0.05`, and
  `abs_sd` is the instrument's absolute precision near zero, not the limit of
  quantification.

### Changed

- **Minimum Python is now 3.12** (`requires-python = ">=3.12"`; was 3.9). 3.9
  and 3.10 are end-of-life, 3.11 is past SPEC 0's three-year window, and
  GitHub's `ubuntu-latest` (26.04) no longer provides a 3.9 build, which had
  failed both py3.9 CI jobs at `setup-python`. CI runs `install-and-import` and
  `syntax` on 3.12 and 3.13. The 3.9-era rule against reusing an f-string's
  delimiter inside its expressions no longer applies (PEP 701). The declared
  dependency floors (`numpy`, `scipy`, `pandas`, `matplotlib`, `pyomo`) are
  unchanged and are known to be below what 3.12 requires; they will be
  corrected separately.
- `eval_sensitivities()` now records the nominal predictions of the grid it
  evaluated (`designer._grid_pred`), alongside the sensitivities they belong
  to. The parallel exact-IFT branch (`n_jobs != 1`, which `initialize()` sets
  whenever `pyomo_model_fn` is given) and the pseudo-Bayesian flat-parallel
  scenario path previously discarded the responses their workers returned;
  they are now kept. `designer.response` is not affected.
- `_eval_W_matrix()` warns when `error_cov` has off-diagonal terms. It scales
  rows by `sqrt(diag(error_cov))` only, so the correlations were being ignored
  silently. The scaling is unchanged; which factor is right for a correlated
  `error_cov` is a mathematical decision that needs a closed-form reference.

### Known issues

- A strict measured subset (`n_m_r < n_r`) fails in `eval_sensitivities()`
  with a broadcast error under finite differences, because the sensitivity
  rows follow the columns `simulate()` returns and are not re-indexed by
  `measurable_responses`. `response_names[self.measurable_responses[row]]` in
  the sensitivity plots indexes the measured-subset array with a full-set
  index for the same reason. Both pre-date `error_variance`, which follows the
  measured-subset convention and raises a clear error on a width mismatch.
- A permuted `measurable_responses` is positional in the FIM and in
  `_eval_W_matrix()` but follows `simulate()` column order in one and the
  measured order in the other. Not changed here.
- `designer.response` is populated by the sequential paths but left `None` by
  the parallel exact-IFT branch and the pseudo-Bayesian flat-parallel path
  (`n_jobs != 1`, the default whenever `pyomo_model_fn` is set), whose workers
  cannot store it. Where it IS populated its shape depends on the path: for a
  single response the sequential IFT blocks are `(n_c, n_spt, 1, 1)` against
  the finite-difference `(n_c, n_spt, 1)`, so the plotting code's
  `response[:, :, i]` reads a different shape. Populating `response` on the
  parallel paths would hand the default IFT user that shape in place of the
  `simulate_candidates()` fallback, so it was not done here; `error_variance`
  takes the nominal predictions from the workers' return values instead
  (`designer._grid_pred`). Fixing the shape and populating `response`
  everywhere is the clean resolution and a separate change.
- `designer.response` accumulates across repeated `eval_sensitivities()`
  calls (a second call appends a second block per candidate). Left as it is
  to avoid changing anything for existing callers; the new code slices from
  the start of each call instead of relying on it.

## [0.8.0] - 2026-09-30

### Removed

- **The PyNumero + cyipopt path in `find_optimal_operating_point()` (Stage 1
  of the V-optimal workflow).** It had never solved anything: its own last
  statement was `raise NotImplementedError("PyNumero path not fully
  implemented; using scipy.")`, and a bare `except Exception` in the
  dispatcher turned that into a silent fall-through to scipy SLSQP. In
  practice it failed even earlier — `m.x = m.ex.inputs` is refused by Pyomo
  6.9.5 and 6.10.1 alike, because a component may have only one owning
  block, and with that corrected the objective and inequality rules fail on
  uninitialised grey-box variables: they call `pyo.value()` on the decision
  variables and return a float, so IPOPT would have been handed a constant
  objective.

  The grey box existed solely to feed cyipopt. Nothing else in Pyomo can
  consume it — the NL writer refuses a grey-box block outright — so no
  shelled-out solver could ever have seen it. **Every `dw` this project has
  ever computed came from scipy SLSQP.**

### Changed

- **`find_optimal_operating_point()` no longer accepts `solver`.** It
  selected nothing: before the change, `"ipopt"`, `"glpk"` and
  `"not-a-real-solver-xyz"` all returned bit-identical results. Passing it
  now raises `SyntaxError` with an explanation, rather than being accepted
  and ignored — the same treatment as the renamed attributes in 0.7.4 and
  the discarded `pseudo_bayesian_type` in 0.7.6. **This is the breaking
  change in this release**; remove the argument from any call.

  `design_experiment(solver=...)` is a separate argument and is unaffected.

- **`solver_options` on Stage 1 is documented against the keys SLSQP
  actually honours** — `ftol`, `maxiter`, `disp`. The docstring had promised
  `tol`, `max_iter` and `linear_solver` (e.g. `ma57`), none of which
  survives the filter; measured, only `maxiter` changes the answer.

### Added

- **`sampling_times_candidates` accepts a 1-D vector**, broadcast across
  every candidate at `initialize()`. Ragged candidate grids are refused, so
  every row of the 2-D form is necessarily identical and
  `np.array([spt for _ in tic])` only restated what the shape already
  forced. A 2-D array of shape `(n_c, n_spt)` behaves exactly as before.

  Broadcasting happens in `_get_component_sizes()` rather than in the
  property setter, because it needs `n_c` and the sampling times and the
  candidate controls may be assigned in either order. With a 1-D vector and
  no candidate controls set at all it raises, naming both remedies, rather
  than guessing a candidate count.

### Documentation

- The README described the removed Stage 1 path in detail and said
  installing `cyipopt` "can speed up the operating-point step". Neither was
  ever true. Its V-optimal snippet also passed `solver="ipopt"` and
  `solver_options={"linear_solver": "ma57"}` to Stage 1, so it would now
  raise if copy-pasted.
- This file's 0.7.6 entry had been pasted inside a fenced code block as part
  of an authoring handover, so the live changelog jumped from the preamble to
  0.7.5. The entry is now a real entry and the handover prose is gone.

### Verification

Capability suite **315/315 across 62 sections**, with every recorded
reference value unchanged: §17 `23.7240`, sequential D-optimal `32.8910`,
static multi-response `12.01978119`, §53 `5.258e-13`, §54 `1.802e-12` /
`3.526e-09`, §55's three designs at gap `0.000e+00`, §59 J_V
`1.00588810e-03` and V/A/D `1.005888e-03` / `1.423637e-03` /
`1.579850e-03`, §60 `23.56852917` and W `5.861e-13`. **No design, criterion
value or reference number moves.**

Absorbed Pyomo noise is now **865**, where it was 865 + 1: the extra line
was a `CyIpoptNLP` deprecation warning emitted by the deleted import.

`tests/` **186 passed**, smoke test 4/4, `compileall` clean,
`ast.parse(feature_version=(3,9))` clean, docs validation build 0 warnings
and publish build exactly 1.

The guard found its callers, as guards do: four suite call sites passed
`solver=` to Stage 1, one of them commented *"passed but SLSQP is used
internally"* — so the inertness was known where the docstring denied it.

## [0.7.6] - 2026-09-03

### Fixed

- **`pseudo_bayesian_type` was silently discarded after
  `load_oed_result()`.** `design_experiment()` reset
  `self._pseudo_bayesian_type` to 0 whenever the keyword was omitted, without
  checking whether the designer already carried a value. Since
  `load_oed_result()` restores that attribute from a saved result, the
  sequence

      solve as type 1 -> save -> fresh designer -> load_oed_result()
      -> design_experiment() without repeating the keyword

  silently switched the aggregation from average-criterion to
  average-information. Measured on a 40-scenario problem, the criterion moved
  from 16.397751 to 16.541379 with no warning, no error, and a report that
  then truthfully said type 0.

  The default is unchanged -- omitting the keyword still means 0, because an
  optional argument should mean "use the default" rather than "reuse whatever
  this object is carrying". What changes is that discarding a different
  existing value now emits a `UserWarning` naming the value and saying how to
  keep it. **No design, criterion value or reference number moves**; a silent
  wrong answer becomes a loud one.

### Documentation

- `design_experiment`'s `pseudo_bayesian_type` entry said the argument is
  "Required when `model_parameters` is a scenario array". It is not: omitting
  it gives 0. The entry now states the default and carries the same overwrite
  note that `regularize_fim` already had.

### Verification

Capability suite 315/315 across 62 sections, absorbed noise 865 + 1
unchanged. `tests/` 175 -> 186 via
`tests/test_pseudo_bayesian_type_discard.py`, whose 11 solver-free tests
split 1 failed / 10 passed against the pre-fix `designer.py` -- the one
failure being the regression case itself. Six negative cases confirm the
warning stays silent on ordinary use, which matters because the warning is
the whole fix.
## [0.7.5] - 2026-09-01

### Added

- **`run_estimability()` returns the figures it draws.** The result dict gains
  a `figures` key: the list of figures when `plot=True`, and `None` when it is
  False. Four figures when `error_cov` was supplied (abs info, E, E-UD,
  correlation) and three otherwise.

  `_plot_estimability()` already returned its figures and the caller discarded
  them. Interactively that cost nothing — the figures are created and left
  open, so `show_plots()` finds them in pyplot's registry — but under a
  non-interactive backend a caller who wanted to save them had no handle and
  had to diff `plt.get_fignums()` around the call. Every other plotter on
  `Designer` returns its figures and the capability suite relies on it, so this
  one method was breaking an existing convention.

  Additive: a new key on an existing dict cannot affect any current caller.
  `plot=False` gives `None` rather than an empty list, so "plotting was not
  attempted" stays distinguishable from "plotting produced nothing".

### Removed

- **`Designer._get_apportioned_candidates()`**, 31 lines, unreferenced
  anywhere in `pydex/`, `tests/`, `testing_scripts/` or `examples/`.

  It was introduced on 2022-07-25 for an emcee-based in-silico Bayesian
  inference feature that no longer exists in this fork — `emcee` has no
  references left in the repository. It had also never worked on a dynamic
  design: its `int(app)` raised `TypeError` on anything but a scalar
  apportionment, which 0.7.0 corrected purely to keep dead code correct rather
  than leave a landmine. That correction is the tax being removed here: every
  change to the apportionment representation obliged an update to a method with
  no caller.

  Private, so no supported API changes. `apportionments` remains public, and
  `get_optimal_candidates_table()` answers the "what do I actually run"
  question in a better form.

### Fixed

- **The published documentation could report a stale version.**
  `docs/source/conf.py` read the version from the *installed* package metadata,
  which `pip install -e .` writes once at install time and never refreshes. The
  code stays live through the editable install's meta-path finder; the version
  does not. Bumping `pyproject.toml` and rebuilding docs therefore embedded the
  old number — which is how the published site reported 0.2.1 across the 0.3.0,
  0.4.0 and 0.4.1 releases.

  `conf.py` now reads the version from `pyproject.toml`, the file that declares
  it, falling back to installed metadata only when `pyproject.toml` is absent
  (a docs build from an unpacked sdist). Both the `tomllib` path and the
  regex fallback for Python 3.9/3.10 were verified against a deliberate
  divergence between the two sources.

  This removes the failure mode rather than guarding it: the documented
  `pip install -e . --no-deps` step before building docs is no longer
  load-bearing for the version.

- **`examples/b_optimal/scenario_2_cstr.py` silently dropped `n_exp=7`.** The
  Figure 9 header and the module docstring both said "n_exp = 6, 7, 8" while
  the loop ran `[6, 8]`, with a comment attributing the omission to per-solve
  cost. Measured on the current 70-candidate pool, `n_exp=7` averages 4.7 s per
  bonmin solve against 6.7 s for `n_exp=6` — the cheapest of the three, not the
  most expensive. The loop is restored to `[6, 7, 8]`.

### Changed

- **CI actions bumped off the deprecated Node 20 runtime**:
  `actions/checkout` v4 → v7, `actions/setup-python` v5 → v7,
  `actions/upload-artifact` v4 → v7. No input or behaviour changes affect this
  workflow. Note that `upload-artifact@v5` is still Node 20, so the
  single-major bump would not have resolved the deprecation.

### Documentation

- **`examples/jupyter/pydex_quickstart.ipynb`**: two markdown cells described a
  pre-0.2.0 API the notebook's code cells no longer use — solver selection via
  `package=`/`optimizer=`, defaulting to cvxpy and SCS. They now describe the
  single `solver=` argument, note `"pounce"` as an alternative that needs no
  downloaded solver binaries, correct "three optional arguments" to two, and
  quote the timings from the run stored in the notebook rather than timings
  from no run at all. Prose only; the code cells were already correct.

### Verification

No design, criterion value or reference number changes. Capability suite
301/301 across 60 sections with absorbed noise 865 + 1 unchanged; `tests/`
169 → 175.

The new `tests/test_estimability_returns_figures.py` was run against the
pre-change `designer.py`: 5 of its 6 tests fail and the one that passes is the
assertion that the rest of the returned payload is untouched — which was
already true and is required to stay true.
## [0.7.4] - 2026-08-28

### Fixed

- **Assigning to a superseded name attribute was accepted and silently
  discarded.** `Designer.__init__` declared `model_parameters_names` and
  `measurable_responses_names` alongside the attributes that replaced them,
  `model_parameter_names` and `response_names`. Nothing read the former pair,
  so labelling parameters through an older name had no effect and produced no
  error, warning or clue. Because `interest_parameters` is matched against
  `model_parameter_names` by exact string equality, the same confusion could
  also make Ds-optimal design appear not to work.

  The two dead declarations are removed, and `Designer` now refuses the
  superseded names with an error naming the attribute to use instead:

      AttributeError: 'model_parameters_names' is not an attribute of
      Designer; it was renamed to 'model_parameter_names'. ...

  Only the fixed list in `Designer._RENAMED_ATTRIBUTES` is refused, so
  attaching your own attributes to a Designer is unaffected. This follows the
  precedent of `design_experiment()` refusing keywords it does not define: an
  out-of-date name must fail loudly rather than change nothing.

  The plural forms were upstream names that this fork's refactor superseded
  without deleting. Four call sites in this repository were assigning them and
  are corrected, so their labels now appear on plot axes where previously they
  did not: `examples/ode/case_2_no_ift_no_collocation.py`,
  `testing_scripts/pydex_full_capability_test.py`,
  `testing_scripts/v_optimal_test_case.py`,
  `testing_scripts/v_optimal_test_case_pyomo.py`.

  No design, criterion value or reference number changes. Capability suite
  301/301 across 60 sections with absorbed noise 865 + 1 unchanged, and every
  printed drift value held: sequential D-optimal 32.8910, section 17 MINLP
  23.7240, static multi-response 12.01978119, section 53 5.258e-13, section 54
  1.802e-12 / 3.526e-09, and section 55's three b_opt designs.

### Documentation

- **`apportion()`'s docstring was wrong in three places and had no `Returns:`
  section.** `compute_actual_efficiency` is documented as the tri-state it is
  rather than a bool; `trimmed` now states that it applies whatever the
  verbosity; and the return value is documented for the first time, including
  that it is a ragged object array when the support is ragged and must be
  totalled with `int(np.nansum(a)) for a in app` rather than `astype(int)`.

- **`Designer.rounding_efficiency` is documented**, including that a value
  above 1.0 is not possible for a rounding of the optimum.

- **The class docstring now lists the labelling attributes**, notes that
  `model_parameter_names` is the only one that is more than cosmetic, and
  points at the renamed-attribute guard.

## [0.7.3] - 2026-08-27

### Documentation

- **Examples and documentation swept for historical references and stale
  numbers.** Example docstrings described how behaviour differed in earlier
  releases rather than what the code does now: "until pydex 0.6.0", "SUPERSEDED
  IN 0.6.0 -- re-measure before quoting", "previously documented as necessary",
  and a cross-file note calling another example's comment stale. All removed in
  favour of present-tense statements of the current contract.

- **Re-measured the `case_2_no_ift*.py` round-1 criterion values.** Their
  docstrings recorded numbers from before 0.6.0, computed when round 1
  requested optimized sampling times while claiming a fixed grid, so they
  described a one-sample-per-run design rather than the eleven-sample design
  the heading claimed. Measured on the current release, all three rounds and
  all three sensitivity paths:

  |                                     | round 1   | round 2   | round 3   |
  |-------------------------------------|-----------|-----------|-----------|
  | `case_2.py` (colloc+IFT)            | 19.489976 | 10.657395 | 13.429393 |
  | `case_2_no_ift.py` (colloc+FD)      | 19.489962 | 10.657397 | 13.429394 |
  | `case_2_no_ift_no_collocation.py`   | 19.489976 | 10.657395 | 13.429393 |

  Support is candidates 21 and 25 in every round for all three paths, with
  efforts identical to two decimal places.

  **The previously documented "IFT sits ~0.6% away" gap does not exist.** It
  was an artifact of comparing FD runs labelled round 1 -- which were in fact
  the round-2 problem -- against genuine round-2 IFT values. The three paths
  agree to roughly seven significant figures in every round.

- **Documented the `n_spt` sampling-time contract** in `README.md`,
  `examples/README.md` and `docs/source/examples.rst`, none of which mentioned
  it. Each now states the three cases (omit `n_spt`, `n_spt=k`,
  `n_spt=<number of listed times>`), that no flag switches optimisation on or
  off, the keywords `design_experiment()` now rejects, that criterion values
  are not comparable across `n_spt` settings, and that ragged candidate grids
  raise at `initialize()` while `set_prior_experiments()` remains exempt.

- **`case_1.py` gained a module docstring**; the other two `case_1` examples
  gained sampling-time and measured-result sections. All three print 100.00%
  rounding efficiency following the 0.7.0 criterion-scale fix.

- **Corrected the capability-suite size in `README.md`** from 55 sections /
  261 assertions to 60 / 301.

- Added a missing section heading above the ASL-elimination entries in
  `examples/README.md`.

No engine change: `pydex/core/designer.py` is untouched and no design,
criterion value or reference number moves as a result of this release.

## [0.7.2] - 2026-08-27

### Fixed

- **`set_prior_experiments()` raised if called in the documented order.**
  `self.feval_sensitivity` — a counter of model evaluations made during
  sensitivity analysis — was initialised to `None` in `__init__` and only set
  to `0` inside `eval_sensitivities()`' per-candidate loop.
  `set_prior_experiments()` computes its own sensitivities through a path that
  reaches `_sensitivity_sim_wrapper`'s unconditional
  `self.feval_sensitivity += 1` without ever entering that loop, so

  ```
  designer.initialize()
  designer.set_prior_experiments(...)
  ```

  failed with `TypeError: unsupported operand type(s) for +=: 'NoneType' and
  'int'`, re-raised as `RuntimeError: Sensitivity computation failed for prior
  experiment 1/1.` — a message naming neither the cause nor anything the user
  had done wrong. Sequential MBDoE was unusable on a fresh `Designer` unless a
  design or an explicit `eval_sensitivities()` call happened to come first.

  Fixed by initialising the counter to `0` where it is declared, which is what
  an accumulator should be from construction. The counter is written but never
  read anywhere in the package, so nothing else is affected: the only
  behavioural difference is in the case that previously raised, and no code
  path that previously succeeded can now produce a different number.

  **Capability suite section 12 exercises `set_prior_experiments()` and passed
  throughout**, because it receives a designer fixture that earlier sections
  have already run `design_experiment()` on — leaving the counter an int. The
  defect is invisible to any ordering that designs first, so a green suite
  meant "not exercised" rather than "correct". Found while testing something
  else (Open Item 3), not by review.

### Added

- `tests/test_set_prior_experiments_ordering.py`, 4 solver-free tests: that
  the counter is an int from construction, that `set_prior_experiments()`
  works directly after `initialize()`, that the resulting prior FIM matches a
  closed-form reference, and that the two orderings agree bit for bit. All
  four fail against 0.7.1.

  **This also closes Open Item 3 on the substance for one of its two sites.**
  That item recorded that `set_prior_experiments()` and `_eval_W_matrix()` are
  untested at their DEFAULT finite-difference step, because the capability
  suite passes explicit `base_step` overrides in every section that reaches
  them — masking the default entirely. The new test passes no override, on a
  model whose small parameter (`k = 0.02`) is exactly the magnitude the
  pre-0.3.0 flat `base_step=2` perturbed by ~2.0, and at long sampling times
  where finite-difference error grows. Measured agreement with the closed form
  is **1.96e-12**, so the 0.3.0 per-parameter step fix genuinely did land at
  that site. `_eval_W_matrix()` remains untested at its default.

  `tests/` 149 → **153**.

### Notes

A false positive worth not repeating: pydex normalises sensitivities by
parameter magnitude (`_norm_sens_by_params` is True by default), i.e. it works
with `d y / d ln(theta) = theta * d y / d theta`. A closed-form reference must
therefore be scaled the same way, `diag(theta) @ FIM @ diag(theta)`. Compared
against the UNSCALED form the deviation is 125% and looks exactly like a
broken FD step. The test docstring records this.

Also noted while verifying: the `Sequential D-optimal (Case B prior + updated
θ)` value the suite prints is only ever printed, never asserted, so drift
there would not fail the run. It is protected by reading the log, not by the
suite.

Verified before release: flat-copy `pytest` **153 passed**; the four new tests
all fail against 0.7.1; capability suite sections 01, 11 and 12 pass;
`compileall -W error` and `ast.parse(feature_version=(3,9))` clean; smoke test
4/4.

## [0.7.1] - 2026-08-27

### Changed

- **Ragged (variable-length or NaN-padded) CANDIDATE sampling grids are now
  refused at `initialize()`** with a `NotImplementedError` that names the real
  per-candidate sampling-time counts and states the supported alternative.
  Previously they raised an opaque numpy broadcasting error from deep inside
  `np.pad`, which named numpy internals rather than the cause and gave no
  indication that the feature was unimplemented rather than that the user had
  made a mistake.

  This is a guard, not a fix: ragged candidate grids reach a FIM through no
  path, and never did. Two independent defects sit behind them, and the first
  masks the second:

  1. `_store_current_response` pads with a 2-tuple `pad_width` for an array
     that is 3-D by that point — the `n_r == 1` branch adds an axis — so
     `np.pad` raises from `_as_pairs`. This fires FIRST, during the simulate
     calls, and takes out `simulate_candidates()` as well. The padding logic
     looks correct on reading and has never executed.
  2. `eval_sensitivities` preallocates
     `np.empty((n_c, n_spt, n_m_r, n_mp))` at the full PADDED width, while
     each of its three assignment sites (serial FD, serial IFT, parallel IFT)
     does `self.sensitivities[i, :] = temp_sens` with that candidate's REAL
     length, because `_current_spt` is NaN-stripped before the model is
     called. `_pad_sensitivities()` exists to reconcile this but runs after
     the loop, too late. The preallocation is shared across all three
     branches, so this is **not** specific to finite differences.

  **Use a union grid instead.** Give every candidate the same grid containing
  the union of the times of interest and leave the sampling times optimised
  (the default: omit `n_spt`). An uninformative time then costs nothing — it
  simply receives zero effort — which is what a per-candidate grid was
  expressing, derived against the FIM rather than committed to in advance.
  Measured on the capability suite's own model, optimising leaves 3,195 of
  3,200 (candidate, time) cells at zero effort.

  Known limitation of that workaround: a union grid cannot express a time that
  is UNMEASURABLE rather than merely uninformative — a batch that has already
  ended, say — because `simulate()` will return an extrapolated value and the
  optimiser may allocate effort to a sample that cannot be taken. The fix for
  that is a per-candidate bound on measurable time, not a ragged grid.

- **`set_prior_experiments()` is unaffected and continues to accept ragged,
  NaN-padded schedules.** It strips NaN per experiment and accumulates the
  prior FIM one sampling time at a time, through a path that never touches the
  candidate-grid machinery. Experiments already run have whatever schedules
  they had, so raggedness there is not a design choice — hence the guard is
  scoped to the candidate grid only. Sequential MBDoE is not restricted.

### Added

- Four tests in `tests/test_criterion_scale_and_apportion_shape.py`: that a
  ragged candidate grid is refused with the per-candidate counts and the
  alternative in the message, that the message does not leave a reader
  believing prior experiments are affected, and — parametrised over
  single- and multi-response models — that uniform grids still initialise.
  The single-response case is parametrised deliberately: the `n_r == 1` branch
  is what triggers the underlying response defect, so it is the case most
  likely to be caught by an over-broad guard.

  `tests/` 145 → **149**.

### Notes

`_var_n_sampling_time` is now only ever `False`, which leaves
`_pad_sampling_times()`, the `_pad_sensitivities()` call site and the response
pad unreachable. All three are kept and marked as such rather than deleted:
they are the partial implementation whoever lifts this restriction will start
from, and the reconciliation logic is the hard part. The response-pad comment
also records that the pad is itself defective, so it cannot be revived on the
assumption that it works.

Verified before release: capability suite **301/301** across 60 sections
(absorbed noise **865 + 1** unchanged), every recorded reference value
unchanged including §17 `23.7240` via BARON/GAMS, §53 `5.258e-13`, §54
`1.802e-12`/`3.526e-09`, sequential D-optimal `32.8910`, static
multi-response `12.01978119` and §55's three b_opt designs; the guard fired on
no legitimate section. Flat-copy `pytest` **149 passed**; smoke test 4/4;
`compileall -W error` and `ast.parse(feature_version=(3,9))` clean.

## [0.7.0] - 2026-08-26

### Fixed

- **Every criterion's scalar-FIM branch had drifted from its own matrix
  branch.** Five criteria carried an `if fim.size == 1:` short-circuit, and
  each computed a different function from the general branch it was meant to
  reproduce:

  | criterion | matrix branch | correct at 1×1 | scalar branch returned |
  |---|---|---|---|
  | `d_opt` | `-log det(FIM)` | `-log(FIM)` | `-FIM` — LOG vs LINEAR |
  | `a_opt` | `trace(FIM⁻¹)` | `+1/FIM` | `-FIM` — sign AND form |
  | `e_opt` | `-min(eig)` | `-FIM` | `-FIM` — correct |
  | `v_opt` | `trace(W FIM⁻¹ Wᵀ)` | `∝ 1/FIM` | `+FIM` — DIRECTION REVERSED |
  | `cvar_d` | `-log det(FIM)` | `-log(FIM)` | `-FIM` — LOG vs LINEAR |

  E-optimality was the one that agreed, which is what identified the rule the
  others were breaking: **a scalar branch must return exactly what the matrix
  branch computes for a 1×1 matrix.**

  Observable consequences, all on single-parameter models:

  - `apportion()` reported a rounding efficiency of **871%** for a D-optimal
    design whose rounded efforts were BIT-IDENTICAL to the continuous ones
    (`max |difference| = 0.000e+00`, so the true answer is exactly 100%), and
    **~0%** for the same design under A-optimality. An efficiency above 100%
    is impossible for a rounding of the optimum. All three `examples/ode/
    case_1*.py` are single-parameter and print this line five times each.
  - `compute_criterion_value()` returned `-FIM` (`-5297.49`) where the
    documented log-det answer is `-8.575`.
  - `a_opt` returned a NEGATIVE score, contradicting capability suite section
    38's assertion that a well-conditioned FIM gives "a finite POSITIVE
    score" — that section uses `n_mp=4` and never reached the scalar branch.
  - `v_opt`, which is MINIMISED, preferred the LEAST informative experiment
    when scored through the numpy evaluator. Latent: V-optimal dispatches
    natively to Pyomo, so this reached reporting and the SLSQP fallback
    rather than the optimiser.
  - `ds_opt` inherited the `d_opt` defect by delegation whenever the nuisance
    set is empty.
  - `d_opt`'s branch also caught the `np.array([0])` sentinel `_eval_fim` can
    return and produced `-0.0` — the BEST value for a minimised criterion,
    the same "broken design scores perfectly" trap `a_opt` was guarded
    against in 0.5.0. It now reports `+inf`, matching `a_opt`/`ds_opt`.

  **Fixed by DELETING all five special cases rather than correcting them.**
  `slogdet`, `inv` and `eigvalsh` are exact on a `(1, 1)` array and `self.fim`
  is already `(1, 1)` when `n_mp == 1`, so the matrix branch already *was* the
  single-parameter answer. The invariant now holds by construction instead of
  by five code paths agreeing.

  This also resolves a value/gradient mismatch inside `_d_opt_criterion`: its
  Jacobian was already the gradient of `-log(FIM)` while the value was `-FIM`
  (measured ratio `FD/jac = 5213.474448` against `FIM = 5213.474154`). The
  gradient identified the intent — the value was the bug. Unreachable in
  production, since `_fd_jac` is `True` in every `design_experiment()` path.

  **No recorded reference value changes.** No single-parameter criterion value
  is recorded anywhere in the tree, and `v_optimal_test_case*.py` uses six
  parameters.

- **`apportion()` produced NaN run counts that `astype(int)` cast silently
  (Open Item 24), and over-allocated the budget on the greatest-effort
  branch.** `opt_eff` was a RECTANGULAR `(n_opt_c, max_n_opt_spt)` array
  NaN-padded to a common width, because supported candidates can carry effort
  at different NUMBERS of sampling times. Its indices addressed "position in
  the supported list" × "position in that candidate's own support list", a
  coordinate system that does not exist in the model, and the padding leaked
  two ways:

  - `_adams_apportionment` composes `ceil(effort * mu)`, and `ceil(NaN)` is
    NaN, so padding cells survived into the result and the final
    `astype(int)` turned them into `-9223372036854775808` behind a single
    `RuntimeWarning`. Ragged support is the NORMAL outcome of optimising
    sampling times, reproduced on the first attempt by three separate real
    IPOPT solves.
  - `_greatest_effort_apportionment` selects with
    `np.where(work == np.nanmax(work))[0]`, which on a 2-D array returns ROW
    indices, so it assigned an entire candidate's row of sampling times at
    once. **This needed no raggedness** — only two or more support times on
    some candidate. `apportion(2)` allocated SIX runs, printed
    `Run 3/2 Experiments`, and reported a Kiefer bound of **150.82%**, which
    is impossible for a bound that is at most 100% — with no warning of any
    kind.

  Both are fixed by flattening the supports to a 1-D vector of real
  `(candidate, sampling time)` pairs, apportioning there, and scattering the
  result back at each candidate's own length. Both helpers are correct on 1-D
  input, which is the representation the `_specified_n_spt` branch already
  used. `_greatest_effort_apportionment` now refuses 2-D input outright.
  Pukelsheim's `mu` is no longer computed from a padded width.

  The apportionment ARITHMETIC was always correct — real cells summed to
  `n_exp` — and the printed per-candidate protocol was never affected, because
  it iterates each candidate's own support list and never reads the padding.
  The garbage existed only in the returned array.

  **Closes Open Item 24**, and corrects that item's premise: it recorded that
  nobody had isolated which branch produced the NaN. The answer is Adams
  ONLY — `_greatest_effort_apportionment` initialises with `np.zeros_like`, so
  its padding was `0` and never NaN. That branch was broken too, but
  differently and worse: silently, with no warning at all. It had no open-item
  number and was found while verifying Item 24.

  Item 24 also noted that the defect stopped reproducing on
  `case_3_ift.py` after 0.6.0 and warned against concluding it was fixed. That
  was right: 0.6.0 moved that example's Design 1 to `n_spt = <full grid>`,
  which takes the already-correct flat branch. The input changed; the code did
  not.

- **The rounding-efficiency ratio mixed two subsystems.** It combined
  `self._criterion_value` — the Pyomo OPTIMISER's objective — with
  `criterion(rounded)` from the numpy evaluator, which is a valid ratio only
  if the two agree up to sign. Nothing asserted that, and they did not (see
  above). Both endpoints are now scored through the SAME evaluator.

  This is independent of the scale fix and still required after it: the two
  numbers describe slightly DIFFERENT designs, because
  `get_optimal_candidates()` → `_remove_zero_effort_candidates()` trims and
  renormalises `self.efforts` in place before the efficiency block runs. Even
  where the scales agreed, `_criterion_value + criterion(continuous)` measured
  `-2.5e-07` rather than 0.

- **`trimmed`, and the Kiefer bound, were silent no-ops at the default
  verbosity.** The `if not trimmed:` swap, `self.epsilon` and
  `non_trimmed_apportionments` all sat inside `if self._verbose >= 1:`, so at
  `verbose=0` the documented `trimmed` argument was ignored and both
  attributes stayed `None`. Only the PRINTING is gated now.

- **`apportion()` returned `None` on the `_specified_n_spt` branch** while
  every other branch returned an array — one function, two return contracts,
  depending on a flag the caller may not be tracking. Affected `case_2.py`,
  `case_3.py`, `case_3_ift.py` and capability suite section 47.

- **`apportion()` called CVaR criteria with an effort vector.**
  `cvar_d_opt_criterion(self, fim)` takes a FIM; the efficiency block passed
  it efforts, which returned `inf` silently. CVaR has no relative-efficiency
  definition, so those criteria are now skipped outright.

- **`_get_apportioned_candidates()` did `int(app)`**, which raised on any
  dynamic design. Unreferenced dead code (Open Item 21), corrected rather than
  left as a landmine now that per-candidate entries are vectors.

### Changed

- **`compute_actual_efficiency` is now tri-state.** `None` (the default) means
  "compute it if it will be reported", preserving the previous cost profile
  exactly — two criterion evaluations are skipped at `verbose=0` as before.
  `True` forces the computation even when silent. The result is stored on the
  new `Designer.rounding_efficiency` so it is reachable programmatically
  rather than only ever appearing in a print.

- **`apportion()` returns ragged per-candidate counts for ragged support.**
  Uniform support widths still return a plain 2-D array. Consumers that
  already aggregate with `np.nansum` per candidate are unaffected.

### Added

- `tests/test_criterion_scale_and_apportion_shape.py` — 21 solver-free tests
  covering both invariants: a criterion's value at a 1×1 FIM equals its own
  matrix formula, and `apportion()` allocates exactly `n_exp` runs with no
  non-finite count whatever the support shape. **20 of the 21 fail against the
  pre-fix `designer.py`, and the one that passes is the E-optimal case** — the
  criterion that already satisfied the invariant, so the suite discriminates
  rather than merely passing.

  `tests/` 123 → **145**.

### Open items

- **Closes Open Item 24** (`apportion()` NaN + silent `astype(int)` cast). The
  root cause was the NaN padding, not the cast; the padding is gone and the
  cast now raises on any non-finite value rather than converting it.
- **Open Item 21** (`_get_apportioned_candidates()` is dead code) is NOT
  closed. It remains unreferenced; only its `int(app)`, which raised on any
  dynamic design and would have broken differently under the new ragged
  representation, was corrected. The delete-or-keep decision stands.
- The following were found during this work and had no item numbers: the
  greatest-effort 2-D row-indexing defect, the criterion scalar-branch scale
  drift across five criteria, `trimmed`/`epsilon` being gated on verbosity,
  `apportion()` returning `None` on the `_specified_n_spt` branch, and CVaR
  criteria being called with an effort vector.

### Notes

The four pre-existing efficiency tests in
`tests/test_apportion_efficiency_report.py` were rewritten. They pinned the
OLD formula using a criterion stub that returned a CONSTANT, which under
like-with-like scoring makes the ratio exactly 1 by construction and cannot
fail. They now use asymmetric efforts, callable stubs, and read the rounded
design back from `non_trimmed_apportionments` rather than hand-computing it —
Adams does not round the way you would guess (0.55/0.45 over 10 runs goes to
5/5, not 6/4).

No capability suite section or committed example was exposed to either
apportionment defect before this release: every one either specifies `n_spt`
(taking the already-correct flat branch) or produces `max_n_opt_spt == 1`,
where the row assignment happens to touch exactly one cell. That is a property
of the models in the tree, not a safeguard — which is why the guards above are
new fixtures rather than assertions added to existing sections.

Verified before release: capability suite **301/301** across 60 sections
(absorbed noise **865 + 1** unchanged), every recorded reference value
unchanged including §17 `23.7240` via BARON/GAMS, §53 `5.258e-13`, §54
`1.802e-12`/`3.526e-09`, sequential D-optimal `32.8910` and static
multi-response `12.01978119`; flat-copy `pytest` **145 passed**; smoke test
4/4; `compileall -W error` and `ast.parse(feature_version=(3,9))` clean.
## [0.6.0] - 2026-08-26

### Fixed

- **The combination atomic FIM averaged sensitivities instead of summing
  information.** For a design with `n_spt=k`, a sampling-time combination's
  contribution was built as `(mean_t S_t)ᵀ W (mean_t S_t)` — the outer product
  of the MEAN sensitivity. Information from independent measurements ADDS, so
  a combination collecting k samples contributes `Σ_t S_tᵀ W S_t`: square,
  then add. Averaging first collapses k samples into one pseudo-sample at the
  average sensitivity and discards exactly the information that comes from the
  times being *different*; in the limit `S_t = −S_t'` it reports ZERO
  information from two highly informative measurements.

  **This changed designs, not just criterion values.** Measured on a
  4-candidate/4-time model, the averaged form deviated from the summed form by
  40% relative and REORDERED the candidates — it preferred candidate 2 where
  the correct form prefers candidate 3.

  A second, separate expression in the cached-atomics branch used
  `mean(Sᵀ W S)`, a third quantity (exactly `sum/k`, so design-preserving).
  That branch was verified UNREACHABLE by instrumentation — the atomics stored
  for `_specified_n_spt` number `n_c × n_spt_comb` while its reshape expects
  `n_c × n_spt`, so the staleness guard always forces a recompute — but it has
  been corrected too, so reviving it cannot silently reintroduce the defect.

  Every design using `n_spt=k` is affected. Superseded reference values are
  listed at the end of this entry.

### Removed

- **`optimize_sampling_times` removed.** It never entered the optimisation: it
  appears nowhere in `_solve_pyomo` or `_solve_scipy_slsqp`, and `True` vs
  `False` gave bit-identical efforts (`max |difference| = 0.0`, criterion
  identical to every digit). It selected only how results were REPORTED, while
  reading as though it controlled whether sampling times were optimised —
  which they always are, per (candidate, sampling-time) cell, unless `n_spt`
  says otherwise.

  That name caused real damage: five examples documented behaviour they never
  had, capability suite sections 03 and 06 were byte-identical duplicates that
  reported the same criterion indefinitely without anyone being able to
  explain it, and section 45's `assert v_opt <= v_fixed` compared a number
  with itself.

  Reporting granularity is a property of the problem rather than a user
  preference, so it is now derived from the model. Passing the argument raises
  with a message naming the replacement.

- **`fixed_sampling_grid`, added in 0.5.0, withdrawn.** With the atomic FIM
  corrected, `n_spt = <number of listed sampling times>` expresses exactly the
  same design problem through the single existing mechanism: `C(n, n) == 1`,
  so one schedule per candidate containing every time, hence one effort per
  experiment. Verified identical — design agreement `2.2e-16` and criterion
  agreement `3.6e-15` against a static multi-response reformulation, which
  reaches the FIM through entirely different machinery. Two ways to pose one
  problem, resting on two different pieces of arithmetic, is worse than one,
  so its constraint machinery was deleted from both solver paths rather than
  kept as a wrapper. Its `1/n_spt` criterion rescaling goes with it.

- **Unknown keywords to `design_experiment()` now raise.** `**kwargs` used to
  swallow anything unrecognised, so a typo (`optimise_sampling_times`,
  `n_spts`) or a withdrawn argument silently produced a different design with
  no error. `optimize_sampling_times`, `fixed_sampling_grid`, `package` and
  `optimizer` (the last two from the pre-0.2.0 cvxpy API, never parameters of
  this fork) each raise with a message naming the replacement.

  **This immediately found nine live instances of the bug it was written to
  prevent**, all in this repository and all silently discarded until now:
  `verbose=0` passed to `design_experiment()` eight times (capability suite
  section 55 twice, and all three `examples/b_optimal/` scenarios) — the
  method has no `verbose` parameter and never has, so none of those calls was
  ever quiet — and `package="pyomo"` once in section 39. All nine call sites
  were corrected rather than the check being relaxed. It also caught a
  `README.md` snippet and a `Designer` docstring example that passed
  non-existent arguments and would have raised if copy-pasted.

### Changed

- **`n_spt` is now the only control over sampling times, and documents three
  cases** — in the `Designer` class docstring, `design_experiment`'s parameter
  documentation, the `sampling_times_candidates` property, capability suite
  sections 06 and 56, and every affected example:

  | What you want | How to ask | Effort allocated per |
  |---|---|---|
  | Optimize sampling: choose conditions AND which times | omit `n_spt` (default) | measurement — (candidate, time) cell |
  | Exactly k samples per run; optimiser chooses which k | `n_spt=k` | run of k samples |
  | Measure every listed time, on every run | `n_spt=<number listed>` | run of the whole series |

  The first and third are genuinely different design problems and generally
  give different answers, because when sampling times are optimized an
  uninformative time costs nothing — it simply gets zero effort — whereas on a
  fixed grid you pay for it regardless. On the suite's own model, optimizing
  leaves **3,195 of 3,200** (candidate, time) cells at zero effort.

- **The design report no longer prints a boolean the reader has to decode.**
  `Sampling Times Optimized: True/False` is replaced at all four print sites
  by a derived line stating which of the three cases applies, e.g.
  `Sampling Times: FIXED -- all 11 listed time(s) measured on every run;
  effort allocated per experiment`. The old line was misleading in both
  directions: it reported `False` while sampling-time effort was in fact being
  optimised, and once the flag was removed it reported `True` even for a fixed
  grid — the one case where sampling times are *not* being chosen. The now
  redundant `Number of Samples Per Experiment` line was folded in.

- **Five examples claimed a fixed sampling grid while requesting the
  optimized case.** `case_2.py`, `case_2_no_ift.py` and
  `case_2_no_ift_no_collocation.py` documented round 1 as "Every selected
  experiment is measured at ALL ELEVEN sampling times"; `case_3.py` and
  `case_3_ift.py` printed "All 11 evenly-spaced time points used per run".
  Their fixed-grid designs now pass `n_spt` equal to the full grid, which is
  what those sentences describe. `case_2_ds.py` makes no such claim and is
  unchanged.

### Testing

- Capability suite: **301 assertions across 60 sections** (was 297 / 60).
  Absorbed Pyomo noise unchanged at **865 + 1** — the fingerprint has held
  across four releases, because the noise originates in `pyomo.dae`
  collocation which none of the new sections builds.
- **Section 06 repurposed.** It was a byte-identical duplicate of section 03.
  It now contrasts optimized sampling times with a fixed grid, asserting they
  give different designs, that the fixed grid allocates one effort per
  experiment, and that optimizing genuinely leaves listed times unused.
  Section 03's criterion is unchanged at `23.2105`.
- **Section 45's comparison de-vacuumed.** `assert v_opt <= v_fixed` compared
  identical calls; the two sides now differ (`8.81110749` optimized vs
  `11.23398687` fixed) and an added assertion requires them to differ, so it
  cannot silently become vacuous again.
- **Section 56 rewritten** to assert the fixed-grid route and the static
  multi-response reformulation agree on BOTH design and criterion, and that
  the optimized default is a different answer. Tightened from `1e-5` with an
  `n_mp·ln(n_spt)` offset to `2.2e-16` / `3.6e-15` with no offset.
- `tests/test_fixed_sampling_grid.py` removed with the feature (129 → 123
  solver-free tests).
- Drift references unchanged: section 17 `23.7240` (BARON/GAMS), section 53
  `5.258e-13`, section 54 `1.802e-12` / `3.526e-09`, section 03 `23.2105`.

### Superseded reference values

Recomputed after the atomic fix and the example corrections:

| what | was | now |
|---|---|---|
| `case_2.py` round 1 (fixed grid, all 11) | `10.657395` (mislabelled) | `19.489976` |
| `case_2.py` round 2 (optimized) | — | `10.657395` |
| `case_2.py` round 3 (`n_spt=2`) | `10.610118` | `13.429393` |
| `case_3.py` design 1 (fixed grid, all 11) | `69.59152865937244` | `75.68585637815247` |
| `case_3.py` design 2 (`n_spt=5`) | `55.96287449735705` | `74.93783375850808` |
| `case_3_ift.py` design 1 (fixed grid, all 11) | — | `33.532162683726085` |
| `case_3_ift.py` design 2 (`n_spt=5`) | — | `32.32621199537052` |

Note `case_2.py`'s old round-1 figure is exactly its new round-2 figure,
confirming those two rounds had been posing the same problem. `case_3_ift.py`
design 2 is bit-identical before and after, as expected — it already used
`n_spt=5` and the corrected atomic, so only design 1 could move.
`case_2_no_ift*.py`'s recorded round-1 values are marked superseded in their
docstrings and need re-measuring.

## [0.5.0] - 2026-08-25

### Added

- **`fixed_sampling_grid` argument to `design_experiment()`** — allocates one
  effort per EXPERIMENT rather than per (candidate, sampling-time) cell, so
  every listed sampling time is measured on every run and the only decision
  is WHICH experimental conditions to run. This is the common industrial case
  of a fixed analytical schedule you do not control; it previously could not
  be posed directly on a dynamic model, because per-sampling-time effort was
  always a free variable.

  Implemented as `n_spt - 1` linear equalities per candidate, applied on BOTH
  the native Pyomo path and the SLSQP fallback — omitting the latter would
  have let the flag be silently ignored for every non-native criterion
  (pseudo-Bayesian type 1, `vdi`, the six prediction-variance criteria, CVaR).

  The resulting FIM is `1/n_spt` times the per-experiment FIM. Because
  `n_spt` is constant this is a CONSTANT rescaling: the design is unaffected
  and log-det criteria shift by exactly `n_mp * ln(n_spt)`, the same
  structure as `error_cov` scaling. **Criterion values are therefore not
  comparable across this flag; designs are.**

  Requires a dynamic model, a grid common to every candidate, and is mutually
  exclusive with `n_spt` (which asks the optimiser to CHOOSE which times to
  sample). Ragged/NaN-padded grids raise `NotImplementedError` deliberately:
  there the rescaling is `1/n_spt_c`, different per candidate, so it would
  silently reweight candidates and change which design is optimal.

  Default `False`, reproducing all previous behaviour exactly. Verified
  against an INDEPENDENT reference — the same experiment posed as a static
  multi-response model, which reaches the FIM through entirely different
  machinery — agreeing on the design to `2.1e-08` with the criterion offset
  matching `n_mp * ln(n_spt)` to 8 significant figures. Guarded by capability
  suite section 56 and `tests/test_fixed_sampling_grid.py`.

### Fixed

- **A-optimality treated a numerically singular FIM as invertible, depending
  on arithmetic path.** `_a_opt_criterion`, `_pb_a_opt_criterion` and
  `_safe_fim_inverse` each tested positive-definiteness with a strict
  `eig > 0` and no tolerance. For a FIM that is exactly singular in theory,
  the residual eigenvalue in the null direction is floating-point roundoff
  whose SIGN depends on the order operations were performed in: measured on
  the same mathematical matrix, accumulate-by-candidate gave `+1.2e-19`, a
  single `S.T @ diag(e) @ S` matmul gave `-9.3e-20`, and longdouble gave
  `-2.4e-20`. On the positive side the FIM "inverted" and A-optimality
  returned a huge finite value (~`8.2e+18`) instead of `+inf`.

  All three now use a RELATIVE cutoff (`rtol=1e-12` against the largest
  eigenvalue), matching `diagnose_fim_structure`'s existing convention for
  the same question. **This is a user-visible behaviour change**: a design
  whose FIM is singular-but-tiny-positive now reports infeasible where it
  previously returned a finite criterion. That is the intended semantics —
  a huge finite value is a near-best score for a minimised criterion, so the
  old behaviour attracted the optimiser toward rank-deficient supports, the
  very bug `smoke_test_designer.py` CHECK 2 exists to catch. Guarded by
  `tests/test_a_opt_singular_fim_guard.py` (12 tests).

- **A static model's `sampling_times_candidates` had the wrong SHAPE.**
  `_get_component_sizes` allocated it following `ti_controls_candidates`,
  i.e. `(n_c, n_tic)`, while `n_spt` is always 1 for a static model, so it
  should be `(n_c, 1)`. 0.4.1 made the contents deterministic but left the
  shape. Latent (every read is behind an `if self._dynamic_system:` guard),
  so this is a correctness cleanup rather than a live bug fix; the array is
  pickled by `save_state`, so the save/load round-trip is now covered too
  (capability suite section 58).

### Changed

- **`optimize_sampling_times` documentation corrected — it does not control
  the formulation.** The flag appears nowhere in either solver path: per
  sampling-time effort is a free decision variable either way, and passing
  `False` vs `True` yields BIT-IDENTICAL efforts (verified: `max |diff| =
  0.0`, criterion identical to all digits, which is why suite sections 03
  and 06 have always reported the same value). What actually changes the
  formulation is `n_spt` — and because `n_spt` force-overrides this flag to
  `True`, the flag looked causal while being only a necessary companion.
  It controls reporting and candidate extraction only.

  In particular the `sampling_times_candidates` docstring claimed that with
  `optimize_sampling_times=False` "every listed time is measured". That was
  false — the optimiser routinely drives most grid times to zero effort
  regardless — and `fixed_sampling_grid` is now the way to require it.

- `.gitignore` now covers `_flat/`, the scratch directory the README's own
  solver-free test recipe tells you to create inside the repo.

### Testing

- Capability suite: **297 assertions across 60 sections** (was 287 / 57).
  New sections 56 (`fixed_sampling_grid` vs an independent reformulation),
  57 (`apportion()` on a NON-D-optimal design — nothing previously
  apportioned anything but D-optimal, which is exactly why 0.4.1's
  `UnboundLocalError` in the efficiency block survived), and 58 (static
  placeholder shape and save/load round-trip). Absorbed Pyomo noise
  unchanged at 865 + 1.
- Solver-free `tests/`: **129 passed** (was 62). Four new files.
- Every new assertion was confirmed to FAIL against the pre-fix code, and two
  first-draft tests were discarded for being vacuous — one whose fixture
  planted a `1e-19` eigenvalue that a `Q @ diag @ Q.T` reconstruction's own
  rounding swamped, and two that asserted on a locally built dict rather than
  on `designer.py`.

## [0.4.1] - 2026-08-25

### Added

- **`print_optimal_candidates_table()` and `get_optimal_candidates_table()`**
  on `Designer` — a tabular, one-row-per-suggested-experiment view of the
  optimal design. Previously the only output was `print_optimal_candidates()`,
  which shows time-invariant controls as raw, unlabelled vectors — readable
  only by decoding against `ti_controls_names` by hand.
  `get_optimal_candidates_table()` returns a `pandas.DataFrame` (numeric,
  unrounded, directly exportable to CSV); `print_optimal_candidates_table()`
  prints a formatted version and is now also called automatically at the end
  of `print_optimal_candidates()`, appended below its existing output, not
  replacing it.

  Columns: `Experiment` (sequential 1..N — the number to use when
  communicating the protocol; does not correspond to anything in the
  original candidate pool), `Candidate` (1-indexed position in the original
  candidate pool, kept for cross-reference with plot legends, solver
  progress logs, and `candidate_names` in exported results), one column per
  `ti_controls_names`, `Schedule` (present only when sampling times were
  optimised with a fixed `n_spt` — two schedules on one candidate are two
  *separate, mandatory* experiments, a required split of effort, not
  alternative/optional ways of running the same one), `Sampling Time`, and
  `Effort`.

  One behavioural fix that fell out of building this: the fixed-grid
  (sampling times not optimised) case now reports only the times carrying
  nonzero effort, rather than the whole predefined grid regardless of use —
  a grid point can end up at zero effort at the optimum, and the previous
  unfiltered dump implied it was part of the recommended protocol when it
  wasn't.

  Found, not fixed, while verifying this against real solves: for a
  **static** system, `get_optimal_candidates()`'s internal sampling-times
  field (`opt_cand[3]`) reads back as uninitialised memory (indexing into a
  `sampling_times_candidates` that is never meaningfully allocated when
  there is no time dependency). The new table never touches that field for
  static systems, so it's unaffected, but anything else reading it directly
  is not safe. Not fixed here — separate issue, separate fix.

  Verified before commit: capability suite 287/287 (absorbed-noise count
  unchanged, 865+1), `smoke_test_designer.py` 4/4, sections 54/55 (via
  direct function import — see Sandbox setup note),
  `PYTHONPATH=_flat pytest -q tests/` 51/51, `compileall` and
  `ast.parse(..., feature_version=(3,9))` both clean.

### Fixed

- **`print_optimal_candidates()` and `apportion()` printed the WRONG
  candidate's sampling grid.** Both reports' fixed-grid branches
  (`optimize_sampling_times=False`) did
  `print(self.sampling_times_candidates[i])` where `i` is the `enumerate`
  counter over `optimal_candidates` -- the position in the SUPPORTED list, not
  the candidate index. Whenever the supported candidates were not the first N
  of the pool, the report showed some other candidate's times under the right
  candidate's heading. Reproduced on pristine v0.4.0: a design supported on
  candidates 3 and 4 printed candidate 2's grid (`[0.44 0.55 0.66]`) beneath
  `[Candidate 4]`, whose real grid is `[1.11 1.22 1.33]`. Both branches now
  read `opt_cand[3]`, which `get_optimal_candidates()` populates from
  `opt_cand[0]`. Visible in capability-suite section 30, which has a distinct
  grid per candidate.

- **Both reports listed sampling times carrying no effort as though they were
  part of the design.** The fixed-grid branch printed the candidate's entire
  grid regardless of effort. Times at zero effort are genuinely NOT in the
  design: verified by construction that the FIM depends on how effort is
  distributed across sampling times even when `optimize_sampling_times` is
  `False` -- holding a candidate's total fixed and moving its effort onto a
  zero-effort time changed `log det(FIM)` from `3.509` to `-34.666`. Both
  reports now list only the effort-carrying times and state how many grid
  times were omitted.

  Note `apportion()`'s run count is per CANDIDATE, not per sampling time
  (`opt_eff` collapses to one value per candidate on this path), so its report
  states that each run samples at the listed times rather than splitting runs
  across them.

  Both defects were found by diffing the existing report against the new table
  on a real solve -- no assertion covered either, so the capability suite
  passed 287/287 while the output was wrong. `tests/test_optimal_candidates_report.py`
  now guards both, and both assertions were confirmed to FAIL against the
  pre-fix `designer.py`. The first version of that guard was VACUOUS and
  passed against the broken code: numpy renders `np.array([0.10, 0.20])` as
  `[0.1 0.2]`, so asserting on `"0.10"` could never fire. The fixture now uses
  values (`0.11`, `0.77`, ...) that render identically whether printed by
  numpy or by the formatted report.

- **`apportion()` crashed with `UnboundLocalError: efficiency` for 11 of the
  15 public criteria.** The efficiency block assigned `efficiency` inside a
  four-way `if`/`elif` chain (`d_opt`, `ds_opt`, `a_opt`, `e_opt`) with no
  `else`, then unconditionally called `np.squeeze(efficiency)`. Every other
  criterion -- `v_opt`, `vdi`, `cvar_d`, `b_opt`, `u_opt` and all six
  prediction-variance criteria (`dg`, `di`, `ag`, `ai`, `eg`, `ei`) -- fell
  through and raised, making apportionment unusable for most of the library.
  Confirmed present on pristine v0.4.0. A relative-efficiency RATIO genuinely
  is undefined for those criteria, so the fix does not invent one: the four
  supported criteria report exactly as before, and the rest now say the
  efficiency is not reported and why, while still printing the Kiefer bound
  (which does hold). Verified across all ten solver-reachable criteria.

  This is a *reporting* fix only -- the apportionment itself was always
  correct, which is why the capability suite never caught it: sections 10 and
  32 apportion a D-optimal design, the one case that worked.

- **A static system's `sampling_times_candidates` was uninitialised memory.**
  `_get_component_sizes` allocated it with `np.empty_like(ti_controls_candidates)`
  for signature-1 (static) models, and `get_optimal_candidates()` copies that
  straight into `opt_cand[3]` -- so a static design carried nondeterministic
  garbage (values like `4.4e-315`) in a field that looks like data. Now
  zero-filled. Latent rather than live: every read is behind an
  `if self._dynamic_system:` guard, so nothing displayed or computed from it,
  and the new table deliberately never reads it for static systems. The array's
  SHAPE is also wrong -- it follows `ti_controls_candidates` while `n_spt` is 1
  -- but correcting that reaches save/load and the sampling-time padding
  helpers, so it is left alone and documented in place.

  Neither of those two fixes is covered by `tests/` (both need a solved
  design); both were verified by execution across the criterion set.

- **`ag`, `ai`, `eg` and `ei` crashed mid-solve on an un-invertible FIM.**
  `eval_pim` sets `self.pvars = None` when `_safe_fim_inverse` cannot invert
  the FIM, and its own comment states the intent: this is so "the consuming
  criteria report an infeasible design (+inf) instead, which is what an
  optimiser can actually act on". `dg_opt`, `di_opt` and `vdi` honour that
  contract; `ag`, `ai`, `eg` and `ei` did not -- they iterated `None` and
  raised

      TypeError: 'NoneType' object is not iterable

  from inside the SLSQP objective, aborting the entire `design_experiment()`
  run instead of steering the optimiser away from an infeasible point. Found
  when a real `design_experiment(eg_opt_criterion)` died this way. The four
  unguarded criteria are exactly the four with no docstring, which is
  plausibly why they were missed when `dg`/`di` were hardened. All six now
  return `+inf`, the worst attainable value for a minimised criterion and
  therefore correct regardless of each one's internal sign convention.

  Guarded by six parametrised tests in
  `tests/test_optimal_candidates_report.py`; the four affected cases were
  confirmed to FAIL against the pre-guard `designer.py` while `dg`/`di` pass,
  so the test discriminates rather than merely passing.

  Note the capability suite exercises all six criteria (sections 29 and 40)
  and never hit this: those runs stay on a well-conditioned FIM, so `pvars`
  is never `None` there.

### Removed

- **`publications/`** (61 MB, 41 scripts, two paper subfolders). The folder
  claimed to hold "the original Python codes written to compute results that
  were previously published", for:

  - Kusumo, Kuriyan, Vaidyaraman, García-Muñoz, Shah & Chachuat, *Risk
    mitigation in model-based experiment design: a continuous-effort approach
    to optimal campaigns*, **Comput. Chem. Eng.** 159 (2022) 107680,
    doi:10.1016/j.compchemeng.2022.107680
  - Kusumo, Kuriyan, Vaidyaraman, García-Muñoz, Shah & Chachuat,
    *Probabilistic framework for optimal experimental campaigns in the
    presence of operational constraints*, **React. Chem. Eng.** 7(11) (2022)
    2359–2374, doi:10.1039/D1RE00465D

  That claim no longer holds for this fork. `risk_mitigation/` calls
  `design_experiment(package="cvxpy", ...)` against MOSEK — the pre-0.2.0 API
  removed in 0.2.0 — so the scripts are not merely numerically stale, they
  cannot execute at all: cvxpy is neither a dependency nor importable here,
  and there is no `package=` argument anywhere in `designer.py`. Retaining
  them under a README asserting they reproduce published figures
  misrepresents this fork.

  **This is not the papers' cited code archive.** The React. Chem. Eng.
  paper's ESI names `https://github.com/omega-icl/pydex` as the source for
  both the package and the case-study files; the same author group and
  lineage covers the Comput. Chem. Eng. paper. Reproducibility for both
  therefore rests with `omega-icl/pydex`, not with this fork, and removing
  the folder here breaks no code-availability citation.

  Removed from HEAD only — no history rewrite. Every file remains recoverable
  from this repository's history and from the `v0.2.0`–`v0.4.0` tags; a
  rewrite would have invalidated those tags and would not shrink existing
  clones anyway. Use `--depth 1` or a sparse checkout for a small clone.

  Stale references removed alongside it: the "Publication code" sections of
  `docs/source/examples.rst` and `examples/README.md`, and the
  `!publications/**/*.pkl` exception in `.gitignore`.

## [0.4.0] - 2026-08-19

### Added

- **`b_opt_criterion` — bracketing-optimal design**, implementing Chen,
  Paulavičius, Adjiman & García-Muñoz (2018), *AIChE J.* 64(11):3944–3957,
  doi:10.1002/aic.16214. This answers a different question from every other
  criterion in pydex: not "which experiments best determine my parameters"
  but "which experiments best bracket my operating space" — the regulator's
  question in a pharmaceutical bracketing study. It is not
  sensitivity-based and does not involve the Fisher information matrix at
  all. Two objectives are combined by weighted-sum scalarisation (the
  paper's Eq. 24), selected with `output_weight`: input-space bracketing
  (D-optimality applied to the scaled input-factor values, giving an
  orthogonal corner-seeking design) at `0`, and output-space coverage
  (maximising the volume spanned by the candidates' predicted responses) at
  `1`.

  Where the paper solves a continuous multiobjective/bilevel NLP, this is
  posed as **binary subset selection over a pre-evaluated candidate pool**:
  the process model is evaluated once per candidate offline, and the MINLP
  contains only a cardinality constraint, two Cholesky lifts and the
  objective — no process model at all. Both log-determinants are lifted
  through Cholesky factors (`M = LLᵀ`, `log det M = 2 Σ log L_jj`), reusing
  the existing `is_d` pattern, so every monomial is bilinear. An earlier
  LDL-with-division formulation produced trilinear monomials, which have
  weaker relaxation envelopes.

  Requires an MINLP solver (`solver="bonmin"`), an exact design size
  (`n_exp`), and `simulate_candidates()` beforehand — b_opt is the only
  criterion that reads `designer.response`.

  The criterion is isolated by construction: `is_b = 'b_opt' in crit_name`
  is collision-free against all 36 existing criterion names, and an early
  return in `_solve_pyomo` dispatches to a dedicated `_solve_pyomo_b_opt`
  ahead of the atomic-FIM computation, the structural-singularity gate and
  the Ds feasibility pre-check, none of which are meaningful here.
  `is_native` and `use_minlp` are unmodified and the `min_effort` sparsity
  constraints are unmoved; only two lines change outside the new code —
  `design_experiment`'s signature and its dispatch call.

- **Two guards on `b_opt_criterion`, both measured rather than derived.**

  `n_exp >= max(phi, n_resp + 2)`, where `phi` is the number of input
  factors. Both Cholesky lifts are built unconditionally, whatever
  `output_weight` is, and both floor their diagonal at `1e-8`; since
  `M == L Lᵀ` with every `L[j,j] >= 1e-8` forces
  `det(M) >= 1e-8**(2*dim)`, a rank-deficient `M` cannot be represented and
  the program is strictly infeasible. The output covariance is *centered*,
  so its rank is at most `n_exp - 1` and the algebraic bound is
  `n_resp + 1` — but that proves insufficient in practice: at exactly that
  value the covariance is full rank with no margin above the floor, and
  bonmin reports the problem infeasible whenever the output term carries
  weight. Measured on a 10-candidate `phi=2`/`n_resp=2` pool: `n_exp=3`
  infeasible at `output_weight >= 0.5`, `n_exp=4` solving at once.

  The check is up front rather than left to the solver because proving
  infeasibility of a nonconvex MINLP is the expensive direction. On a
  70-candidate `phi=6` pool, `n_exp=5` ran for over 17 minutes of bonmin CPU
  without terminating, while `n_exp=6` solved in seconds — so without the
  guard, a mistyped `n_exp` costs an unbounded hang and prints no diagnosis.

  A **failed solve no longer yields a design**. When bonmin returns
  `infeasible`, `pyo.value(m.b[i])` evaluates to 1.0 for every candidate, so
  the previous warn-and-continue produced a "design" selecting the entire
  pool at effort `1/n_exp` each — breaching the cardinality constraint, with
  efforts summing to `n_c/n_exp` rather than 1 — behind nothing but a
  printed warning. Hard terminations (`infeasible`, `unbounded`, `error`)
  now raise `RuntimeError` before any extraction, and the returned selection
  is validated against `n_exp` and for binariness independently of what the
  solver reported. Solves stopping at a time or iteration limit still return
  their incumbent, but say so, and record `_b_opt_termination` and
  `_b_opt_proven_optimal` so a caller can tell an incumbent from a proven
  optimum.

- **`tests/test_b_opt_guards.py`** — 23 solver-free argument-validation
  tests, so CI covers the b_opt guards on py3.9/3.11/3.12. The `tests/`
  total goes 26 → 51. The behaviour tests need an MINLP solver and live in
  the capability suite, which CI does not run; splitting them this way means
  a brand-new criterion is not left with documentation promising specific
  behaviour and no automatic guard.

- **Capability suite section 55** — `b_opt_criterion` verified against
  **exhaustive enumeration**. On a 10-candidate pool at `n_exp=4`, all
  C(10,4)=210 subsets are enumerated in-process and bonmin's design is
  asserted to be the true global optimum, not merely a good one: exact
  agreement at `output_weight` 0.0, 0.5 and 1.0 with objective gap
  `0.000e+00`. Also asserts that the two extremes select *different*
  designs (without which the section would pass on a criterion that ignored
  `output_weight`), that efforts are exactly `1/n_exp` and sum to 1, that
  the weight sweep is monotone in both objectives with no dominated point,
  and that the `n_exp` bound is enforced.

- **Capability suite section 54** — `run_estimability` regression on both
  sensitivity paths against an **analytic reference**, closing the gap
  recorded under Known issues in 0.2.0. The fixture is an over-parameterised
  first-order decay, `A(t) = exp(p1 + p2) * exp(-k*t)`, in which `p1` and
  `p2` enter only as a sum: the closed-form sensitivities `dA/dp1` and
  `dA/dp2` are therefore *identical*, so correlation `+1`, FIM rank exactly
  2 of 3 and one null direction are all known on paper rather than recorded
  from a previous run. Finite differences agree with the closed form to
  `1.8e-12` and exact IFT to `3.5e-09`; both find rank 2 of 3 with the
  redundant pair as culprits, and the documented E-index floors (`1e-3` for
  finite differences, `1e-7` for IFT) are pinned explicitly, since
  `examples/ode/case_3.py` and `case_3_ift.py` both now depend on them.

  Because the two columns are analytically equal, *which* member of the pair
  gets flagged is decided by floating-point noise — and the two paths do
  disagree, which is the `case_3` FD-versus-IFT disagreement in miniature
  and provably a convention rather than a contradiction. The section
  therefore asserts the set and the count, never the member.

  The section passes **no** `base_step` override, so the default
  per-parameter finite-difference step introduced in 0.3.0 is what is
  tested; run with the pre-0.3.0 flat `base_step=2` the same fixture returns
  `2.3e-03` and fails. Every other section reaching a finite-difference step
  passes an explicit one, which would have masked a broken default
  indefinitely.

  Suite totals: 261 → 287 assertions across 57 sections. The absorbed-noise
  fingerprint is unchanged at 865 + 1.

- **`examples/b_optimal/`** — three worked scenarios. `scenario_1` and
  `scenario_2` reproduce the paper's film-coating and two-CSTR case studies
  (Table 1 and Figures 2–5, and Figures 8–9 respectively); `scenario_3`
  applies the criterion to a Suzuki–Miyaura coupling not from the paper and
  cross-checks its design against exhaustive enumeration of all 658,008
  five-point subsets. Model fidelity differs and is stated in each file: the
  CSTR model is transcribed from the GAMS source published with the paper
  and carries its actual numbers, whereas the coater model is an independent
  thermodynamic model rather than the paper's Supporting-Information
  equations, and the Suzuki kinetics are representative rather than fitted.

- **`examples/ode/case_3.py` gained the estimability workflow** already
  present in `case_3_ift.py` (previously un-versioned, on `main` since
  `f68a635`): estimability on all nine parameters, fix the two flagged
  unresolvable, estimability again on the reduced seven, then design. With
  all nine free `design_experiment()` refuses the model, since the rate law
  has an exact invariance — adding a constant to every `theta_i0` at once,
  or to every `theta_i1`, leaves every prediction unchanged. The point of
  the finite-difference version is that estimability analysis needs no
  tractable model: `run_estimability()` reads the sensitivity matrix and is
  indifferent to its provenance. Reference criterion values for the
  seven-parameter form are `69.59152865937244` (fixed sampling times) and
  `55.96287449735705` (5 of 11 times optimised).

### Known issues

- **The weighted sum reaches only the convex-hull portion of the Pareto
  frontier.** This is a real limit on what a user can ask for, and it is
  measured rather than argued. Maximising
  `(1-w)*log f_in + w*log f_out` is geometrically a straight line of slope
  `-(1-w)/w` swept in from outside the achievable set, so the winner is
  always a point on the convex hull of that set. A design that is genuinely
  Pareto-efficient but sits slightly *inside* the hull — in a dent of the
  frontier — is therefore optimal for **no weight at all** and cannot be
  returned however finely `output_weight` is swept. Enumerated exhaustively
  on the `scenario_1` coater pool (36 candidates, `n_exp=4`, all 58,905
  subsets): 13 Pareto-efficient designs, of which **5 are reachable and 8 are
  not**. The Pareto figures in `scenario_1` and `scenario_2` consequently
  under-report the frontier, and a practitioner sweeping the weight is never
  shown those designs.

  The restriction is not purely a loss, which is why it is recorded here
  rather than treated as a defect. A hull design is optimal over a *range* of
  weights and is properly Pareto-optimal, with a bounded marginal trade-off
  between bracketing and coverage; dent designs are optimal at knife-edge
  preferences where that exchange rate can be arbitrarily extreme. The
  monotone weight sweep asserted in capability-suite section 55 — `f_in`
  non-increasing and `f_out` non-decreasing in `output_weight` — is a
  *consequence* of traversing a convex hull over a fixed finite candidate
  set, not an independent property, and it is what makes the sweep figures
  legible. And `output_weight` has a clean reading as a marginal rate of
  substitution, so "0.5 is the balanced compromise" is meaningful.

  Two candidate completions, neither implemented:

  The paper's own Tchebycheff / L∞ scalarisation (Eq. 27) minimises the worst
  weighted shortfall from a reference point. Its level sets are right-angled
  cones rather than straight lines, and a corner can reach into a dent that no
  line can. Cheap here: one extra continuous variable and two linear
  constraints over log-determinant expressions the model already builds, with
  the reference point available free from the two single-objective solves any
  sweep already performs. But the plain weighted form admits **weakly**
  Pareto-optimal points, i.e. designs that are dominated — for a regulatory
  bracketing study that is a worse failure than an unreachable design, so it
  would need the augmented form (a small `rho * sum` term) to restore a
  proper-efficiency guarantee. Note also that a Tchebycheff sweep carries no
  monotonicity guarantee, so section 55's assertion would not transfer.

  For this *discrete* formulation the better fit is probably the
  epsilon-constraint method: maximise `log f_out` subject to
  `log f_in >= epsilon`. It provably reaches every Pareto-efficient design
  including those in dents, needs one extra linear constraint on an existing
  expression, has no weak-Pareto pathology, and its parameter states a
  requirement directly — "at least this much input bracketing" is much closer
  to how a bracketing requirement is actually specified than a weight is.
  Bounds on `epsilon` come from the same two single-objective solves.

  The bilevel formulation of the paper's Eqs. 28-31 is likewise not
  implemented.

- **Bonmin offers no global-optimality guarantee** for nonconvex MINLP. Its
  record on the instances tried here is perfect — five independent
  brute-force cross-checks agreeing exactly, including section 55 — but that
  is empirical evidence about those problems, not a proof.
- **Cost grows sharply with the number of input factors.** The coater
  (`phi=3`) solves in seconds; a `phi=6` reactor pool of 246 candidates took
  minutes per solve, and the shipped scenario is scaled down accordingly.
  This does not repeal the NP-hardness of cardinality-constrained subset
  selection.
- **The anti-clustering mechanism (`_b_opt_min_sep_frac`) is untested in
  anger.** It generates precomputed linear mutual-exclusion constraints on
  near-duplicate response candidates, the discrete analogue of the paper's
  tuned log-barrier. In every case tried it generated zero constraints,
  because the output term already separated the points. Selecting from a
  fixed pre-filtered pool is plausibly immune to the pathology it exists to
  fix rather than merely controlling it, but that is unverified.

## [0.3.0] - 2026-08-11

### Fixed

- **The finite-difference step was a flat constant applied to every model
  parameter regardless of its magnitude, at three separate call sites.**
  numdifftools builds its step sequence as
  `step_nom * base_step * step_ratio ** i`, where the default `step_nom`
  heuristic is `max(log(e + |x|), 1)`. That heuristic floors at 1, so it
  scales the step *up* for parameters larger than O(1) and does nothing at
  all for parameters smaller than O(1). With a flat `base_step = 2`, a
  parameter of nominal value 0.02 therefore received an initial
  perturbation of ~2.0 — a hundred times its own value. Richardson
  extrapolation then worked downward from a starting point far outside the
  local linear regime it assumes, fitting curvature and saturation rather
  than a derivative.

  The failure was silent — no warning, no exception, no convergence
  complaint — and selective in a way that disguised it. Parameters with
  nominal magnitude near or above 1 (Michaelis constants, concentrations)
  were unaffected; small-magnitude kinetic rate constants were badly wrong,
  and the error grew with elapsed time along a trajectory. On a minimal
  two-ODE reproduction this produced a 65% disagreement between the
  finite-difference and IFT sensitivity paths at the longest sampling time.
  The IFT path was correct throughout; the finite-difference step was the
  defect. Confirmed against an independent `scipy.integrate` Radau solution
  at `rtol=1e-13`, converged across five step sizes: IFT matched ground
  truth to 4–5 significant figures, finite differences did not.

  Step resolution is now a single module-level helper,
  `_resolve_fd_base_step()`, returning a per-parameter array:
  `max(relative_base_step * abs(theta_i), absolute_step_floor)` with
  defaults `1e-2` and `1e-8`. The floor exists because a pure percentage
  gives a parameter of nominal value exactly 0 a step of exactly 0.
  Magnitude is used rather than signed value, so a negative parameter does
  not get a sign-flipped perturbation. For a pseudo-Bayesian scenario set
  (shape `(n_scr, n_mp)`) the magnitude is the per-parameter maximum across
  scenarios, so no scenario silently under-steps relative to the others.

  All three finite-difference sites now call it:

  1. **`eval_sensitivities()`** — `base_step` now defaults to `None`,
     meaning "resolve per parameter". Passing an explicit `base_step`
     (scalar or array) reproduces the previous unconditional behaviour
     exactly and bypasses the scaling; `relative_base_step` and
     `absolute_step_floor` are exposed as arguments.
  2. **`set_prior_experiments()`** — was flat `2`. This one compounds: the
     corrupted sensitivities propagate into the prior FIM that every
     subsequent sequential design builds on.
  3. **`_eval_W_matrix()`** (V-optimal weighting matrix) — was flat `2`,
     while its own docstring claimed "identical step generator settings" to
     `eval_sensitivities()`. That claim was false and is corrected; this
     path uses the defaults and does not expose the arguments.

  The clearest evidence is capability-suite §53, which compares the
  finite-difference sensitivities against a **closed-form analytic**
  derivative rather than against another numerical path:

  | | FD vs analytic |
  |---|---|
  | before | `7.343e-04` |
  | after  | `5.258e-13` |

  Nine orders of magnitude, on a case where the correct answer is known
  exactly. §52's IFT-vs-FD cross-check also tightened across all nine
  criteria plus both Ds subsets (`d_opt` `1e-4 -> 0`, `e_opt` `1e-4 -> 0`,
  `eg_opt` `2e-4 -> 0`, `ds_opt` one-parameter subset `3e-4 -> 0`): the two
  independent paths now agree more closely than before, with FD having
  moved toward IFT.

  Fixing sites 2 and 3 moved exactly three values in the suite and nothing
  else — sequential D-optimal `32.89070549 -> 32.89095883`, and the
  V-optimal criterion `9.993E-04 -> 9.981E-04` / `-0.00100701 ->
  -0.00100586`. §52 and §53 were byte-identical across that run, confirming
  the refactor of `eval_sensitivities()` onto the shared helper was
  behaviour-preserving. The shifts are small because the suite's models use
  well-scaled parameters near O(1), which is where a flat step of 2 happens
  to be roughly right; models with small rate constants are where these
  paths were badly wrong, and the suite contains none.

  **Sites 2 and 3 remain untested at their defaults.** They survived the
  first pass of this fix precisely because the capability suite passes
  explicit `base_step` overrides in the sections that reach them
  (`base_step=0.01` and `base_step=1e-4`), masking the default. Anyone
  adding coverage here should omit the override.

  A side effect worth recording: §07 (pseudo-Bayesian type 0) got roughly
  12–14% faster (sensitivity analysis `220.39 -> 189.60` CPU seconds
  sequential, `220.31 -> 194.66` parallel) with its criterion unchanged to
  four decimal places. Perturbed models are now a small displacement from
  the nominal solution rather than a hundredfold one, so IPOPT converges in
  fewer iterations. Not the goal of the change, but consistent with it.

  No assertion required re-baselining — every pinned tolerance in the suite
  was loose enough to absorb the improvement.

  Verbose output at level >= 2 now prints the resolved per-parameter step
  under `FD base_step (per parameter)`. The step being invisible is a large
  part of why this survived as long as it did.

- **`_PYNUMERO_ASL_AVAILABLE` was treated as a runtime guarantee when it is
  only an import-time one.** The flag is set by a `try: import ... except:`
  around `PyomoNLP`. That import tests whether the *Python* class is
  importable; PyNumero's Python interface ships with Pyomo and always is.
  The ASL Jacobian machinery it wraps depends on a separately-built
  compiled extension that can be missing or broken while the import above
  still succeeds — so the flag can read `True` on a machine where
  `PyomoNLP(m)` raises the moment it is called.

  Both call sites in `_eval_sensitivities_pyomo_ift()` — the main build and
  the causal per-sampling-time rebuild — branched on that flag and wrapped
  the call in `try/finally`, not `try/except`. The `finally` re-fixed the
  parameter Vars correctly, but any exception from `PyomoNLP` propagated
  uncaught. Because the branch had already been chosen by the frozen flag,
  the pure-Python `differentiate()` fallback sitting in the `else` arm was
  unreachable in exactly the situation it exists for: the run died instead
  of falling back.

  Both sites now catch the failure, emit a `RuntimeWarning` naming the
  original exception, downgrade `_PYNUMERO_ASL_AVAILABLE` so the remainder
  of the process goes straight to the fallback rather than re-attempting a
  backend already shown not to work, and continue on the pure-Python
  Jacobian. The parameter-refixing `finally` is unchanged. The fallback
  loop itself, previously duplicated verbatim at both sites, is now a
  single module-level `_pyomo_ift_fd_jacobian()` helper.

  **Verified by inspection only.** This branch does not execute on a
  machine with a working ASL extension, which includes every machine the
  capability suite has been run on, so the suite does not cover it. It is
  deliberately minimal for that reason.

## [0.2.1] - 2026-08-10

### Removed

- **`pydex/core/bnb/`** — the pre-Pyomo, cvxpy-era branch-and-bound
  implementation. It was unreachable (referenced by no module, its own
  `__init__.py` was empty, and `tree.py` did not even import `node.py`), but it
  was still shipping in the wheel, and `node.py` opened with `import cvxpy` —
  a dependency this fork removed. So `import pydex.core.bnb` on a fresh install
  raised `ModuleNotFoundError: No module named 'cvxpy'`: the same class of
  defect as the undeclared `pandas`, hiding in a module nothing imports. It also
  contained five `is` comparisons against string literals, which have raised
  `SyntaxWarning` since Python 3.8 — evidence it had not been executed in years.
  Sparse designs are served by the Pyomo MINLP path (`min_effort` with bonmin).

  Nothing could have depended on this: the module could not be imported at all
  on a clean install, which is why removing it is a patch release rather than a
  breaking change.

### Added

- **CI byte-compiles `examples/` and `testing_scripts/`.** Neither tree is
  installed (`packages.find` is scoped to `pydex*`), collected by pytest, or run
  by any CI job, so a plain syntax error in an example previously shipped
  unnoticed. The new `syntax` job runs `compileall` on py3.9 as well as py3.12:
  the floor is the version that matters, because compiling on 3.12 does **not**
  catch PEP 701 f-string quote reuse — 3.12 is where that became legal. It also
  uses `-W error`, promoting `SyntaxWarning` to a failure, which catches `is`
  against string literals and invalid escape sequences. The now-deleted `bnb`
  was the only thing blocking that stricter setting.

## [0.2.0] - 2026-08-10

First tagged release of this fork. Everything below is relative to upstream
[KennedyPutraKusumo/pydex](https://github.com/KennedyPutraKusumo/pydex), which
this diverged from substantially: the solver stack moved from cvxpy to Pyomo,
exact IFT sensitivities and V-optimal design were added, and twelve defects in
`designer.py` were fixed.

### Added

- **`Designer.run_estimability(tol=None, corr_tol=0.95, plot=True, report=True)`**
  — ranks model parameters from most to least estimable using the Yao et al.
  (2003) orthogonalisation as set out in Table 1 of Wu, McLean, Harris &
  McAuley (2011), implemented as pivoted QR. Verified against a literal
  Table-1 implementation: identical ordering, residual norms agreeing to
  machine precision. Returns `table` and `correlation` as pandas DataFrames
  plus correlation groups and raw arrays, and draws four figures. Reports
  three distinct quantities: `abs_info` (absolute, dimensionless — below 1
  the candidate grid cannot determine the parameter to within its own
  magnitude), `E`/`E_UD` (relative ranking for weighted/unweighted least
  squares respectively) and `group` (mutually correlated, hence
  interchangeable, parameters). Advisory only — no other code path reads it.
- **Structural-singularity gate on `design_experiment()`**, controlled by
  `allow_singular_fim` (default `False`). Refuses a design whose FIM is
  rank-deficient for *every* admissible design and names the parameters
  responsible, rather than returning a plausible-looking number from a
  Cholesky factor with a floored diagonal. Ds-optimality is exempt, since
  marginalising a singular nuisance block is precisely its purpose.
- **`Designer.diagnose_fim_structure()`** — reports rank, condition number
  and the eigenvector composition of null directions of the
  fully-supported FIM, and names the implicated parameters.
- **V-optimal MBDoE**: two-stage workflow targeting prediction accuracy at a
  user-specified operating condition (`find_optimal_operating_point()` then
  `design_v_optimal()`).
- **Pyomo.DAE support** — a DAE model can serve as both simulator and IFT
  sensitivity source; signature-2 multi-output models supported.
- **Parallel IFT sensitivity evaluation** via `joblib`, parallelised over
  candidates (local designs) or scenarios (pseudo-Bayesian designs).
- **Sphinx documentation** under `docs/`, built from the in-source
  docstrings via `autodoc` + `napoleon`.
- **`CHANGELOG.md`** (this file) and an examples index at
  `examples/README.md`.

### Changed

- **cvxpy removed.** The OED problem is now formulated and solved entirely
  through Pyomo, giving access to any solver Pyomo knows about (IPOPT, GLPK,
  Gurobi, CPLEX, Bonmin, SHOT, GAMS/BARON, …) via
  `design_experiment(solver=..., solver_options={...})`. IPOPT is the default.
- **`pandas` is now a hard, module-level dependency** of `designer.py`
  (`run_estimability` returns DataFrames) and is declared in the packaging
  metadata — see *Fixed* below.
- **Documentation restructured around what a user is choosing between.** The
  class docstring gave V-optimal and Ds-optimal a full prose section each while
  the other nine criteria appeared only as one-line entries in a monospaced
  block, which made the rendered page read as though those two were the
  supported options. There is now a `Design types` section with a subsection
  per family — D, A, E, Ds, V, the prediction-variance family, pseudo-Bayesian,
  CVaR-D and U — each explaining what it optimises, when to choose it, and what
  it fails at.
- **New `Tools and helpers` section** covering estimability analysis, the FIM
  and sensitivity diagnostics, ASL elimination, and apportionment. The
  estimability guidance in particular was reachable only by opening
  `run_estimability`'s own reference entry, despite being the first thing worth
  running on a new model; it is now a section of its own that explains how to
  read `abs_info` against `E` against the correlation groups.
- **Examples page added to the documentation** (`docs/source/examples.rst`) —
  the naming scheme as a table, a subsection per case family, the ASL demo, and
  the test scripts as worked examples. Notebooks are linked to GitHub rather
  than rendered inline, which avoids adding a notebook-execution extension to
  the docs toolchain.
- **POUNCE documented as an alternative solver** in both the README and the
  installation page: a pure-Rust port of IPOPT whose default build needs no
  Fortran, HSL or system BLAS, registered with Pyomo's `SolverFactory` by
  `pip install pyomo-pounce` plus `import pyomo_pounce`. Verified on
  `examples/ode/case_1.py` driving both the design formulation and the IFT
  collocation solve: D-optimal criterion agreeing with IPOPT to 3.6e-15
  relative on the same support, sensitivities still via PyomoNLP/ASL. IPOPT
  remains the reference configuration, being what the capability suite runs
  against.
- **Removed the class-level `References` section**, which cited a single paper
  and sat below the numerical-controls tables. Method-level citations, such as
  the Wu et al. (2011) reference in `run_estimability`, are kept where they
  apply.

- All 69 previously-undocumented public callables are now documented,
  Google-style. 14 pre-existing NumPy-style docstrings are left as-is and
  handled by `napoleon_numpy_docstring`.

### Fixed

Twelve defects in `designer.py`, each guarded by a section of
`testing_scripts/pydex_full_capability_test.py` (section numbers in
parentheses):

1. **A-optimality scored `0` — its *best* attainable value — for a singular
   or indefinite FIM**, so a structurally broken design ranked as perfect.
   Now returns `+inf`. (§38)
2. **`_pb_scenario_worker` passed the wrong sampling times** and hard-coded
   `_dynamic_system=True`. (§22, §27, §41)
3. **`dg`/`di` returned noise or `+inf`**; `0*exp(inf) = nan` silently
   dropped 78 of 135 blocks. (§29, §40)
4. **IFT derived response names positionally**, producing duplicated
   response rows. Names are now matched by name. (§42, §44)
5. **IFT snapped absolute sampling times against a normalised grid.** (§44)
6. **`apportion` branch inverted** — allocated 4 of 12 requested
   experiments. (§47)
7. **`_greatest_effort_apportionment` mutated the caller's effort array.**
   (§47)
8. **`_pb_d`/`_pb_e` fell through to a silent `None`.** (§38)
9. **`tight_layout` warnings on 3-D axes** across 16 call sites. (full-suite
   output scan)
10. **`_eval_W_matrix` crashed on static single-response models**
    (numdifftools cannot take a Jacobian of a length-1 output). (manual)
11. **`_swap_candidates`/`_revert_candidates` were never wired together**,
    making the `vdi` criterion unreachable. (§51)
12. **`_revert_candidates` restored `tv_controls` *and* `sampling_times`
    from `old_tic_cands`.** (§51)

Also fixed, outside `designer.py`:

- **`pandas` was undeclared in the packaging metadata**, so a fresh install
  failed at import with a bare `ModuleNotFoundError`. Now declared, along
  with version floors for the other runtime dependencies.
- **`designer.py` would not parse below Python 3.12.** Two `print` statements
  reused the double-quote delimiter inside an f-string expression
  (`f"...{getattr(self, "_cvar_mean_phi", float("nan"))}..."`). PEP 701 made
  that legal in 3.12; on 3.9 and 3.11 it is a hard `SyntaxError`, so the
  package could not even be imported. Both now use single quotes inside. Found
  by the CI matrix on its first run — the local environment is 3.12, where the
  syntax is valid, so nothing local could have caught it.

- **The class docstring advertised two criteria that do not exist.** It listed
  a `G-optimal` criterion — there is no `g_opt_criterion` anywhere in the
  codebase — and `CVaR-D/A/E`, when only `cvar_d_opt_criterion` exists and
  `solve_cvar_problem` rejects any criterion whose name lacks `cvar`. Both
  claims were rendered on the published API page. The G-optimal line is
  removed; the CVaR entry now names CVaR-D only. The nearest real equivalent of
  classical G-optimality is the `eg` criterion (worst-case largest eigenvalue
  of PVAR), which the prediction-variance section documents.

- **`diagnose_sensitivity()`'s report rules were hardcoded to 100 characters**
  while the table's width is computed from the parameter names
  (`2 + 20 + n_mp*(pcw+2) + 22`). The rule was therefore wrong in both
  directions — 158 characters of table under a 100-character rule for a
  6-parameter model, and a 100-character rule overhanging an 82-character
  table for a 2-parameter one. The header is now built first and the rules
  and centred title derive their width from it.

- **`run_estimability()`'s `abs info` figure carried the wrong axis label and
  no threshold.** The x-axis read "normalised to the largest", inherited from
  the two E panels, which is false for `abs_info` — it is an absolute,
  dimensionless quantity, and that is the whole reason it is reported. The
  figure also drew no threshold line, so the one place `abs_info < 1` was
  invisible was the plot, while the returned table's `underdetermined`
  column and the printed report both flag it. Each panel now carries its own
  threshold and axis label: `abs info` gets a dashed line at 1 labelled
  "under-determined below 1", the E indices keep the resolution tolerance.
  The `_plot_estimability` docstring's two stale references to the removed
  "step-1 norm" metric are corrected to `abs info`.

- **`plot_sensitivities()` crashed on any single-response or
  single-parameter model.** `plt.subplots(nrows=n_m_r, ncols=n_mp)`
  collapses its return to a 1-D array of axes when either dimension is 1
  (and to a bare `Axes` when both are), but the body indexes
  `axes[row, col]` unconditionally — so the method raised `IndexError`
  (or `TypeError` for a 1x1 grid) on three of the four possible grid
  shapes. Only a model with multiple responses *and* multiple parameters
  worked, which is why the capability suite never caught it. Fixed with
  `squeeze=False`; the sibling `_plot_optimal_sensitivities()` already
  handled this by reshaping after the call and was unaffected. Unrelated
  to matplotlib version — reproduced identically on 3.10.9 and 3.11.1.

- **matplotlib 3.11 compatibility.** `designer.py` called
  `matplotlib.cm.get_cmap()` at two plotting sites. That function was
  deprecated in matplotlib 3.7 and **removed in 3.11**, so those paths
  raised `AttributeError` on any current install. Both now use
  `matplotlib.pyplot.get_cmap(name, lut)`, matching the third call site
  which already did. `matplotlib.cm` is no longer imported. Verified by
  running the plotting paths under both matplotlib 3.10 and 3.11; no
  version cap is needed and the `>=3.4` floor is unchanged.
- **`examples/ode` case-2 collocation grid**: a sampling time sat a hair off
  an existing collocation node, creating a machine-epsilon finite element.
  IPOPT reported "Optimal Solution Found" while returning `CA = 31 mol/L`
  from `CA0 = 5`, and `case_2_no_ift.py` reported a D-optimal criterion of
  45.31 against the correct 10.72. Refining `nfe` did not help — the
  signature of a formulation problem rather than truncation error.

Fixed in `testing_scripts/pydex_full_capability_test.py`:

- **The CyIpoptNLP warning suppression never worked.** Pyomo emits through
  `logging`, not the `warnings` module, so `warnings.filterwarnings()` could
  not see it and the deprecation appeared in every run. Replaced with a
  `logging.Filter` attached to the handler pyomo installs on the `pyomo`
  logger — it must be the handler, not the logger, because records
  propagating up from `pyomo.dae` do not have the parent logger's filters
  applied. The same filter collapses the `More finite elements were found in
  ContinuousSet` message, which a full run emitted **871 times** for 2613
  lines — 58% of a 4492-line log. Both are counted rather than discarded and
  reported at the end of the run, because the case_2 collocation bug had this
  fingerprint and a change in the count is worth seeing.
- **The stale-module guard matched the test file's own name.** The loop
  clearing `sys.modules` used `startswith('pydex')`, which also matches
  `pydex_full_capability_test`, so importing the suite under its own name
  died with `KeyError`. Harmless under `__main__`, but it blocked importing a
  single section for debugging. Now matches `'pydex'` exactly or the `'pydex.'`
  prefix.

### Known issues

- `vdi_criterion` collapses to D-optimality when `n_m_r == n_mp`, because
  `W` is then square and `det(PVAR) = det(W)²/det(FIM)`. It is a distinct
  criterion only when there are fewer measured responses than parameters.
- `run_estimability` has no regression section in the capability suite yet —
  it is the only new capability without a guard.
- `design_experiment(regularize_fim=True)` overwrites the `_regularize_fim`
  attribute from its keyword argument, so setting the attribute directly on
  the instance is silently discarded.
