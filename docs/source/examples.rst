Examples
========

Every example is a pair of files: a ``*_model.py`` holding the model (a
``simulate()`` function and, where relevant, a ``build_pyomo_model()``), and a
runner script that builds the :class:`~pydex.core.designer.Designer`, sets the
candidate grid, and designs the experiment. Run the runner, not the model:

.. code-block:: bash

   cd examples/ode
   python case_2.py

Most examples solve an NLP, so they need IPOPT on ``PATH`` — see
:doc:`installation`.

Naming scheme
-------------

The ``case_N`` families vary one axis at a time, so the suffix tells you which
sensitivity path a script exercises:

.. list-table::
   :header-rows: 1
   :widths: 24 32 44

   * - suffix
     - sensitivities
     - model solved by
   * - *(none)*
     - exact, via the Implicit Function Theorem (``pyomo_model_fn`` assigned)
     - Pyomo.DAE orthogonal collocation + IPOPT
   * - ``_no_ift``
     - finite differences
     - Pyomo.DAE orthogonal collocation + IPOPT
   * - ``_no_ift_no_collocation``
     - finite differences
     - Pyomo ``Simulator`` (scipy/vode) forward integration

Comparing ``case_1.py`` against ``case_1_no_ift.py`` therefore isolates the
effect of the sensitivity method alone — same model, same grid, same criterion.
The three paths should agree on the design, and the capability suite asserts
this: section 52 compares nine criteria across both paths and requires
agreement within 5%, typically achieving about 0.01%.

Sampling times — ``n_spt`` is the only control
----------------------------------------------

Every dynamic example makes a choice here, so it is worth reading once. A
design spends a fixed budget of effort; ``n_spt`` decides what one unit of that
effort buys.

.. list-table::
   :header-rows: 1
   :widths: 38 30 32

   * - what you want
     - how to ask
     - effort allocated per
   * - choose the conditions **and** which times to measure
     - omit ``n_spt`` (the default)
     - measurement: one (candidate, time) cell
   * - exactly ``k`` samples per run, optimiser picks which ``k``
     - ``n_spt=k``
     - run of ``k`` samples: one (candidate, schedule)
   * - measure every listed time on every run
     - ``n_spt=<number of listed times>``
     - one whole experiment

The first and third are genuinely different design problems. With sampling
times optimised an uninformative time costs nothing, because it receives zero
effort; on a fixed grid you pay for it regardless.

There is **no flag** that switches sampling-time optimisation on or off.
``optimize_sampling_times`` and ``fixed_sampling_grid`` no longer exist and
raise if passed, as does any other unrecognised keyword to
:meth:`~pydex.core.designer.Designer.design_experiment` — including
``verbose``, which has never been a parameter of that method.
:meth:`~pydex.core.designer.Designer.initialize` does take ``verbose``.

Two consequences worth knowing before comparing runs:

* **Criterion values are not comparable across** ``n_spt`` **settings.** A
  fixed grid rescales the FIM by ``1/n_spt``, shifting a log-det criterion by
  exactly ``n_mp*ln(n_spt)``. Compare designs, not criterion values. The same
  trap applies to rescaling ``error_cov``.
* **Candidate sampling grids must be common to every candidate.** A ragged
  grid raises at :meth:`~pydex.core.designer.Designer.initialize`. Use a union
  grid with sampling times optimised, since an uninformative time receives
  zero effort. Prior experiments are exempt:
  :meth:`~pydex.core.designer.Designer.set_prior_experiments` accepts ragged
  NaN-padded schedules, because experiments already run have whatever
  schedules they had.

The report states which case is in force rather than printing a boolean, for
example ``FIXED -- all 11 listed time(s) measured on every run; effort
allocated per experiment``.

Steady-state VLE
----------------

A binary vapour--liquid equilibrium problem: estimating the two van Laar
activity-coefficient parameters from total-pressure and vapour-composition
measurements. Static, and nonlinear in the parameters -- the step between a
linear response surface and a dynamic model.

* ``examples/vle/van_laar_model.py`` -- the model. Two-parameter van Laar
  activity coefficients, modified Raoult's law, and Antoine constants that are
  known rather than fitted.
* ``examples/vle/van_laar_design.py`` -- the runner. D-optimal design over 7
  compositions by 3 temperatures.
* ``examples/vle/van_laar_criteria.py`` -- a second, independent runner on the
  same problem: D- vs A- vs E-optimal, then pseudo-Bayesian D-optimal in both
  aggregation types, ending in a figure of the parameter confidence regions.
  Written as nine numbered sections with every design spelled out in full.

This model has no time axis, so ``n_spt`` does not apply.

The design is two support points for two parameters, both at the highest
temperature, at ``x1 = 0.05`` and ``0.35`` -- not at the corners of the
composition range, which is where a linear model would place them. Criterion
``16.782682``; ``apportion(8)`` gives 4 runs and 4, and the rounded design is
99.88% as informative as the continuous one.

Because the model is nonlinear the design depends on the nominal parameters: at
``theta = [1.10, 1.45]`` the support moves to candidates 6 and 12. That is the
motivation for sequential design rather than a defect.

The example also demonstrates the labelling attributes
(:attr:`~pydex.core.designer.Designer.model_parameter_names`,
``ti_controls_names``, ``response_names`` and the unit names), which put real
names into the design table and onto the plot axes.

ODE examples
------------

Case 1 — first-order reaction, one parameter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The smallest useful dynamic example: ``dCA/dt = -k*CA``, one parameter, one
control, one response. Start here.

* ``case_1.py`` — IFT sensitivities via PyomoNLP.
* ``case_1_no_ift.py`` — finite differences over the collocation solve.
* ``case_1_no_ift_no_collocation.py`` — finite differences over forward
  integration. Also shows, in a commented block, what happens if
  ``pyomo_model_fn`` is assigned to a model built for the ``Simulator`` path.

Case 2 — A→B with Arrhenius kinetics, four parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``dCA/dt = -k*CA^alpha``, ``dCB/dt = nu*k*CA^alpha``, with
``k = exp(theta_0 + theta_1*(T-273.15)/T)``. Four parameters, two controls
``[CA0, T]``, two responses ``[CA, CB]`` — the first example with multiple
responses.

* ``case_2.py`` — D-optimal, IFT path.
* ``case_2_no_ift.py``, ``case_2_no_ift_no_collocation.py`` — as above.
* ``case_2_ds.py`` — **Ds-optimal**: same model, grid and parameters as
  ``case_2.py``, only the criterion changes. Worth reading even though this
  model's FIM is healthy, because it shows designing for a *subset* of
  parameters while marginalising the rest, which is the usual reason to reach
  for Ds.

.. warning::

   The collocation grid in this family is sensitive to a sampling time that
   sits a hair off an existing collocation node: embedding one produces a
   machine-epsilon finite element, and IPOPT then reports "Optimal Solution
   Found" while returning ``CA = 31 mol/L`` from ``CA0 = 5``. The model files
   snap such times to the nearest node and warn when they do. If you adapt
   this example and see a physically impossible result reported as optimal,
   check that every sampling time lands exactly on a collocation node —
   refining ``nfe`` will not help, because this is a formulation problem
   rather than truncation error.

Case 3 — Michaelis-Menten-style network, nine parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``A -> B`` through an inhibited power-law rate,
``r = k1(T)*CA^alpha / (k2(T) + k3(T)*CA^beta)`` with
``ki(T) = exp(theta_i0 + theta_i1*(T-273.15)/T)``. Nine parameters
``[theta_10, theta_11, theta_20, theta_21, theta_30, theta_31, nu, alpha,
beta]``, three controls ``[CA0, T, tau]``, two responses. The largest example,
and the one where the sensitivity path matters most.

* ``case_3.py`` — scipy/finite-difference path. Its own header reports roughly
  350 s in sensitivity analysis, at about 45 model evaluations per candidate.
  The candidate count is not fixed: ``enumerate_candidates`` builds a
  5x5x5 = 125 point grid, then a feasibility filter drops the candidates whose
  conversion falls below ``MIN_CONVERSION`` at the nominal parameters, and the
  script prints how many survived.
* ``case_3_ift.py`` — the same design via exact IFT sensitivities taken from
  the KKT conditions of the collocation NLP, one IPOPT solve per candidate. Its
  header quotes 5-15 s for the same step. This is the fast version, and the
  clearest illustration of why the IFT path exists. Timings are from the
  example's own documentation, so treat them as indicative of the ratio rather
  than as measurements on your hardware.

Both scripts run :meth:`~pydex.core.designer.Designer.run_estimability` before
designing, and both act on what it says. The nine-parameter form is structurally
singular: the rate law carries an exact invariance — adding a constant to every
``theta_i0`` at once, or to every ``theta_i1``, leaves every prediction
unchanged — so ``design_experiment()`` refuses it. Each script fixes the two
parameters its own analysis flags as unresolvable, re-runs estimability on the
reduced seven to see what the reduction did and did not fix, and then designs.

``case_3.py`` makes the complementary point, which is that **estimability
analysis does not require a tractable model**.
:meth:`~pydex.core.designer.Designer.run_estimability` reads
:attr:`~pydex.core.designer.Designer.sensitivities` and is indifferent to their
provenance: here they are finite differences over scipy's Radau integrator, and
``simulate()`` could equally be a legacy binary, a commercial process simulator
or a network call.

Two things follow from the lower accuracy of that path. The ``UNRESOLVABLE``
threshold is inferred from the sensitivity method — about ``1e-3`` for finite
differences against ``1e-7`` for exact IFT derivatives — so the flag should be
read as "cannot be resolved by this analysis" rather than as a verdict on the
model. And the two parameters named differ: ``case_3_ift.py`` fixes ``theta_20``
and ``theta_21``, ``case_3.py`` fixes ``theta_21`` and ``theta_31``. Both are
correct. The redundancy is a common shift within an Arrhenius triple, so which
member is held still is a convention, and at finite-difference accuracy the
residuals deciding the order sit close enough together that the tie breaks
differently.

Case 4 / Case 5 — local vs pseudo-Bayesian D-optimal, A -> B -> C network
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A different reaction network from cases 1-3, introducing **pseudo-Bayesian
design** — designing under uncertainty in the model parameters rather than
at a single nominal guess. Neither file carries a ``_no_ift`` /
``_no_ift_no_collocation`` suffix even though both use the
finite-difference-over-forward-integration sensitivity path (no
``pyomo_model_fn``); that suffix scheme is specific to the cases 1-3
sensitivity-path comparison, and this family has no IFT/collocation
counterpart.

* ``case_4.py`` — **local** D-optimal design on two rate constants
  ``[k1, k2]`` at a single nominal guess, with one control (feed rate
  ``f_in``). ``f_in`` feeds pure A with no outflow term, so this is a
  continuously-fed semi-batch reactor rather than a closed system: total
  moles grow as ``1 + f_in * t`` once ``f_in > 0``, confirmed numerically.
  ``pseudo_bayesian_type`` only takes effect when ``model_parameters`` is
  2-D, so passing it here (a 1-D nominal vector) has no effect — the
  design stays local. Also demonstrates recovering ``[k1, k2]`` from data
  simulated at the apportioned design, via PyMC — see below.
* ``case_5.py`` — the Arrhenius version of the same network (``f_in`` fixed
  to 0, so this one is closed) under a **genuine pseudo-Bayesian Type-1**
  D-optimal design: ``model_parameters`` is a scenario array drawn from a
  uniform prior over all four kinetic parameters, and the criterion is
  averaged over scenarios rather than over averaged information matrices.
  Ships with ``N_SCR = 20`` (roughly 13 s/scenario measured on this grid,
  so a few minutes total) rather than a much larger ensemble; raise
  ``N_SCR`` for a smoother estimate at the cost of runtime.
  ``save_atomics`` must be passed to ``design_experiment()`` as a keyword,
  not set as ``designer._save_atomics`` beforehand — the keyword's own
  default silently overwrites the attribute either way, the same as
  ``regularize_fim``.

Both models fold their reaction rates directly into the mass balance
rather than defining them as a separate algebraic constraint, which keeps
each system a pure ODE — required by scipy's ``Simulator`` backend, which
only integrates ODEs, not DAEs.

Bayesian inference in ``case_4.py`` -- via PyMC, not pydex
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``case_4.py`` ends by recovering ``[k1, k2]`` from data simulated at the
apportioned design, using **PyMC** (``pip install pymc arviz`` — not a
pydex dependency, only needed for this section): synthetic "observed" data
is simulated at the apportioned design's condition(s) using the same
nominal parameters the design was built on, plus measurement noise drawn
from ``error_cov``, and PyMC samples the posterior over ``[k1, k2]`` given
that data.

This is ordinary downstream analysis written against the public API
(``designer.optimal_candidates``, ``designer.apportionments``,
``error_cov``, ``simulate()``) — pydex has no Bayesian-inference capability
of its own. ``simulate()`` runs through scipy's Simulator, a black box with
no symbolic gradient, so it is wrapped with ``pytensor.wrap_py`` and
sampled with ``pm.Metropolis`` rather than PyMC's default (gradient-based)
NUTS sampler. A 2-parameter local D-optimal design with an unconstrained
budget typically collapses to a single condition run several times rather
than spread across several; 4 chains x (500 tune + 800 draws) in parallel
takes a few minutes and should recover ``k1``/``k2`` close to their true
values, with r_hat typically landing around 1.01-1.04 — inside PyMC's own
"probably fine, more draws would help" range rather than fully converged.
The draw/tune/chain/core counts are constants at the top of that section
if tighter diagnostics are needed, at the cost of runtime.

Sequential design
-----------------

Extending a campaign that has already been run. A Suzuki--Miyaura coupling with
six kinetic parameters, and the workflow a process chemist actually faces: some
experiments exist, the model has been fitted to them, and the question is what
to run next.

* ``examples/sequential/suzuki_kinetics.py`` -- the model. Three competing
  reactions, each rate centred on a reference temperature rather than written
  as ``(A, Ea)``. Integrated with a plain Runge--Kutta loop, which also
  demonstrates that pydex does not care how the model is solved.
* ``examples/sequential/suzuki_sequential.py`` -- the runner: fit, audit,
  design, refit, compare.
* ``examples/sequential/noise_and_estimability.py`` -- the same exercise across
  twelve sets of measurements.

The workflow is: experiments exist, fit them, audit with
:meth:`~pydex.core.designer.Designer.run_estimability` pointed at *those
conditions*, fix whatever the data cannot support, register the completed runs
with
:meth:`~pydex.core.designer.Designer.set_prior_experiments`, design more, then
refit and compare.

The audit step is the one worth noting. Estimability is usually run over a
candidate grid before designing; pointing it at the experiments already
executed audits the data in hand instead. On the default seed it flags ``Ea3``
with an ``abs info`` of 0.069, two orders below anything else.

After the second round the 95% confidence region for the protodeboronation pair
shrinks 7.5x in area, while the coupling parameters barely move. Repeated over
twelve noise realisations the region shrinks every time (3.4x to 12.8x, median
7.2x), though which parameter gets flagged varies -- which is what
``noise_and_estimability.py`` is for.

Needs an NLP solver only. Nothing is written to disk.

Bracketing-optimal design
-------------------------

``examples/b_optimal/``

Worked scenarios for :meth:`~pydex.core.designer.Designer.b_opt_criterion`,
which implements the bracketing-optimal design of Chen, Paulavičius, Adjiman
and García-Muñoz (2018), *AIChE J.* 64(11):3944–3957,
`doi:10.1002/aic.16214 <https://doi.org/10.1002/aic.16214>`_.

This criterion answers a different question from every other criterion in
pydex. Not "which experiments best determine my parameters", but "which
experiments best bracket my operating space" — the regulator's question in a
pharmaceutical bracketing study. It is not sensitivity-based and does not
involve the Fisher information matrix at all. Two objectives are combined by
weighted sum, selected with ``output_weight``:

* **input-space bracketing** (``output_weight=0``) — D-optimality applied to
  the scaled input-factor values themselves, giving a balanced design that
  tests every factor at both its high and its low. pydex uses the *centred*
  covariance of the inputs, which is classical D-optimality for a
  first-order model with an intercept; the paper uses the uncentred second
  moment, which is D-optimality for a model forced through the centre of the
  scaled box. On a feasibility-truncated region the difference is large:
  measured on the film coater at four runs, the uncentred form covered 18.6%
  of the output space and the centred form 63.2%, with less confounding;
* **output-space coverage** (``output_weight=1``) — maximise the volume
  spanned by the candidates' predicted responses, so the design maps the
  output space rather than a sliver of it.

The problem is posed as binary subset selection over a pre-evaluated
candidate pool, so it needs an MINLP solver (``solver="bonmin"``) and an
exact design size (``n_exp``)::

    designer.simulate_candidates()          # REQUIRED: b_opt reads responses
    designer.design_experiment(
        "B-optimal",
        n_exp         = 6,                  # even, >= max(phi + 1, n_resp + 2)
        output_weight = 0.5,
        solver        = "bonmin",
    )
    designer.bracketing_coverage(designer.efforts)   # how well it brackets

Two usage requirements are enforced up front, both raising rather than
failing quietly:

* :meth:`~pydex.core.designer.Designer.simulate_candidates` must be called
  first. b_opt is the only criterion that reads
  :attr:`~pydex.core.designer.Designer.response`, so omitting it raises
  ``RuntimeError``.
* ``n_exp`` must be **even**. A bracketing design tests every factor at both
  its high and its low, and an odd number of runs cannot balance two levels.
* ``n_exp >= max(phi + 1, n_resp + 2)``, where ``phi`` is the number of input
  factors. Both Cholesky lifts floor their diagonal at ``1e-8``, so a
  rank-deficient matrix cannot be represented and the program becomes
  strictly infeasible. An MINLP solver does not report infeasibility
  quickly; it appears to hang. Hence the explicit ``ValueError``.

  Both covariances are *centred*, so each loses one rank to its mean: n runs
  span at most n − 1 directions. For the inputs the algebraic bound
  ``phi + 1`` was measured to be sufficient. For the outputs it was not: at
  exactly ``n_resp + 1`` the covariance has no margin above the Cholesky
  floor and the solver reports infeasible whenever the output term carries
  weight, so the output bound is ``n_resp + 2``. In practice that makes the
  smallest budget four for the coater, six for the Suzuki coupling and eight
  for the CSTR.

Failure handling is deliberately strict. If the MINLP terminates
``infeasible``, ``unbounded`` or ``error``,
:meth:`~pydex.core.designer.Designer.design_experiment` raises
``RuntimeError`` rather than returning a design, and the returned selection
is validated against ``n_exp`` independently of the reported status. Solves
that stop at a time or iteration limit do return their incumbent, but warn
that they stopped early and record it in ``oed_result["solver_termination"]``
and ``oed_result["solver_converged"]``, so a caller can tell a solve that ran to
completion from one stopped at a limit. For this nonconvex problem, running
to completion is still not a proof of the *global* optimum.

:meth:`~pydex.core.designer.Designer.bracketing_coverage` scores any
selection the way a bracketing study is judged: the share of the whole
candidate pool's convex hull it encloses in the input and in the output
space, with the largest pairwise correlation and variance inflation factor
among the inputs. Unlike the criterion values, these are comparable across
budgets.

The scenarios:

* ``scenario_1_film_coating.py`` with ``film_coating_model.py`` — the
  paper's motivating example, a tablet film coater: three inputs (inlet air
  temperature, coating-solution flow, air flow) to two outputs (exhaust
  temperature and exhaust %RH). The model reproduces the paper's Table 3 to
  about 1 °C. Because pydex centres the input term, the figures are not a
  reproduction of the paper's: Figure 2 sets pure input bracketing against
  pure output coverage at four runs; Figure 3 is the four-run frontier;
  Figure 4 is the frontier as the budget grows from four to twelve runs,
  scored against the whole pool so the curves are comparable; Figure 5 shows
  a compromise design at four runs and at six — at four the compromise is
  the input-only design, at six it is not.
* ``scenario_2_cstr.py`` with ``cstr_model.py`` — the paper's second case
  study, two CSTRs in series: six inputs to three outputs, with the kinetic
  and energy model transcribed from the authors' own GAMS source. Figure 8
  is the output hull of an eight-run design; Figure 9 is the frontier at 8,
  10 and 12 runs. Eight is the smallest budget this reactor allows. The
  feasible region itself is strongly confounded — max VIF 50.5 across the
  whole pool, with flow rate and the second reactor volume moving together
  because jointly they set the residence time the quality limits constrain —
  so no design drawn from it can be unconfounded, whatever the criterion.
* ``scenario_3_suzuki.py`` with ``suzuki_model.py`` — a Suzuki-Miyaura
  coupling, **not** from the paper: five inputs to three critical quality
  attributes under real process constraints. This is the practitioner-facing
  walkthrough. Part A is a six-run study solved uncapped; Part B covers
  choosing a design size across 6, 8 and 10 runs; Part C exercises the
  anti-clustering control; Part D exercises the guards. The kinetics are representative of a realistic system rather than
  fitted to a particular substrate.

Running them
^^^^^^^^^^^^

Each script may be run from any working directory: the model modules are
imported relative to the script's own location rather than the cwd, matching
``examples/ode/case_2_no_ift_no_collocation.py``::

    python examples/b_optimal/scenario_1_film_coating.py

Figures are written to the **working** directory (``OUT_DIR = "."``), so the
destination is the caller's choice. That is deliberate rather than an
oversight — pinning output to the script directory would drop generated PNGs
inside the repository. The figures should not be committed.

``scenario_1`` takes a couple of minutes, ``scenario_2`` about four and
``scenario_3`` under five. Parts B and C of ``scenario_3`` cap each solve
with
``solver_options={"bonmin.time_limit": 90}``. **A capped solve returns
bonmin's best incumbent rather than a proven optimum**, so individual rows
in those tables are indicative rather than exact — the pure-input instances
(``output_weight=0``) are much the hardest and are the ones that reach the
cap. Part A runs uncapped, so bonmin reaches its own termination rather
than a time limit.

Bonmin offers no global-optimality guarantee for nonconvex MINLP, and b_opt
is nonconvex: bonmin's "optimal" means it closed its own search, not that no
better design exists. Its record is perfect — capability suite section 55
agrees with exhaustive enumeration on every run, and six film-coater cases
matched enumeration exactly under the centred formulation — but that is
empirical evidence about these problems, not a proof.

Measurement error
-----------------

``examples/error_model/`` — the first-order decay designed under a constant and
under a relative measurement error, using the name-keyed ``error_variance``.
With ``k = 0.5`` the constant-error design is ``{0, 2.0}``; with ``rel_sd =
0.05`` the second sampling time moves to 2.8, 4.4 or 7.0 as ``abs_sd`` falls
from 0.02 to 0.005 to 0.001.

* ``relative_error_ab_reaction.py`` — the teaching version: the A->B
  reaction of ``case_2_no_ift_no_collocation.py`` designed under four error
  models, with three figures
* ``relative_error_design.py`` — the minimal check on a single-response
  analytic model

The floor, ``abs_sd``, is what bounds how late the design will go, so it is the
number to get right: it is the instrument's absolute precision near zero, not
its limit of quantification. The script ends with a misspelt response name
being refused, because the keys are matched against ``response_names`` exactly.

ASL elimination
---------------

``examples/ASL Elimination/``

* ``asl_elimination_demo.py`` — demonstrates the diagnostic in
  ``pydex.utils.diagnose_asl_elimination``, which checks that every parameter
  ``Var`` survives into the ASL primal vector by name. This is the
  precondition pydex's IFT column-matching relies on;
  :meth:`~pydex.core.designer.Designer.initialize` runs the same check
  automatically when the utility is importable.
* ``pydex_ift_asl_guide.docx`` — background on the IFT/ASL interaction.

Jupyter notebooks
-----------------

The notebooks are not rendered here — building them into these pages would add
a notebook-execution extension to the docs toolchain. They are kept in the
repository with their outputs stored, so they read correctly on GitHub without
being run:

* `pydex_quickstart.ipynb
  <https://github.com/salvadorgarciamunoz/pydex/blob/main/examples/jupyter/pydex_quickstart.ipynb>`_
  — narrated walkthrough of a first design.
* `pydex_quickstart_with_names.ipynb
  <https://github.com/salvadorgarciamunoz/pydex/blob/main/examples/jupyter/pydex_quickstart_with_names.ipynb>`_
  — the same first design with the labelling attributes set.
* `pydex_ode_model.ipynb
  <https://github.com/salvadorgarciamunoz/pydex/blob/main/examples/jupyter/pydex_ode_model.ipynb>`_
  — the same for a dynamic model.

To run them locally:

.. code-block:: bash

   cd examples/jupyter
   jupyter lab

The simplest design problem
---------------------------

``examples/first_order/`` — the first-order reaction ``A -> B``, with
``A(t) = A0*exp(-k*t)``. The decision variable is the sampling time and the
parameters are ``[k, A0]``. Each script runs a local D-optimal design and two
pseudo-Bayesian designs.

* ``first_order_design.py`` — exact IFT sensitivities via Pyomo collocation,
  including the minimal ``build_pyomo_model()`` that path requires
* ``first_order_design_no_ift.py`` — finite differences over the analytic
  solution

Start here to see the whole workflow with nothing else going on: for a single
parameter the D-optimal sampling time is ``t* = 1/k``, so the design can be
checked by hand.

V-optimal MBDoE
---------------

``examples/v_optimal/`` — V-optimal design on the three-reaction batch
reactor. The V-optimal design needs only the operating point ``dw``, which can
come from anywhere; these examples obtain it by process optimisation, which
finds the operating point that maximises yield subject to quality and safety
constraints. The V-optimal design then chooses the experiments, and the
scripts compare them against A- and D-optimal designs to quantify the
prediction-accuracy benefit at that operating point. A plant nominal point
would serve as ``dw`` equally well.

* ``v_optimal_design.py`` — exact IFT sensitivities via Pyomo collocation
* ``v_optimal_design_no_ift.py`` — finite-difference sensitivities

Unlike ``examples/ode/``, each script is self-contained rather than split into
a ``*_model.py`` and a driver. Guarded by capability-suite sections 59 and 60.

I-optimal design
----------------

I-optimal design is V-optimal design over a region instead of at a point. Set
the region with :meth:`~pydex.core.designer.Designer.set_prediction_region`,
then pass ``"I-optimal"``.

* ``examples/i_optimal/quadratic_surface.py`` — a full quadratic in two factors
  on [-1, 1]², designed D-optimally and I-optimally with the same designer.
  Both select the same 3² factorial and differ only in weighting: the centre
  takes 9.62% of the effort under D and 27.09% under I. I-optimal lowers the
  average prediction variance by 21.4%; D-optimal wins on log det FIM by 0.608.

Test scripts
------------

``testing_scripts/`` holds tests rather than examples: the capability suite,
``coverage_audit.py``, and ``smoke_test_designer.py`` -- the fastest
end-to-end check that needs a solver, covering Ds-optimality resolved by name,
the A-optimality singular-FIM behaviour, Ds succeeding where D-optimal cannot,
and the ``regularize_fim`` path. None is run by CI, since they need IPOPT, an
MINLP solver and PyNumero's compiled ASL extension.

This folder used to double as a home for larger worked examples. Everything
demonstrative now lives under ``examples/``; the three-reaction batch model the
capability suite is built on lives in ``examples/v_optimal/``.

Publication code
----------------

The scripts reproducing figures from the two 2022 papers behind pydex
(*Comput. Chem. Eng.* 159:107680 and *React. Chem. Eng.* 7(11):2359–2374) are
**not** kept in this fork. They target the pre-0.2.0 cvxpy/MOSEK API, which no
longer exists here, so they cannot run against current pydex. The code archive
cited by those papers is `omega-icl/pydex <https://github.com/omega-icl/pydex>`_.
