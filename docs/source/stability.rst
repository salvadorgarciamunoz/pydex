Stability
=========

From version 1.0, pydex follows semantic versioning: what this page calls
*stable* changes only in a major release. Releases before 1.0 could break
things, and ``CHANGELOG.md`` records where they did.

What is stable
--------------

- Every public method and property of
  :class:`~pydex.core.designer.Designer` documented on the :doc:`api` page —
  its name, its arguments and what it returns — except those listed below as
  experimental or deprecated.
- The attributes documented there and on :doc:`reading_the_design`: the
  inputs you set, such as ``model_parameter_names`` or ``error_variance``, and
  the results you read, such as ``efforts``, ``fim`` and ``oed_result``.
- The keys of ``oed_result``.
- The criterion names accepted by ``design_experiment()`` and
  ``compute_criterion_value()``: ``"D-optimal"``, ``"Ds-optimal"``,
  ``"A-optimal"``, ``"E-optimal"``, ``"V-optimal"``, ``"I-optimal"`` and
  ``"B-optimal"``.

What is not
-----------

- **Printed reports and plots.** Their content and layout are for people and
  may improve in any release. Read results from ``oed_result`` and the methods
  above, not by parsing printed text.
- **Anything whose name starts with an underscore.**
- **Attributes that are not documented.** ``Designer`` carries many internal
  attributes with public-looking names; only documented ones are promised.
- **The experimental features** listed below.
- **The last digits of numerical results.** Designs and criterion values are
  reproducible to the solver's tolerance, but digits beyond about the eighth
  can change with the versions of numpy, scipy, numdifftools or the solver.

Experimental
------------

These are public but outside the promise: they may change, or be removed,
without a deprecation period. Each says so in its docstring.

- **Prediction-variance criteria**, tested only at fixed efforts:
  ``dg_opt_criterion``, ``di_opt_criterion``, ``ag_opt_criterion``,
  ``ai_opt_criterion``, ``eg_opt_criterion``, ``ei_opt_criterion``,
  ``vdi_criterion`` and ``reset_pvar_logdet_mode``, with the ``pvars`` they
  leave on the designer.
- **CVaR design**, which has no reference value or worked example yet:
  ``solve_cvar_problem``, ``cvar_d_opt_criterion``, ``plot_criterion_cdf``,
  ``plot_criterion_pdf`` and ``plot_pareto_frontier``, with ``beta``.

Deprecation
-----------

Before anything stable is removed or changed incompatibly, it emits a
``FutureWarning`` for at least one minor release, saying what to use instead.
pydex uses ``FutureWarning`` rather than ``DeprecationWarning`` because Python
hides the latter unless your own script made the call, and criteria are called
from inside pydex.

Nothing is deprecated at present.

Removed in 1.0, after warning through 0.11:

- **Unused**: ``simulate_optimal_candidates``, ``solve_cvar_problem_alt``,
  ``u_opt_criterion``, ``plot_prediction_variance``, ``save_responses``,
  ``load_atomics``, ``start_logging`` and ``stop_logging``.
- **Internal helpers**, which live on as private methods with a leading
  underscore where pydex still uses them: ``create_grid``, ``detect_sensitivity_analysis_function``,
  ``eval_pim_for_v_opt``, ``eval_pim``, ``eval_atom_fims`` and
  ``create_result_dir``.

Supported Python
----------------

Python 3.12 and later, as declared in ``pyproject.toml``. The floor follows
SPEC 0, dropping a Python version about three years after its release.
