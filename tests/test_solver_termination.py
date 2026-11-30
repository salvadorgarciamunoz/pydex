"""
How a design solve ended, and what pydex does about it.

Pyomo reports WHY a solver stopped, not merely whether it produced numbers.
pydex used that coarsely: it accepted ``feasible`` as success without a word,
and for anything else printed one line and returned the variable values as a
design -- even after ``infeasible`` or ``error``. The scipy path warned about
an unconverged SLSQP solve only at ``verbose >= 1``.

It mattered. An A-optimal design solved by BARON with a 10% minimum effort
stopped early at J_A = 173 -- a single-temperature design, 378x the V-optimal
prediction variance -- where a feasible design with J_A = 1.06 existed, and
nothing was reported.

The policy now, in _check_solver_termination():
  converged      optimal, globallyOptimal, locallyOptimal  -> silent
  stopped short  feasible, maxIterations, maxTimeLimit, ... -> RuntimeWarning
  failed         infeasible, unbounded, error, ...          -> RuntimeError
recorded on the designer and in oed_result.

Solver-free: each solve path is driven with a stand-in solver that reports a
chosen termination condition.
"""
import os
import sys
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import test_criterion_by_name as _crit     # noqa: E402  stubbed import + fixture
import test_b_opt_centred as _bopt          # noqa: E402

pyo = pytest.importorskip("pyomo.environ")
TC = pyo.TerminationCondition

CONVERGED = {TC.optimal, TC.globallyOptimal, TC.locallyOptimal}
FAILED = {TC.infeasible, TC.infeasibleOrUnbounded, TC.unbounded, TC.error,
          TC.internalSolverError, TC.solverFailure, TC.invalidProblem,
          TC.licensingProblems, TC.noSolution, TC.userInterrupt,
          TC.resourceInterrupt}
STOPPED_SHORT = set(TC) - CONVERGED - FAILED


def _result(tc):
    return NS(solver=NS(termination_condition=tc))


class _FakeSolver:
    def __init__(self, tc):
        self.tc = tc

    def solve(self, m, tee=False, **kwargs):
        return _result(self.tc)


def _termination_warnings(record):
    return [w for w in record if issubclass(w.category, RuntimeWarning)
            and "stopped" in str(w.message)]


# ---------------------------------------------------------------------------
# the policy itself, over every condition Pyomo defines
# ---------------------------------------------------------------------------
def test_every_condition_is_classified():
    """A new Pyomo condition lands in 'stopped short' -- warned, never silent."""
    assert STOPPED_SHORT, "expected some conditions to be neither converged nor failed"
    assert TC.feasible in STOPPED_SHORT
    assert TC.maxTimeLimit in STOPPED_SHORT


@pytest.mark.parametrize("tc", sorted(CONVERGED, key=str))
def test_a_converged_solve_is_accepted_silently(tc):
    d = _crit._designer()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d._check_solver_termination(_result(tc), "test")
    assert not _termination_warnings(w)
    assert d._solver_termination == str(tc)
    assert d._solver_converged is True


@pytest.mark.parametrize("tc", sorted(STOPPED_SHORT, key=str))
def test_a_solve_that_stopped_short_warns_and_is_recorded(tc):
    d = _crit._designer()
    with pytest.warns(RuntimeWarning, match="stopped"):
        d._check_solver_termination(_result(tc), "test")
    assert d._solver_termination == str(tc)
    assert d._solver_converged is False


@pytest.mark.parametrize("tc", sorted(FAILED, key=str))
def test_a_failed_solve_raises(tc):
    d = _crit._designer()
    with pytest.raises(RuntimeError, match="no design to report"):
        d._check_solver_termination(_result(tc), "test")


def test_the_failure_hint_is_included():
    d = _crit._designer()
    with pytest.raises(RuntimeError, match="try something else"):
        d._check_solver_termination(_result(TC.infeasible), "test",
                                    failure_hint="try something else")


# ---------------------------------------------------------------------------
# the general Pyomo path is wired to it
# ---------------------------------------------------------------------------
def _design_with(tc):
    d = _crit._designer()
    d._make_pyomo_solver = lambda opts: _FakeSolver(tc)
    return d, d.design_experiment("D-optimal", solver="ipopt")


def test_design_experiment_records_a_converged_solve():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, result = _design_with(TC.optimal)
    assert not _termination_warnings(w)
    assert result["solver_termination"] == "optimal"
    assert result["solver_converged"] is True


def test_design_experiment_warns_on_feasible_and_still_returns_a_design():
    """The BARON case: an incumbent the solver could not prove optimal."""
    with pytest.warns(RuntimeWarning, match="'feasible'"):
        d, result = _design_with(TC.feasible)
    assert result["solver_termination"] == "feasible"
    assert result["solver_converged"] is False
    assert np.isclose(np.asarray(d.efforts).sum(), 1.0)


def test_design_experiment_warns_on_a_time_limit():
    with pytest.warns(RuntimeWarning, match="maxTimeLimit"):
        _, result = _design_with(TC.maxTimeLimit)
    assert result["solver_converged"] is False


def test_design_experiment_raises_rather_than_return_a_failed_solve():
    with pytest.raises(RuntimeError, match="'infeasible'"):
        _design_with(TC.infeasible)


# ---------------------------------------------------------------------------
# the b_opt path is wired to the same policy, with its own hint
# ---------------------------------------------------------------------------
def test_b_opt_failure_hint_states_the_current_rank_bound():
    """phi = 5, n_resp = 3: the bound is max(phi + 1, n_resp + 2) = 6.

    The hint used to state max(phi, n_resp + 2) = 5 -- the bound from before
    the input covariance was centred.
    """
    d = _bopt._designer(n_c=30, phi=5, n_resp=3)
    d._make_pyomo_solver = lambda opts: _FakeSolver(TC.infeasible)
    with pytest.raises(RuntimeError) as err:
        d._solve_pyomo_b_opt(e0=np.ones((30, 1)) / 30, fix_effort=None,
                             solver_options=None, n_exp=6, output_weight=0.5)
    assert "n_exp >= 6" in str(err.value)
    assert "n_exp >= 5" not in str(err.value)


# ---------------------------------------------------------------------------
# the scipy SLSQP path records it and warns at every verbosity
# ---------------------------------------------------------------------------
def test_an_unconverged_slsqp_solve_warns_at_the_default_verbosity(monkeypatch):
    """It used to warn only at verbose >= 1, so at the default it was silent."""
    import scipy.optimize
    d = _crit._designer()
    e0 = np.full(d.n_c, 1.0 / d.n_c)
    fake = NS(success=False, message="Iteration limit reached", x=e0, fun=0.0)
    monkeypatch.setattr(scipy.optimize, "minimize", lambda *a, **k: fake)
    with pytest.warns(RuntimeWarning, match="Iteration limit reached"):
        d._solve_scipy_slsqp(d.d_opt_criterion, e0, None, None)
    assert d._solver_termination == "SLSQP: Iteration limit reached"
    assert d._solver_converged is False


# ---------------------------------------------------------------------------
# saved results
# ---------------------------------------------------------------------------
def test_a_result_saved_before_these_keys_existed_still_loads(tmp_path, monkeypatch):
    """The real load_oed_result(), on a file without the new keys."""
    import dill
    d, result = _design_with(TC.optimal)
    old = {k: v for k, v in result.items()
           if k not in ("solver_termination", "solver_converged")}
    with open(tmp_path / "old_result.pkl", "wb") as f:
        dill.dump(old, f)
    monkeypatch.chdir(tmp_path)
    d._solver_termination = d._solver_converged = "stale"
    d.load_oed_result("/old_result.pkl")      # path is appended to getcwd()
    assert d._solver_termination is None
    assert d._solver_converged is None


def test_a_saved_result_round_trips_its_termination(tmp_path, monkeypatch):
    import dill
    d, result = _design_with(TC.optimal)
    with open(tmp_path / "result.pkl", "wb") as f:
        dill.dump(result, f)
    monkeypatch.chdir(tmp_path)
    d._solver_termination = d._solver_converged = "stale"
    d.load_oed_result("/result.pkl")
    assert d._solver_termination == "optimal"
    assert d._solver_converged is True
