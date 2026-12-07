"""
find_optimal_operating_point() chooses dw only from starts that converged to
a feasible point.

It used to keep whichever start had the best objective, without checking
SLSQP's success flag or the constraints. On a constrained problem that is
worse than it sounds: a start that fails can stop outside the constraints,
where the objective may beat every feasible point -- so the search could pick
a dw BECAUSE it violates a constraint.

The toy problem makes that concrete: maximise -(x - 1)^2 subject to x <= 0.5,
with 0 <= x <= 2. The answer is x = 0.5, objective -0.25. The unconstrained
optimum x = 1 has a better objective, 0, and is infeasible.

Solver-free apart from scipy. Scripted starts return chosen points; their
objectives are computed by the designer's own process objective, so only the
convergence status is staged.
"""
import os
import sys
import types
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "_flat"))


def _stub_pydex():
    if "pydex" in sys.modules:
        return
    for name in ("pydex", "pydex.utils", "pydex.core"):
        sys.modules[name] = types.ModuleType(name)
    tp = types.ModuleType("pydex.utils.trellis_plotter")
    lg = types.ModuleType("pydex.core.logger")
    tp.TrellisPlotter = type("TrellisPlotter", (), {})
    lg.Logger = type("Logger", (), {})
    sys.modules["pydex.utils.trellis_plotter"] = tp
    sys.modules["pydex.core.logger"] = lg


_stub_pydex()
from designer import Designer  # noqa: E402


def _designer():
    d = Designer()
    d.simulate = lambda ti_controls, model_parameters: np.array([ti_controls[0]])
    d.ti_controls_candidates = np.linspace(0.0, 2.0, 5)[:, None]
    d.model_parameters = np.array([1.0])
    d.error_cov = np.eye(1)
    d.initialize(verbose=0)
    d.process_objective = lambda tic, tvc, mp: -(tic[0] - 1.0) ** 2
    d.process_constraints = lambda tic, tvc, mp: [
        {"type": "ineq", "fun": lambda tic, tvc, mp: 0.5 - tic[0]}]
    d.dw_bounds_tic = [(0.0, 2.0)]
    d.dw_sense = "maximize"
    return d


def _scripted(monkeypatch, starts):
    """Each call returns the next (x, converged) with its true objective."""
    import scipy.optimize
    queue = list(starts)

    def fake_minimize(fun, x0, *args, **kwargs):
        x, ok = queue.pop(0)
        x = np.array([x], dtype=float)
        return NS(x=x, fun=fun(x), success=ok, status=0 if ok else 9,
                  message="ok" if ok else "Iteration limit reached")
    monkeypatch.setattr(scipy.optimize, "minimize", fake_minimize)


def _search_warnings(record):
    return [w for w in record if issubclass(w.category, RuntimeWarning)
            and "find_optimal_operating_point" in str(w.message)]


def test_real_slsqp_finds_the_constrained_optimum():
    d = _designer()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d.find_optimal_operating_point(init_guess=np.array([[0.2]]), n_starts=3)
    assert d.dw_tic[0, 0] == pytest.approx(0.5, abs=1e-5)
    assert not _search_warnings(w)
    assert d._dw_search[0]["selected_converged_feasible"] is True


def test_an_infeasible_start_is_not_chosen_for_its_better_objective(monkeypatch):
    """x = 1 'converges' to objective 0 by breaking x <= 0.5; x = 0.5 is the answer."""
    d = _designer()
    _scripted(monkeypatch, [(1.0, True), (0.5, True)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d.find_optimal_operating_point(init_guess=np.array([[0.2]]), n_starts=2)
    assert d.dw_tic[0, 0] == pytest.approx(0.5)
    assert not _search_warnings(w)
    assert d._dw_search[0]["converged_feasible"] == 1


def test_an_unconverged_start_is_not_chosen(monkeypatch):
    """0.45 has the better objective, but SLSQP did not converge there."""
    d = _designer()
    _scripted(monkeypatch, [(0.3, True), (0.45, False)])
    d.find_optimal_operating_point(init_guess=np.array([[0.2]]), n_starts=2)
    assert d.dw_tic[0, 0] == pytest.approx(0.3)


def test_no_qualifying_start_keeps_the_best_and_warns(monkeypatch):
    d = _designer()
    _scripted(monkeypatch, [(0.4, False), (0.45, False)])
    with pytest.warns(RuntimeWarning, match="no start converged to a feasible point"):
        d.find_optimal_operating_point(init_guess=np.array([[0.2]]), n_starts=2)
    assert d.dw_tic[0, 0] == pytest.approx(0.45)
    assert d._dw_search[0]["selected_converged_feasible"] is False


def test_the_warning_says_why(monkeypatch):
    d = _designer()
    _scripted(monkeypatch, [(1.0, True)])          # converged, but infeasible
    with pytest.warns(RuntimeWarning, match="violates the process constraints"):
        d.find_optimal_operating_point(init_guess=np.array([[0.2]]), n_starts=1)
