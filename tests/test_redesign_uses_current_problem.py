"""
A redesign after changing the problem uses the changed problem.

design_experiment() reused its cached atomic FIMs whenever their COUNT still
matched, without asking whether they had been computed for the current
parameters and candidates. Change model_parameters after a design -- the
sequential-design workflow: fit, update, redesign -- and the redesign silently
returned the OLD design; initialize() did not help. Measured on the van Laar
example: candidates 3 and 9 at 16.782682 instead of 6 and 12 at 16.081178.
The same held for changed candidate VALUES at the same count.

These tests need no solver. eval_fim() is replaced by a trap: if pydex decides
to recompute, the trap fires; if it reuses the cache, the call goes on to the
solve and fails for another reason. The unchanged case matters as much as the
changed ones -- a fix that recomputed every time would also pass those.
"""
import os
import sys
import types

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


class _Recomputed(Exception):
    pass


def _designer():
    """Static, nonlinear in its parameters, with its FIMs already cached."""
    d = Designer()
    d.simulate = lambda ti_controls, model_parameters: np.array(
        [model_parameters[0] * np.exp(-model_parameters[1] * ti_controls[0])])
    d.ti_controls_candidates = np.linspace(0.0, 2.0, 6)[:, None]
    d.model_parameters = np.array([1.0, 0.7])
    d.error_cov = np.eye(1)
    d.initialize(verbose=0)
    d.eval_fim(np.full((6, 1), 1 / 6))
    assert d.atomic_fims is not None
    return d


def _design_with_trap(d, monkeypatch):
    def trap(*args, **kwargs):
        raise _Recomputed()
    monkeypatch.setattr(d, "eval_fim", trap)
    d.design_experiment("D-optimal", solver="no-such-solver")


def test_new_parameter_values_force_a_recompute(monkeypatch):
    d = _designer()
    d.model_parameters = np.array([1.0, 1.4])
    with pytest.raises(_Recomputed):
        _design_with_trap(d, monkeypatch)


def test_new_candidate_values_at_the_same_count_force_a_recompute(monkeypatch):
    d = _designer()
    d.ti_controls_candidates = np.linspace(0.5, 2.5, 6)[:, None]
    d.initialize(verbose=0)
    with pytest.raises(_Recomputed):
        _design_with_trap(d, monkeypatch)


def test_an_unchanged_problem_reuses_the_cache(monkeypatch):
    """No recompute when nothing changed: the call reaches the solve and
    fails there, for want of a solver, instead of at the trap."""
    d = _designer()
    with pytest.raises(Exception) as err:
        _design_with_trap(d, monkeypatch)
    assert not isinstance(err.value, _Recomputed), "recomputed with nothing changed"


def test_a_scenario_recompute_starts_each_scenario_with_its_own_response():
    """A pseudo-Bayesian recompute stacked a leftover response onto the first
    scenario's, so the scenario responses came out ragged -- (18, ...) against
    (6, ...) -- and the design failed with a ValueError before reaching the
    solver. The old stale-cache reuse had kept capability-suite section 18 from
    ever reaching it. With no solver installed, a fixed designer gets past the
    recompute and fails only at the solve."""
    d = _designer()                                   # a local evaluation first
    d.model_parameters = np.array([[1.0, 0.5], [1.0, 1.0], [1.0, 2.0]])
    d.eval_fim(np.full((6, 1), 1 / 6))
    with pytest.raises(Exception) as err:
        d.design_experiment("D-optimal", solver="no-such-solver", pseudo_bayesian_type=0)
    assert "inhomogeneous" not in str(err.value), err.value
