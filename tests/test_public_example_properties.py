"""
dw_objective_values, prior_fim and fd_num_steps: the public names for what the
examples used to reach through private attributes.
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


def _designer():
    d = Designer()
    d.simulate = lambda ti_controls, model_parameters: np.array(
        [model_parameters[0] + model_parameters[1] * ti_controls[0]])
    d.ti_controls_candidates = np.linspace(-1.0, 1.0, 5)[:, None]
    d.model_parameters = np.array([1.0, 2.0])
    d.error_cov = np.eye(1)
    d.initialize(verbose=0)
    return d


def test_fd_num_steps_defaults_to_5_and_sets_the_engine_value():
    d = Designer()
    assert d.fd_num_steps == 5
    d.fd_num_steps = 15
    assert d.fd_num_steps == 15 and d._num_steps == 15


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "five"])
def test_fd_num_steps_rejects_nonsense(bad):
    with pytest.raises((ValueError, TypeError)):
        Designer().fd_num_steps = bad


def test_prior_fim_is_none_until_set_and_then_the_stored_matrix():
    d = _designer()
    assert d.prior_fim is None
    d.set_prior_fim(np.array([[2.0, 0.1], [0.1, 3.0]]), d.model_parameters)
    assert d.prior_fim is not None
    assert np.array_equal(d.prior_fim, d._prior_fim)
    d.clear_prior()
    assert d.prior_fim is None


def test_dw_objective_values_is_none_until_the_search_runs():
    d = _designer()
    assert d.dw_objective_values is None
    d.process_objective = lambda tic, tvc, mp: -(tic[0] - 0.3) ** 2
    d.dw_bounds_tic = [(-1.0, 1.0)]
    d.dw_sense = "maximize"
    d.find_optimal_operating_point(init_guess=np.array([[0.0]]), n_starts=2)
    assert d.dw_objective_values == pytest.approx([0.0], abs=1e-8)


@pytest.mark.parametrize("name", ["dw_objective_values", "prior_fim"])
def test_the_values_are_read_only(name):
    with pytest.raises(AttributeError):
        setattr(Designer(), name, 1.0)
