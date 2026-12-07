"""
Criterion values are reported in their natural form.

The reported value used to be the negated optimiser objective: natural for
D-optimality (log det FIM) but a NEGATIVE variance for every naturally
minimised criterion -- capability-suite section 13 printed V-optimal
J_V: -0.0010. compute_criterion_value() used the opposite convention, the
minimised form, so one design scored +16.78 in the report and -16.78 from
compute_criterion_value("D-optimal"). Now both give the natural quantity,
oed_result["criterion_sense"] says which direction is better, and results
saved under the old convention are converted when loaded.

Each value is checked against an independent computation on the designer's
own FIM, not against another pydex path.
"""
import os
import pickle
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


@pytest.fixture
def designer():
    d = Designer()
    d.simulate = lambda ti_controls, model_parameters: np.array(
        [model_parameters[0] + model_parameters[1] * ti_controls[0]])
    d.ti_controls_candidates = np.linspace(-1.0, 1.0, 5)[:, None]
    d.model_parameters = np.array([1.0, 2.0])
    d.error_cov = np.eye(1)
    d.initialize(verbose=0)
    d.efforts = np.array([[0.3], [0.0], [0.2], [0.0], [0.5]])
    return d


@pytest.mark.parametrize("name, sense", [
    ("d_opt_criterion", "maximise"), ("ds_opt_criterion", "maximise"),
    ("e_opt_criterion", "maximise"), ("b_opt_criterion", "maximise"),
    ("a_opt_criterion", "minimise"), ("v_opt_criterion", "minimise"),
    ("i_opt_criterion", "minimise"), ("di_opt_criterion", "minimise"),
    ("ag_opt_criterion", "minimise"), ("vdi_criterion", "minimise"),
])
def test_each_criterion_has_the_right_sense(name, sense):
    assert Designer()._criterion_sense(name) == sense


def test_d_optimal_is_log_det_fim(designer):
    value = designer.compute_criterion_value("D-optimal")
    sign, logdet = np.linalg.slogdet(designer.fim)
    assert sign > 0
    assert value == pytest.approx(logdet, rel=1e-10)


def test_a_optimal_is_the_trace_of_the_inverse_and_positive(designer):
    value = designer.compute_criterion_value("A-optimal")
    assert value > 0
    assert value == pytest.approx(np.trace(np.linalg.inv(designer.fim)), rel=1e-10)


def test_e_optimal_is_the_smallest_eigenvalue(designer):
    value = designer.compute_criterion_value("E-optimal")
    assert value == pytest.approx(np.linalg.eigvalsh(designer.fim).min(), rel=1e-10)


def _saved(path, criterion, value, sense=None):
    """A result file as load_oed_result() reads it."""
    result = {
        "optimization_time": 0.0, "sensitivity_analysis_time": 0.0,
        "optimality_criterion": criterion, "criterion_value": value,
        "ti_controls_candidates": np.linspace(-1, 1, 5)[:, None],
        "tv_controls_candidates": None, "model_parameters": np.array([1.0, 2.0]),
        "sampling_times_candidates": None, "optimal_efforts": np.full((5, 1), 0.2),
        "pseudo_bayesian": False, "pseudo_bayesian_type": None,
        "optimize_sampling_times": False, "regularized": False, "n_spt_spec": None,
    }
    if sense is not None:
        result["criterion_sense"] = sense
    with open(path, "wb") as f:
        pickle.dump(result, f)


def test_an_old_a_optimal_result_is_converted_on_load(tmp_path, monkeypatch):
    """Saved before the change: A stored as a NEGATIVE trace."""
    monkeypatch.chdir(tmp_path)
    _saved(tmp_path / "old.pkl", "a_opt_criterion", -5.146692e-04)
    d = Designer()
    d.load_oed_result("/old.pkl")
    assert d.oed_result["criterion_value"] == pytest.approx(5.146692e-04)
    assert d.oed_result["criterion_sense"] == "minimise"
    assert "lower is better" in d._criterion_value_label()


def test_an_old_d_optimal_result_is_unchanged_on_load(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _saved(tmp_path / "old.pkl", "d_opt_criterion", 16.78268)
    d = Designer()
    d.load_oed_result("/old.pkl")
    assert d.oed_result["criterion_value"] == pytest.approx(16.78268)
    assert "higher is better" in d._criterion_value_label()


def test_a_new_result_is_not_converted_twice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _saved(tmp_path / "new.pkl", "a_opt_criterion", 5.146692e-04, sense="minimise")
    d = Designer()
    d.load_oed_result("/new.pkl")
    assert d.oed_result["criterion_value"] == pytest.approx(5.146692e-04)


# dg and di: the prediction-variance criteria whose natural value can be
# NEGATIVE. They were classified correctly as minimised, but nothing checked a
# value until the full suite showed them flipping positive -> negative, against
# an expectation that every minimised criterion would come out positive. These
# pin the natural value itself, independently of the classification.

def _pvar_blocks(designer):
    P = np.asarray(designer.pvars, dtype=float)
    return P.reshape(-1, P.shape[-2], P.shape[-1])


def test_di_is_the_sum_of_prediction_variance_log_determinants(designer):
    value = designer.compute_criterion_value(designer.di_opt_criterion)
    logdets = [np.linalg.slogdet(b)[1] for b in _pvar_blocks(designer)]
    assert value == pytest.approx(sum(logdets), rel=1e-10)


def test_dg_is_the_largest_prediction_variance_determinant(designer):
    """On well-conditioned blocks dg keeps the plain determinant (it switches to
    a log-pseudo-determinant otherwise): the WORST, i.e. largest, block."""
    value = designer.compute_criterion_value(designer.dg_opt_criterion)
    dets = [np.linalg.det(b) for b in _pvar_blocks(designer)]
    assert value == pytest.approx(max(dets), rel=1e-10)
