"""
Tests for the centred input objective of ``b_opt_criterion``, the even-budget
rule, and ``bracketing_coverage()``.

Solver-free. The design itself is checked in the capability suite; what is
pinned here is the arithmetic, which is where a regression would hide.

WHY THE INPUT TERM IS CENTRED
-----------------------------
``b_opt`` used to score input coverage with the UNCENTRED second moment
sum_i u_i u_i^T, inherited from Chen et al. (2018), who call it classical
D-optimality applied to the inputs. It is not. For a first-order model with
an intercept, y = b0 + sum_p b_p u_p, the information matrix is [1,U]^T[1,U]
and by the Schur complement

    det([1,U]^T [1,U]) == n * det( sum_i (u_i - u_bar)(u_i - u_bar)^T )

-- the CENTRED scatter. The uncentred form is the information for a model
forced through the centre of the scaled box, with no intercept. The first
test below pins that identity, because it is the justification for the change.

Measured on the 36-candidate film coater at n_exp = 4, w = 0, against an
exhaustive enumeration: output hull coverage 18.6% uncentred, 63.2% centred,
with lower max VIF (1.36 against 1.60).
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

RNG = np.random.default_rng(11)


def _designer(n_c=24, phi=3, n_resp=2):
    """Only what _b_opt_criterion and bracketing_coverage read."""
    d = Designer()
    d.ti_controls_candidates = RNG.uniform(0.0, 1.0, size=(n_c, phi))
    d.n_c = n_c
    d.response = RNG.uniform(0.0, 1.0, size=(n_c, n_resp))
    return d


def _scaled_inputs(d):
    U_raw = np.asarray(d.ti_controls_candidates, dtype=float)
    lb, ub = U_raw.min(axis=0), U_raw.max(axis=0)
    return 2.0 * (U_raw - lb) / (ub - lb) - 1.0


def _scaled_outputs(d):
    Y = np.asarray(d.response, dtype=float)
    return (Y - Y.mean(axis=0)) / Y.std(axis=0)


# ---------------------------------------------------------------------------
# the justification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n, phi", [(4, 3), (6, 3), (8, 2), (10, 4)])
def test_centred_scatter_is_d_optimality_with_an_intercept(n, phi):
    """det([1,U]^T [1,U]) == n * det(centred scatter), by the Schur complement."""
    U = RNG.uniform(-1, 1, size=(n, phi))
    X = np.column_stack([np.ones(n), U])
    Uc = U - U.mean(axis=0)
    assert np.linalg.det(X.T @ X) == pytest.approx(
        n * np.linalg.det(Uc.T @ Uc), rel=1e-10)


def test_the_uncentred_moment_is_not_d_optimality_with_an_intercept():
    """The counterpart: without it the identity above is unfalsified."""
    U = RNG.uniform(-1, 1, size=(5, 3)) + 0.4     # off-centre, so it shows
    X = np.column_stack([np.ones(5), U])
    assert np.linalg.det(X.T @ X) != pytest.approx(
        5 * np.linalg.det(U.T @ U), rel=1e-3)


def test_log_det_decomposes_into_correlation_and_variances():
    """log det(C) == log det(R) + sum log var: unconfounded plus extreme."""
    U = RNG.uniform(-1, 1, size=(8, 3))
    C = np.cov(U, rowvar=False)
    R = np.corrcoef(U, rowvar=False)
    assert np.linalg.slogdet(C)[1] == pytest.approx(
        np.linalg.slogdet(R)[1] + np.log(np.diag(C)).sum(), rel=1e-10)


# ---------------------------------------------------------------------------
# the reporting path matches the centred formulation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w", [0.0, 0.5, 1.0])
def test_b_opt_criterion_uses_the_centred_input_covariance(w):
    """Computed by hand from the definition, at a fixed selection.

    Against the old uncentred implementation this disagrees whenever the input
    term carries weight, which is what makes it discriminate.
    """
    d = _designer()
    d._b_opt_output_weight = w
    selected = np.array([1, 4, 9, 13, 17, 22])
    efforts = np.zeros(d.n_c)
    efforts[selected] = 1.0 / selected.size

    U = _scaled_inputs(d)[selected]
    Uc = U - U.mean(axis=0)
    logdet_in = np.linalg.slogdet(Uc.T @ Uc / (selected.size - 1))[1]
    Y = _scaled_outputs(d)[selected]
    Yc = Y - Y.mean(axis=0)
    logdet_out = np.linalg.slogdet(Yc.T @ Yc / (selected.size - 1))[1]
    expected = -((1.0 - w) * logdet_in + w * logdet_out)

    assert d._b_opt_criterion(efforts) == pytest.approx(expected, rel=1e-12)


def test_the_input_term_is_independent_of_where_the_selection_sits():
    """A centred term depends on the selection's spread, not its offset.

    Two selections with identical shape at different positions in the scaled
    box give the same centred input term. The uncentred moment would reward the
    one further from the centre.

    The geometry matters. pydex rescales the pool to [-1, 1], and the
    uncentred moment is unchanged by u -> -u, so two squares that land
    SYMMETRICALLY about the origin would score equally under the old code too
    and the test would prove nothing -- which is exactly what an earlier
    version of it did. An anchor candidate at (1, 1) fixes the scaling so the
    two squares sit at different distances from the origin: one near the
    corner, one near the centre.
    """
    d = _designer(n_c=9, phi=2, n_resp=2)
    square = np.array([[0.0, 0.0], [0.2, 0.0], [0.0, 0.2], [0.2, 0.2]])
    d.ti_controls_candidates = np.vstack([square, square + 0.3, [[1.0, 1.0]]])
    d.n_c = 9
    d._b_opt_output_weight = 0.0                   # input term only
    near_corner = np.zeros(9); near_corner[:4] = 0.25
    near_centre = np.zeros(9); near_centre[4:8] = 0.25
    assert d._b_opt_criterion(near_corner) == pytest.approx(
        d._b_opt_criterion(near_centre), rel=1e-12)


# ---------------------------------------------------------------------------
# even n_exp
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_exp", [5, 7, 9])
def test_odd_n_exp_is_refused(n_exp):
    d = _designer(n_c=30)
    with pytest.raises(ValueError, match="must be even"):
        d._solve_pyomo_b_opt(e0=np.ones((30, 1)) / 30, fix_effort=None,
                             solver_options=None, n_exp=n_exp,
                             output_weight=0.5)


def test_the_refusal_explains_the_balance_reason():
    d = _designer(n_c=30)
    with pytest.raises(ValueError) as err:
        d._solve_pyomo_b_opt(e0=np.ones((30, 1)) / 30, fix_effort=None,
                             solver_options=None, n_exp=5, output_weight=0.5)
    assert "both its high and its low" in str(err.value)


# ---------------------------------------------------------------------------
# bracketing_coverage()
# ---------------------------------------------------------------------------
def test_coverage_returns_the_documented_keys():
    cov = _designer().bracketing_coverage([0, 3, 7, 11, 15, 19])
    assert set(cov) == {"input_hull", "output_hull", "max_abs_corr",
                        "max_vif", "n_selected"}
    assert cov["n_selected"] == 6


def test_selecting_the_whole_pool_covers_all_of_it():
    d = _designer()
    cov = d.bracketing_coverage(np.arange(d.n_c))
    assert cov["input_hull"] == pytest.approx(100.0, rel=1e-9)
    assert cov["output_hull"] == pytest.approx(100.0, rel=1e-9)


def test_coverage_is_a_fraction_of_the_pool():
    cov = _designer().bracketing_coverage([0, 5, 10, 15, 20, 23])
    assert 0.0 <= cov["input_hull"] <= 100.0
    assert 0.0 <= cov["output_hull"] <= 100.0


def test_too_few_points_to_enclose_a_volume_report_zero():
    """Three points cannot enclose a volume in three dimensions."""
    cov = _designer(phi=3).bracketing_coverage([0, 1, 2])
    assert cov["input_hull"] == 0.0


def test_indices_mask_and_efforts_all_select_the_same_design():
    d = _designer()
    idx = [2, 6, 10, 14, 18, 21]
    mask = np.zeros(d.n_c, dtype=bool); mask[idx] = True
    efforts = np.zeros(d.n_c); efforts[idx] = 1.0 / len(idx)
    a = d.bracketing_coverage(idx)
    b = d.bracketing_coverage(mask)
    c = d.bracketing_coverage(efforts)
    for key in ("input_hull", "output_hull", "max_vif"):
        assert a[key] == pytest.approx(b[key]) == pytest.approx(c[key])


def test_an_orthogonal_design_has_unit_vif():
    """The confounding diagnostic must read 1 for a balanced factorial."""
    d = Designer()
    corners = np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.)
                        for z in (0., 1.)])
    d.ti_controls_candidates = np.vstack([corners, [[0.5, 0.5, 0.5]]])
    d.n_c = 9
    d.response = RNG.uniform(size=(9, 2))
    cov = d.bracketing_coverage(np.arange(8))
    assert cov["max_vif"] == pytest.approx(1.0, abs=1e-9)
    assert cov["max_abs_corr"] == pytest.approx(0.0, abs=1e-9)


def test_coverage_needs_predicted_responses():
    d = _designer()
    d.response = None
    with pytest.raises(RuntimeError, match="simulate_candidates"):
        d.bracketing_coverage([0, 1, 2, 3])
