"""
A prediction region must lie inside the candidates' convex hull (Open Item 40).

The check used to be per control: each axis of the region within the
candidates' range. Candidates filling a disk then passed the square around it,
corners and all -- the classic case of an irregular candidate set, such as a
constrained feasible region, whose bounding box is much larger than itself.
"""
import os
import sys
import types
import warnings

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


def _disk():
    rng = np.random.default_rng(0)
    ang = rng.uniform(0, 2 * np.pi, 200)
    rad = np.sqrt(rng.uniform(0, 1, 200))
    pts = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    # the four axis extremes, so every control's range reaches -1 and +1
    return np.vstack([pts, [[1, 0], [-1, 0], [0, 1], [0, -1]]])


def _designer(candidates):
    d = Designer()
    d.simulate = lambda ti_controls, model_parameters: np.array(
        [model_parameters[0] + model_parameters[1] * ti_controls[0]
         + model_parameters[2] * ti_controls[1]])
    d.ti_controls_candidates = candidates
    d.ti_controls_names = ["x1", "x2"]
    d.model_parameters = np.array([1.0, 2.0, 3.0])
    d.error_cov = np.eye(1)
    d.initialize(verbose=0)
    return d


def test_the_square_around_a_disk_is_refused_and_its_corners_named():
    with pytest.raises(SyntaxError, match="outside the candidates") as err:
        _designer(_disk()).set_prediction_region(bounds=[(-1, 1), (-1, 1)])
    assert "x1=1, x2=1" in str(err.value)


def test_a_square_inside_the_disk_is_accepted():
    _designer(_disk()).set_prediction_region(bounds=[(-0.6, 0.6), (-0.6, 0.6)])


def test_a_full_factorial_grid_is_unaffected():
    grid = np.array([[a, b] for a in np.linspace(-1, 1, 5) for b in np.linspace(-1, 1, 5)])
    _designer(grid).set_prediction_region(bounds=[(-1, 1), (-1, 1)])


def test_allow_extrapolation_downgrades_the_hull_refusal_to_a_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _designer(_disk()).set_prediction_region(bounds=[(-1, 1), (-1, 1)],
                                                 allow_extrapolation=True)
    assert any("outside the candidates" in str(w.message) for w in caught)


def test_a_flat_candidate_set_is_handled():
    """One control held at a single value. A Delaunay triangulation of such a
    set fails outright; the linear program does not. Tested on the helper,
    because set_prediction_region() refuses a zero-width interval before any
    coverage check runs."""
    flat = np.c_[np.linspace(-1, 1, 9), np.full(9, 0.3)]
    d = _designer(flat)
    assert d._region_corners_outside_hull(flat, [(-1, 1), (0.3, 0.3)]) == []
    assert len(d._region_corners_outside_hull(flat, [(-1, 1), (0.2, 0.4)])) == 4
