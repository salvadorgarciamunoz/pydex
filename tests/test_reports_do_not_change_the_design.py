"""
Looking at a design does not change it.

get_optimal_candidates() trimmed efforts below a tolerance to zero and
renormalised the rest IN PLACE, on designer.efforts. Every report, every
effort plot, the design table and apportion() go through it, so printing a
design changed it: capability-suite section 13's solve value and its later
compute_criterion_value() differed by 0.78%, evaluated at two different
designs. The trimming now works on a copy. Reports still SHOW the trimmed
design; designer.efforts stays as solved.

The fixture's design has one negligible effort, 0.00005, which every report
must leave out -- and which apportion() must give no run.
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

SOLVED = np.array([[0.5], [0.0], [0.00005], [0.0], [0.49995]])


@pytest.fixture
def designer():
    d = Designer()
    d.simulate = lambda ti_controls, model_parameters: np.array(
        [model_parameters[0] + model_parameters[1] * ti_controls[0]])
    d.ti_controls_candidates = np.linspace(-1.0, 1.0, 5)[:, None]
    d.model_parameters = np.array([1.0, 2.0])
    d.error_cov = np.eye(1)
    d.initialize(verbose=0)
    d.efforts = SOLVED.copy()
    return d


ROUTES = {
    "get_optimal_candidates": lambda d: d.get_optimal_candidates(),
    "get_optimal_candidates_table": lambda d: d.get_optimal_candidates_table(),
    "print_optimal_candidates": lambda d: d.print_optimal_candidates(),
    "apportion": lambda d: d.apportion(4),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_the_design_is_unchanged(designer, route, capsys):
    ROUTES[route](designer)
    assert np.array_equal(designer.efforts, SOLVED), (
        f"{route}() changed designer.efforts")


def test_reports_still_show_the_trimmed_design(designer):
    cands = designer.get_optimal_candidates()
    assert [c[0] for c in cands] == [0, 4], "the 0.00005 effort was reported"
    shown = np.array([np.sum(c[4]) for c in cands])
    assert shown.sum() == pytest.approx(1.0)
    assert shown == pytest.approx([0.5 / 0.99995, 0.49995 / 0.99995])


def test_apportion_gives_the_negligible_candidate_no_run(designer):
    runs = designer.apportion(4)
    total = sum(int(np.nansum(a)) for a in runs)
    assert total == 4
    assert len(runs) == 2, "apportion() allotted runs to a negligible candidate"
