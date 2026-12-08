"""
Experimental features say so, and stable ones do not.

The pre-1.0 interface review placed the prediction-variance criteria and CVaR
outside pydex's stability promise. Each says so in the same opening sentence
of its docstring, which is what the API page shows and what the stability page
lists. This keeps the label from being lost in an edit -- and from spreading
to features that ARE promised.
"""
import inspect
import os
import sys
import types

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

LABEL = ("Experimental: outside pydex's stability promise, and may change or be "
         "removed without a deprecation period.")

EXPERIMENTAL = [
    "dg_opt_criterion", "di_opt_criterion", "ag_opt_criterion", "ai_opt_criterion",
    "eg_opt_criterion", "ei_opt_criterion", "vdi_criterion", "reset_pvar_logdet_mode",
    "solve_cvar_problem", "cvar_d_opt_criterion", "plot_criterion_cdf",
    "plot_criterion_pdf", "plot_pareto_frontier",
]
STABLE_SAMPLE = [
    "design_experiment", "d_opt_criterion", "a_opt_criterion", "v_opt_criterion",
    "apportion", "compute_criterion_value", "set_prediction_region", "eval_fim",
]


def _doc(name):
    return " ".join((inspect.getdoc(getattr(Designer, name)) or "").split())


@pytest.mark.parametrize("name", EXPERIMENTAL)
def test_an_experimental_feature_opens_with_the_label(name):
    assert _doc(name).startswith(LABEL), f"{name} lost its experimental label"


@pytest.mark.parametrize("name", STABLE_SAMPLE)
def test_a_stable_feature_does_not_carry_it(name):
    assert LABEL not in _doc(name)


def test_the_class_docstring_labels_both_families():
    doc = " ".join(inspect.getdoc(Designer).split())
    assert doc.count(LABEL) == 2
    assert "``pvars``" in doc and "``beta``" in doc
