"""
Dead attributes removed; unused methods deprecated.

Eighteen attributes were set and never read, by pydex or anything else. They
are gone, and assigning one now raises -- Python would otherwise accept the
assignment and do nothing with it. Eight public methods that nothing uses warn
that they will be removed in pydex 1.0. And eval_fim, which was defined twice
(the second silently replacing the first), is defined once.
"""
import inspect
import os
import pathlib
import re
import sys
import types
import warnings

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

REMOVED = ("F bayesian_pe_samples cand_cost cost do_sensitivity_analysis mp_covar "
           "n_exp normalized_sensitivity opt_eff opt_spt opt_spt_combs opt_tic opt_tvc "
           "p_var run_no scr_criterion_val spt_binary spt_cost").split()
DEPRECATED = ["simulate_optimal_candidates", "solve_cvar_problem_alt", "u_opt_criterion",
              "plot_prediction_variance", "save_responses", "load_atomics",
              "start_logging", "stop_logging"]


@pytest.mark.parametrize("name", REMOVED)
def test_a_removed_attribute_does_not_exist(name):
    assert not hasattr(Designer(), name)


@pytest.mark.parametrize("name", REMOVED)
def test_assigning_a_removed_attribute_raises(name):
    with pytest.raises(AttributeError, match="was removed"):
        setattr(Designer(), name, 1)


def test_ordinary_attributes_are_still_settable():
    d = Designer()
    d.my_own_note = "fine"
    d.n_jobs = 1
    assert d.my_own_note == "fine" and d.n_jobs == 1


@pytest.mark.parametrize("name", DEPRECATED)
def test_a_deprecated_method_warns_first(name, tmp_path, monkeypatch):
    """The warning is the method's FIRST act, so it fires even when the call
    then fails for want of set-up."""
    monkeypatch.chdir(tmp_path)
    d = Designer()
    method = getattr(d, name)
    required = [p for p in inspect.signature(method).parameters.values()
                if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    with pytest.warns(FutureWarning, match=rf"Designer\.{name}\(\) is deprecated"):
        try:
            method(*([None] * len(required)))
        except Exception:
            pass


def test_eval_fim_is_defined_once():
    """Read the source of the Designer actually imported, not a fixed path:
    a fixed path would check a different file from the one under test."""
    src = pathlib.Path(inspect.getsourcefile(Designer)).read_text()
    assert len(re.findall(r"\n    def eval_fim\(", src)) == 1


# Six internal helpers made private before 1.0. Their public names stay for one
# release as aliases that warn and forward, so a caller outside pydex gets a
# warning rather than an AttributeError.
MADE_PRIVATE = ["create_grid", "detect_sensitivity_analysis_function", "eval_pim_for_v_opt",
                "eval_pim", "eval_atom_fims", "create_result_dir"]


@pytest.mark.parametrize("name", MADE_PRIVATE)
def test_a_made_private_method_exists_under_its_private_name(name):
    assert callable(getattr(Designer, f"_{name}", None))


@pytest.mark.parametrize("name", MADE_PRIVATE)
def test_its_public_alias_warns_and_forwards(name, monkeypatch):
    d = Designer()
    seen = {}

    def fake(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return "forwarded"

    monkeypatch.setattr(d, f"_{name}", fake)
    with pytest.warns(FutureWarning, match=rf"Designer\.{name}\(\) is deprecated"):
        result = getattr(d, name)(1, key=2)
    assert result == "forwarded"
    assert seen == {"args": (1,), "kwargs": {"key": 2}}
