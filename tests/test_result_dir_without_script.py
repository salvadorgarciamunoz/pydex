"""
Saving works where there is no script file: notebooks, interactive sessions,
``python -c``.

_create_result_dir() names the result directory after the running script,
read from __main__.__file__. In a Jupyter notebook, an interactive session or
``python -c``, __main__ has no __file__, so every write raised AttributeError
-- save_state(), write_oed_result(), save_sensitivities=True and every plot
saved with write=True. Without a script file the directory is now
``pydex_result/``; with one, nothing changes.
"""
import os
import sys
import types
from pathlib import Path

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

_MODULE = sys.modules[Designer.__module__]


def _no_script_main(monkeypatch):
    """A __main__ like a notebook kernel's or python -c's: no __file__."""
    monkeypatch.setattr(_MODULE, "main", types.ModuleType("__main__"))


def _script_main(monkeypatch, filename):
    m = types.ModuleType("__main__")
    m.__file__ = filename
    monkeypatch.setattr(_MODULE, "main", m)


def _initialized():
    d = Designer()
    d.simulate = lambda ti_controls, model_parameters: np.array(
        [model_parameters[0] * ti_controls[0]])
    d.ti_controls_candidates = np.linspace(0.0, 1.0, 5)[:, None]
    d.model_parameters = np.array([2.0])
    d.error_cov = np.eye(1)
    d.initialize(verbose=0)
    return d


def test_without_a_script_the_directory_is_pydex_result(tmp_path, monkeypatch):
    _no_script_main(monkeypatch)
    monkeypatch.chdir(tmp_path)
    d = Designer()
    d._create_result_dir()
    assert (tmp_path / "pydex_result").is_dir()


def test_with_a_script_it_is_named_after_the_script(tmp_path, monkeypatch):
    _script_main(monkeypatch, "/somewhere/my_study.py")
    monkeypatch.chdir(tmp_path)
    d = Designer()
    d._create_result_dir()
    assert (tmp_path / "my_study_result").is_dir()


def test_an_empty_file_attribute_also_falls_back(tmp_path, monkeypatch):
    _script_main(monkeypatch, "")
    monkeypatch.chdir(tmp_path)
    Designer()._create_result_dir()
    assert (tmp_path / "pydex_result").is_dir()


def test_save_state_works_without_a_script(tmp_path, monkeypatch):
    """The reported failure, end to end: save_state() under python -c."""
    _no_script_main(monkeypatch)
    monkeypatch.chdir(tmp_path)
    d = _initialized()
    d.save_state()
    assert list(Path(tmp_path, "pydex_result").rglob("state.pkl"))
