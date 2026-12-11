"""
The stability page says exactly what the code does.

docs/source/stability.rst lists the experimental features, the deprecations
due in 1.0, the criterion names and the supported Python. Each list here is
compared with its source of truth -- the lists the label and deprecation tests
enforce, the engine's criterion-name table, pyproject.toml -- so the page
cannot drift from the code.
"""
import pathlib
import re

from test_experimental_labels import EXPERIMENTAL, Designer
from test_removed_and_deprecated import DEPRECATED, MADE_PRIVATE

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "source" / "stability.rst").read_text()


def _section(title):
    m = re.search(rf"^{re.escape(title)}\n-+\n(.*?)(?=^\S[^\n]*\n-+\n|\Z)", PAGE, re.S | re.M)
    assert m, f"no section {title!r} on the stability page"
    return m.group(1)


def _names(text):
    return set(re.findall(r"``([a-z_][a-z0-9_]*)``", text))


def test_the_experimental_list_matches_the_labelled_features():
    assert _names(_section("Experimental")) == set(EXPERIMENTAL) | {"pvars", "beta"}


def test_the_removed_list_matches_what_was_removed():
    removed = _section("Deprecation").split("Removed in 1.0, after warning through 0.11:")[1]
    assert _names(removed) == set(DEPRECATED) | set(MADE_PRIVATE)
    assert not any(hasattr(Designer, n) for n in _names(removed))


def test_the_page_says_nothing_is_deprecated():
    assert "Nothing is deprecated at present." in _section("Deprecation")


def test_the_criterion_names_match_the_engine():
    listed = set(re.findall(r'``"([A-Za-z]+-optimal)"``', _section("What is stable")))
    engine = {(k.upper() if len(k) == 1 else k.capitalize()) + "-optimal"
              for k in Designer._CRITERION_NAMES}
    assert listed == engine


def test_the_python_floor_matches_pyproject():
    floor = re.search(r'requires-python\s*=\s*">=\s*([0-9.]+)"',
                      (ROOT / "pyproject.toml").read_text()).group(1)
    assert f"Python {floor} and later" in PAGE


def test_the_page_is_in_the_table_of_contents():
    index = (ROOT / "docs" / "source" / "index.rst").read_text()
    assert re.search(r"^\s+stability\s*$", index, re.M)
