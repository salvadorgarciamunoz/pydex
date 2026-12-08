"""
The examples use only pydex's public interface.

Examples are what users copy, so a private attribute in an example becomes a
private attribute in someone's script -- and a dependency on something pydex
never promised. This parses every example (scripts and notebook code cells)
and fails if code touches a name Designer defines privately. Comments and
docstrings do not count: a warning ABOUT a private name is allowed.
"""
import ast
import json
import warnings
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DESIGNER = ROOT / "pydex" / "core" / "designer.py"


def _private_designer_names():
    src = DESIGNER.read_text()
    names = set(re.findall(r"self\.(_[a-z]\w*)\s*=", src))
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Designer")
    names |= {n.name for n in cls.body
              if isinstance(n, ast.FunctionDef) and n.name.startswith("_")
              and not n.name.startswith("__")}
    return names


def _example_files(pattern):
    """Example files, skipping Jupyter's .ipynb_checkpoints autosave copies,
    which are not examples and are never committed."""
    return sorted(p for p in (ROOT / "examples").rglob(pattern)
                  if ".ipynb_checkpoints" not in p.parts)


def _example_sources():
    for path in _example_files("*.py"):
        yield path, path.read_text()
    for path in _example_files("*.ipynb"):
        cells = json.loads(path.read_text()).get("cells", [])
        code = []
        for cell in cells:
            if cell.get("cell_type") == "code":
                lines = cell.get("source", [])
                text = "".join(lines) if isinstance(lines, list) else lines
                # drop IPython magics and shell escapes, which are not Python
                code.append("\n".join(l for l in text.splitlines()
                                      if not l.lstrip().startswith(("%", "!"))))
        yield path, "\n\n".join(code)


PRIVATE = _private_designer_names()


def test_the_private_name_set_is_real():
    """Guard the guard: if this set were empty the main test could never fail."""
    assert {"_criterion_value", "_num_steps", "_prior_fim"} <= PRIVATE


@pytest.mark.parametrize("path, source", list(_example_sources()),
                         ids=lambda v: str(v.relative_to(ROOT)) if isinstance(v, pathlib.Path) else "")
def test_example_touches_no_private_designer_name(path, source):
    with warnings.catch_warnings():
        # a notebook cell may hold an invalid escape such as "\\q"; that is the
        # notebook's own defect, not this test's concern
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source, filename=str(path))
    hits = sorted({f"line {node.lineno}: .{node.attr}"
                   for node in ast.walk(tree)
                   if isinstance(node, ast.Attribute) and node.attr in PRIVATE
                   and not (isinstance(node.value, ast.Name) and node.value.id == "self")})
    assert not hits, f"{path.relative_to(ROOT)} uses private Designer names: {hits}"
