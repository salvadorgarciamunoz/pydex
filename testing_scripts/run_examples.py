"""
Run every pydex example once and report what happened.

CI does not run the examples, so this is the only check that they still work.
For each example it records the outcome, the runtime, pydex's own warnings,
and any number quoted in the example's docstring that its output never prints
-- the usual sign of a stale docstring.

What counts as an example
    * Runner: a script in examples/ that no other example imports.
    * Model self-check: a module other examples import that also has its own
      ``if __name__ == "__main__":`` block (a validation, say).
    * Notebook: every .ipynb in examples/ (checkpoints skipped).

Each run happens in its own scratch directory OUTSIDE the repository, so no
figure or result folder lands in the working tree. Scripts are run by absolute
path; examples find their sibling modules through __file__, so one that only
works from its own folder shows up as a failure -- a finding, not a fault of
this script. Notebooks are copied to scratch with their folder and executed
there with nbconvert; the committed notebooks are never touched.

Usage, from the repository root
    python testing_scripts/run_examples.py [--repo /path/to/pydex] [--timeout 1800]
                           [--only PATTERN] [--skip-notebooks]
                           [--skip-self-checks] [--out DIR]

Output: DIR/report.md, DIR/report.json and one log per example.
"""
import argparse
import ast
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

# ── what to look for in the output ──────────────────────────────────────────
PYDEX_WARNINGS = {
    "deprecation": [r"is deprecated and will be removed in pydex"],
    "convergence": [r"stopped without converging", r"(?<!not )stopped short",
                           r"no start converged", r"did not converge"],
    "extrapolation": [r"reaches outside the candidates",
                      r"wider than the candidate grid"],
    "other pydex RuntimeWarning": [r"designer\.py:\d+: RuntimeWarning"],
}
INFO_PATTERNS = {
    "error_cov defaulted": r"because the error_cov is not given",
}
# Quoted constants, not results: never expected in an example's output.
IGNORED_NUMBERS = {"273.15"}
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?|(?<![\w.])[-+]?\d+[eE][-+]?\d+")


def classify(repo):
    """Runners, model self-checks and notebooks, as described above."""
    ex = repo / "examples"
    pys = sorted(p for p in ex.rglob("*.py") if ".ipynb_checkpoints" not in p.parts)
    stems = {p: p.stem for p in pys}
    imported = set()
    for p in pys:
        src = p.read_text(errors="replace")
        for q, stem in stems.items():
            if q != p and re.search(rf"^\s*(from|import)\s+{re.escape(stem)}\b", src, re.M):
                imported.add(q)
    runners = [p for p in pys if p not in imported]
    self_checks = [p for p in pys if p in imported and
                   re.search(r"__name__\s*==\s*['\"]__main__['\"]", p.read_text(errors="replace"))]
    notebooks = sorted(p for p in ex.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
    return runners, self_checks, notebooks


def docstring_numbers(path):
    """Numbers of four or more significant figures quoted in the docstring."""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(errors="replace"))) or ""
    except SyntaxError:
        return []
    out = []
    for m in NUMBER.finditer(doc):
        tok = m.group(0)
        if doc[m.end():m.end() + 1] == "/" or tok in IGNORED_NUMBERS:   # a DOI, or a constant
            continue
        digits = re.sub(r"[eE].*", "", tok).replace("-", "").replace("+", "").replace(".", "").lstrip("0")
        if len(digits) >= 4:
            out.append(tok)
    return sorted(set(out), key=lambda t: doc.find(t))


def seen_in_output(token, log_numbers):
    """Is a docstring number printed, at the docstring's own precision?"""
    try:
        target = float(token)
    except ValueError:
        return True
    if "e" in token.lower():
        return any(v != 0 and abs(v - target) <= 1e-3 * abs(target) for v in log_numbers)
    decimals = len(token.split(".")[1]) if "." in token else 0
    return any(round(v, decimals) == round(target, decimals) for v in log_numbers)


def scan(text):
    found = {}
    for kind, pats in PYDEX_WARNINGS.items():
        lines = [l.strip() for l in text.splitlines() if any(re.search(p, l) for p in pats)]
        if lines:
            found[kind] = sorted(set(lines))[:5]
    info = {k: len(re.findall(p, text)) for k, p in INFO_PATTERNS.items()}
    return found, info


def outcome(code, timed_out, text):
    if timed_out:
        return "TIMEOUT"
    if code == 0:
        return "OK"
    m = re.findall(r"ModuleNotFoundError: No module named '([^']+)'", text)
    if m:
        return f"MISSING DEPENDENCY ({m[-1]})"
    return "FAILED"


def last_error(text):
    errs = [l.strip() for l in text.splitlines()
            if re.match(r"\s*\w+(Error|Exception)\b.*:", l)]
    return errs[-1][:200] if errs else ""


def run_script(path, scratch, timeout, env):
    scratch.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, "-u", str(path)], cwd=scratch, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=timeout)
        return proc.returncode, False, proc.stdout, time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return None, True, out, time.time() - t0


def run_notebook(path, scratch, timeout, env):
    if shutil.which("jupyter") is None:
        return None, False, "jupyter not available: notebook not run", 0.0
    work = scratch / path.parent.name
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(path.parent, work, ignore=shutil.ignore_patterns(".ipynb_checkpoints"))
    nb = work / path.name
    t0 = time.time()
    try:
        proc = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute",
                               f"--ExecutePreprocessor.timeout={timeout}",
                               "--output", nb.stem + "_executed", str(nb)],
                              cwd=work, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=timeout + 60)
        text = proc.stdout
        executed = work / (nb.stem + "_executed.ipynb")
        if executed.exists():
            cells = json.loads(executed.read_text()).get("cells", [])
            for c in cells:
                for o in c.get("outputs", []):
                    t = o.get("text") or "".join(o.get("traceback", []) or [])
                    text += "\n" + ("".join(t) if isinstance(t, list) else t)
                    data = o.get("data", {}).get("text/plain")
                    if data:
                        text += "\n" + ("".join(data) if isinstance(data, list) else data)
        return proc.returncode, False, text, time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return None, True, out, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    here = pathlib.Path(__file__).resolve().parent.parent
    ap.add_argument("--repo", type=pathlib.Path,
                    default=here if (here / "examples").is_dir() else pathlib.Path.cwd())
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per example")
    ap.add_argument("--only", default=None, help="run only paths containing this text")
    ap.add_argument("--skip-notebooks", action="store_true")
    ap.add_argument("--skip-self-checks", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()
    repo = a.repo.resolve()
    if not (repo / "examples").is_dir():
        sys.exit(f"{repo} has no examples/ folder; pass --repo")
    out = a.out or pathlib.Path(f"/tmp/pydex_examples_{dt.datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="default")

    runners, self_checks, notebooks = classify(repo)
    plan = [("runner", p) for p in runners]
    if not a.skip_self_checks:
        plan += [("self-check", p) for p in self_checks]
    if not a.skip_notebooks:
        plan += [("notebook", p) for p in notebooks]
    if a.only:
        plan = [(k, p) for k, p in plan if a.only in str(p)]

    print(f"{len(plan)} to run -> {out}", flush=True)
    results = []
    for i, (kind, path) in enumerate(plan, 1):
        rel = str(path.relative_to(repo))
        scratch = out / "scratch" / re.sub(r"[^\w.-]", "_", rel)
        print(f"[{i}/{len(plan)}] {kind:10} {rel} ...", end="", flush=True)
        runner = run_notebook if kind == "notebook" else run_script
        code, timed_out, text, secs = runner(path, scratch, a.timeout, env)
        status = ("NOT RUN (no jupyter)" if code is None and not timed_out and kind == "notebook"
                  and "jupyter not available" in text else outcome(code, timed_out, text))
        logname = re.sub(r"[^\w.-]", "_", rel) + ".log"
        (out / logname).write_text(text)
        warnings_found, info = scan(text)
        doc_nums = docstring_numbers(path) if kind != "notebook" else []
        log_numbers = [float(t) for t in NUMBER.findall(text) if t not in ("+", "-")]
        unseen = [t for t in doc_nums if not seen_in_output(t, log_numbers)] if status == "OK" else []
        results.append(dict(example=rel, kind=kind, status=status, seconds=round(secs, 1),
                            error=last_error(text) if status not in ("OK",) else "",
                            pydex_warnings=warnings_found, info=info,
                            docstring_numbers=len(doc_nums),
                            docstring_numbers_not_seen=unseen, log=logname))
        print(f" {status} ({secs:.0f} s)", flush=True)

    (out / "report.json").write_text(json.dumps(results, indent=1))
    ok = sum(r["status"] == "OK" for r in results)
    lines = [f"# pydex examples sweep — {dt.datetime.now():%Y-%m-%d %H:%M}", "",
             f"Repository `{repo}`, timeout {a.timeout} s. "
             f"**{ok} of {len(results)} OK.**", "",
             "| example | kind | status | time (s) | pydex warnings | docstring numbers not seen |",
             "|---|---|---|---|---|---|"]
    for r in results:
        w = "; ".join(f"{k} ({len(v)})" for k, v in r["pydex_warnings"].items()) or "—"
        unseen = ", ".join(r["docstring_numbers_not_seen"][:6]) or "—"
        if len(r["docstring_numbers_not_seen"]) > 6:
            unseen += f" … (+{len(r['docstring_numbers_not_seen']) - 6})"
        lines.append(f"| `{r['example']}` | {r['kind']} | {r['status']} | {r['seconds']} | {w} | {unseen} |")
    lines += ["", "## Details", ""]
    for r in results:
        if r["status"] != "OK" or r["pydex_warnings"] or r["docstring_numbers_not_seen"]:
            lines.append(f"### `{r['example']}` — {r['status']}")
            if r["error"]:
                lines.append(f"- last error: `{r['error']}`")
            for k, v in r["pydex_warnings"].items():
                lines.append(f"- {k}:")
                lines += [f"  - `{x[:180]}`" for x in v]
            if r["docstring_numbers_not_seen"]:
                lines.append(f"- docstring numbers not found in the output (review — some may be "
                             f"inputs or literature values): {', '.join(r['docstring_numbers_not_seen'])}")
            lines.append(f"- log: `{r['log']}`")
            lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    print(f"\n{ok} of {len(results)} OK. Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
