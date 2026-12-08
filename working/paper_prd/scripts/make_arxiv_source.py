#!/usr/bin/env python
"""The source package for arXiv and the journal: the manuscript without its comments and with only the macros it uses.

    python scripts/make_arxiv_source.py --out <new or empty directory> [--main main.tex]

main.tex carries source comments for the authors, and values/results_macros.tex carries one comment per macro with the
run it came from; neither belongs in a public source (REVIEW_4 S30). This script writes into --out:
    main.tex      the manuscript with every TeX comment removed and one \\input{macros} in place of the two of values/
    macros.tex    the definitions of the macros that main.tex uses (and those that these use), without comments
    main.bbl      the reference list as built
    refs.bib      copied
    figures/      the PDF of every figure that main.tex includes
It then builds both the package and the original and compares the text of the two PDFs: they must be identical. It also
lists words in the shipped .tex files that a reader should not meet (paths, run names, internal vocabulary), for a look.
It reads the paper directory and writes only into --out. Exit status 1 if the texts differ or a build fails.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TECTONIC = Path.home() / "bin" / "tectonic"
DEF = re.compile(r"^\\(?:newcommand|renewcommand|providecommand)\*?\{?\\([A-Za-z]+)\}?")
WORD = re.compile(r"\\([A-Za-z]+)")
LOOK = re.compile(r"/hildafs|realization_\d|\b(?:owner|audit|lane|seed|pipeline|rerun|oracle|planted|TODO|FIXME|EXPECTED|placeholder)\b",
                  re.I)


def strip_comments(text):
    """Remove TeX comments. A line that is only a comment disappears; a trailing comment leaves its % (which keeps the
    line end from becoming a space, as in the original). An escaped percent sign is text."""
    out = []
    for line in text.split("\n"):
        cut = None
        for m in re.finditer("%", line):
            i = m.start()
            n = 0
            while i - n - 1 >= 0 and line[i - n - 1] == "\\":
                n += 1
            if n % 2 == 0:
                cut = i
                break
        if cut is None:
            out.append(line)
        elif line[:cut].strip() == "":
            continue
        else:
            out.append(line[:cut] + "%")          # the text before the comment as it is: a space there is a space in print
    return "\n".join(out)


def macro_table(paths):
    """name -> the definition's lines (comments stripped), in file order; the first definition of a name wins for
    \\providecommand semantics (results_macros before fallback_macros)."""
    table, order = {}, []
    for p in paths:
        cur = None
        for line in strip_comments(p.read_text()).split("\n"):
            m = DEF.match(line)
            if m:
                cur = m.group(1)
                if cur in table:
                    cur = None
                    continue
                table[cur] = [line]
                order.append(cur)
            elif cur is not None and line.strip():
                table[cur].append(line)      # a definition that runs over several lines
            elif line.strip() and cur is None and not m:
                table.setdefault("__other__", []).append(line)
    return table, order


def used_closure(text, table):
    need, stack = set(), [w for w in WORD.findall(text) if w in table]
    while stack:
        w = stack.pop()
        if w in need:
            continue
        need.add(w)
        body = "\n".join(table[w])
        stack += [x for x in WORD.findall(body) if x in table and x not in need and x != w]
    return need


def build(directory, keep_bbl=False):
    r = subprocess.run([str(TECTONIC), "--keep-intermediates", "main.tex"], cwd=directory, capture_output=True, text=True)
    if r.returncode != 0 or not (directory / "main.pdf").exists():
        sys.exit(f"[fatal] the build in {directory} failed:\n{r.stderr[-2000:]}")
    txt = subprocess.run(["pdftotext", "-layout", "main.pdf", "-"], cwd=directory, capture_output=True, text=True).stdout
    for f in directory.iterdir():
        if f.suffix in (".aux", ".log", ".out", ".blg", ".pdf") or f.name.endswith("Notes.bib") or (f.suffix == ".bbl" and not keep_bbl):
            f.unlink()
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--main", default=str(HERE / "main.tex"))
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"[fatal] {out} is not empty")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    src = Path(a.main).read_text()

    inputs = re.findall(r"^\\input\{(values/[A-Za-z_]+)\}\s*$", src, flags=re.M)
    if inputs != ["values/results_macros", "values/fallback_macros"]:
        sys.exit(f"[fatal] expected the two \\input lines of values/, found {inputs}")
    table, order = macro_table([HERE / f"{i}.tex" for i in inputs])
    other = table.pop("__other__", [])          # lines that define no macro (colours): kept, and printed for a look
    body = strip_comments(src)
    need = used_closure(body, table)
    macros = "\n".join(other + ["\n".join(table[n]) for n in order if n in need]) + "\n"
    body = re.sub(r"^\\input\{values/results_macros\}%?\n", "\\\\input{macros}\n", body, flags=re.M)
    body = re.sub(r"^\\input\{values/fallback_macros\}%?\n", "", body, flags=re.M)
    (out / "main.tex").write_text(body)
    (out / "macros.tex").write_text(macros)
    shutil.copy(HERE / "refs.bib", out / "refs.bib")
    figs = sorted(set(re.findall(r"\\figslot\{([^}]+)\}", body)) | set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}#]+)\}", body)))
    missing = []
    for f in figs:
        p = HERE / "figures" / f"{Path(f).name}.pdf"
        if p.exists():
            shutil.copy(p, out / "figures" / p.name)
        else:
            missing.append(f)

    # the original, built in a temporary copy, against the package
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "values").mkdir()
        (t / "main.tex").write_text(src)
        for i in inputs:
            shutil.copy(HERE / f"{i}.tex", t / f"{i}.tex")
        shutil.copy(HERE / "refs.bib", t / "refs.bib")
        shutil.copytree(out / "figures", t / "figures")
        ref = build(t)
    new = build(out, keep_bbl=True)
    same = ref == new
    print(f"macros: {len(need)} of {len(order)} shipped; figures: {len(figs) - len(missing)} copied"
          + (f", NOT FOUND: {missing}" if missing else ""))
    print(f"lines of the macro files kept as they are: {other}")
    print(f"files: {sorted(p.name for p in out.iterdir())}; sizes: main.tex {len(body)} bytes, macros.tex {len(macros)} bytes")
    hits = []
    for name in ("main.tex", "macros.tex"):
        for k, line in enumerate((out / name).read_text().split("\n"), 1):
            for m in LOOK.finditer(line):
                # a hit inside a control word (a macro's name) is not reader-facing
                s = line[:m.start()]
                inside = re.search(r"\\[A-Za-z]*$", s) is not None
                hits.append((name, k, m.group(0), "macro name" if inside else "TEXT", line.strip()[:110]))
    text_hits = [h for h in hits if h[3] == "TEXT"]
    print(f"words to look at: {len(text_hits)} in text, {len(hits) - len(text_hits)} inside macro names")
    for h in text_hits:
        print("   %s:%d  %s  | %s" % (h[0], h[1], h[2], h[4]))
    print("rendered text of the package against the original:", "IDENTICAL" if same else "DIFFERENT")
    if not same:
        a_, b_ = ref.split("\n"), new.split("\n")
        n = sum(1 for x, y in zip(a_, b_) if x != y) + abs(len(a_) - len(b_))
        print(f"   {n} lines differ; first: ", next(((x, y) for x, y in zip(a_, b_) if x != y), None))
    sys.exit(0 if same and not missing else 1)


if __name__ == "__main__":
    main()
