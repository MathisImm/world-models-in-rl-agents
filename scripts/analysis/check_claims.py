"""Check every number the paper wraps as \\claim{key}{text} against the collected results.

    check_claims.py --results <Paper/paper_results> --tex <main.tex> [<supplements.tex> ...] [--tree <progress.json>]
                    [--list]

For each \\claim{key}{text} in the given files: the key must be in claims.CLAIMS; its function computes the numbers
from the results; the numbers in the typed text (signs as -, $-$ or a Unicode minus; thousands as 2{,}000 or 2,000;
"k of n", ranges "a--b" or "a to b") must equal the computed ones rounded half-up to the decimals typed, compared as
sorted lists. Exits non-zero on any mismatch, unknown key or failing computation, so it can gate a build. Also reports,
per file, the decimal numbers outside \\claim in the Results (main.tex) and Supplementary Results (supplements.tex)
sections - the numbers not yet checked - so coverage is visible; --list prints them. --tree: every claim must map to a
node of the results tree (claims.TREE) that the tree has; the claims are counted per node. (2026-10-13; the user's choice of
"checked claims" over generated numbers: the text stays readable, the check catches drift.)
"""
import argparse
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CLAIM = re.compile(r"\\claim\{([^{}]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}")
NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:,\d{3})*(?:\.\d+)?)")
SECTIONS = {"main.tex": (r"\section{Results}", r"\section{Discussion}"),
            "supplements.tex": (r"\section{Supplementary Results}", r"\section*{"),
            "supplement_body.tex": (r"\section{Supplementary Results}", None)}   # the supplement's content (13 Oct)


def _claims():
    spec = importlib.util.spec_from_file_location("claims", os.path.join(HERE, "claims.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12}


def numbers(text):
    """The numbers of a claim's text, as (value, decimals): LaTeX minus signs and thousands braces normalised, number
    words (one to twelve) read as numbers."""
    t = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: str(WORDS[m.group(1).lower()]), text, flags=re.I)
    t = t.replace("$-$", "-").replace("\u2212", "-").replace("{,}", ",").replace("--", " ")
    t = re.sub(r"\$[^$]*\$", " ", t)   # any other math (e.g. \alpha) carries no number of the claim
    t = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " ", t)   # a plain hyphen between numbers is a range, not a sign
    out = []
    for m in NUMBER.finditer(t):
        s = m.group(1).replace(",", "")
        out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
    return out


_nf_spec = importlib.util.spec_from_file_location("numfmt", os.path.join(HERE, "numfmt.py"))
nf = importlib.util.module_from_spec(_nf_spec)
_nf_spec.loader.exec_module(nf)   # the rounding rule the table generators print with


def rounded(value, places):
    return float(nf.rounded(value, places))


def check(text, computed):
    """None if the typed numbers match the computed ones, else the reason."""
    typed = numbers(text)
    if len(typed) != len(computed):
        return f"typed {len(typed)} numbers, the claim computes {len(computed)} ({computed})"
    want = sorted(v for v, _ in typed)
    # round each computed value to the decimals of the typed number it is compared with (sorted alignment)
    got = sorted(computed)
    places = [p for _, p in sorted(typed)]
    got = [rounded(g, p) for g, p in zip(got, places)]
    if any(abs(a - b) > 1e-9 for a, b in zip(want, got)):
        return f"typed {want}, computed {got} (unrounded {sorted(computed)})"
    return None


def unwrapped(source, name):
    """Decimal numbers of the Results section outside \\claim, with their line numbers."""
    start, end = SECTIONS.get(name, (None, None))
    # claims are removed from the whole text first: a claim broken across lines would otherwise leave its tail behind;
    # each keeps its line breaks, so line numbers stay those of the file (15 Oct)
    lines = CLAIM.sub(lambda m: "\n" * m.group(0).count("\n"), source).splitlines()
    inside, out = start is None, []
    for i, line in enumerate(lines, 1):
        if start and line.startswith(start):
            inside = True
        elif end and inside and line.startswith(end) and i > 1:
            inside = False
        if not inside or line.lstrip().startswith("%"):
            continue
        bare = re.sub(r"\\(ref|label|cite\w*|includegraphics|input)\{[^}]*\}", "", line)
        for m in re.finditer(r"(?<![\w.{])\d+\.\d+", bare):
            out.append((i, m.group(0)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--tex", nargs="+", required=True)
    ap.add_argument("--list", action="store_true", help="print every unwrapped decimal number")
    ap.add_argument("--only", default=None, help="regular expression: compute only the claims whose key matches (every"
                    " key is still checked to be registered); the full check runs without it")
    ap.add_argument("--tree", default=None, help="the results tree (progress.json): every claim must have a node there")
    args = ap.parse_args(argv)
    module = _claims()
    registry = module.CLAIMS
    nodes = None
    if args.tree:
        import json
        def walk(n):
            yield n
            for c in n.get("children", []):
                yield from walk(c)
        nodes = {n["id"] for root in json.load(open(args.tree))["nodes"] for n in walk(root) if "id" in n}
    only = re.compile(args.only) if args.only else None
    failures, checked, skipped, used, memo = [], 0, 0, set(), {}
    for path in args.tex:
        source = open(path).read()
        name = os.path.basename(path)
        for m in CLAIM.finditer(source):
            key, text = m.group(1), m.group(2)
            line = source[:m.start()].count("\n") + 1
            used.add(key)
            if key not in registry:
                failures.append(f"{name}:{line} {key}: not in claims.CLAIMS")
                continue
            if only and not only.search(key):
                skipped += 1
                continue
            try:
                if key not in memo:   # a key used twice is computed once
                    memo[key] = registry[key][2](args.results)
                computed = memo[key]
            except Exception as e:   # a failing computation is a failure of the check, with its reason
                failures.append(f"{name}:{line} {key}: computation failed: {e}")
                continue
            reason = check(text, computed)
            if nodes is not None:
                node = module.tree_node(key)
                if node is None or node not in nodes:
                    reason = (reason + "; " if reason else "") + f"no results-tree node ({node!r})"
            checked += 1
            if reason:
                failures.append(f"{name}:{line} {key} \"{text}\": {reason}")
        loose = unwrapped(source, name)
        print(f"{name}: {sum(1 for _ in CLAIM.finditer(source))} claims; {len(loose)} decimal numbers in the results "
              f"sections not yet wrapped")
        if args.list:
            for i, n in loose:
                print(f"  {name}:{i} {n}")
    unused = sorted(set(registry) - used)
    if unused:
        print(f"registry keys not used in the text: {', '.join(unused)}")
    if failures:
        print(f"\n{len(failures)} of {checked + len(failures)} claims FAIL:")
        print("\n".join(f"  {f}" for f in failures))
        return 1
    if only:
        if not checked:
            print(f"--only {args.only!r} matches no claim in the text")
            return 1
        print(f"all {checked} claims matching {args.only!r} match the results ({skipped} others not computed: "
              f"a partial check)")
        return 0
    print(f"all {checked} claims match the results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
