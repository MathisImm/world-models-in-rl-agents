"""Check every number the paper wraps as \\claim{key}{text} against the collected results.

    check_claims.py --results <results folder> --claims paper/claims.csv
    check_claims.py --results <results folder> --tex <main.tex> [<supplement_body.tex> ...] [--list]
                    [--write-claims <claims.csv>]

--claims reads the claims from a list (document, section, key, text as printed; paper/claims.csv lists the paper's),
--tex from the manuscript's LaTeX sources; --write-claims writes that list from the sources, only if every claim
matches. For each claim: the key must be in claims.CLAIMS; its function computes the numbers
from the results; the numbers in the typed text (signs as -, $-$ or a Unicode minus; thousands as 2{,}000 or 2,000;
"k of n", ranges "a--b" or "a to b") must equal the computed ones rounded half-up to the decimals typed, compared as
sorted lists. Exits non-zero on any mismatch, unknown key or failing computation, so it can gate a build. Also reports,
per file, the decimal numbers outside \\claim in the Results (main.tex) and Supplementary Results (supplements.tex)
sections - the numbers not yet checked - so coverage is visible; --list prints them (--tex only).
"""
import csv
import argparse
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HEADING = re.compile(r"\\(section|subsection)\*?\{((?:[^{}]|\{[^{}]*\})*)\}")
DOCUMENTS = {"main.tex": "main", "supplement_body.tex": "supplement", "supplements.tex": "supplement"}
PLAIN = [("$-$", "\u2212"), ("--", "\u2013"), ("{,}", ","), ("\\,", "\u2009"), ("\\%", "%"), ("~", " ")]
LIST_COLUMNS = ["document", "section", "key", "text"]
CLAIM = re.compile(r"\\claim\{([^{}]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}")
NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:,\d{3})*(?:\.\d+)?)")
SECTIONS = {"main.tex": (r"\section{Results}", r"\section{Discussion}"),
            "supplements.tex": (r"\section{Supplementary Results}", r"\section*{"),
            "supplement_body.tex": (r"\section{Supplementary Results}", r"\section{Supplementary Methods}")}


def _claims():
    spec = importlib.util.spec_from_file_location("claims", os.path.join(HERE, "claims.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WORDS = {"no": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12}


def numbers(text):
    """The numbers of a claim's text, as (value, decimals): LaTeX minus signs and thousands braces normalised, number
    words (no and none as 0, one to twelve) read as numbers."""
    t = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: str(WORDS[m.group(1).lower()]), text, flags=re.I)
    t = t.replace("$-$", "-").replace("\u2212", "-").replace("{,}", ",").replace("--", " ").replace("\u2013", " ")
    t = t.replace("\u2009", " ")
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


def plain(text):
    """A claim's LaTeX text as printed (minus sign, en dash, thousands comma, thin space, percent); other LaTeX stops."""
    for old, new in PLAIN:
        text = text.replace(old, new)
    if "\\" in text or "$" in text or "{" in text:
        raise ValueError(f"claim text {text!r}: LaTeX without a plain form")
    return text


def heading(text):
    text = re.sub(r"\\[A-Za-z]+\*?\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", text)
    return re.sub(r"\\[A-Za-z]+\*?|[{}]", "", text).replace("~", " ").strip()


def tex_claims(path):
    """(location, document or None for a file that is no manuscript source, section, key, LaTeX text) of every claim
    in a source, in order."""
    source = open(path).read()
    name = os.path.basename(path)
    heads = [(m.start(), m.group(1), heading(m.group(2))) for m in HEADING.finditer(source)]
    out = []
    for m in CLAIM.finditer(source):
        section = subsection = ""
        for pos, level, title in heads:
            if pos > m.start():
                break
            if level == "section":
                section, subsection = title, ""
            else:
                subsection = title
        line = source[:m.start()].count("\n") + 1
        out.append((f"{name}:{line}", DOCUMENTS.get(name), " > ".join(t for t in (section, subsection) if t),
                    m.group(1), m.group(2)))
    return source, out


def list_claims(path):
    """(location, document, section, key, text) of every row of a claims list."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != LIST_COLUMNS:
            raise ValueError(f"{path}: columns {reader.fieldnames}, expected {LIST_COLUMNS}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no claims")
    return [(f"{os.path.basename(path)}:{i}", r["document"], r["section"], r["key"], r["text"])
            for i, r in enumerate(rows, 2)]


def unwrapped(source, name):
    """Decimal numbers of the Results section outside \\claim, with their line numbers."""
    start, end = SECTIONS.get(name, (None, None))
    # claims are removed from the whole text first: a claim broken across lines would otherwise leave its tail behind;
    # each keeps its line breaks, so line numbers stay those of the file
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
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--claims", help="a claims list (document, section, key, text), e.g. paper/claims.csv")
    src.add_argument("--tex", nargs="+", help="the manuscript's LaTeX sources")
    ap.add_argument("--write-claims", default=None, help="with --tex: write the claims list here if every claim matches")
    ap.add_argument("--list", action="store_true", help="print every unwrapped decimal number (--tex only)")
    ap.add_argument("--only", default=None, help="regular expression: compute only the claims whose key matches (every"
                    " key is still checked to be registered); the full check runs without it")
    args = ap.parse_args(argv)
    if args.write_claims and not args.tex:
        ap.error("--write-claims needs --tex")
    if args.write_claims and args.only:
        ap.error("--write-claims needs the full check (no --only)")
    module = _claims()
    registry = module.CLAIMS
    only = re.compile(args.only) if args.only else None
    failures, checked, skipped, used, memo, rows = [], 0, 0, set(), {}, []
    if args.claims:
        claims = list_claims(args.claims)
        print(f"{os.path.basename(args.claims)}: {len(claims)} claims")
        groups = [claims]
    else:
        groups = []
        for path in args.tex:
            source, claims = tex_claims(path)
            name = os.path.basename(path)
            loose = unwrapped(source, name)
            print(f"{name}: {len(claims)} claims; {len(loose)} decimal numbers in the results sections not yet wrapped")
            if args.list:
                for i, n in loose:
                    print(f"  {name}:{i} {n}")
            groups.append(claims)
    for claims in groups:
        for where, document, section, key, text in claims:
            used.add(key)
            if args.write_claims:
                if document is None:
                    failures.append(f"{where} {key}: not in a manuscript source ({', '.join(DOCUMENTS)})")
                    continue
                try:
                    printed = plain(text)
                except ValueError as e:
                    failures.append(f"{where} {key}: {e}")
                    continue
                if numbers(printed) != numbers(text):
                    failures.append(f"{where} {key}: the printed text {printed!r} reads other numbers than {text!r}")
                    continue
                rows.append({"document": document, "section": section, "key": key, "text": printed})
            if key not in registry:
                failures.append(f"{where} {key}: not in claims.CLAIMS")
                continue
            if only and not only.search(key):
                skipped += 1
                continue
            try:
                if key not in memo:   # a key used twice is computed once
                    memo[key] = registry[key][2](args.results)
                computed = memo[key]
            except Exception as e:   # a failing computation is a failure of the check, with its reason
                failures.append(f"{where} {key}: computation failed: {e}")
                continue
            reason = check(text, computed)
            checked += 1
            if reason:
                failures.append(f"{where} {key} \"{text}\": {reason}")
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
    if args.write_claims:
        with open(args.write_claims, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LIST_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} claims written to {args.write_claims}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
