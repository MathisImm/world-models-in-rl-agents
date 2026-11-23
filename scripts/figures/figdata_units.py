"""Shared machinery of the figure-data scripts (figdata_act1/2/3.py, 22 Nov 2026): outputs that can be rebuilt one at a
time, with bootstrap draws that depend only on what is computed, not on the order or on what else is built.

Until 22 Nov each script drew every interval from one generator in sequence, so changing one panel meant recomputing
everything before it (about an hour for Act 2) to keep the other files' draws. Now a script declares its outputs (one
CSV each) and the units they are made of. A unit is one analysis call on one run (e.g. the path fade on the shards of
one network), named by a key; its generator is seeded from that key (unit_rng), so its intervals are the same whichever
outputs are built, in whichever order, on however many workers. A unit that several outputs use is computed once per
invocation. Point estimates do not depend on any generator.

Command line, shared by the three scripts:

  --results <paper results>  --out-dir <dir>
  --all | --only a,b         build every output, or the named ones (the files of the others are left as they are)
  --workers N                units in parallel processes (1: serial; the results do not depend on N)
"""
import argparse
import concurrent.futures
import hashlib
import multiprocessing
import os
import time

import numpy as np


def unit_rng(key):
    """A generator seeded from a unit's key: the same key gives the same draws in any process and any order."""
    digest = hashlib.sha256(repr(key).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class Unit:
    """One analysis call: fn(rng=unit_rng(key), **kwargs), a top-level function returning a DataFrame."""

    def __init__(self, key, fn, **kwargs):
        if not isinstance(key, tuple) or not key:
            raise ValueError(f"a unit key is a non-empty tuple, got {key!r}")
        self.key, self.fn, self.kwargs = key, fn, kwargs

    def same(self, other):
        return self.fn is other.fn and repr(sorted(self.kwargs.items())) == repr(sorted(other.kwargs.items()))


def _run(unit):
    return unit.key, unit.fn(rng=unit_rng(unit.key), **unit.kwargs)


_TODO = []   # the units of the running compute(): forked workers inherit it and receive only indices


def _run_index(i):
    return _run(_TODO[i])


def compute(units, workers):
    """{key: result} for every unit, each computed once; two units with one key must be the same call."""
    unique = {}
    for u in units:
        if u.key in unique:
            if not unique[u.key].same(u):
                raise ValueError(f"two different units share the key {u.key!r}")
            continue
        unique[u.key] = u
    todo = list(unique.values())
    if workers < 1:
        raise ValueError(f"--workers must be at least 1, got {workers}")
    start = time.time()
    if workers == 1 or len(todo) <= 1:
        out = dict(_run(u) for u in todo)
    else:
        _TODO[:] = todo   # forked workers inherit the units, so no function has to be pickled
        context = multiprocessing.get_context("fork")
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                out = dict(pool.map(_run_index, range(len(todo))))
        finally:
            _TODO.clear()
    print(f"{len(todo)} units in {time.time() - start:.0f} s on {workers} worker(s)", flush=True)
    return out


def parse_args(doc, argv=None):
    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true", help="build every output")
    which.add_argument("--only", help="comma-separated outputs to build (file names without .csv)")
    ap.add_argument("--workers", type=int, required=True, help="parallel processes for the units (1: serial)")
    return ap.parse_args(argv)


def build(outputs, args):
    """outputs: {name: (units, combine)}; units is a list of Unit, combine(results) returns the output's DataFrame.
    Builds the requested outputs and writes <out-dir>/<name>.csv for each."""
    names = list(outputs) if args.all else [n.strip() for n in args.only.split(",") if n.strip()]
    unknown = [n for n in names if n not in outputs]
    if unknown or not names:
        raise SystemExit(f"unknown outputs {unknown} (known: {', '.join(outputs)})" if unknown else "no output named")
    os.makedirs(args.out_dir, exist_ok=True)
    results = compute([u for n in names for u in outputs[n][0]], args.workers)
    for n in names:
        units, combine = outputs[n]
        frame = combine({u.key: results[u.key] for u in units})
        frame.to_csv(os.path.join(args.out_dir, f"{n}.csv"), index=False)
        print(f"wrote {n}.csv ({len(frame)} rows)", flush=True)
