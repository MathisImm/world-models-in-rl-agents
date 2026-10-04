"""Is the swap effect about the remembered water, or about another direction the transplanted state carries?

    direction_confounds.py <swap csv> [<swap csv> ...] [--steps 4] [--outcome water|home]

A swap transplants every direction the recurrent state holds, and several are correlated with the remembered water:
the recent heading (already matched and controlled), where the agent was 8 and 16 steps ago - it walks away from
water after drinking and towards it when thirsty - and where it started. Need does not separate them either, since
path direction flips sign with thirst just as water direction does.

Controls, all on the same events (heading relative to the recipient's own water after --steps steps):

  1. **joint regression**: the outcome on 1 - cos of the angle between recipient and donor for every direction at
     once (water, heading, path 8, path 16, spawn). If the water coefficient keeps its size and interval, the effect
     is carried by the water memory rather than by a correlated direction;
  2. **decorrelation by age of the memory**: water seen long ago lies in a direction unrelated to the recent path.
     Events are stratified by the older of the two agents' water sightings; if the water coefficient holds where the
     water and path angles are uncorrelated, path memory cannot be what drives it;
  3. **drinking sites** (swap CSVs that log them): agents on dense structured maps keep returning to one home water,
     which is not always the nearest remembered one. The recipient-donor mismatch of the home water (most drinking
     bouts so far) joins the fit on the events where both agents have drunk ("drink sites" sample; the fits on all
     events are unchanged), also in the stratum where both agents' home water lies at least 90 degrees from their
     nearest remembered water (at sampled states the home is 90 degrees or more off in 14 % on m64 structured 63).
     If the effect is about the home, the home coefficient carries it. The last drink site is logged too but not
     fitted: it is the home cell in 86-93 % of sampled states. ``--outcome home`` scores the movement relative to the
     recipient's own home water instead of its nearest water. The stratum "both on a trip" keeps events where both
     agents are at least TRIP_DISTANCE (Chebyshev) from their home water, where returning needs memory.

  4. **landmarks** (swap CSVs from 2026-09-17 on): the directions to the map centre, to the centroid of the cells each
     agent has occupied and to its nearest remembered foliage, and the gap in steps since the last drink, join the fit
     on events where all are defined ("landmarks" sample), since a whole-state swap transfers them with the water.

Rows are grouped by need and, where logged, by the donor's need (cross-need swaps) and the interchange mode (subspace or
complement). Every coefficient carries a 95 % interval from resampling episodes, and the correlation of the water angle with the
others is reported so collinearity is visible.
"""
import argparse

import numpy as np
import pandas as pd

BASE_TERMS = {"water": (("own_dr", "own_dc"), ("injected_dr", "injected_dc")),
              "heading": (("heading_dr", "heading_dc"), ("donor_heading_dr", "donor_heading_dc")),
              "path8": (("past8_dr", "past8_dc"), ("donor_past8_dr", "donor_past8_dc")),
              "path16": (("past16_dr", "past16_dc"), ("donor_past16_dr", "donor_past16_dc")),
              "spawn": (("spawn_dr", "spawn_dc"), ("donor_spawn_dr", "donor_spawn_dc"))}
DRINK_TERMS = {"home": (("home_dr", "home_dc"), ("donor_home_dr", "donor_home_dc"))}  # last drink site: collinear
LANDMARK_TERMS = {"centre": (("centre_dr", "centre_dc"), ("donor_centre_dr", "donor_centre_dc")),
                  "explored": (("explored_dr", "explored_dc"), ("donor_explored_dr", "donor_explored_dc")),
                  "foliage": (("foliage_dr", "foliage_dc"), ("donor_foliage_dr", "donor_foliage_dc"))}
TERMS = {**BASE_TERMS, **DRINK_TERMS, **LANDMARK_TERMS}
OUTCOMES = {"water": ("own_dr", "own_dc"), "home": ("home_dr", "home_dc")}
AGE_BINS = ((0, 8), (9, 16), (17, 32), (33, 10 ** 6))
HOME_OFF = "home off water 90+"
TRIP_DISTANCE = 4
ON_TRIP = f"both on a trip ({TRIP_DISTANCE}+ from home)"
DRAWS = 800
MIN_EVENTS = 80


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.full_like(v, np.nan), where=n > 0)


def design(d, steps, outcome="water"):
    """Outcome and 1 - cos angle per term; the outcome is 0 for an agent that did not move and NaN where it is undefined
    (died, or no direction to score against); terms are NaN where a direction is undefined (too young, never drank)."""
    columns = list(OUTCOMES[outcome])
    if not set(columns) <= set(d.columns):
        raise SystemExit(f"--outcome {outcome} needs the columns {columns}")
    own = unit(d[columns].to_numpy(float))
    step = d[[f"dr_{steps}", f"dc_{steps}"]].to_numpy(float)
    moved = np.linalg.norm(step, axis=1) > 0
    y = np.where(moved, (np.nan_to_num(unit(step)) * own).sum(1), 0.0)
    y[np.isnan(step).any(1) | np.isnan(own).any(1)] = np.nan
    out = pd.DataFrame({"episode": d.episode.to_numpy(), "y": y})
    for name, (mine, theirs) in TERMS.items():
        if not set(mine + theirs) <= set(d.columns):
            continue
        a, b = unit(d[list(mine)].to_numpy(float)), unit(d[list(theirs)].to_numpy(float))
        out[name] = 1 - (a * b).sum(1)
    if {"since_drink", "donor_since_drink"} <= set(d.columns):
        out["since_drink_gap"] = np.abs(d.since_drink.to_numpy(float) - d.donor_since_drink.to_numpy(float)) / 16.0
    if {"water_recency", "donor_water_recency"} <= set(d.columns):
        out["memory_age"] = np.fmax(d.water_recency.to_numpy(float), d.donor_water_recency.to_numpy(float))
    if "home" in out.columns:
        cos = lambda first, second: (unit(d[list(first)].to_numpy(float)) * unit(d[list(second)].to_numpy(float))).sum(1)
        with np.errstate(invalid="ignore"):
            out["home_off_water"] = ((cos(BASE_TERMS["water"][0], DRINK_TERMS["home"][0]) <= 0)
                                     & (cos(BASE_TERMS["water"][1], DRINK_TERMS["home"][1]) <= 0))
        cheb = lambda cols: np.abs(d[list(cols)].to_numpy(float)).max(1)
        with np.errstate(invalid="ignore"):
            out["on_trip"] = ((cheb(DRINK_TERMS["home"][0]) >= TRIP_DISTANCE)
                              & (cheb(DRINK_TERMS["home"][1]) >= TRIP_DISTANCE))
    return out


def fit_terms(frame, terms, rng, draws=DRAWS):
    """OLS of y on the terms with an intercept; point estimates and episode-bootstrap intervals per coefficient."""
    X = np.column_stack([np.ones(len(frame))] + [frame[t].to_numpy() for t in terms])
    y = frame.y.to_numpy()
    solve = lambda w: np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    point = solve(np.ones(len(y)))
    unique, index = np.unique(frame.episode.to_numpy(), return_inverse=True)
    boots = np.array([solve(np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[index]
                            .astype(float)) for _ in range(draws)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ["intercept"] + list(terms)
    return {n: (float(p), float(l), float(h)) for n, p, l, h in zip(names, point, lo, hi)}


def _groups(d):
    """(label dict, sub-frame) per need, and per donor need and interchange mode where those are logged."""
    keys = ["need"] + [k for k in ("donor_need", "mode") if k in d.columns and d[k].notna().any()
                       and (d[k].astype(str) != "").any()]
    for values, sub in d.groupby(keys, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        yield dict(zip(keys, values)), sub


def summarise(d, steps, rng, outcome="water"):
    rows = []
    for label_values, part in _groups(d):
        frame = design(part, steps, outcome)
        base_terms = [t for t in BASE_TERMS if t in frame.columns]
        drink_terms = [t for t in DRINK_TERMS if t in frame.columns]
        landmark_terms = [t for t in LANDMARK_TERMS if t in frame.columns] + (
            ["since_drink_gap"] if "since_drink_gap" in frame.columns else [])
        samples = [("all events", base_terms, (("water only", ["water"]), ("all directions", base_terms)))]
        if drink_terms:
            samples.append(("drink sites", base_terms + drink_terms,
                            (("water only", ["water"]), ("all directions", base_terms),
                             ("with drink sites", base_terms + drink_terms))))
        if landmark_terms:
            full = base_terms + drink_terms + landmark_terms
            samples.append(("landmarks", full, (("water only", ["water"]), ("all directions", base_terms),
                                                ("with landmarks", full))))
        strata = [("all", np.ones(len(frame), bool), False)]
        if "memory_age" in frame.columns:
            strata += [(f"memory age {lo}-{hi if hi < 10 ** 6 else ''}",
                        ((frame.memory_age >= lo) & (frame.memory_age <= hi)).to_numpy(), False) for lo, hi in AGE_BINS]
        if "home_off_water" in frame.columns:
            strata.append((HOME_OFF, frame.home_off_water.to_numpy(), True))
            strata.append((ON_TRIP, frame.on_trip.to_numpy(), True))
        for label, mask, drink_sites_only in strata:
            for sample, needed, models in samples:
                if drink_sites_only and sample == "all events":
                    continue
                sub = frame[np.asarray(mask)].dropna(subset=["y"] + needed)
                if len(sub) < MIN_EVENTS:
                    continue
                base = {"run": d.run.iloc[0].replace("pilot_", "").replace("_s1", ""), "outcome": outcome, **label_values,
                        "stratum": label, "sample": sample, "events": len(sub), "episodes": int(sub.episode.nunique())}
                for other in needed[1:]:
                    base[f"corr_water_{other}"] = float(np.corrcoef(sub.water, sub[other])[0, 1])
                for model, used in models:
                    coefs = fit_terms(sub, used, rng)
                    rows.append({**base, "model": model,
                                 **{f"b_{t}": f"{coefs[t][0]:+.3f} [{coefs[t][1]:+.3f}, {coefs[t][2]:+.3f}]" for t in used}})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--outcome", choices=tuple(OUTCOMES), default="water",
                    help="score movement relative to the recipient's nearest remembered water or its home water")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    out = pd.DataFrame([r for p in args.csvs for r in summarise(pd.read_csv(p), args.steps, rng, args.outcome)])
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(out.round(3).fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
