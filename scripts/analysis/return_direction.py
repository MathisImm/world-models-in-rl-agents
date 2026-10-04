"""Is there a return state in the recurrent state, and is it more than thirst, a clock, the path or the heading?

    return_direction.py --episodes-dir <pool> --trips <..._excursions_trips.csv> --checkpoint <model.pt>
                        --config-path <cfg> --cells distance_water_age --split-seed 0 --draws 200 --seed 0 --out-dir <dir>

Stage 0 of the main-water return design (ledger: design-main-water.html), on recorded states only. The main water is
the water cell drunk from in the most bouts so far (drink_sites; "home" in behaviour.py and its trips file). Sampled
states that fall inside a *returned* trip are labelled outbound (start < age < apex) or inbound (apex < age < end);
the trip's main water is fixed at its start, so it is something the agent could know.

The return direction is a difference of means, inbound minus outbound, averaged over cells matched on Manhattan
distance to the main water, water level and age (weights n_in n_out / (n_in + n_out)), estimated on train maps.
Trip length and time since leaving are not matched: the first is an outcome, the second may be the mechanism.
--cells distance_water_age_heading adds the absolute heading of the last 4 steps to the cells: where trips run along
one axis (m96 structured), heading does not cancel across trips and the vector picks up a fixed move direction. Scores
are the projection onto the discriminant Sigma^-1 v; lengths are in standard deviations of the states (Mahalanobis).

  1. separation   - inbound against outbound AUC on test maps within matched cells, for c, h and c with the axis of
                    a time-since-leaving read-out projected out; episode-bootstrap intervals
  2. identity     - the share of v (whitened) along the write axes (Sigma W) of read-outs of water level, time since
                    leaving, the 8-step path offset, nearest water and the main-water offset, and for h the move
                    head's rows; AUC within each absolute-heading bin (last 4 steps)
  3. timing       - mean score against time to the apex, by trip-length tercile; on outbound states the partial
                    correlation of the score with time to the apex and with time since leaving, net of the cells
  4. read by head - on outbound test states, h + k v_h (k = +-0.5, 1, 2 sd): change in move mass toward the main water,
                    against random directions of the same Mahalanobis length
  5. location arm - near the apex (-8 .. 0), the share of states whose main-water offset and 8-step path offset are far
                    from collinear (|cos| < 0.5), and the main-water read-out's error there

Writes results.csv (one row per number) and vectors.npz (v for c, h and c without time out, with the covariances).
"""
import argparse
import os

import numpy as np
import pandas as pd
import yaml

from rlmt_repro.collection.intervene import MOVES
from rlmt_repro.probing.episode_data import load_records
from rlmt_repro.probing.episode_probes import code_version, splits_of
from rlmt_repro.probing.linear_readout import fit_ridge, state_covariance, targets_of
from rlmt_repro.probing.steer_logits import distribution, mass_toward, move_head, move_mask

DIST_BINS = ((0, 3), (4, 6), (7, 10), (11, 10 ** 6))
WATER_BINS = ((0, 33), (34, 66), (67, 100))
AGE_BINS = ((0, 63), (64, 127), (128, 255), (256, 10 ** 6))
MIN_CELL = 20          # records per leg before a cell enters the difference of means (train) or the AUC (test: 10)
HEADING_STEPS = 4
DOSES = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
TAU = 16               # time-to-apex window of the timing curves
NEAR_APEX = (-8, 0)


def _bin(value, bins):
    for k, (lo, hi) in enumerate(bins):
        if lo <= value <= hi:
            return k
    raise ValueError(f"{value} outside every bin {bins}")


CELLS = ("distance_water_age", "distance_water_age_heading")


def label_trip_states(records, trips, cells):
    """DataFrame of the records inside returned trips: index into records, leg (1 inbound, 0 outbound), time to the
    apex, time since leaving, trip length, main-water cell, distance to it, water level, age and heading bin."""
    returned = trips[trips.outcome == "returned"]
    by_life = {}
    for t in returned.itertuples():
        by_life.setdefault((int(t.episode), int(t.agent)), []).append(t)
    rows = []
    meta = records.meta
    for i in range(len(meta["age"])):
        e, a, age = int(meta["episode"][i]), int(meta["agent"][i]), int(meta["age"][i])
        for t in by_life.get((e, a), ()):
            if not t.start < age < t.end or age == t.apex:
                continue
            traj = records.trajectories[(e, a)].astype(np.int64)
            pos = traj[age]
            main = np.array([int(t.home_row), int(t.home_col)])
            move = pos - traj[max(age - HEADING_STEPS, 0)]
            heading = -1 if not move.any() else (0 if abs(move[0]) >= abs(move[1]) else 2) + int(
                (move[0] if abs(move[0]) >= abs(move[1]) else move[1]) > 0)
            rows.append({"record": i, "episode": e, "leg": int(age > t.apex), "tau": age - int(t.apex),
                         "since_start": age - int(t.start), "trip_len": int(t.end) - int(t.start),
                         "main_r": int(main[0]), "main_c": int(main[1]),
                         "dist": int(np.abs(main - pos).sum()), "water": int(records.vitals[(e, a)][age, 2]),
                         "age": age, "heading": heading, "split": meta["split"][i]})
            break
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("no sampled record falls inside a returned trip")
    if cells not in CELLS:
        raise ValueError(f"cells must be one of {CELLS}, got {cells!r}")
    d["cell"] = [(_bin(r.dist, DIST_BINS), _bin(r.water, WATER_BINS), _bin(r.age, AGE_BINS))
                 + ((r.heading,) if cells.endswith("heading") else ()) for r in d.itertuples()]
    return d


def matched_difference(x, leg, cell, min_cell=MIN_CELL):
    """Inbound minus outbound mean of x, averaged over cells with at least min_cell records per leg."""
    total, weight = np.zeros(x.shape[1]), 0.0
    for c in set(cell):
        m = np.array([cc == c for cc in cell])
        n_in, n_out = int((m & (leg == 1)).sum()), int((m & (leg == 0)).sum())
        if n_in < min_cell or n_out < min_cell:
            continue
        w = n_in * n_out / (n_in + n_out)
        total += w * (x[m & (leg == 1)].mean(0) - x[m & (leg == 0)].mean(0))
        weight += w
    if weight == 0:
        raise SystemExit(f"no cell has {min_cell} records on both legs")
    return total / weight


def mahalanobis_unit(v, cov):
    return v / np.sqrt(float(v @ np.linalg.solve(cov, v)))


def project_out(v, axes, cov):
    """v without its component along the span of `axes` (d, k), orthogonal in the metric Sigma^-1."""
    inv_a = np.linalg.solve(cov, axes)
    return v - axes @ np.linalg.solve(axes.T @ inv_a, inv_a.T @ v)


def whitened_share(v, axes, cov):
    """Share of v's squared Mahalanobis length that lies in the span of `axes` (d, k)."""
    chol = np.linalg.cholesky(cov)
    z, b = np.linalg.solve(chol, v), np.linalg.solve(chol, axes)
    proj = b @ np.linalg.lstsq(b, z, rcond=None)[0]
    return float(proj @ proj / (z @ z))


def weighted_auc(score, label, weight):
    """P(score of a label-1 record > score of a label-0 record), ties count half, records weighted."""
    order = np.argsort(score, kind="mergesort")
    s, y, w = score[order], label[order], weight[order]
    w1, w0 = np.where(y == 1, w, 0.0), np.where(y == 0, w, 0.0)
    if w1.sum() == 0 or w0.sum() == 0:
        return np.nan
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    below, total = 0.0, 0.0
    for a, n in zip(start, counts):
        g1, g0 = w1[a:a + n].sum(), w0[a:a + n].sum()
        total += g1 * (below + 0.5 * g0)
        below += g0
    return total / (w1.sum() * w0.sum())


def cell_auc(score, label, groups, weight, min_cell=10):
    """Within-group AUC averaged over groups with min_cell records per label, weighted n1 n0 / (n1 + n0)."""
    num, den = 0.0, 0.0
    for g in set(groups):
        m = np.array([gg == g for gg in groups])
        n1, n0 = int((m & (label == 1)).sum()), int((m & (label == 0)).sum())
        if n1 < min_cell or n0 < min_cell:
            continue
        auc = weighted_auc(score[m], label[m], weight[m])
        if np.isfinite(auc):
            k = n1 * n0 / (n1 + n0)
            num, den = num + k * auc, den + k
    return num / den if den else np.nan


def episode_weights(episodes, rng, draws):
    """Row 0 all ones (the point estimate), then `draws` episode-bootstrap multiplicities per record."""
    unique, index = np.unique(episodes, return_inverse=True)
    w = [np.ones(len(episodes))]
    for _ in range(draws):
        w.append(np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[index].astype(float))
    return w


def with_interval(fn, weights):
    values = np.array([fn(w) for w in weights])
    lo, hi = np.nanpercentile(values[1:], [2.5, 97.5]) if len(values) > 1 else (np.nan, np.nan)
    return float(values[0]), float(lo), float(hi)


def partial_r(y, x, z):
    """Correlation of y and x after both are regressed on [1, z]."""
    design = np.column_stack([np.ones(len(z)), z])
    res = lambda v: v - design @ np.linalg.lstsq(design, v, rcond=None)[0]
    ry, rx = res(y), res(x)
    return float(ry @ rx / np.sqrt((ry @ ry) * (rx @ rx)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--trips", required=True, help="<run>_excursions_trips.csv from probing/behaviour.py")
    ap.add_argument("--checkpoint", required=True, help="model_NNNNNN.pt the pool was collected from (move head)")
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--cells", choices=CELLS, required=True, help="what the difference of means is matched on")
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--draws", type=int, required=True, help="episode-bootstrap draws")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    if os.path.exists(os.path.join(args.out_dir, "results.csv")):
        raise SystemExit(f"{args.out_dir} already holds results; choose a new --out-dir")
    rng = np.random.default_rng(args.seed)
    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    records = load_records(args.episodes_dir, "sampled", args.split_seed)
    if records.vitals is None:
        raise SystemExit(f"{args.episodes_dir}: no vitals, so no drinking history")
    trips = pd.read_csv(args.trips)
    d = label_trip_states(records, trips, args.cells)
    pool = os.path.basename(os.path.dirname(os.path.normpath(args.episodes_dir)))
    rows = []

    def put(check, variant, stratum, value, lo=np.nan, hi=np.nan, n=np.nan):
        rows.append({"pool": pool, "check": check, "variant": variant, "stratum": stratum, "value": value,
                     "ci_low": lo, "ci_high": hi, "n": n})

    tr, te = d[d.split == "train"], d[d.split == "test"]
    for name, part in (("train", tr), ("test", te)):
        put("count", name, "outbound", int((part.leg == 0).sum()))
        put("count", name, "inbound", int((part.leg == 1).sum()))
    splits = splits_of(records.meta["split"])
    targets = targets_of(records, env["map_size"], env["map_center"], ("home_water",))

    # time since leaving, defined on trip records only
    since = np.zeros(len(records.meta["age"]))
    since_ok = np.zeros(len(since), dtype=bool)
    since[d.record.to_numpy()], since_ok[d.record.to_numpy()] = d.since_start.to_numpy(), True
    targets["since_leaving"] = (since[:, None], since_ok, "level")

    vectors, scores = {}, {}
    cells_tr, cells_te = list(tr.cell), list(te.cell)
    for state in ("c", "h"):
        x = records.inputs[state].astype(np.float64)
        cov = state_covariance(x, splits["train"])
        readouts = {}
        for name in ("water", "since_leaving", "past_offset_8", "nearest_water", "home_water"):
            y, mask, _ = targets[name]
            sub = {k: v[mask[v]] for k, v in splits.items()}
            readouts[name] = fit_ridge(x, y.astype(np.float64), sub)
        v = mahalanobis_unit(matched_difference(x[tr.record.to_numpy()], tr.leg.to_numpy(), cells_tr), cov)
        variants = {state: v}
        if state == "c":
            axis = cov @ readouts["since_leaving"][0]
            variants["c_without_time_out"] = mahalanobis_unit(project_out(v, axis, cov), cov)
        for vname, vec in variants.items():
            vectors[vname] = vec
            score = x @ np.linalg.solve(cov, vec)
            scores[vname] = score
            s_te, leg_te = score[te.record.to_numpy()], te.leg.to_numpy()
            weights = episode_weights(te.episode.to_numpy(), rng, args.draws)
            put("separation", vname, "matched_cells", *with_interval(lambda w: cell_auc(s_te, leg_te, cells_te, w),
                                                                     weights), n=len(te))
            put("separation", vname, "pooled", *with_interval(lambda w: weighted_auc(s_te, leg_te, w), weights),
                n=len(te))
            for hb, hname in ((-1, "still"), (0, "north"), (1, "south"), (2, "west"), (3, "east")):
                m = (te.heading == hb).to_numpy()
                if m.sum() >= 40:
                    put("identity", vname, f"auc_heading_{hname}",
                        cell_auc(s_te[m], leg_te[m], [c for c, k in zip(cells_te, m) if k], np.ones(m.sum())),
                        n=int(m.sum()))
            for name, (w_r, _, _) in readouts.items():
                put("identity", vname, f"share_along_{name}", whitened_share(vec, cov @ w_r, cov))
            if state == "h":
                head_w = move_head(args.checkpoint)[0]
                put("identity", vname, "share_along_move_head", whitened_share(vec, cov @ head_w.T, cov))
        if state == "h":
            cov_h, v_h = cov, v

    # 3. timing, on c
    s = scores["c"][te.record.to_numpy()]
    terc = np.quantile(tr.trip_len, [1 / 3, 2 / 3])
    length_bin = np.digitize(te.trip_len.to_numpy(), terc)
    for lb, lname in enumerate(("short", "mid", "long")):
        for tau in range(-TAU, TAU + 1):
            m = (length_bin == lb) & (te.tau.to_numpy() == tau)
            if m.sum() >= 15:
                put("timing", "c", f"{lname}_tau{tau:+d}", float(s[m].mean()), n=int(m.sum()))
    out = (te.leg == 0).to_numpy()
    cell_codes = np.unique([str(c) for c in te.cell], return_inverse=True)[1]
    dummies = np.eye(cell_codes.max() + 1)[cell_codes][out][:, 1:]
    tau_o, since_o = te.tau.to_numpy()[out].astype(float), te.since_start.to_numpy()[out].astype(float)
    put("timing", "c", "outbound_partial_r_time_to_apex",
        partial_r(s[out], tau_o, np.column_stack([dummies, since_o])), n=int(out.sum()))
    put("timing", "c", "outbound_partial_r_since_leaving",
        partial_r(s[out], since_o, np.column_stack([dummies, tau_o])), n=int(out.sum()))

    # 4. read by the head: h + k v_h on outbound test states
    weight, bias = move_head(args.checkpoint)[:2]
    idx = te.record.to_numpy()[out]
    h = records.inputs["h"][idx].astype(np.float64)
    mask = move_mask(records, idx)
    main = te[["main_r", "main_c"]].to_numpy()[out] - np.stack([records.meta["row"][idx], records.meta["col"][idx]], 1)
    before = mass_toward(distribution(h, weight, bias, mask), main.astype(float))
    chol = np.linalg.cholesky(cov_h)
    eps = te.episode.to_numpy()[out]
    for k in DOSES:
        treated = mass_toward(distribution(h + k * v_h, weight, bias, mask), main.astype(float)) - before
        g = rng.standard_normal(h.shape)
        placebo_dir = (g / np.linalg.norm(g, axis=1, keepdims=True)) @ chol.T * abs(k)
        placebo = mass_toward(distribution(h + placebo_dir, weight, bias, mask), main.astype(float)) - before
        weights = episode_weights(eps, rng, args.draws)
        put("read_by_head", "h", f"dose{k:+.1f}_treated", *with_interval(
            lambda w: float(w @ treated / w.sum()), weights), n=len(idx))
        put("read_by_head", "h", f"dose{k:+.1f}_treated_minus_placebo", *with_interval(
            lambda w: float(w @ (treated - placebo) / w.sum()), weights), n=len(idx))

    # 5. can the location arm be run: separability near the apex, and the main-water read-out there
    near = te[(te.tau >= NEAR_APEX[0]) & (te.tau <= NEAR_APEX[1])]
    if len(near):
        cos, err_near = [], []
        x = records.inputs["c"].astype(np.float64)
        y_main, ok_main, _ = targets["home_water"]
        w_m, b_m, _ = fit_ridge(x, y_main.astype(np.float64), {k: v[ok_main[v]] for k, v in splits.items()})
        for r in near.itertuples():
            traj = records.trajectories[(int(r.episode), int(records.meta["agent"][r.record]))].astype(np.int64)
            age = int(r.age)
            pos = traj[age]
            offset = np.array([r.main_r, r.main_c]) - pos
            back = traj[age - 8] - pos if age >= 8 else np.zeros(2)
            nb, nm = np.linalg.norm(back), np.linalg.norm(offset)
            cos.append(abs(float(back @ offset) / (nb * nm)) if nb and nm else np.nan)
            err_near.append(float(np.linalg.norm(x[r.record] @ w_m + b_m - offset)) if ok_main[r.record] else np.nan)
        cos, err_near = np.array(cos), np.array(err_near)
        put("location_arm", "c", "share_abs_cos_below_0.5", float(np.nanmean(cos < 0.5)), n=int(np.isfinite(cos).sum()))
        put("location_arm", "c", "median_abs_cos", float(np.nanmedian(cos)), n=int(np.isfinite(cos).sum()))
        sep = cos < 0.5
        put("location_arm", "c", "main_water_error_separable", float(np.nanmean(err_near[sep])), n=int(sep.sum()))
        put("location_arm", "c", "main_water_error_collinear", float(np.nanmean(err_near[~sep & np.isfinite(cos)])),
            n=int((~sep & np.isfinite(cos)).sum()))

    os.makedirs(args.out_dir, exist_ok=True)
    out_df = pd.DataFrame(rows).assign(code_version=code_version())
    out_df.to_csv(os.path.join(args.out_dir, "results.csv"), index=False)
    np.savez(os.path.join(args.out_dir, "vectors.npz"), **vectors, cov_c=state_covariance(
        records.inputs["c"].astype(np.float64), splits["train"]), cov_h=cov_h)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    show = out_df[out_df.check != "timing"].drop(columns=["pool", "code_version"])
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
