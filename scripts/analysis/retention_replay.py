"""Does the body signal change how much the store keeps - over real steps, and through which units?

    retention_replay.py --episodes-dir <pool> --checkpoint <model.pt> --readout <c.npz> --fixed-age A
                        [--targets ...] [--horizons 1,4,8] [--out-csv ...]

Replaces gating_retention.py, which had two defects. The collector records (h, c) *after* the step that read the
observation, so stepping the recorded state with the recorded observation fed that observation twice - a plausible
input, but not the agent's next step. And its "forget gate only" column was an identity: this LSTM has no peepholes,
so a perturbation of c_prev reaches c only through f, and swapping f reproduces all of any effect by construction.

What this does instead. Pools collected with a 32-frame history hold every observation of a life up to age 31, so
each life can be replayed exactly from the zero state at spawn; the replayed state at the record's age must equal
the recorded one or the script stops. From the replayed state at t0 = A - H:

  1. perturb c(t0) by +/- eps along each axis a read-out steers along, and run the real recurrence over the agent's
     *actual* next H observations (open loop: what it saw is held fixed, as in the frozen-action runs);
  2. do it with the body value in every one of those observations set to its pool's 10th percentile, to its 90th,
     and left as recorded; the gain is the decoded change at age A per unit of perturbation;
  3. at H = 1 the gain is exactly f(t0+1) . L, with L_u = sum over read-out dimensions of w_u * axis_u, so the body
     effect is dF . L. That makes "address" measurable: the units the body moves (dF) either line up with the units
     a variable is read from (L) or they do not. The null keeps dF and permutes which unit it lands on; a general
     gain survives the permutation, an address does not.

Intervals resample episodes. Food is the specificity control throughout.
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import torch

_spec = importlib.util.spec_from_file_location("gp", pathlib.Path(__file__).resolve().parent / "gate_pathway.py")
gp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(gp)
_spec = importlib.util.spec_from_file_location("gr", pathlib.Path(__file__).resolve().parent / "gating_retention.py")
gr = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(gr)

from rlmt_repro.collection.dynamics import edit_vectors
from rlmt_repro.probing.episode_data import load_records

# The replay runs in float64 numpy, the recorded states came from the float32 kernel: over 16-31 steps the two
# differ by up to about 2e-4 (2026-10-04), while misaligned frames or a wrong initial state are off by 0.1 or more.
REPLAY_TOLERANCE = 1e-3
ENCODE_CHUNK = 20000


def encode_frames(policy, frames):
    """(n, T, D) raw observations -> (n, T, hidden_in) LSTM inputs, in chunks."""
    n, t, d = frames.shape
    flat = frames.reshape(n * t, d)
    out = np.concatenate([gp.encode(policy, flat[i:i + ENCODE_CHUNK]) for i in range(0, len(flat), ENCODE_CHUNK)])
    return out.reshape(n, t, -1)


def replay(lstm, x):
    """States after each step from the zero state; x (n, T, in). Returns h, c of shape (n, T, hidden)."""
    n, t, _ = x.shape
    h = np.zeros((n, lstm.hidden_size)); c = np.zeros((n, lstm.hidden_size))
    hs, cs = [], []
    for k in range(t):
        h, c = gp.cell(gp.pre_activations(lstm, x[:, k], h), c)
        hs.append(h); cs.append(c)
    return np.stack(hs, 1), np.stack(cs, 1)


def run_forward(lstm, x, h, c):
    for k in range(x.shape[1]):
        h, c = gp.cell(gp.pre_activations(lstm, x[:, k], h), c)
    return h, c


def gain(lstm, x_window, h0, c0, vectors, weights, bias, eps):
    """Per-state gain: decoded change at the end of the window per unit perturbation of c at its start, averaged over
    the read-out's steering axes."""
    out = []
    for k in range(vectors.shape[0]):
        ends = [run_forward(lstm, x_window, h0, c0 + s * eps * vectors[k])[1] @ weights + bias for s in (1.0, -1.0)]
        out.append(((ends[0] - ends[1]) / (2 * eps))[:, k])
    return np.stack(out, 1).mean(1)


def natural_retention(lstm, x_window, h0, c0, vectors, weights, bias, value):
    """The same question at natural scale: replace the read-out's value in c(t0) with `value` - the population mean
    (one value for all, the alpha = 1 write of the fade; shape (k,)) or a donor's value per state (a value agents
    actually hold; shape (n, k)) - run the window, and return per state the share of that change still decoded at
    the end, projected on the change itself; NaN where the change is below 0.1."""
    change = np.broadcast_to(value, (len(c0), len(bias))) - (c0 @ weights + bias)
    delta = change @ vectors
    end_edit = run_forward(lstm, x_window, h0, c0 + delta)[1] @ weights + bias
    end_base = run_forward(lstm, x_window, h0, c0)[1] @ weights + bias
    size = (change ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = ((end_edit - end_base) * change).sum(1) / size
    return np.where(np.sqrt(size) >= 0.1, share, np.nan)


def loadings(weights, vectors):
    """L_u such that the one-step gain is f . L: mean over read-out dimensions k of w[u, k] * axis_k[u]."""
    return (weights.T * vectors).mean(0)


def permutation_null(df, load, rng, draws):
    """Mean of dF . L over states with L's units permuted; returns the draws."""
    mean_df = df.mean(0)
    return np.array([mean_df @ load[rng.permutation(len(load))] for _ in range(draws)])


def cluster_interval(values, episodes, rng, draws):
    unique, index = np.unique(episodes, return_inverse=True)
    sums = np.bincount(index, values, len(unique)); counts = np.bincount(index, minlength=len(unique))
    boot = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        boot.append((w @ sums) / (w @ counts))
    return np.percentile(boot, [2.5, 97.5])


def parse_levels(text):
    """"water=36,96;food=36,69" -> {"water": (36.0, 96.0), "food": (36.0, 69.0)}; both variables, low < high."""
    levels = {}
    for part in text.split(";"):
        name, _, values = part.partition("=")
        low, high = (float(v) for v in values.split(","))
        if not low < high:
            raise SystemExit(f"--levels {name}: low {low} must be below high {high}")
        levels[name.strip()] = (low, high)
    if set(levels) != {"water", "food"}:
        raise SystemExit(f"--levels needs exactly water and food, got {sorted(levels)}")
    return levels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--readout", required=True, help="read-out npz on c (linear_readout --save-readout)")
    ap.add_argument("--targets", default="nearest_water,nearest_foliage,past_offset_8,position")
    ap.add_argument("--steer", default="whitened", choices=("whitened", "dim"))
    ap.add_argument("--fixed-age", type=int, required=True)
    ap.add_argument("--horizons", default="1,4,8")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--max-states", type=int, default=3000)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--contrast", default="10,90", help="percentiles of the pool distribution to contrast")
    ap.add_argument("--levels", default=None,
                    help="absolute body levels instead of percentiles, the same on every pool: water=LOW,HIGH;food=LOW,HIGH")
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    age = args.fixed_age
    horizons = [int(v) for v in args.horizons.split(",")]
    if max(horizons) > age:
        raise SystemExit(f"a horizon of {max(horizons)} needs a state at age {age - max(horizons)} < 0")
    lo_pct, hi_pct = (float(v) for v in args.contrast.split(","))
    levels = parse_levels(args.levels) if args.levels else None
    rng = np.random.default_rng(args.seed)

    loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    loaded.eval()
    policy, lstm = gp.inner_policy(loaded), gp.the_lstm(loaded)
    if lstm.num_layers != 1:
        raise SystemExit(f"replay is written for a one-layer LSTM, this one has {lstm.num_layers}")

    records = load_records(args.episodes_dir, "fixed", args.split_seed, age)
    if "obs_history" not in records.inputs:
        raise SystemExit(f"{args.episodes_dir}: no observation history, so lives cannot be replayed")
    history = records.inputs["obs_history"]
    if history.shape[1] < age + 1:
        raise SystemExit(f"replaying to age {age} needs {age + 1} frames; this pool kept {history.shape[1]}")
    take = np.sort(rng.permutation(len(records))[:args.max_states])
    frames = history[take][:, -(age + 1):].astype(np.float32)   # the reset observation (age 0) through age A
    agents = np.asarray(records.meta["agent"])[take]
    episodes = np.asarray(records.meta["episode"])[take]

    x_real = encode_frames(policy, frames)
    hs, cs = replay(lstm, x_real)
    h_rec, c_rec = records.inputs["h"][take].astype(np.float64), records.inputs["c"][take].astype(np.float64)
    gap = max(np.abs(hs[:, -1] - h_rec).max(), np.abs(cs[:, -1] - c_rec).max())
    if gap > REPLAY_TOLERANCE:
        raise SystemExit(f"replaying from the zero state does not reproduce the recorded state at age {age} "
                         f"(max gap {gap:.2e}); the frames or the initial state are not what the agent had")

    pool_obs, pool_agents = records.inputs["obs"], np.asarray(records.meta["agent"])
    patched = {}
    for variable in ("water", "food"):
        _, _, values = gp.body_contrast(pool_obs, pool_agents, variable, 0, 0)
        if levels is None:
            low, high = np.percentile(values, [lo_pct, hi_pct])
        else:
            low, high = levels[variable]
            print(f"{variable}: fixed levels {low:g} and {high:g} are the pool's "
                  f"{(values < low).mean():.0%} and {(values < high).mean():.0%} quantiles")
        lo_frames, hi_frames = frames.copy(), frames.copy()
        for t in range(frames.shape[1]):
            lo_frames[:, t], hi_frames[:, t], _ = gp.body_contrast(frames[:, t], agents, variable, low, high)
        patched[variable] = {"low": encode_frames(policy, lo_frames), "high": encode_frames(policy, hi_frames),
                             "levels": (float(low), float(high))}

    rows = []
    run = pathlib.Path(args.checkpoint).parent.name
    print(f"{run}  age {age}  n={len(take)} states from {len(np.unique(episodes))} episodes  eps={args.eps}  "
          f"replay gap {gap:.1e}\n")
    for target in args.targets.split(","):
        weights, bias, axes = gr.load_readout(args.readout, target, args.steer)
        vectors = edit_vectors((weights, bias, axes))
        load = loadings(weights, vectors)
        mean_value = np.load(args.readout)["state_mean"].astype(np.float64) @ weights + bias
        for horizon in horizons:
            t0 = age - horizon
            h0, c0 = hs[:, t0], cs[:, t0]
            window = slice(t0 + 1, age + 1)
            g_real = gain(lstm, x_real[:, window], h0, c0, vectors, weights, bias, args.eps)
            n_real = natural_retention(lstm, x_real[:, window], h0, c0, vectors, weights, bias, mean_value)
            # donor: the value another sampled agent decodes at the same age t0, drawn once per target and horizon
            donor = (c0 @ weights + bias)[rng.permutation(len(c0))]
            for variable, arms in patched.items():
                g_lo = gain(lstm, arms["low"][:, window], h0, c0, vectors, weights, bias, args.eps)
                g_hi = gain(lstm, arms["high"][:, window], h0, c0, vectors, weights, bias, args.eps)
                diff = g_hi - g_lo
                ci = cluster_interval(diff, episodes, rng, args.boot)
                row = {"run": run, "age": age, "target": target, "horizon": horizon, "body": variable,
                       "level_low": arms["levels"][0], "level_high": arms["levels"][1],
                       "gain_real": g_real.mean(), "gain_low": g_lo.mean(), "gain_high": g_hi.mean(),
                       "high_minus_low": diff.mean(), "ci_low": ci[0], "ci_high": ci[1], "n": len(diff)}
                n_lo = natural_retention(lstm, arms["low"][:, window], h0, c0, vectors, weights, bias, mean_value)
                n_hi = natural_retention(lstm, arms["high"][:, window], h0, c0, vectors, weights, bias, mean_value)
                ok = np.isfinite(n_lo) & np.isfinite(n_hi)
                n_diff = (n_hi - n_lo)[ok]
                n_ci = cluster_interval(n_diff, episodes[ok], rng, args.boot)
                d_lo = natural_retention(lstm, arms["low"][:, window], h0, c0, vectors, weights, bias, donor)
                d_hi = natural_retention(lstm, arms["high"][:, window], h0, c0, vectors, weights, bias, donor)
                ok_d = np.isfinite(d_lo) & np.isfinite(d_hi)
                d_diff = (d_hi - d_lo)[ok_d]
                d_ci = cluster_interval(d_diff, episodes[ok_d], rng, args.boot)
                row.update({"donor_low": float(d_lo[ok_d].mean()), "donor_high": float(d_hi[ok_d].mean()),
                            "donor_high_minus_low": float(d_diff.mean()), "donor_ci_low": d_ci[0],
                            "donor_ci_high": d_ci[1], "donor_n": int(ok_d.sum())})
                row.update({"natural_real": float(np.nanmean(n_real)), "natural_low": float(n_lo[ok].mean()),
                            "natural_high": float(n_hi[ok].mean()), "natural_high_minus_low": float(n_diff.mean()),
                            "natural_ci_low": n_ci[0], "natural_ci_high": n_ci[1], "natural_n": int(ok.sum())})
                if horizon == 1:
                    pre = {s: gp.pre_activations(lstm, arms[s][:, t0 + 1], h0)["forget"] for s in ("low", "high")}
                    f_lo, f_hi = (1 / (1 + np.exp(-pre[s])) for s in ("low", "high"))
                    closed = (f_hi - f_lo) @ load
                    if np.abs(closed - diff).max() > 1e-6 * max(1.0, np.abs(diff).max()):
                        raise SystemExit(f"{target}: the one-step gain is not f . L "
                                         f"(gap {np.abs(closed - diff).max():.2e}); the decomposition is wrong")
                    null = permutation_null(f_hi - f_lo, load, rng, args.permutations)
                    row.update({"uniform_part": float(null.mean()), "aligned_part": float(diff.mean() - null.mean()),
                                "aligned_z": float((diff.mean() - null.mean()) / null.std()),
                                "aligned_p": float(np.mean(np.abs(null - null.mean())
                                                           >= abs(diff.mean() - null.mean())))})
                rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 230)
    show = d.assign(effect=d.apply(lambda r: f"{r.high_minus_low:+.4f} [{r.ci_low:+.4f},{r.ci_high:+.4f}]", axis=1))
    print("Body value high minus low: change in how much of a perturbation survives to age A (episode intervals)")
    print(show.pivot_table(index=["target", "horizon"], columns="body", values="effect", aggfunc="first").to_string())
    one = d[d.horizon == 1]
    if len(one):
        print("\nOne step, split into what any spread of the same forget-gate change gives (uniform) and what depends "
              "on it landing on this variable's units (aligned):")
        print(one.pivot_table(index="target", columns="body",
                              values=["uniform_part", "aligned_part", "aligned_z"]).round(4).to_string())


if __name__ == "__main__":
    main()
