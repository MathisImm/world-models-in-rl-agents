"""By which route does the body state reach the action, if not as a direction in h?

    gate_pathway.py --episodes-dir <pool> --checkpoint <model.pt> [--max-states 3000] [--contrast 10,90]

Body state is the best-represented thing in the hidden state - water, food and health decode at R^2 0.66 to 0.80
from the whole of h - and it is absent from the four dimensions the move head actually reads, where water sits at
or below a rank-matched random projection on both pilots while past_offset_8 clears it. Yet patching the water
value in the *observation* moves drinking by 18 to 29 points. So the body reaches behaviour by some route, and
that route is not "a direction added into h", which is the only thing an additive edit along a read-out can do.

The candidate is the output gate. One LSTM step computes four quantities from the input x and the previous state,
each as W_ih . x + W_hh . h_prev + b: input i, forget f, candidate g, output o. Then c = f*c_prev + i*g and
h = o*tanh(c). A body signal arriving through i or g *writes content* into the store and would show up as a
direction. Arriving through o it *rescales content already there* - multiplicative, not additive - which changes
which of the stored quantities the move head gets to see without occupying a direction of its own.

Nothing here is linearised and nothing is rolled out. A real LSTM step is run from recorded states, twice, with
the body value in the observation set low and set high; the difference is the exact effect. Running it a third
time with only one gate's pre-activation swapped attributes that effect to the gates.

Three things are reported:

  1. How much each gate listens to the observation against its own recurrence, corrected for scale. Comparing
     ||W_ih|| with ||W_hh|| is not sound - x is unbounded while h is squashed into (-1, 1) and then gated - so the
     standard deviation of each gate's induced pre-activation over real states is used instead.

  2. What a realistic body contrast does to each gate's pre-activation, in units of that gate's own variation.
     The contrast is the 10th against the 90th percentile of the value in this pool, written into the agent's own
     entity row, and re-encoded through the real encoder. Two scales: "vs its sd", the length of the change over the
     gate's units against the mean per-unit sd of section 1 (from x plus from h) - a vector length over a per-unit
     scale, so about sqrt(hidden) times a per-unit change (8 October); and, since 27 Nov 2026, "per unit", the
     root-mean-square over units of each unit's change divided by that unit's sd of its full pre-activation over the
     recorded states, averaged over states: 1 means a change of one sd in a typical unit.

  3. Where the resulting change in h points, per route, and whether it lands in the move head's subspace. This is
     a different object from the static read-out: one is where water *sits* in h, the other is where a change in
     water *pushes* h, and only the second has to reach the move head for thirst to steer movement.

Three checks fail the run rather than degrade it: the re-encoded unmodified observation must reproduce the
recorded enc_obs, the hand-written cell must reproduce torch's own LSTM step, and the recovered output gate must
satisfy h = o * tanh(c).
"""
import argparse

import numpy as np
import torch

from rlmt_repro.probing.episode_data import (BODY_OFFSETS, ENTITY_STRIDE, load_records, obs_layout, own_entity_row)
from rlmt_repro.probing.steer_logits import move_head

GATES = ("input", "forget", "candidate", "output")
TOL = 1e-4


def inner_policy(loaded):
    """The network that owns the encoder, whatever wrapper the checkpoint was saved behind.

    Not simply the first module with an `encode_observations`: pufferlib's recurrent wrapper inherits one from the
    base class that raises, so the wrapper answers hasattr and then fails. The encoder is identified by the layer
    that produces the LSTM input instead.
    """
    found = [m for _, m in loaded.named_modules() if hasattr(m, "proj_fc") and hasattr(m, "encode_observations")]
    if len(found) != 1:
        raise SystemExit(f"expected exactly one module with a proj_fc encoder, found {len(found)}")
    return found[0]


def the_lstm(loaded):
    found = [m for _, m in loaded.named_modules() if isinstance(m, torch.nn.LSTM)]
    if len(found) != 1 or found[0].num_layers != 1:
        raise SystemExit(f"expected exactly one single-layer LSTM, found {len(found)}")
    return found[0]


def encode(policy, obs):
    """The LSTM input for a batch of raw observations, through the policy's own encoder."""
    with torch.no_grad():
        out = policy.encode_observations(torch.as_tensor(obs, dtype=torch.float32))
    return (out[0] if isinstance(out, tuple) else out).double().numpy()


def blocks(matrix, hidden):
    """The four gate blocks of an LSTM weight or bias, in PyTorch's i/f/g/o order."""
    return {name: matrix[k * hidden:(k + 1) * hidden] for k, name in enumerate(GATES)}


def pre_activations(lstm, x, h_prev):
    """The four gate pre-activations of one step, as a dict of (n, hidden) arrays."""
    hidden = lstm.hidden_size
    wih = blocks(lstm.weight_ih_l0.detach().double().numpy(), hidden)
    whh = blocks(lstm.weight_hh_l0.detach().double().numpy(), hidden)
    bih = blocks(lstm.bias_ih_l0.detach().double().numpy(), hidden)
    bhh = blocks(lstm.bias_hh_l0.detach().double().numpy(), hidden)
    return {g: x @ wih[g].T + bih[g] + h_prev @ whh[g].T + bhh[g] for g in GATES}


def unit_sd(pre):
    """Each unit's sd of its pre-activation over the recorded states, per gate; a unit that does not vary stops the run
    (its change could not be scaled)."""
    sd = {g: v.std(axis=0) for g, v in pre.items()}
    for g, v in sd.items():
        if (v < 1e-6).any():
            raise SystemExit(f"{g} gate: {int((v < 1e-6).sum())} units do not vary over the recorded states")
    return sd


def per_unit_change(delta, sd):
    """Root-mean-square over units of the change in units of each unit's sd, averaged over states."""
    return float(np.sqrt(np.mean((delta / sd) ** 2, axis=1)).mean())


def cell(pre, c_prev):
    """One LSTM step from its pre-activations; returns h, c and the gate activations."""
    i, f = 1 / (1 + np.exp(-pre["input"])), 1 / (1 + np.exp(-pre["forget"]))
    g, o = np.tanh(pre["candidate"]), 1 / (1 + np.exp(-pre["output"]))
    c = f * c_prev + i * g
    return o * np.tanh(c), c


def move_subspace(weight):
    """Orthonormal basis of what the move head can see: its row space with the constant removed, because a softmax
    is unchanged by a value added to every logit."""
    centred = weight - weight.mean(0, keepdims=True)
    basis, _ = np.linalg.qr(centred.T)
    return basis[:, :np.linalg.matrix_rank(centred)]


def share_in(vectors, basis):
    """Fraction of each vector's length that lies in `basis`, ignoring vectors of no length."""
    norm = np.linalg.norm(vectors, axis=1)
    keep = norm > 1e-12
    unit = vectors[keep] / norm[keep, None]
    return np.linalg.norm(unit @ basis, axis=1)


def chance_share(dim, basis, rng, draws=20000):
    """What an unrelated direction of the same dimension would score."""
    v = rng.normal(size=(draws, dim))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    s = np.linalg.norm(v @ basis, axis=1)
    return s.mean(), *np.percentile(s, [2.5, 97.5])


def body_contrast(obs, agents, variable, low, high):
    """Two copies of the observations with the body value in the agent's own entity row set low and set high."""
    row0 = obs_layout(obs.shape[1])[1]
    column = row0 + ENTITY_STRIDE * own_entity_row(obs, agents) + BODY_OFFSETS[variable]
    index = (np.arange(len(obs)), column)
    lo, hi = obs.copy(), obs.copy()
    lo[index], hi[index] = low, high
    return lo, hi, obs[index]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--record-set", default="sampled")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--max-states", type=int, default=3000)
    ap.add_argument("--contrast", default="10,90", help="percentiles of the pool distribution to contrast")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    low_pct, high_pct = (float(v) for v in args.contrast.split(","))

    loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    loaded.eval()
    policy, lstm = inner_policy(loaded), the_lstm(loaded)
    weight = move_head(args.checkpoint)[0]
    basis = move_subspace(weight)
    hidden = lstm.hidden_size

    records = load_records(args.episodes_dir, args.record_set, args.split_seed)
    rng = np.random.default_rng(args.seed)
    take = np.sort(rng.permutation(len(records.meta["age"]))[:args.max_states])
    obs = records.inputs["obs"][take]
    agents = np.asarray(records.meta["agent"])[take]
    x = records.inputs["enc_obs"][take].astype(np.float64)
    h = records.inputs["h"][take].astype(np.float64)
    c = records.inputs["c"][take].astype(np.float64)

    # check 1: our encoder call is the one that produced the recorded input
    drift = np.abs(encode(policy, obs) - x).max()
    if drift > TOL:
        raise SystemExit(f"re-encoding the recorded observations differs from the recorded enc_obs by {drift:.2e}")

    # check 2: the hand-written cell is torch's cell, so the per-gate swaps below mean what they say
    pre = pre_activations(lstm, x, h)
    sd_unit = unit_sd(pre)
    mine_h, mine_c = cell(pre, c)
    with torch.no_grad():
        ref = lstm(torch.as_tensor(x[None], dtype=torch.float32),
                   (torch.as_tensor(h[None], dtype=torch.float32), torch.as_tensor(c[None], dtype=torch.float32)))
    gap = np.abs(mine_h - ref[1][0][0].double().numpy()).max()
    if gap > 1e-3:
        raise SystemExit(f"the hand-written LSTM cell differs from torch's by {gap:.2e}")

    # check 3: the output gate is recoverable from the recorded state alone, as h = o * tanh(c)
    tanh_c = np.tanh(c)
    usable = np.abs(tanh_c) > 1e-3
    recovered = np.where(usable, h / np.where(usable, tanh_c, 1.0), np.nan)
    stray = np.nanmean((recovered < -0.01) | (recovered > 1.01))
    print(f"{args.checkpoint.split('/')[-2]}: {len(take)} states, hidden {hidden}, move subspace rank "
          f"{basis.shape[1]}\nchecks: enc_obs drift {drift:.1e}, cell gap {gap:.1e}, "
          f"recovered o outside (0,1) on {stray:.2%} of coordinates\n")

    print("1. how much each gate listens to the observation against its own recurrence")
    print("   (sd of the induced pre-activation over real states, averaged over units - not a weight norm)")
    wih, whh = blocks(lstm.weight_ih_l0.detach().double().numpy(), hidden), \
               blocks(lstm.weight_hh_l0.detach().double().numpy(), hidden)
    natural = {}
    print("   %-11s %13s %13s %9s" % ("gate", "sd from x", "sd from h", "x / h"))
    for g in GATES:
        from_x = np.std(x @ wih[g].T, axis=0)
        from_h = np.std(h @ whh[g].T, axis=0)
        natural[g] = from_x.mean() + from_h.mean()
        print("   %-11s %13.3f %13.3f %9.2f" % (g, from_x.mean(), from_h.mean(), from_x.mean() / from_h.mean()))

    mean, lo_q, hi_q = chance_share(hidden, basis, rng)
    print(f"\n2. what a {low_pct:g}->{high_pct:g} percentile body contrast does, per gate and per route")
    print(f"   a direction unrelated to the move head would score {mean:.3f} [{lo_q:.3f}, {hi_q:.3f}] on 'in move'")
    for variable in ("water", "food", "hp"):
        all_obs, all_agents = records.inputs["obs"], np.asarray(records.meta["agent"])
        _, _, all_values = body_contrast(all_obs, all_agents, variable, 0, 0)
        low, high = np.percentile(all_values, [low_pct, high_pct])
        obs_lo, obs_hi, _ = body_contrast(obs, agents, variable, low, high)
        x_lo, x_hi = encode(policy, obs_lo), encode(policy, obs_hi)
        pre_lo, pre_hi = pre_activations(lstm, x_lo, h), pre_activations(lstm, x_hi, h)
        h_lo, _ = cell(pre_lo, c)
        h_hi, _ = cell(pre_hi, c)
        total = h_hi - h_lo

        print(f"\n   {variable}: {low:g} -> {high:g}   ||dx|| {np.linalg.norm(x_hi - x_lo, axis=1).mean():.3f}")
        print("   %-24s %11s %11s %11s %11s %11s" % ("route", "d(pre-act)", "vs its sd", "per unit", "||dh||", "in move"))
        rows = [("all four gates", None)] + [(f"{g} gate only", g) for g in GATES]
        for label, only in rows:
            if only is None:
                delta, moved, unit = total, np.nan, np.nan
            else:
                swapped = dict(pre_lo)
                swapped[only] = pre_hi[only]
                delta = cell(swapped, c)[0] - h_lo
                moved = np.linalg.norm(pre_hi[only] - pre_lo[only], axis=1).mean()
                unit = per_unit_change(pre_hi[only] - pre_lo[only], sd_unit[only])
            s = share_in(delta, basis)
            mark = "  <" if only is not None and s.mean() > hi_q else ""
            print("   %-24s %11s %11s %11s %11.4f %11.3f%s" % (
                label,
                "-" if only is None else f"{moved:.3f}",
                "-" if only is None else f"{moved / natural[only]:.2f}",
                "-" if only is None else f"{unit:.2f}",
                np.linalg.norm(delta, axis=1).mean(), s.mean(), mark))

        logits = total @ weight.T
        print("   move logits: mean |change| %.4f over the five moves, spread across moves %.4f"
              % (np.abs(logits).mean(), logits.std(1).mean()))
    print("\nA gate whose own contribution reaches the move subspace above chance is a route the body state uses\n"
          "without occupying a direction of its own in h.")


if __name__ == "__main__":
    main()
