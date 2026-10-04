"""Does the body state change how much the store *keeps*? And is it the forget gate that does it?

SUPERSEDED by retention_replay.py (2026-10-04). Two defects: the recorded (h, c) are taken *after* the step that read
the recorded observation, so stepping them with that observation feeds it twice; and the "forget only" column is an
identity of a peephole-free LSTM (a perturbation of c_prev reaches c only through f), so it reads 100 % by
construction. Kept because its results are cited in the ledger with that caveat.

    gating_retention.py --episodes-dir <pool> --checkpoint <model.pt> --readout <c.npz> [--variables ...]

The gain-not-address framing says the body modulates how strongly the world model is held rather than which part
of it is consulted. Two measurements point that way and neither closes it. The dynamics found that needy agents
retain *everything* better - thirsty minus fed gains of +0.058 to +0.297, and hunger does it too - but that is a
comparison between different agents, standardised on age and distance yet still correlational: a thirsty agent is
older, further from water and has seen its target less recently. And the gate decomposition found that a body
contrast moves the forget gate's pre-activation by 7.4x its own spread, but that is a weight-level fact with no
behaviour attached.

This joins them at one state. Nothing is rolled out and no agents are compared.

  1. Take a recorded state (h, c) and perturb c along a variable's read-out axes by +/- eps.
  2. Run the agent's real LSTM step from that perturbed state, twice: once with the body value in the observation
     patched low, once patched high. The gain - how much of the perturbation survives the step - is the store's
     retention, and the difference between the two runs is the *causal* effect of the body signal on it, with the
     agent, the state, the age and the world all held fixed.
  3. Run it a third time with every gate's pre-activation taken from the low observation *except the forget
     gate's*. If that reproduces the full difference, the forget gate mediates it; if it does not, something else
     does and the mechanism story is wrong.

Food is carried as the specificity control. A gain knob predicts that hunger raises retention of the water code as
much as thirst does; an address predicts it does not.
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import torch

_spec = importlib.util.spec_from_file_location("gp", pathlib.Path(__file__).resolve().parent / "gate_pathway.py")
gp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(gp)

from rlmt_repro.collection.dynamics import edit_vectors
from rlmt_repro.probing.episode_data import load_records, obs_layout, own_entity_row, BODY_OFFSETS, ENTITY_STRIDE


def load_readout(path, target, steer="whitened"):
    """Weights, bias and steering axes for one target, exactly as intervene.py reads them.

    The npz keeps <target>_weights, <target>_bias and <target>_dim alongside the training-state covariance; the
    whitened axes are not stored but derived as state_cov @ w, which is what an edit actually moves along.
    """
    z = np.load(path)
    key = f"{target}_weights"
    if key not in z:
        have = sorted({k.rsplit("_", 1)[0] for k in z.files if k.endswith("_weights")})
        raise SystemExit(f"{path} has no read-out for {target!r}; it holds {have}")
    w = z[key].astype(np.float64)
    b = z[f"{target}_bias"].astype(np.float64)
    axes = (z["state_cov"] @ w) if steer == "whitened" else z[f"{target}_dim"]
    return w, b, np.asarray(axes, dtype=np.float64)


def gains(lstm, x, h, c, vectors, weights, bias, eps, forget_from=None, x_base=None):
    """Mean diagonal gain: how much of a one-unit perturbation of the decoded value survives one real step."""
    out = []
    for k in range(vectors.shape[0]):
        decoded = []
        for sign in (1.0, -1.0):
            c_pert = c + sign * eps * vectors[k]
            pre = gp.pre_activations(lstm, x, h)
            if forget_from is not None:
                pre = dict(pre)
                pre["forget"] = gp.pre_activations(lstm, forget_from, h)["forget"]
            _, c_new = gp.cell(pre, c_pert)
            decoded.append(c_new @ weights + bias)
        out.append(((decoded[0] - decoded[1]) / (2 * eps))[:, k])
    return np.stack(out, 1).mean(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--readout", required=True, help="read-out npz on c (from linear_readout --save-readout)")
    ap.add_argument("--target", default="nearest_water", help="which read-out in that file to perturb along")
    ap.add_argument("--steer", default="whitened", choices=("whitened", "dim"))
    ap.add_argument("--record-set", default="sampled")
    ap.add_argument("--fixed-age", type=int, default=None)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--max-states", type=int, default=3000)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--contrast", default="10,90")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    lo_pct, hi_pct = (float(v) for v in args.contrast.split(","))

    loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    loaded.eval()
    policy, lstm = gp.inner_policy(loaded), gp.the_lstm(loaded)
    weights, bias, axes = load_readout(args.readout, args.target, args.steer)
    vectors = edit_vectors((weights, bias, axes))

    records = load_records(args.episodes_dir, args.record_set, args.split_seed, args.fixed_age)
    rng = np.random.default_rng(args.seed)
    take = np.sort(rng.permutation(len(records.meta["age"]))[:args.max_states])
    obs = records.inputs["obs"][take]
    agents = np.asarray(records.meta["agent"])[take]
    h = records.inputs["h"][take].astype(np.float64)
    c = records.inputs["c"][take].astype(np.float64)
    x_rec = records.inputs["enc_obs"][take].astype(np.float64)

    drift = np.abs(gp.encode(policy, obs) - x_rec).max()
    if drift > 1e-4:
        raise SystemExit(f"re-encoding differs from the recorded enc_obs by {drift:.2e}")

    print(f"{args.checkpoint.split('/')[-2]}  n={len(take)}  eps={args.eps}  target={args.target}  "
          f"steer={args.steer}  rank {vectors.shape[0]}  age={args.fixed_age or 'sampled'}")
    print(f"checks: enc_obs drift {drift:.1e}\n")
    print(f"  {'body variable':<14}{'gain lo':>10}{'gain hi':>10}{'hi - lo':>12}"
          f"{'forget only':>14}{'mediated':>10}")
    for variable in ("water", "food"):
        all_obs, all_agents = records.inputs["obs"], np.asarray(records.meta["agent"])
        stub = type("R", (), {"inputs": {"obs": all_obs}, "meta": {"agent": all_agents}})
        _, _, values = gp.body_contrast(all_obs, all_agents, variable, 0, 0)
        low, high = np.percentile(values, [lo_pct, hi_pct])
        o_lo, o_hi, _ = gp.body_contrast(obs, agents, variable, low, high)
        x_lo, x_hi = gp.encode(policy, o_lo), gp.encode(policy, o_hi)
        g_lo = gains(lstm, x_lo, h, c, vectors, weights, bias, args.eps)
        g_hi = gains(lstm, x_hi, h, c, vectors, weights, bias, args.eps)
        g_fg = gains(lstm, x_lo, h, c, vectors, weights, bias, args.eps, forget_from=x_hi)
        full, part = (g_hi - g_lo).mean(), (g_fg - g_lo).mean()
        share = part / full if abs(full) > 1e-9 else np.nan
        print(f"  {variable:<14}{g_lo.mean():>10.4f}{g_hi.mean():>10.4f}{full:>12.4f}"
              f"{part:>14.4f}{share:>9.0%}")
    print("\nA body contrast that changes the gain is the protoself setting how hard the store holds. If the\n"
          "forget-gate-only column reproduces it, that gate is the mechanism; if not, the story is wrong.")


if __name__ == "__main__":
    main()
