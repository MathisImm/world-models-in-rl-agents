"""Does the policy's action head look where the probe reads? A diagnostic that needs no rollout.

    read_path.py <checkpoint.pt> <readout_h.npz> [<readout_c.npz>]

The probes read the cell state c, but the action head reads the LSTM output h (pufferlib's RecurrentWrapper hands
`hidden` to decode_actions). So a direction can be perfectly decodable from the state and still barely move an
action, which would explain a null steering result without any claim about what the agent "uses". That is
answerable from the weights alone.

Two things decide how much a direction matters, and both are reported:

  * **Which head.** Every layer of the action decoder reads h in parallel, but only `move` steers the agent; the
    attack heads are masked or irrelevant at our agent densities, and `attack_target` alone contributes 64 of the
    73 output rows, so pooling the heads measures mostly the wrong thing.
  * **How far the state actually travels along the direction.** A unit step is not equally available in every
    direction: one that lies along a barely-used axis needs an excursion that never occurs. The per-standard-
    deviation column rescales each direction by the spread the states really have along it, sqrt(u' Sigma u),
    which is the honest measure of influence.

`tanh` saturation of the cell state is reported too: it bounds what an edit written to c can ever do to h.
"""
import sys

import numpy as np
import torch

HEADS = ("move", "attack_style", "attack_target", "value_head")


def head_weights(state_dict):
    """{head: (rows, d)} for every layer that reads the hidden state directly."""
    out = {}
    for key, value in state_dict.items():
        if getattr(value, "ndim", 0) == 2 and key.endswith("weight"):
            for head in HEADS:
                if key.endswith(f"{head}.weight"):
                    out[head] = value.numpy()
    if "move" not in out:
        raise SystemExit(f"no move head found among {sorted(state_dict)[:20]}")
    return out


def gains(directions, weights, cov):
    """Logit change per unit step and per standard deviation of travel, for each row of `directions`."""
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    per_step = np.linalg.norm(unit @ weights.T, axis=1)
    spread = np.sqrt(np.maximum((unit * (unit @ cov)).sum(1), 0.0))
    return per_step, per_step * spread


def percentile_spread(direction, weights, cov, reference, rng, n=200, noise=0.15):
    """5th-95th percentile of the per-standard-deviation percentile when the read-out direction is perturbed.

    Ridge picks one direction out of a family that decodes the target about equally well; perturbing it by a
    fraction of its own length and re-scoring shows how much of the headline percentile is the direction itself
    rather than an arbitrary choice inside that family.
    """
    scale = np.linalg.norm(direction) * noise
    perturbed = direction + rng.standard_normal((n, len(direction))) * scale
    _, sd = gains(perturbed, weights, cov)
    scores = np.array([(reference < v).mean() for v in sd])
    return float(np.percentile(scores, 5)), float(np.percentile(scores, 95))


def main(checkpoint, readout_h, readout_c=None):
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)  # a pickled module, as elsewhere here
    heads = head_weights(loaded.state_dict() if hasattr(loaded, "state_dict") else loaded)
    data = np.load(readout_h)
    cov = data["state_cov"]

    rng = np.random.default_rng(0)
    # The null must be directions the state could plausibly hold, not isotropic noise in raw coordinates: drawing
    # them from the state's own covariance makes "a typical direction" mean a direction the data actually contain.
    reference = rng.standard_normal((4000, cov.shape[0])) @ np.linalg.cholesky(cov).T
    targets = [(f"{k[:-8]}[{j}]", data[k][:, j]) for k in sorted(data) if k.endswith("_weights")
               for j in range(data[k].shape[1]) if np.linalg.norm(data[k][:, j]) > 0]
    directions = np.array([v for _, v in targets])

    for head, weights in ((h, heads[h]) for h in HEADS if h in heads):
        ref_step, ref_sd = gains(reference, weights, cov)
        step, sd = gains(directions, weights, cov)
        # A read-out direction is one member of a family that decodes about as well, so a percentile computed for
        # the single ridge solution overstates what is known. The spread over that family is the error bar.
        jitter = np.array([percentile_spread(v, weights, cov, ref_sd, rng) for _, v in targets])
        print(f"\n{head} ({weights.shape[0]} outputs): a random direction moves it by {np.median(ref_step):.3f} "
              f"per unit step, {np.median(ref_sd):.3f} per standard deviation of travel")
        print(f"{'target':18s} {'per step':>9s} {'pctile':>7s} {'per s.d.':>9s} {'pctile':>7s} {'5-95%':>13s}")
        for i, (name, _) in enumerate(targets):
            print(f"{name:18s} {step[i]:9.3f} {(ref_step < step[i]).mean():7.3f} "
                  f"{sd[i]:9.3f} {(ref_sd < sd[i]).mean():7.3f}  {jitter[i][0]:.2f}-{jitter[i][1]:.2f}")

    if readout_c:  # how much of an edit written to c can reach h at all
        cell = np.load(readout_c)
        mean, var = cell["state_mean"], cell["state_cov"].diagonal()
        print(f"\ncell state: {np.mean(np.abs(mean) > 2.0):.2f} of units sit beyond |c| = 2 at the mean, mean tanh "
              f"slope {np.mean(1 - np.tanh(mean) ** 2):.3f} (1.0 would pass an edit on unchanged); "
              f"typical unit spread {np.sqrt(var).mean():.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
