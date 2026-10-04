"""Closed-form ridge probes, shared across targets and L2 strengths.

A FeatureSpace standardises one input with train statistics, optionally maps it through random Fourier features (an
approximation of Gaussian-kernel ridge regression), and eigendecomposes the train Gram matrix once. Each target then
needs one projection of its train targets, and each L2 strength only a rescaling of the eigenvalues:

    W(lambda) = Q diag(1 / (e + n lambda)) Q^T Z^T (Y - mean),     prediction = Z W + mean

(ridge on the mean squared error with penalty lambda ||W||^2; Z is centred on train, so no intercept column is needed).

Targets
  * position: one-hot class per coordinate, argmax per coordinate
  * body state: the scalar
  * tile type, ridge ("whole-map readout"): the one-hot map of the playable area, one linear readout per cell and
    class, trained on every cell of every train record's map; evaluated at the class-balanced queries of the MLP
    probe, with scores divided by the train class frequencies (a uniform class prior, matching the balanced queries).
    It detects only map memory that is linear in the state for every cell.
  * tile type, random features (tile_type_joint): kernel ridge on [state, query position], the kernel analogue of the
    MLP probe, trained on the class-balanced train queries and streamed in chunks (N queries x D^2 per pass)

Every L2 strength (and bandwidth, for random features) is selected on the validation split; the test split is
evaluated once.
"""
import math

import numpy as np
import torch

from .episode_data import TILE_CLASSES, playable_bounds

LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
BANDWIDTHS = (0.5, 1.0, 2.0)  # Gaussian kernel width in units of sqrt(input dimension), on standardised inputs
CHUNK = 8192


def standardize(z, train_idx):
    """Standardise with train statistics; columns constant on the train split are dropped."""
    if z.shape[1] == 0:
        return z
    tr = z[train_idx]
    mean, std = tr.mean(0), tr.std(0)
    keep = std > 1e-6
    return (z[:, keep] - mean[keep]) / std[keep]


class FeatureSpace:
    def __init__(self, x, splits, device, rff_dim=None, bandwidth=None, seed=0):
        dev = torch.device(device)
        idx = {k: torch.as_tensor(v, device=dev) for k, v in splits.items()}
        z = standardize(torch.as_tensor(x, dtype=torch.float32, device=dev), idx["train"])
        if rff_dim is not None:
            if z.shape[1] == 0:
                raise ValueError("random Fourier features need a non-empty input")
            gen = torch.Generator(device="cpu").manual_seed(seed)
            omega = (torch.randn(z.shape[1], rff_dim, generator=gen) / (bandwidth * math.sqrt(z.shape[1]))).to(dev)
            phase = (2 * math.pi * torch.rand(rff_dim, generator=gen)).to(dev)
            z = standardize(torch.cat([torch.cos(c @ omega + phase) for c in z.split(CHUNK)]), idx["train"])
        self.dim = z.shape[1]
        self.n_train = len(splits["train"])
        self.z_train = z[idx["train"]]
        gram = torch.zeros(self.dim, self.dim, dtype=torch.float64, device=dev)
        for c in self.z_train.split(CHUNK):
            c = c.double()
            gram += c.T @ c
        if self.dim:
            evals, self.Q = torch.linalg.eigh(gram)
        else:
            evals, self.Q = torch.zeros(0, dtype=torch.float64, device=dev), gram
        self.evals = evals.clamp(min=0.0)
        self.proj = {k: torch.cat([c.double() @ self.Q for c in z[idx[k]].split(CHUNK)]) for k in ("validation", "test")}

    def train_rhs(self, y_centred):
        """Z_train^T (Y - mean) for dense targets (n_train, K)."""
        rhs = torch.zeros(self.dim, y_centred.shape[1], dtype=torch.float64, device=y_centred.device)
        for c, yc in zip(self.z_train.split(CHUNK), y_centred.split(CHUNK)):
            rhs += c.double().T @ yc
        return rhs

    def shrink(self, lam):
        return 1.0 / (self.evals + self.n_train * lam)

    def predict(self, split, coef, lam):
        """Centred predictions for a split, coef = Q^T rhs (D, K)."""
        return self.proj[split] @ (self.shrink(lam)[:, None] * coef)


def fit_dense(space, y, splits, score):
    """Ridge for dense targets y (n, K) of all records; score(pred_val, y_val) is maximised over the L2 strengths.

    Returns test predictions (n_test, K) and (best validation score, lambda)."""
    dev = space.Q.device
    y_tr = torch.as_tensor(y[splits["train"]], dtype=torch.float64, device=dev)
    mean = y_tr.mean(0)
    coef = space.Q.T @ space.train_rhs(y_tr - mean)
    y_va = y[splits["validation"]]
    best = None
    for lam in LAMBDAS:
        s = score((space.predict("validation", coef, lam) + mean).cpu().numpy(), y_va)
        if best is None or s > best[0]:
            best = (s, lam)
    return (space.predict("test", coef, best[1]) + mean).cpu().numpy(), best


def position(space, y, n_classes, splits):
    """y: (n, 2) class indices. Returns test class predictions (n_test, 2) and (validation accuracy, lambda)."""
    onehot = np.zeros((len(y), 2 * n_classes))
    rows = np.arange(len(y))
    onehot[rows, y[:, 0]] = 1.0
    onehot[rows, n_classes + y[:, 1]] = 1.0
    decide = lambda p: np.stack([p[:, :n_classes].argmax(1), p[:, n_classes:].argmax(1)], axis=1)
    score = lambda p, _: float((decide(p) == y[splits["validation"]]).mean())
    pred, best = fit_dense(space, onehot, splits, score)
    return decide(pred), best


def position_coordinates(space, y, n_classes, splits):
    """Ridge on the coordinates as numbers, not as classes. y: (n, 2) class indices, which on a grid are the
    coordinates themselves. The one-hot fit in `position` has to learn every class boundary from the few lives that
    land in it; a map from the state to a number can use that neighbouring cells are neighbours, which is what a
    position that is a sum of displacements needs. Predictions are rounded and clipped to the grid, and lambda is
    chosen on validation distance. Returns test class predictions (n_test, 2) and (-validation distance, lambda)."""
    decide = lambda p: np.clip(np.rint(p), 0, n_classes - 1).astype(np.int64)
    score = lambda p, yv: -float(np.sqrt(((decide(p) - yv) ** 2).sum(1)).mean())
    pred, best = fit_dense(space, y.astype(np.float64), splits, score)
    return decide(pred), best


def body(space, y, splits):
    """y: (n,) scalar target. Returns test predictions (n_test,) and (-validation MAE, lambda)."""
    score = lambda p, yv: -float(np.abs(p[:, 0] - yv[:, 0]).mean())
    pred, best = fit_dense(space, y[:, None].astype(np.float64), splits, score)
    return pred[:, 0], best


def tile_type(space, records, splits, queries, map_size, map_center):
    """Whole-map readout evaluated at the queries. Returns the test query indices, their class predictions and
    (validation accuracy, lambda)."""
    dev = space.Q.device
    low, high = playable_bounds(map_size, map_center)
    side = high - low + 1
    ep_ids, rows = np.unique(records.meta["episode"][splits["train"]], return_inverse=True)
    maps = torch.zeros(len(ep_ids), side * side * 3, dtype=torch.float64, device=dev)
    for i, e in enumerate(ep_ids):
        area = records.tiles[e][low:high + 1, low:high + 1].reshape(-1)
        for material, cls in TILE_CLASSES.items():
            maps[i, torch.as_tensor(np.flatnonzero(area == material) * 3 + cls, device=dev)] = 1.0
    counts = torch.as_tensor(np.bincount(rows, minlength=len(ep_ids)), dtype=torch.float64, device=dev)
    sums = torch.zeros(len(ep_ids), space.dim, dtype=torch.float64, device=dev)
    for c, r in zip(space.z_train.split(CHUNK), torch.as_tensor(rows, device=dev).split(CHUNK)):
        sums.index_add_(0, r, c.double())
    mean = (counts[:, None] * maps).sum(0) / space.n_train
    # Z^T (Y - mean): records of one episode share the map, so Z^T Y = sum over episodes of (sum of z) x map
    coef = space.Q.T @ (sums.T @ maps - sums.sum(0)[:, None] * mean[None, :])
    prior = mean.view(-1, 3).sum(0)
    prior = prior / prior.sum()
    if (prior <= 0).any():
        raise ValueError(f"a tile class never occurs on the train maps (class frequencies {prior.tolist()})")

    cells = (queries["row"] - low) * side + (queries["col"] - low)
    return _select_at_queries(space, records, splits, queries, coef, mean, prior, cells)


def tile_type_egocentric(space, records, splits, queries, map_size, map_center):
    """Egocentric readout: the one-hot playable map in a window of radius map_center around the agent (every playable
    cell lies inside it from every position), one linear readout per offset and class, trained on every offset of
    every train record; evaluated at the queries with a uniform class prior. Returns the test query indices, their
    class predictions and (validation accuracy, lambda)."""
    dev = space.Q.device
    low, high = playable_bounds(map_size, map_center)
    radius = map_center
    side = 2 * radius + 1
    padded = {}

    def window(i):
        e = records.meta["episode"][i]
        if e not in padded:
            area = np.zeros((map_size + 2 * radius, map_size + 2 * radius, 3), dtype=np.float32)
            playable = np.zeros(records.tiles[e].shape, dtype=bool)
            playable[low:high + 1, low:high + 1] = True
            for material, cls in TILE_CLASSES.items():
                area[radius:radius + map_size, radius:radius + map_size, cls] = playable & (records.tiles[e] == material)
            padded[e] = area
        r, c = records.meta["row"][i], records.meta["col"][i]
        return padded[e][r:r + side, c:c + side].reshape(-1)

    step = max(CHUNK // 8, 1)
    train = splits["train"]
    rhs = torch.zeros(space.dim, side * side * 3, dtype=torch.float64, device=dev)
    total = torch.zeros(side * side * 3, dtype=torch.float64, device=dev)
    for start, zc in zip(range(0, len(train), step), space.z_train.split(step)):
        y = torch.as_tensor(np.stack([window(i) for i in train[start:start + step]]), dtype=torch.float64, device=dev)
        rhs += zc.double().T @ y
        total += y.sum(0)
    mean = total / space.n_train
    coef = space.Q.T @ (rhs - space.z_train.double().sum(0)[:, None] * mean[None, :])
    prior = mean.view(-1, 3).sum(0)
    prior = prior / prior.sum()
    if (prior <= 0).any():
        raise ValueError(f"a tile class never occurs on the train maps (class frequencies {prior.tolist()})")
    rec = queries["record"]
    cells = (queries["row"] - records.meta["row"][rec] + radius) * side + (queries["col"] - records.meta["col"][rec] + radius)
    return _select_at_queries(space, records, splits, queries, coef, mean, prior, cells)


def _select_at_queries(space, records, splits, queries, coef, mean, prior, cells):
    """Scores of readout cells (coef: D x cells*3) at the queries; L2 strength by validation accuracy, then test."""
    dev = space.Q.device
    position_in_split = np.empty(len(records), dtype=np.int64)
    for name in ("train", "validation", "test"):
        position_in_split[splits[name]] = np.arange(len(splits[name]))
    query_split = records.meta["split"][queries["record"]]
    step = max(CHUNK // 4, 1)

    def predict(split, lam):
        sel = np.flatnonzero(query_split == split)
        r = torch.as_tensor(position_in_split[queries["record"][sel]], device=dev)
        cols = torch.as_tensor(cells[sel][:, None] * 3 + np.arange(3)[None, :], device=dev)
        shrink = space.shrink(lam)
        out = [torch.einsum("qd,dqc->qc", space.proj[split][rc] * shrink, coef[:, cc]) + mean[cc]
               for rc, cc in zip(r.split(step), cols.split(step))]
        return sel, (torch.cat(out) / prior).argmax(1).cpu().numpy()

    best = None
    for lam in LAMBDAS:
        sel, pred = predict("validation", lam)
        acc = float((pred == queries["label"][sel]).mean())
        if best is None or acc > best[0]:
            best = (acc, lam)
    sel, pred = predict("test", best[1])
    return sel, pred, best


def tile_type_joint(x, record, query_feats, labels, query_splits, rff_dim, bandwidth, seed, device):
    """Kernel ridge (random Fourier features) on [state of the query's record, query position features].

    Inputs are standardised on the train queries; the query block is scaled to the same total variance as the state
    block, so both enter the kernel with equal weight. Features are never stored: one streamed pass accumulates the
    Gram matrix and the target projection, one pass scores the validation queries for every L2 strength, one pass
    predicts the test queries. Returns test predictions (in query_splits["test"] order) and (validation accuracy,
    lambda)."""
    dev = torch.device(device)
    xs = torch.as_tensor(x, dtype=torch.float32, device=dev)
    qf = torch.as_tensor(query_feats, dtype=torch.float32, device=dev)
    rec = torch.as_tensor(record, device=dev)
    lab = torch.as_tensor(labels, device=dev)
    idx = {k: torch.as_tensor(v, device=dev) for k, v in query_splits.items()}
    raw = lambda i: torch.cat([xs[rec[i]], qf[i]], 1)
    d_state = xs.shape[1]
    n = len(idx["train"])

    s1 = torch.zeros(d_state + qf.shape[1], dtype=torch.float64, device=dev)
    s2 = torch.zeros_like(s1)
    for i in idx["train"].split(CHUNK):
        r = raw(i).double()
        s1 += r.sum(0)
        s2 += (r * r).sum(0)
    mean = s1 / n
    std = ((s2 / n - mean ** 2).clamp(min=0.0) * n / (n - 1)).sqrt()
    keep = std > 1e-6
    k_state, k_query = int(keep[:d_state].sum()), int(keep[d_state:].sum())
    scale = torch.ones_like(s1)
    if k_state and k_query:
        scale[d_state:] = math.sqrt(k_state / k_query)
    total_variance = 2 * k_state if (k_state and k_query) else max(k_state, k_query)
    mean_k, inv_k = mean[keep].float(), (scale[keep] / std[keep]).float()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    omega = (torch.randn(int(keep.sum()), rff_dim, generator=gen) / (bandwidth * math.sqrt(total_variance))).to(dev)
    phase = (2 * math.pi * torch.rand(rff_dim, generator=gen)).to(dev)
    feats = lambda i: torch.cos(((raw(i)[:, keep] - mean_k) * inv_k) @ omega + phase)

    sf = torch.zeros(rff_dim, dtype=torch.float64, device=dev)
    sff = torch.zeros(rff_dim, rff_dim, dtype=torch.float64, device=dev)
    sfy = torch.zeros(rff_dim, 3, dtype=torch.float64, device=dev)
    sy = torch.zeros(3, dtype=torch.float64, device=dev)
    for i in idx["train"].split(CHUNK):
        f = feats(i)
        y = torch.nn.functional.one_hot(lab[i], 3).float()
        sf += f.sum(0).double()
        sff += (f.T @ f).double()
        sfy += (f.T @ y).double()
        sy += y.sum(0).double()
    mu, ybar = sf / n, sy / n
    var = (sff.diagonal() / n - mu ** 2) * n / (n - 1)
    kf = var > 1e-12
    sig = var[kf].sqrt()
    gram = (sff - n * torch.outer(mu, mu))[kf][:, kf] / torch.outer(sig, sig)
    rhs = (sfy - n * torch.outer(mu, ybar))[kf] / sig[:, None]
    evals, Q = torch.linalg.eigh(gram)
    evals = evals.clamp(min=0.0)
    coef = Q.T @ rhs
    weights = torch.stack([Q @ (coef / (evals + n * lam)[:, None]) for lam in LAMBDAS])  # (L, D, 3)
    z = lambda i: (feats(i).double()[:, kf] - mu[kf]) / sig

    correct = torch.zeros(len(LAMBDAS), dtype=torch.float64, device=dev)
    for i in idx["validation"].split(CHUNK):
        pred = (torch.einsum("nd,ldc->nlc", z(i), weights) + ybar).argmax(2)
        correct += (pred == lab[i][:, None]).sum(0).double()
    acc = correct / len(idx["validation"])
    best = int(torch.argmax(acc))  # first maximum: the smallest lambda among ties
    test = torch.cat([(z(i) @ weights[best] + ybar).argmax(1) for i in idx["test"].split(CHUNK)])
    return test.cpu().numpy(), (float(acc[best]), LAMBDAS[best])
