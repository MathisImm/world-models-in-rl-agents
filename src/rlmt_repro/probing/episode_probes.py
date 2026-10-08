"""Probes on episode records: position, body state and tile type, from the recurrent state and from baselines.

Models
  * linear: multinomial logistic regression for position (both coordinates jointly, L-BFGS) and ridge regression for
    body state, L2 strength chosen on validation; no tile-type variant (a linear model on [state, query] cannot
    represent the state-query interaction)
  * ridge: closed-form ridge for every target from one eigendecomposition per input (analytic_probes): one-hot
    position, body state, and a whole-map readout for tile type
  * ridge_coord: the same ridge on the position coordinates as numbers (rounded to the grid), for position, spawn
    position and spawn offset only - a classifier over 33-49 cells per coordinate cannot use that neighbouring cells
    are neighbours, which a position built from summed displacements needs
  * rff: the same on random Fourier features (Gaussian-kernel approximation), bandwidth and L2 chosen on validation;
    refits draw new features; for tile type a kernel ridge on [state, query position] (the kernel analogue of the
    MLP probe) instead of the whole-map readout
  * mlp: two hidden layers of 256 units, AdamW with a step budget and early stopping on the validation score, learning
    rate and weight decay chosen on validation (fit_mlp); body state with a Huber loss on standardised targets; tile
    type from [state, query position]; for the position family a classifier over cells per coordinate (the class-based
    probe that fails the path-plus-spawn control, kept for the old comparisons)
  * mlp_coord: the same MLP as a regression on the position coordinates as numbers (Huber loss on standardised
    coordinates, early stopping on validation distance, predictions rounded and clipped to the grid as ridge_coord's),
    for position, spawn position and spawn offset only - the non-linear counterpart of ridge_coord (2026-10-08)

Inputs are the recorded ones (episode_data.INPUTS) plus controls: "none" (an empty input, so the probe can only
learn a constant, or for tile type the position prior of each cell), "agent_position" (the true position; for tile
type the prior given where the agent is), "view_position" (the current 3x3 tile view plus the true position: a
positive control that must decode tile-type queries inside the view), and the history inputs of
episode_data.history_input: frame stacks of the last k observations (obs_hist2/4/8) and path-integration controls
(path32[_vitals], obs_hist8_path8, obs_hist8_path32[_vitals]). The observation holds no position, so a frame stack
knows what the last views showed but not where they were taken; with the path it knows both. Incremental inputs
(episode_data.combined_input) join the recurrent state c, or c with rows shuffled within the split, to a history
input: c + X beating c_shuffled + X means c holds information X lacks.

Every fit sees the train split only, selects on the validation split and is evaluated once on the test split
(map-grouped splits from episode_data). Results go to a long-format CSV (one row per metric) and per-sample test
predictions to one .npz file per fit.
"""
import argparse
import csv
import os
import subprocess
import time
import warnings

import numpy as np
import torch
import yaml
from torch import nn

from . import analytic_probes as analytic
from .episode_data import (COMBINED_INPUTS, HISTORY_INPUTS, INPUTS, PROJECTED_PATTERN, QUERY_STRATA, RECORD_SETS,
                           body_targets, projected_input,
                           combined_input, history_input, is_combined, load_records, playable_bounds, position_targets,
                           query_features, relative_query_features, tile_type_queries)

CONTROL_INPUTS = ("none", "agent_position", "view_position") + HISTORY_INPUTS + COMBINED_INPUTS
TARGETS = ("position", "spawn_position", "spawn_offset", "hp", "food", "water", "tile_type")
# "position" is the current cell in map coordinates. The observation carries no absolute position, so the state can
# only reconstruct it as spawn + integrated displacement, and the advantage we report for it mixes two different
# competences: dead reckoning, and anchoring that reckoning to a remembered map. The two come apart here:
#   spawn_offset   - displacement from the spawn cell: path integration alone, no map anchor needed;
#   spawn_position - the spawn cell itself: the anchor alone, constant within a life.
# The ratio for each is built against the same observation baselines as "position", so the three are comparable.
MODELS = ("linear", "ridge", "ridge_coord", "rff", "mlp", "mlp_coord")
POSITION_TARGETS = ("position", "spawn_position", "spawn_offset")
SEEDED_MODELS = ("rff", "mlp", "mlp_coord")  # refits change the random features or the initialisation
RECENCY_BINS = ((1, 1), (2, 3), (4, 8), (9, 32), (33, None))  # steps since a seen tile was last in view
LAMBDAS = (100.0, 10.0, 1.0, 0.1, 1e-2, 1e-3, 1e-4)  # logistic/ridge (linear model), strongest first
RESULT_FIELDS = ["run", "ckp", "record_set", "fixed_age", "query_frame", "target", "input", "input_contains_target", "model",
                 "split_seed", "refit", "metric", "stratum", "value", "chance", "n_train", "n_val", "n_test",
                 "selected", "seconds", "code_version", "timestamp"]


def probe_input(records, name, map_size, map_center, query_dim):
    if name in INPUTS:
        return records.inputs[name]
    if name in HISTORY_INPUTS:
        return history_input(records, name)
    if is_combined(name):
        return combined_input(records, name)
    if PROJECTED_PATTERN.fullmatch(name):
        return projected_input(records, name)
    if name == "none":
        return np.zeros((len(records), 0), dtype=np.float32)
    if name == "agent_position":
        return query_features(records.meta["row"], records.meta["col"], map_size, map_center, query_dim)
    if name == "view_position":  # positive control: current 3x3 view plus true position
        return np.concatenate([records.inputs["tile_obs"],
                               query_features(records.meta["row"], records.meta["col"], map_size, map_center, query_dim)], 1)
    raise ValueError(f"unknown input {name!r}")


def contains_target(target, inp):
    """Inputs with direct access to the target: identity checks, not baselines (view_position holds the type of the
    queried tile when it is in view)."""
    if target in ("hp", "food", "water"):
        # any part of a combined input (c+obs, c_shuffled+obs_hist8_path32_vitals, ...) that holds the bars or the
        # levels counts; until 2026-10-04 combined inputs were never flagged
        parts = inp.split("+")
        # path _vitals carry food and water at past ages, not health
        return any(p in ("obs", "enc_obs") or p.startswith("obs_hist") or ("_vitals" in p and target != "hp")
                   for p in parts)
    if target == "tile_type":
        return inp == "view_position"
    # agent_position and view_position hand the probe the current cell, so they are the positive control for
    # "position" and leak it outright for the two targets derived from it.
    # path + spawn determines the current cell exactly, and hands spawn_position over outright, so every input
    # carrying "_spawn" is a positive control for the position family rather than a baseline.
    leaks = ("agent_position", "view_position")
    return target in ("position", "spawn_position", "spawn_offset") and (inp in leaks or "_spawn" in inp)


def subsample_train_maps(split_labels, map_ids, fraction, seed):
    """Split labels with all but `fraction` of the training *maps* relabelled "unused", for learning curves.

    Maps, not records, are dropped, so the probe still never trains and tests on the same map; and the kept maps are a
    prefix of one fixed permutation, so a smaller fraction is always a subset of a larger one and the curve is not
    confounded with which maps happened to be drawn. Validation and test are left untouched, so every point of the
    curve is scored on the same held-out maps.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"train fraction must be in (0, 1], got {fraction}")
    labels = np.asarray(split_labels).astype(object)
    if fraction == 1:
        return labels
    train_maps = np.unique(np.asarray(map_ids)[labels == "train"])
    order = np.random.default_rng(seed).permutation(train_maps)
    keep = order[:max(1, int(round(fraction * len(train_maps))))]
    drop = (labels == "train") & ~np.isin(map_ids, keep)
    labels[drop] = "unused"
    return labels


LEARNING_CURVE_SEED = 7919
AGE_BAND_SEED = 5651


def restrict_to_age_band(split_labels, ages, low, high):
    """Relabel every record outside [low, high) "unused", in all three splits.

    The density ladder is read as a ratio of the state read-out to the observation baselines, and that ratio falls
    steeply with age - about 2.1 at ages 8-15 down to 0.8 past 128, where the baselines beat the state. Sparse rungs
    hold two thirds of their records in the young bins against under a third on dense rungs, so a pooled comparison
    is partly a comparison of who survived. Re-scoring a pooled fit inside a bin is not enough either: the probe was
    still *fitted* on the pooled distribution, so the composition difference only moves from evaluation into
    training. Confining both to one band removes it from both.
    """
    if not low < high:
        raise ValueError(f"age band needs low < high, got [{low}, {high})")
    labels = np.asarray(split_labels).astype(object)
    ages = np.asarray(ages)
    labels[(ages < low) | (ages >= high)] = "unused"
    return labels


def cap_each_split(split_labels, cap, seed):
    """Cut every split to exactly `cap` records, so two runs differ in their environment and in nothing else.

    Matching the *number* of training samples matters as much as matching the age range: a probe fitted on 3,000
    states is not comparable with one fitted on 700, and the rung with more data is the one whose agents lived
    longer. Raises when a split cannot supply the cap - a rung that cannot is not comparable at this band and has to
    be dropped deliberately rather than quietly fitted on less.
    """
    if cap < 1:
        raise ValueError(f"cap must be at least 1, got {cap}")
    labels = np.asarray(split_labels).astype(object)
    rng = np.random.default_rng(seed)
    for name in ("train", "validation", "test"):
        idx = np.flatnonzero(labels == name)
        if len(idx) < cap:
            raise ValueError(f"split {name!r} has {len(idx)} records, fewer than the cap of {cap}: this run cannot "
                             f"be matched at this age band, so exclude it rather than fit it on less")
        labels[rng.permutation(idx)[cap:]] = "unused"
    return labels


def splits_of(split_labels):
    idx = {name: np.flatnonzero(split_labels == name) for name in ("train", "validation", "test")}
    empty = [k for k, v in idx.items() if len(v) == 0]
    if empty:
        raise ValueError(f"empty splits {empty}: too few maps for a map-grouped split")
    return idx


# ----------------------------------------------------------------------------------------------- iterative models
def _standardize(train, *others):
    """Standardise with train statistics; columns constant on the train split are dropped (otherwise a column
    constant in train but not in test is scaled by 1e6, or feeds weights that never received a gradient)."""
    if train.shape[1] == 0:  # the "none" control input
        return [train, *others]
    std = train.std(0)
    keep = std > 1e-6
    mean = train.mean(0)
    return [(x[:, keep] - mean[keep]) / std[keep] for x in (train, *others)]


def fit_ridge(x_tr, y_tr, x_va, y_va, x_te):
    """Ridge regression on the mean squared error (float64 solve); the L2 strength minimising validation MAE is kept."""
    x_tr, x_va, x_te = [x.double() for x in _standardize(x_tr, x_va, x_te)]
    y_tr, y_va = y_tr.double(), y_va.double()
    add1 = lambda x: torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype, device=x.device)], 1)
    a_tr, a_va, a_te = add1(x_tr), add1(x_va), add1(x_te)
    gram, rhs = a_tr.T @ a_tr, a_tr.T @ y_tr
    best = None
    for lam in LAMBDAS:
        reg = lam * len(a_tr) * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        reg[-1, -1] = 0.0  # intercept not penalised
        w = torch.linalg.solve(gram + reg, rhs)
        mae = (a_va @ w - y_va).abs().mean().item()
        if best is None or mae < best[0]:
            best = (mae, lam, w)
    return (a_te @ best[2]).float(), f"lambda={best[1]}"


def fit_logistic(x_tr, y_tr, x_va, y_va, x_te, n_classes, max_iter=100):
    """Multinomial logistic regression for k class columns (y: (n, k)), fitted jointly with L-BFGS on the mean
    cross-entropy plus lambda * ||W||^2; strengths from strong to weak with warm starts, the one with the highest
    mean validation accuracy is kept. Returns test logits (n_test, k, n_classes)."""
    x_tr, x_va, x_te = _standardize(x_tr, x_va, x_te)
    k = y_tr.shape[1]
    layer = nn.Linear(x_tr.shape[1], k * n_classes).to(x_tr.device)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    best = None
    for lam in LAMBDAS:
        opt = torch.optim.LBFGS(layer.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = layer(x_tr).view(-1, n_classes, k)
            loss = nn.functional.cross_entropy(logits, y_tr) + lam * layer.weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            acc = (layer(x_va).view(-1, n_classes, k).argmax(1) == y_va).float().mean().item()
            if best is None or acc > best[0]:
                best = (acc, lam, layer(x_te).view(-1, n_classes, k).permute(0, 2, 1))
    return best[2], f"lambda={best[1]}"


class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


def _batched(model, x, batch_size):
    return torch.cat([model(x[i]) for i in torch.arange(len(x), device=x.device).split(batch_size)])


PLATEAU_EVALS = 3  # evaluations without improvement before the learning rate is divided by 3
EVAL_BATCH = 8192


def fit_mlp(x_tr, y_tr, x_va, y_va, x_te, loss_fn, score_fn, n_out, seed, batch_size, max_steps, eval_every, patience,
            lrs, weight_decays, hidden=256):
    """MLP probe with a step budget, selected on validation.

    For every learning rate x weight decay (AdamW): shuffled mini-batches for at most max_steps optimiser steps; every
    eval_every steps the validation score (score_fn, higher is better) is computed, the learning rate is divided by 3
    after PLATEAU_EVALS evaluations without improvement, and training stops after `patience` evaluations without
    improvement. The weights with the best validation score over all settings give the test outputs."""
    x_tr, x_va, x_te = _standardize(x_tr, x_va, x_te)
    best = None
    for lr in lrs:
        for wd in weight_decays:
            torch.manual_seed(seed)
            model = MLP(x_tr.shape[1], n_out, hidden).to(x_tr.device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=1 / 3, patience=PLATEAU_EVALS - 1,
                                                               threshold=1e-9, threshold_mode="abs")
            gen = torch.Generator(device="cpu").manual_seed(seed)
            run_best, run_state, run_step, stale, step, done = -float("inf"), None, 0, 0, 0, False
            while not done:
                for idx in torch.randperm(len(x_tr), generator=gen).split(batch_size):
                    model.train()
                    idx = idx.to(x_tr.device)
                    opt.zero_grad()
                    loss_fn(model(x_tr[idx]), y_tr[idx]).backward()
                    opt.step()
                    step += 1
                    if step % eval_every and step < max_steps:
                        continue
                    model.eval()
                    with torch.no_grad():
                        score = score_fn(_batched(model, x_va, EVAL_BATCH), y_va)
                    if not np.isfinite(score):
                        raise RuntimeError(f"validation score {score} at step {step} (lr {lr}, weight decay {wd})")
                    sched.step(score)
                    if score > run_best:
                        run_best, run_step, stale = score, step, 0
                        run_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        stale += 1
                    if stale >= patience or step >= max_steps:
                        done = True
                        break
            if best is None or run_best > best[0]:
                best = (run_best, lr, wd, run_step, run_state)
    model.load_state_dict(best[4])
    model.eval()
    with torch.no_grad():
        return _batched(model, x_te, EVAL_BATCH), f"lr={best[1]};wd={best[2]};step={best[3]}"


# ---------------------------------------------------------------------------------------------------------- targets
def _tensor(device, dtype=torch.float32):
    return lambda a: torch.as_tensor(a, dtype=dtype, device=device)


def _analytic(model, space_for, fit):
    """Run an analytic fit on the ridge space, or on each random-feature bandwidth keeping the best on validation.
    fit(space) returns (*outputs, (validation score, lambda))."""
    best = None
    for bandwidth in ([None] if model in ("ridge", "ridge_coord") else analytic.BANDWIDTHS):
        out = fit(space_for(bandwidth))
        if best is None or out[-1][0] > best[0]:
            best = (out[-1][0], bandwidth, out)
    selected = f"lambda={best[2][-1][1]}" + ("" if best[1] is None else f";bandwidth={best[1]}")
    return best[2][:-1], selected


def spawn_relative_targets(records, target, map_size, map_center):
    """Class indices and class count for the two targets that split "position" into its parts.

    spawn_offset runs from -map_center to +map_center, so it is shifted to non-negative indices and has twice the
    classes; its chance level therefore differs from position's, which is one reason the ladder is read as a ratio
    to the observation baselines rather than as a difference in points.
    """
    from .memory_probes import spawn_targets  # deferred: memory_probes imports from this module
    y, _ = spawn_targets(records, target, map_size, map_center)
    if target == "spawn_offset":
        return np.rint(y).astype(np.int64) + map_center, 2 * map_center + 1
    return np.rint(y).astype(np.int64), map_center + 1


def run_position(records, splits, x, model, space_for, map_size, map_center, device, seed, mlp_args,
                 target="position"):
    if target == "position":
        y, n_classes = position_targets(records, map_size, map_center)
    else:
        y, n_classes = spawn_relative_targets(records, target, map_size, map_center)
    if y.min() < 0 or y.max() >= n_classes:
        raise ValueError(f"{target}: class indices {y.min()}..{y.max()} outside [0, {n_classes})")
    s = splits
    f, l = _tensor(device), _tensor(device, torch.long)
    if model == "linear":
        logits, sel = fit_logistic(f(x[s["train"]]), l(y[s["train"]]), f(x[s["validation"]]), l(y[s["validation"]]),
                                   f(x[s["test"]]), n_classes)
        pred = logits.argmax(2).cpu().numpy()
    elif model == "mlp":
        loss = lambda out, yy: nn.functional.cross_entropy(out.view(-1, n_classes, 2), yy)
        score = lambda out, yy: float((out.view(-1, n_classes, 2).argmax(1) == yy).float().mean())
        out, sel = fit_mlp(f(x[s["train"]]), l(y[s["train"]]), f(x[s["validation"]]), l(y[s["validation"]]),
                           f(x[s["test"]]), loss, score, 2 * n_classes, seed, **mlp_args)
        pred = out.view(-1, n_classes, 2).argmax(1).cpu().numpy()
    elif model == "mlp_coord":
        yf = y.astype(np.float32)
        mean, std = yf[s["train"]].mean(0), np.maximum(yf[s["train"]].std(0), 1e-6)
        z = lambda a: f((a - mean) / std)
        scale = torch.as_tensor(std, device=device)
        loss = lambda o, yy: nn.functional.smooth_l1_loss(o, yy, beta=1.0)   # Huber, standardised coordinates
        score = lambda o, yy: -float((((o - yy) * scale) ** 2).sum(1).sqrt().mean())   # validation distance, tiles
        out, sel = fit_mlp(f(x[s["train"]]), z(yf[s["train"]]), f(x[s["validation"]]), z(yf[s["validation"]]),
                           f(x[s["test"]]), loss, score, 2, seed, **mlp_args)
        pred = np.clip(np.rint(out.cpu().numpy() * std + mean), 0, n_classes - 1).astype(np.int64)
    elif model == "ridge_coord":
        (pred,), sel = _analytic(model, space_for,
                                 lambda space: analytic.position_coordinates(space, y, n_classes, s))
    else:
        (pred,), sel = _analytic(model, space_for, lambda space: analytic.position(space, y, n_classes, s))
    true = y[s["test"]]
    metrics = [
        ("accuracy_per_coordinate", "all", float((pred == true).mean()), 1.0 / n_classes),
        ("accuracy_both", "all", float((pred == true).all(1).mean()), 1.0 / n_classes ** 2),
        ("distance_error_tiles", "all", float(np.sqrt(((pred - true) ** 2).sum(1)).mean()), None),
    ]
    return metrics, {"pred": pred, "true": true, "record": s["test"]}, sel


def run_body(records, splits, x, target, model, space_for, device, seed, mlp_args):
    y = body_targets(records, target)
    s = splits
    f = _tensor(device)
    if model == "linear":
        out, sel = fit_ridge(f(x[s["train"]]), f(y[s["train"]]), f(x[s["validation"]]), f(y[s["validation"]]),
                             f(x[s["test"]]))
        pred = out.reshape(-1).cpu().numpy()
    elif model == "mlp":
        mean, std = float(y[s["train"]].mean()), max(float(y[s["train"]].std()), 1e-6)
        z = lambda a: f((a - mean) / std)
        loss = lambda o, yy: nn.functional.smooth_l1_loss(o.squeeze(1), yy, beta=1.0)  # Huber, standardised units
        score = lambda o, yy: -float((o.squeeze(1) - yy).abs().mean())
        out, sel = fit_mlp(f(x[s["train"]]), z(y[s["train"]]), f(x[s["validation"]]), z(y[s["validation"]]),
                           f(x[s["test"]]), loss, score, 1, seed, **mlp_args)
        pred = (out * std + mean).reshape(-1).cpu().numpy()
    else:
        (pred,), sel = _analytic(model, space_for, lambda space: analytic.body(space, y, s))
    true = y[s["test"]]
    null = float(np.abs(true - np.median(y[s["train"]])).mean())
    metrics = [("mae", "all", float(np.abs(pred - true).mean()), None), ("constant_predictor_mae", "all", null, None)]
    return metrics, {"pred": pred, "true": true, "record": s["test"]}, sel


def run_tile_type(records, splits, x, model, space_for, queries, map_size, map_center, device, seed, mlp_args,
                  query_dim, rff_dim, query_frame):
    q = queries
    if query_frame == "absolute":
        qf = query_features(q["row"], q["col"], map_size, map_center, query_dim)
    elif query_frame == "egocentric":
        qf = relative_query_features(q["row"], q["col"], records.meta["row"][q["record"]],
                                     records.meta["col"][q["record"]], map_center, query_dim)
    else:
        raise ValueError(f"query frame must be absolute or egocentric, got {query_frame!r}")
    if model == "rff":
        qs = splits_of(records.meta["split"][q["record"]])
        (pred,), sel = _analytic(model, lambda bandwidth: bandwidth, lambda bandwidth: analytic.tile_type_joint(
            x, q["record"], qf, q["label"], qs, rff_dim, bandwidth, seed, device))
        test = qs["test"]
    elif model == "mlp":
        feats = np.concatenate([x[q["record"]], qf], 1)
        qs = splits_of(records.meta["split"][q["record"]])
        f, l = _tensor(device), _tensor(device, torch.long)
        # Select on the validation loss, not accuracy: most queries (never seen, or seen long ago) are unpredictable,
        # so accuracy over all queries hardly moves while the predictable ones are learned and stopped fits early.
        out, sel = fit_mlp(f(feats[qs["train"]]), l(q["label"][qs["train"]]), f(feats[qs["validation"]]),
                           l(q["label"][qs["validation"]]), f(feats[qs["test"]]), nn.functional.cross_entropy,
                           lambda out, yy: -float(nn.functional.cross_entropy(out, yy)), 3, seed, **mlp_args)
        test, pred = qs["test"], out.argmax(1).cpu().numpy()
    elif model == "ridge":
        (test, pred), sel = _analytic(model, space_for,
                                      lambda space: (analytic.tile_type if query_frame == "absolute" else
                                                     analytic.tile_type_egocentric)(space, records, splits, q, map_size,
                                                                                    map_center))
    else:
        raise ValueError(f"no tile-type probe for model {model!r}")
    true, seen = q["label"][test], q["seen"][test]
    metrics = [("accuracy", "all", float((pred == true).mean()), 1 / 3),
               ("eligible_cells", "all", float(q["eligible"].sum()), None)]
    for name, mask in (("seen", seen), ("never_seen", ~seen)):
        if mask.any():
            metrics.append(("accuracy", name, float((pred[mask] == true[mask]).mean()), 1 / 3))
            metrics.append(("n_queries", name, float(mask.sum()), None))
    in_view, recency = q["in_view"][test], q["recency"][test]
    # in view, and seen before by steps since last in view; these subsets are not class-balanced: mean recall over
    # the classes present, chance 1 / their number
    subsets = [("in_view", in_view)] + [(f"recency_{lo}" if lo == hi else f"recency_{lo}-{hi if hi else ''}",
                                         (recency >= lo) & ((recency <= hi) if hi else True)) for lo, hi in RECENCY_BINS]
    for name, mask in subsets:
        if mask.any():
            classes = np.unique(true[mask])
            recall = [float((pred[mask & (true == k)] == k).mean()) for k in classes]
            metrics.append(("balanced_accuracy", name, float(np.mean(recall)), 1 / len(classes)))
            metrics.append(("n_queries", name, float(mask.sum()), None))
    rec = q["record"][test]
    extra = {"pred": pred, "true": true, "record": rec, "row": q["row"][test], "col": q["col"][test],
             "seen": seen, "in_view": in_view, "recency": recency,
             # the agent's own cell, so recency can be crossed with the distance to the queried cell offline
             "agent_row": records.meta["row"][rec], "agent_col": records.meta["col"][rec]}
    return metrics, extra, sel


# ------------------------------------------------------------------------------------------------------------- main
def _floats(text):
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}") from exc
    if not values or any(v < 0 for v in values):
        raise argparse.ArgumentTypeError(f"expected non-negative numbers, got {text!r}")
    return values


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Probe episode records (position, body state, tile type).")
    p.add_argument("--episodes-dir", required=True, help=".../episodes/<run>_NNNNNN/pool")
    p.add_argument("--config-path", required=True, help="run config (map size and centre)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True)
    p.add_argument("--record-set", choices=RECORD_SETS, required=True)
    p.add_argument("--age-band", default=None, metavar="LOW:HIGH",
                   help="fit and evaluate only on records with age in [LOW, HIGH); removes the age-composition "
                        "difference between rungs from the training distribution, not just from the evaluation")
    p.add_argument("--cap-per-split", type=int, default=None, metavar="N",
                   help="cut every split to exactly N records, so two runs are fitted on the same amount of data; "
                        "fails when a split cannot supply N")
    p.add_argument("--fixed-age", type=int, default=None, help="required with --record-set fixed")
    p.add_argument("--targets", required=True, help=f"comma-separated subset of {TARGETS}")
    p.add_argument("--inputs", required=True, help=f"comma-separated subset of {INPUTS + CONTROL_INPUTS}")
    p.add_argument("--models", required=True, help=f"comma-separated subset of {MODELS}; tile type has no linear model")
    p.add_argument("--split-seed", type=int, required=True, help="map-grouped split; also seeds the tile-type queries")
    p.add_argument("--refits", type=int, required=True, help=f"refits with seeds 0..refits-1 for {SEEDED_MODELS}; other models are fitted once")
    p.add_argument("--queries-per-class", type=int, required=True, help="tile type: queries per class and stratum per record")
    p.add_argument("--query-dim", type=int, required=True, help="sinusoidal position encoding dimension (queries, agent_position)")
    p.add_argument("--query-frame", choices=["absolute", "egocentric"], default=None,
                   help="tile type (required there): queried cell on the map, or relative to the agent's position")
    p.add_argument("--query-strata", choices=sorted(QUERY_STRATA), default=None,
                   help="tile type (required there): query cells the agent has seen only, or seen and never-seen cells")
    p.add_argument("--mlp-hidden", type=int, default=256,
                   help="width of the probe's two hidden layers; the ladder is a ratio of two capacity-limited "
                        "scores, so it has to be checked that the ordering does not move with this")
    p.add_argument("--mlp-batch-size", type=int, required=True)
    p.add_argument("--mlp-max-steps", type=int, required=True, help="optimiser steps per learning-rate/weight-decay setting at most")
    p.add_argument("--mlp-eval-every", type=int, required=True, help="validation every N optimiser steps")
    p.add_argument("--mlp-patience", type=int, required=True, help="validation evaluations without improvement before stopping")
    p.add_argument("--mlp-lrs", type=_floats, required=True, help="comma-separated learning rates, chosen on validation")
    p.add_argument("--mlp-weight-decays", type=_floats, required=True, help="comma-separated AdamW weight decays, chosen on validation")
    p.add_argument("--rff-dim", type=int, default=None, help="random Fourier features (required with the rff model)")
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--threads", type=int, required=True, help="torch CPU threads")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="fraction of the training maps to fit on (learning curves); the kept maps are nested across "
                        "fractions and validation and test maps are unchanged")
    return p.parse_args(argv)


def _subset(text, allowed, name):
    items = [x for x in text.split(",") if x]
    # projected inputs are generated (c_pca64, h_rand128, ...), so they are matched by pattern rather than listed
    bad = [x for x in items if x not in allowed
           and not (name == "inputs" and (PROJECTED_PATTERN.fullmatch(x) or is_combined(x)))]
    if not items or bad or len(set(items)) != len(items):
        raise SystemExit(f"--{name}: {bad or items} must be distinct values from {allowed}, "
                         f"or match {PROJECTED_PATTERN.pattern}")
    return items


def code_version():
    out = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "describe", "--always", "--dirty",
                          "--abbrev=7"], capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        raise SystemExit(f"cannot determine the code version from git: {out.stderr.strip()}")
    return out.stdout.strip()


def main(argv=None):
    args = parse_args(argv)
    targets = _subset(args.targets, TARGETS, "targets")
    inputs = _subset(args.inputs, INPUTS + CONTROL_INPUTS, "inputs")
    models = _subset(args.models, MODELS, "models")
    if targets == ["tile_type"] and models == ["linear"]:
        raise SystemExit("tile_type has no linear model; use ridge, rff or mlp")
    for coord in ("ridge_coord", "mlp_coord"):
        if coord in models and any(t not in POSITION_TARGETS for t in targets):
            raise SystemExit(f"{coord} fits coordinates and takes only {', '.join(POSITION_TARGETS)} as targets")
    if ("tile_type" in targets) != (args.query_frame is not None):
        raise SystemExit("--query-frame is required with the tile_type target and only there")
    if ("tile_type" in targets) != (args.query_strata is not None):
        raise SystemExit("--query-strata is required with the tile_type target and only there")
    if ("rff" in models) != (args.rff_dim is not None):
        raise SystemExit("--rff-dim is required with the rff model and only there")
    if args.refits < 1:
        raise SystemExit("--refits must be >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    torch.set_num_threads(args.threads)
    warnings.filterwarnings("ignore", message="Initializing zero-element tensors is a no-op")  # "none" input

    age_tag = args.fixed_age if args.fixed_age is not None else ""
    fits = [(target, inp, model, refit) for inp in inputs for refit in range(args.refits) for target in targets
            for model in models
            if not (target == "tile_type" and model == "linear") and (refit == 0 or model in SEEDED_MODELS)
            and not (inp == "none" and model == "rff" and target != "tile_type")]
    if "none" in inputs and "rff" in models and targets != ["tile_type"]:
        print("note: rff on the empty input 'none' only for tile type (query position alone); for the other targets "
              "random features of nothing are the constant that ridge on 'none' already fits")
    tag = lambda target: f"_{args.query_frame}_{args.query_strata}" if target == "tile_type" else ""
    pred_path = lambda t: os.path.join(args.out_dir, f"pred_{args.record_set}{age_tag}_{t[0]}{tag(t[0])}_{t[1]}_{t[2]}"
                                                     f"_split{args.split_seed}_refit{t[3]}.npz")
    done = [t for t in fits if os.path.exists(pred_path(t))]
    if done:
        raise SystemExit(f"{len(done)} of {len(fits)} fits already have predictions in {args.out_dir} "
                         f"(e.g. {os.path.basename(pred_path(done[0]))}); use a new --out-dir")
    csv_path = os.path.join(args.out_dir, "results.csv")
    new_file = not os.path.exists(csv_path)
    if not new_file:
        with open(csv_path) as fh:
            if next(csv.reader(fh)) != RESULT_FIELDS:
                raise SystemExit(f"{csv_path} has a different header; use a new --out-dir")
    version = code_version()

    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    map_size, map_center = env["map_size"], env["map_center"]
    records = load_records(args.episodes_dir, args.record_set, args.split_seed, args.fixed_age)
    # learning curves: drop training maps before anything reads the split labels, so every probe respects it
    records.meta["split"] = subsample_train_maps(records.meta["split"], records.meta["map_id"], args.train_fraction,
                                                 args.split_seed + LEARNING_CURVE_SEED)
    if args.age_band is not None:
        low, high = (int(v) for v in args.age_band.split(":"))
        records.meta["split"] = restrict_to_age_band(records.meta["split"], records.meta["age"], low, high)
    if args.cap_per_split is not None:
        records.meta["split"] = cap_each_split(records.meta["split"], args.cap_per_split,
                                               args.split_seed + AGE_BAND_SEED)
    splits = splits_of(records.meta["split"])
    if args.age_band is not None or args.cap_per_split is not None:
        print("band/cap in force: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()), flush=True)
    queries = None
    if "tile_type" in targets:
        queries = tile_type_queries(records, map_size, map_center, args.queries_per_class,
                                    np.random.default_rng(args.split_seed), args.query_strata)
    mlp_args = {"batch_size": args.mlp_batch_size, "max_steps": args.mlp_max_steps, "eval_every": args.mlp_eval_every,
                "patience": args.mlp_patience, "lrs": args.mlp_lrs, "weight_decays": args.mlp_weight_decays,
                "hidden": args.mlp_hidden}
    spaces, space_key = {}, None
    os.makedirs(args.out_dir, exist_ok=True)
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        for t in fits:
            target, inp, model, refit = t
            if space_key != (inp, refit):  # feature spaces are shared by the targets of one input and refit
                spaces, space_key = {}, (inp, refit)
            start = time.time()
            x = probe_input(records, inp, map_size, map_center, args.query_dim)

            def space_for(bandwidth, model=model, x=x, refit=refit):
                key = (model, bandwidth)
                if key not in spaces:
                    spaces[key] = analytic.FeatureSpace(x, splits, args.device, seed=refit, bandwidth=bandwidth,
                                                        rff_dim=args.rff_dim if model == "rff" else None)
                return spaces[key]

            if target in ("position", "spawn_position", "spawn_offset"):
                metrics, extra, sel = run_position(records, splits, x, model, space_for, map_size, map_center,
                                                   args.device, refit, mlp_args, target)
            elif target == "tile_type":
                metrics, extra, sel = run_tile_type(records, splits, x, model, space_for, queries, map_size, map_center,
                                                    args.device, refit, mlp_args, args.query_dim, args.rff_dim,
                                                    args.query_frame)
            else:
                metrics, extra, sel = run_body(records, splits, x, target, model, space_for, args.device, refit, mlp_args)
            seconds = time.time() - start
            sizes = ({k: len(v) for k, v in splits_of(records.meta["split"][queries["record"]]).items()}
                     if target == "tile_type" else {k: len(v) for k, v in splits.items()})
            base = {"run": args.run_id, "ckp": args.ckp, "record_set": args.record_set, "fixed_age": age_tag,
                    "query_frame": args.query_frame if target == "tile_type" else "",
                    "target": target, "input": inp, "input_contains_target": contains_target(target, inp),
                    "model": model, "split_seed": args.split_seed, "refit": refit, "n_train": sizes["train"],
                    "n_val": sizes["validation"], "n_test": sizes["test"], "selected": sel,
                    "seconds": round(seconds, 2), "code_version": version,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
            for metric, stratum, value, chance in metrics:
                writer.writerow({**base, "metric": metric, "stratum": stratum, "value": value,
                                 "chance": "" if chance is None else chance})
            fh.flush()
            np.savez_compressed(pred_path(t), **extra)
            print(f"{os.path.basename(pred_path(t))[5:-4]}: {[(m, st, round(v, 4)) for m, st, v, _ in metrics]} "
                  f"({seconds:.1f} s, {sel})", flush=True)


if __name__ == "__main__":
    main()
