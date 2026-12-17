#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

Which model predicts a NEW SESSION better, Model B or Model D? PSIS-LOO (Compare_D.py)
leaves out one trial at a time, with the rest of its session known. Here whole
sessions are left out: 10 folds, balanced over distractor amplitude. Each model is
fit to the other sessions and scored on the sessions left out.

Main score, fixed before any result was seen: the log predictive density of all
responses of a left-out session together,
    log mean over draws of  integral p(session's responses | session parameters) p(session parameters | hyperparameters).
The integral is a Monte Carlo average over N_NEW new sessions per posterior draw; hands
(and, in Model B, conditions) are independent given the hyperparameters, so it is taken
per hand (per hand and condition). Model D knows the new session's distractor amplitude;
Model B has no use for it.
Second score: each trial of the new session predicted on its own.

Job number i is fold i // 2 with model 'BD'[i % 2], one core each:
    python KFold_Sessions_D.py fit --first 0 --last 19
    python KFold_Sessions_D.py summarize
On a computing server: SCRIPT=KFold_Sessions_D bash Run_Calibration_D.sh FIRST LAST

@author: vmschroe
"""

import os
for var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[var] = '1'          # one core per job; has to be set before numpy is imported

import argparse
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

MODEL_DIR = Path(__file__).resolve().parent
REPO = MODEL_DIR.parent
SEED, N_FOLDS, N_NEW, CHAINS = 20261222, 10, 250, 4
TARGET_ACCEPT = {'B': 0.8, 'D': 0.95}


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def make_folds(amp):
    """Fold of every session: sessions sorted by amplitude (ties at random) are dealt out, each fold once per round."""
    rng = np.random.default_rng(SEED)
    order = np.lexsort((rng.random(len(amp)), amp))
    folds = np.empty(len(amp), int)
    for start in range(0, len(amp), N_FOLDS):
        block = order[start:start + N_FOLDS]
        folds[block] = rng.permutation(N_FOLDS)[:len(block)]
    return folds


def new_session_probs(model, post, d_s, x, rng):
    """P(high) for new sessions: list of independent blocks of (sample, new session, cells, stimulus), with the
    (hand, condition) cells of each block."""
    get = lambda name, *dims: post[name].transpose('sample', *dims).values[..., None]
    z = lambda: rng.standard_normal((post.sizes['sample'], N_NEW))
    blocks = []
    if model == 'D':
        mu, sig = get('mu_betas', 'betas', 'groups'), get('sig_betas', 'betas', 'groups')
        gh, gl, b2, b3 = get('gam_h', 'groups', 'conditions'), get('gam_l', 'groups', 'conditions'), get('b2', 'groups'), get('b3', 'groups')
        for h in range(2):
            b0, b1 = mu[:, 0, h] + sig[:, 0, h] * z(), np.exp(mu[:, 1, h] + sig[:, 1, h] * z())
            p = [gh[:, h, c, None] + (1 - gh[:, h, c, None] - gl[:, h, c, None])
                 * expit((b0 + c * (b3[:, h] + b2[:, h] * d_s))[..., None] + b1[..., None] * x) for c in range(2)]
            blocks.append((np.stack(p, axis=2), [(h, 0), (h, 1)]))
    else:
        # Build_Model_B.py indexes the gamma hyperparameters with the 'betas' dim: b0 -> gam_h, b1 -> gam_l
        mu, sig, mg, sg = (get(v, 'betas', 'groups') for v in ['mu_betas', 'sig_betas', 'mu_gams', 'sig_gams'])
        for g in range(4):                                   # left_uni, left_bi, right_uni, right_bi
            b0, b1 = mu[:, 0, g] + sig[:, 0, g] * z(), mu[:, 1, g] + sig[:, 1, g] * z()
            gh, gl = 0.25 * expit(mg[:, 0, g] + sg[:, 0, g] * z()), 0.25 * expit(mg[:, 1, g] + sg[:, 1, g] * z())
            p = gh[..., None] + (1 - gh - gl)[..., None] * expit(b0[..., None] + b1[..., None] * x)
            blocks.append((p[:, :, None, :], [(g // 2, g % 2)]))
    return blocks


def score(blocks, k, n):
    """Joint log predictive density of a session with counts k of n (hand, cond, stim), and the trial-by-trial one."""
    per_draw, single, p_mean = 0, 0, np.empty(k.shape)
    for p, cells in blocks:
        p = np.clip(p, 1e-8, 1 - 1e-8)
        kk, nn = (np.array([a[c] for c in cells]) for a in (k, n))
        loglik = (kk * np.log(p) + (nn - kk) * np.log1p(-p)).sum(axis=(2, 3))
        per_draw = per_draw + logsumexp(loglik, axis=1) - np.log(loglik.shape[1])
        for j, c in enumerate(cells):
            p_mean[c] = p[:, :, j].mean(axis=(0, 1))
            single += (kk[j] * np.log(p_mean[c]) + (nn[j] - kk[j]) * np.log1p(-p_mean[c])).sum()
    return float(logsumexp(per_draw) - np.log(len(per_draw))), float(single), p_mean


def fit(args):
    import arviz as az
    import pymc as pm

    data_B, data_D = (load(REPO / f"Model_{m}" / f"Data_{m}" / f"ReadyData_Sirius_{m}.pkl") for m in 'BD')
    assert np.array_equal(data_B['resp'], data_D['resp']) and np.array_equal(data_B['sess_idx'], data_D['sess_idx'])
    assert np.array_equal(data_B['grp_idx'], data_D['grp_idx'] * 2 + data_D['cond_idx'])      # Model B's groups: hand, then condition
    sess, resp, names = data_D['sess_idx'], data_D['resp'], list(data_D['dates_sess_idx'])
    folds = make_folds(np.round(data_D['sess_x_dist'] * data_D['x_sig']).astype(int))
    stims = np.unique(data_D['stim_amp'])
    cell = np.ravel_multi_index((sess, data_D['grp_idx'], data_D['cond_idx'], np.searchsorted(stims, data_D['stim_amp'])), (len(names), 2, 2, len(stims)))
    n = np.bincount(cell, minlength=len(names) * 4 * len(stims)).reshape(len(names), 2, 2, len(stims))
    k = np.bincount(cell, weights=resp, minlength=n.size).reshape(n.shape)
    x = (stims - data_D['x_mu']) / data_D['x_sig']

    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.first, args.last + 1, args.step):
        fold, m = i // 2, 'BD'[i % 2]
        path = args.out / f"fold_{fold}_{m}.json"
        if path.exists():
            print(f"fold {fold}, model {m}: already saved, skipped", flush=True)
            continue
        start = time.time()
        train = folds[sess] != fold
        # all 42 sessions stay in the model; those left out have no trials, so nothing about them is learned
        ns = {'sess_idx': sess[train], 'sessions': names, 'obs_data': resp[train]}
        if m == 'D':
            ns |= {v: data_D[v][train] for v in ['x_stim', 'cond_idx', 'grp_idx']} | {'sess_x_dist': data_D['sess_x_dist']}
        else:
            ns |= {v: data_B[v][train] for v in ['cov_mat', 'grp_idx']}
        exec((REPO / f"Model_{m}" / f"Build_Model_{m}.py").read_text(), ns)
        with ns[f'model_{m}']:
            trace = pm.sample(draws=args.draws, tune=args.tune, chains=CHAINS, cores=1, target_accept=TARGET_ACCEPT[m],
                              random_seed=SEED + i, progressbar=False)
        hyper = ['mu_betas', 'sig_betas'] + (['mu_gams', 'sig_gams'] if m == 'B' else ['b2', 'b3', 'gam_h', 'gam_l'])
        diag = az.summary(trace, var_names=hyper, kind='diagnostics', round_to='none')
        post = trace.posterior.stack(sample=('chain', 'draw'))
        rng = np.random.default_rng([SEED, i])
        sessions = []
        for s in np.flatnonzero(folds == fold):
            joint, single, p = score(new_session_probs(m, post, data_D['sess_x_dist'][s], x, rng), k[s], n[s])
            again = score(new_session_probs(m, post, data_D['sess_x_dist'][s], x, rng), k[s], n[s])[0]      # Monte Carlo error
            # check of the formulas above: the model's own draws for this unseen session must give the same P(high)
            own = lambda name: post[name].isel(sessions=s).transpose('sample', ...).values
            beta = own('beta_vec')                                                                     # (sample, betas, groups)
            if m == 'D':
                gh, gl = (post[g].transpose('sample', 'groups', 'conditions').values[..., None] for g in ['gam_h', 'gam_l'])
                eta = (beta[:, 0, :, None] + own('delta')[..., None] * np.arange(2))[..., None] + beta[:, 1, :, None, None] * x
            else:
                gh, gl = (own(g).reshape(-1, 2, 2, 1) for g in ['gam_h', 'gam_l'])
                eta = (beta[:, 0, :, None] + beta[:, 1, :, None] * x).reshape(-1, 2, 2, len(x))
            gap = np.abs((gh + (1 - gh - gl) * expit(eta)).mean(0) - p).max()
            sessions.append({'session': names[s], 'distractor': round(float(data_D['sess_x_dist'][s] * data_D['x_sig'])), 'trials': int(n[s].sum()),
                             'joint': joint, 'joint_again': again, 'single': single, 'check_gap': float(gap)})
        result = {'fold': fold, 'model': m, 'draws': args.draws, 'tune': args.tune, 'seed': SEED, 'sessions': sessions,
                  'divergences': int(trace.sample_stats['diverging'].sum()), 'r_hat': float(diag['r_hat'].max()),
                  'ess': float(min(diag['ess_bulk'].min(), diag['ess_tail'].min())), 'minutes': (time.time() - start) / 60}
        tmp = path.with_suffix('.tmp')                       # written whole or not at all
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        print(f"fold {fold}, model {m}: {result['minutes']:.1f} min, divergences {result['divergences']}, r_hat {result['r_hat']:.3f}, "
              f"largest check gap {max(s['check_gap'] for s in sessions):.3f}", flush=True)


def summarize(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    runs = [json.loads(p.read_text()) for p in sorted(args.out.glob('fold_*.json'))]
    if not runs:
        raise SystemExit(f"no saved folds in {args.out}")
    assert len({(r['draws'], r['tune'], r['seed']) for r in runs}) == 1, "the saved folds mix different settings"
    long = pd.DataFrame([s | {'model': r['model'], 'fold': r['fold']} for r in runs for s in r['sessions']])
    wide = long.pivot(index=['session', 'distractor', 'trials', 'fold'], columns='model', values=['joint', 'single', 'joint_again']).dropna()
    lines = []
    def report(text=''):
        print(text)
        lines.append(str(text))
    report(f"New-session prediction, Model D against Model B: {len(wide)} of 42 sessions scored, {N_FOLDS} folds, {runs[0]['draws']} draws x {CHAINS} chains, {N_NEW} new sessions per draw")
    rows = []
    for name, label in [('joint', 'whole session (main score)'), ('single', 'trial by trial')]:
        diff = wide[name]['D'] - wide[name]['B']
        se = np.sqrt(len(diff)) * diff.std(ddof=1)
        rows.append({'score': label, 'Model B': wide[name]['B'].sum(), 'Model D': wide[name]['D'].sum(), 'D - B': diff.sum(), 'se': se, 'z': diff.sum() / se,
                     'sessions favoring D': int((diff > 0).sum())})
    report(pd.DataFrame(rows).round(2).to_string(index=False))
    diff = (wide['joint']['D'] - wide['joint']['B']).rename('D - B').reset_index()
    report("\nWhole-session score by distractor amplitude (um)")
    report(diff.groupby('distractor')['D - B'].agg(['size', 'sum', 'mean']).round(2).to_string())
    report("\nEvery session, sorted by the difference")
    report(diff.sort_values('D - B').round(2).to_string(index=False))
    report("\nChecks")
    error = (long['joint'] - long['joint_again']).abs().groupby(long['model']).max()
    report("largest Monte Carlo difference between two evaluations of one session's score: " + ", ".join(f"{m} {v:.2f}" for m, v in error.items()))
    report("largest gap to the model's own P(high) for the unseen sessions: " + ", ".join(f"{m} {v:.3f}" for m, v in long.groupby('model')['check_gap'].max().items()))
    d = pd.DataFrame([{v: r[v] for v in ['model', 'divergences', 'r_hat', 'ess', 'minutes']} for r in runs]).groupby('model')
    report(d.agg({'divergences': 'sum', 'r_hat': 'max', 'ess': 'min', 'minutes': 'median'}).round(3).to_string())
    args.results.write_text("\n".join(lines) + "\n")

    args.plots.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    jitter = np.random.default_rng(0).uniform(-0.6, 0.6, len(diff))
    ax.axhline(0, color='#8a8984', linestyle='--', linewidth=1)
    ax.plot(diff['distractor'] + jitter, diff['D - B'], 'o', color='#2a78d6', alpha=0.75)
    ax.set_xlabel(r'distractor amplitude of the left-out session ($\mu m$)')
    ax.set_ylabel('log predictive density, D − B\n(> 0 favors Model D)')
    fig.savefig(args.plots / "kfold_sessions.png", dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Leave-sessions-out comparison of Models B and D")
    parser.add_argument('mode', choices=['fit', 'summarize'])
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--last', type=int, default=2 * N_FOLDS - 1)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--draws', type=int, default=1000)
    parser.add_argument('--tune', type=int, default=1000)
    parser.add_argument('--out', type=Path, default=MODEL_DIR / "KFold_Sessions_D")
    parser.add_argument('--results', type=Path, default=MODEL_DIR / "KFold_Sessions_D_Results.txt")
    parser.add_argument('--plots', type=Path, default=MODEL_DIR / "Plots_D" / "Compare_Plots_D")
    args = parser.parse_args()
    fit(args) if args.mode == 'fit' else summarize(args)
