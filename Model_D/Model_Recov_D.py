#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

Model recovery study for Model D against Models A, B and C: can PSIS-LOO tell which
of the four generated a dataset? It extends Model_C/Model_Recov_C.py, with the same
data generators for A, B and C.

A replicate draws one dataset from each model on the real trial design, and fits all
four models to each. True values are posterior means of the real-data fits, so that
the synthetic data resemble the real data; they only generate data, and no prior
depends on them. Session-level parameters are drawn afresh from the hyperparameters.

Dataset number i is replicate i // 4 from model 'ABCD'[i % 4]. Each dataset is one
single-core job with its own seed and file, as in Calibration_D.py:

    python Model_Recov_D.py fit --first 0 --last 39
    python Model_Recov_D.py summarize

On a computing server: SCRIPT=Model_Recov_D bash Run_Calibration_D.sh FIRST LAST

@author: vmschroe
"""

import os
for var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[var] = '1'          # one core per job; has to be set before numpy is imported

import argparse
import json
import pickle
import socket
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
REPO = MODEL_DIR.parent
MODELS = 'ABCD'
PAIRS = [('D', 'A'), ('D', 'B'), ('D', 'C'), ('C', 'B')]      # elpd_diff_XY = elpd(X) - elpd(Y)
SEED = 20261220
CHAINS = 4
TARGET_ACCEPT = {'A': 0.8, 'B': 0.8, 'C': 0.8, 'D': 0.95}      # as in each model's own fits


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def invlogit(x):
    return 1 / (1 + np.exp(-x))


def generators(data_AB, data_C, data_D):
    """Functions that simulate responses from each model at its real-data posterior means."""
    sys.path.insert(0, str(REPO / "Model_C"))
    from SynthData_C import GROUPS, HYPER_NAMES, sample_session_params, simulate_resp
    import arviz as az

    groups = sorted(data_AB['names_grp_idx'], key=data_AB['names_grp_idx'].get)
    sess, n_sess = data_D['sess_idx'], len(data_D['dates_sess_idx'])
    grp, x = data_AB['grp_idx'], data_D['x_stim']
    means = {m: load(REPO / f"Model_{m}" / f"Results_{m}.pkl")['az_summary_trace']['mean'] for m in 'ABC'}
    get = lambda m, var, beta=None: np.array([means[m][f"{var}[{beta + ', ' if beta else ''}{g}]"] for g in groups])
    psi = lambda gh, gl, eta: gh + (1 - gh - gl) * invlogit(eta)

    def simulate_A(rng):
        gh, gl, b0, b1 = get('A', 'gam_h'), get('A', 'gam_l'), get('A', 'beta_vec', 'b0'), get('A', 'beta_vec', 'b1')
        return rng.binomial(1, psi(gh[grp], gl[grp], b0[grp] + b1[grp] * x))

    def simulate_B(rng):
        # Build_Model_B.py indexes the gamma hyperparameters with the 'betas' dim: b0 -> gam_h, b1 -> gam_l
        draw = lambda var, beta: (get('B', f'mu_{var}', beta)[:, None]
                                  + get('B', f'sig_{var}', beta)[:, None] * rng.standard_normal((len(groups), n_sess)))[grp, sess]
        b0, b1 = draw('betas', 'b0'), draw('betas', 'b1')
        gh, gl = 0.25 * invlogit(draw('gams', 'b0')), 0.25 * invlogit(draw('gams', 'b1'))
        return rng.binomial(1, psi(gh, gl, b0 + b1 * x))

    def simulate_C(rng):
        true = pd.DataFrame({h: {f'{s}_{b}': means['C'][f'{s}_betas[{b}, {h}]'] for s in ('mu', 'sig') for b in ('b0', 'b1', 'b2')}
                                | {f'{s}_{g}': means['C'][f'{s}_gams[{g}, {h}]'] for s in ('mu', 'sig') for g in ('gam_h', 'gam_l')}
                             for h in GROUPS}).loc[HYPER_NAMES, GROUPS]
        return simulate_resp(sample_session_params(true, n_sess, rng), data_C['cov_mat'], data_C['grp_idx'], sess, rng)

    def simulate_D(rng):
        post = az.from_netcdf(MODEL_DIR / "Trace_D.nc").posterior
        mean = lambda name: post[name].mean(('chain', 'draw')).values
        mu, sig, gh, gl = mean('mu_betas'), mean('sig_betas'), mean('gam_h'), mean('gam_l')       # (betas, hands), (hands, conditions)
        hand, cond = data_D['grp_idx'], data_D['cond_idx']
        b = mu[..., None] + sig[..., None] * rng.standard_normal((2, 2, n_sess))
        shift = mean('b3')[hand] + mean('b2')[hand] * data_D['sess_x_dist'][sess]
        eta = b[0][hand, sess] + np.exp(b[1][hand, sess]) * x + shift * cond
        return rng.binomial(1, psi(gh[hand, cond], gl[hand, cond], eta))

    return {'A': simulate_A, 'B': simulate_B, 'C': simulate_C, 'D': simulate_D}


def fit(args):
    import arviz as az
    import pymc as pm

    data_AB, data_C, data_D = (load(REPO / f"Model_{m}" / f"Data_{m}" / f"ReadyData_Sirius_{m}.pkl") for m in 'BCD')
    for other in (data_AB, data_C):      # compared trial by trial, so the trials must be the same and in the same order
        assert np.array_equal(data_D['resp'], other['resp']) and np.array_equal(data_D['sess_idx'], other['sess_idx'])
        assert np.allclose(data_D['x_stim'], other['cov_mat'][:, 1])
    simulate = generators(data_AB, data_C, data_D)

    models = {}
    for m, design in zip(MODELS, [data_AB, data_AB, data_C, data_D]):
        names = ['x_stim', 'cond_idx', 'grp_idx', 'sess_x_dist'] if m == 'D' else ['cov_mat', 'grp_idx'] + (['sess_x_dist'] if m == 'C' else [])
        ns = {k: design[k] for k in names} | {'sess_idx': data_D['sess_idx'], 'sessions': list(data_D['dates_sess_idx']),
                                              'obs_data': np.zeros(len(data_D['resp']), dtype=int)}
        exec((REPO / f"Model_{m}" / f"Build_Model_{m}.py").read_text(), ns)
        models[m] = ns[f'model_{m}']

    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.first, args.last + 1, args.step):
        path = args.out / f"data_{i:03d}.json"
        if path.exists():
            print(f"dataset {i}: already saved, skipped", flush=True)
            continue
        rng = np.random.default_rng([SEED, i])
        true_model = MODELS[i % 4]
        obs = simulate[true_model](rng)
        row = {'dataset': i, 'rep': i // 4, 'true_model': true_model, 'host': socket.gethostname(),
               'draws': args.draws, 'tune': args.tune, 'seed': SEED, 'mean_resp': float(obs.mean())}
        loo = {}
        for m, model in models.items():
            start = time.time()
            with model:
                pm.set_data({'obs_data': obs})
                trace = pm.sample(draws=args.draws, tune=args.tune, chains=CHAINS, cores=1, target_accept=TARGET_ACCEPT[m],
                                  random_seed=int(rng.integers(2**31)), progressbar=False, idata_kwargs={'log_likelihood': True})
            loo[m] = az.loo(trace, pointwise=True)
            # the sign of Model B's z_sig_* is unidentified and has no effect (see Model_Recov_BA_Report), so leave them out
            checked = [v.name for v in model.free_RVs if not (m == 'B' and v.name.startswith('z_sig_'))] + [v.name for v in model.deterministics]
            row |= {f'elpd_{m}': float(loo[m].elpd_loo), f'p_loo_{m}': float(loo[m].p_loo), f'max_k_{m}': float(loo[m].pareto_k.max()),
                    f'r_hat_{m}': float(az.rhat(trace, var_names=checked).to_array().max()),
                    f'ess_{m}': float(az.ess(trace, var_names=checked).to_array().min()),
                    f'divergences_{m}': int(trace.sample_stats['diverging'].sum()), f'minutes_{m}': (time.time() - start) / 60}
            del trace                                    # its log likelihood is ~400 MB
            print(f"dataset {i} (from {true_model}), model {m}: {row[f'minutes_{m}']:.1f} min, divergences {row[f'divergences_{m}']}, "
                  f"r_hat {row[f'r_hat_{m}']:.3f}", flush=True)
        for a, b in PAIRS:
            diff = loo[a].loo_i.values - loo[b].loo_i.values
            row[f'diff_{a}{b}'], row[f'dse_{a}{b}'] = float(diff.sum()), float(np.sqrt(diff.size * diff.var()))
        row['selected'] = max(MODELS, key=lambda m: row[f'elpd_{m}'])
        tmp = path.with_suffix('.tmp')                   # written whole or not at all
        tmp.write_text(json.dumps(row))
        tmp.replace(path)
        print(f"dataset {i}: saved", flush=True)


def summarize(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    files = sorted(args.out.glob('data_*.json'))
    if not files:
        raise SystemExit(f"no saved datasets in {args.out}")
    r = pd.DataFrame([json.loads(p.read_text()) for p in files])
    assert len(r[['draws', 'tune', 'seed']].drop_duplicates()) == 1, "the saved datasets mix different settings"
    for a, b in PAIRS:
        r[f'z_{a}{b}'] = r[f'diff_{a}{b}'] / r[f'dse_{a}{b}']
    selection = pd.crosstab(r['true_model'], r['selected']).reindex(index=list(MODELS), columns=list(MODELS), fill_value=0)
    selection.index.name, selection.columns.name = 'generating model', 'selected model'
    worst = pd.DataFrame({m: {'max r_hat': r[f'r_hat_{m}'].max(), 'min bulk ESS': r[f'ess_{m}'].min(), 'divergences': r[f'divergences_{m}'].sum(),
                              'fits with divergences': (r[f'divergences_{m}'] > 0).sum(), 'max Pareto k': r[f'max_k_{m}'].max(),
                              'median minutes': r[f'minutes_{m}'].median()} for m in MODELS})
    pairs = [f'{q}_{a}{b}' for a, b in PAIRS for q in ('diff', 'z')]
    text = "\n\n".join([
        f"Model recovery, Model D against Models A, B and C: {len(r)} datasets, {CHAINS} chains x {r['draws'][0]} draws ({r['tune'][0]} tune), seed {SEED}",
        "Selected = highest elpd_loo\n" + selection.to_string(),
        "diff_XY = elpd_loo(X) - elpd_loo(Y), z_XY = diff / its standard error: min, median, max over replicates\n"
        + r.groupby('true_model')[pairs].agg(['min', 'median', 'max']).T.round(2).to_string(),
        "Per dataset\n" + r[['rep', 'true_model', 'selected'] + pairs].sort_values(['true_model', 'rep']).round(2).to_string(index=False),
        "Worst diagnostics by fitted model\n" + worst.round(3).to_string()])
    print(text)
    args.results.write_text(text + "\n")

    args.plots.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharey='row', constrained_layout=True)
    for row_axes, (a, b) in zip(axes, PAIRS[:3]):
        for ax, true_model in zip(row_axes, MODELS):
            d = r[r['true_model'] == true_model]
            ax.errorbar(d['rep'] + 1, d[f'diff_{a}{b}'], yerr=2 * d[f'dse_{a}{b}'], fmt='o', color='#2a78d6')
            ax.axhline(0, linestyle='--', linewidth=1, color='#8a8984')
        row_axes[0].set_ylabel(f'elpd({a}) − elpd({b}), ± 2 dse\n(> 0 favors {a})')
    for ax, true_model in zip(axes[0], MODELS):
        ax.set_title(f'Data from Model {true_model}:\n{selection.loc[true_model, true_model]}/{selection.loc[true_model].sum()} select {true_model}', fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel('replicate')
    fig.savefig(args.plots / "elpd_diff_by_replicate.png", dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Model recovery of Models A, B, C and D")
    parser.add_argument('mode', choices=['fit', 'summarize'])
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--last', type=int, default=39)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--draws', type=int, default=1000)
    parser.add_argument('--tune', type=int, default=1000)
    parser.add_argument('--out', type=Path, default=MODEL_DIR / "Model_Recov_D")
    parser.add_argument('--results', type=Path, default=MODEL_DIR / "Model_Recov_D_Results.txt")
    parser.add_argument('--plots', type=Path, default=MODEL_DIR / "Plots_D" / "Model_Recov_Plots_D")
    args = parser.parse_args()
    fit(args) if args.mode == 'fit' else summarize(args)
