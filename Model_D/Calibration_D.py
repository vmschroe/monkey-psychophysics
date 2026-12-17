#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

Steps 6 and 8-11 of the workflow for Model D: fit an ensemble of datasets simulated
from the model's own prior, and check the fits against the values that made the data.
    - Algorithmic calibration: sampler diagnostics of every fit, and simulation-based
      calibration (SBC). If the posteriors are right, the rank of the true value among
      the posterior draws is uniform over the ensemble.
    - Inferential calibration: posterior z-score against contraction.

The trial design is the real one; the real responses are never used.

    python Calibration_D.py fit --first 0 --last 19            fit simulations 0 to 19
    python Calibration_D.py fit --first 0 --last 99 --step 4   every 4th of them (for parallel jobs)
    python Calibration_D.py summarize                          results and figures from all saved fits

Each fit runs on one core, its chains one after another, so a job is one core. Each
simulation has its own seed and file (Calibration_D/sim_0000.json), so jobs can be
split in any way and saved simulations are skipped on a restart. Run_Calibration_D.sh
starts the jobs on a department computing server.

@author: vmschroe
"""

import os
for var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[var] = '1'          # one core per job; has to be set before numpy is imported

import argparse
import hashlib
import json
import pickle
import socket
import time
from pathlib import Path
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
SEED = 20261218
CHAINS = 4
N_RANK = 255                       # thinned draws used for the SBC ranks, so ranks run from 0 to 255
PRIOR_SD = {'mu0': 1, 'mu1': 0.5, 'sig0': 0.6 * np.sqrt(1 - 2 / np.pi), 'sig1': 0.3 * np.sqrt(1 - 2 / np.pi), 'b2': 0.75, 'b3': 1.5}


def quantities(ds, x_sig):
    """Hand-level quantities as {name: array over (chain, draw)}; works for the prior and the posterior."""
    out = {}
    for hand in ['left', 'right']:
        d = ds.sel(groups=hand)
        b2, b3 = d['b2'], d['b3']
        out |= {f'mu0 {hand}': d['mu_betas'].sel(betas='b0'), f'mu1 {hand}': d['mu_betas'].sel(betas='b1'),
                f'sig0 {hand}': d['sig_betas'].sel(betas='b0'), f'sig1 {hand}': d['sig_betas'].sel(betas='b1'),
                f'b2 {hand}': b2, f'b3 {hand}': b3,
                f'shift6 {hand}': b3 + b2 * 6 / x_sig, f'shift32 {hand}': b3 + b2 * 32 / x_sig}
        for g in ['gam_h', 'gam_l']:
            for c in ['uni', 'bi']:
                out[f'{g} {c} {hand}'] = d[g].sel(conditions=c)
    return {k: v.transpose('chain', 'draw').values for k, v in out.items()}


def fit(args):
    import arviz as az
    import pymc as pm

    with open(MODEL_DIR / "Data_D" / "ReadyData_Sirius_D.pkl", "rb") as f:
        data_dict = pickle.load(f)
    ns = {k: data_dict[k] for k in ['x_stim', 'cond_idx', 'grp_idx', 'sess_idx', 'sess_x_dist']}
    ns['sessions'] = list(data_dict['dates_sess_idx'])
    ns['obs_data'] = np.zeros_like(data_dict['resp'])     # only sets the shape; the responses stay unused
    x_sig = data_dict['x_sig']
    del data_dict
    source = (MODEL_DIR / "Build_Model_D.py").read_text()
    exec(source, ns)
    model = ns['model_D']
    settings = {'draws': args.draws, 'tune': args.tune, 'target_accept': args.target_accept, 'chains': CHAINS, 'seed': SEED,
                'model': hashlib.sha256(source.encode()).hexdigest()[:12], 'pymc': pm.__version__}
    args.out.mkdir(parents=True, exist_ok=True)

    for sim in range(args.first, args.last + 1, args.step):
        path = args.out / f"sim_{sim:04d}.json"
        if path.exists():
            print(f"sim {sim}: already saved, skipped", flush=True)
            continue
        seed_truth, seed_fit = (int(s) for s in np.random.SeedSequence([SEED, sim]).generate_state(2))
        start = time.time()
        with model:
            pm.set_data({'obs_data': ns['obs_data']})
            simulated = pm.sample_prior_predictive(draws=1, random_seed=seed_truth)
            pm.set_data({'obs_data': simulated.prior_predictive['resp'].values.reshape(-1).astype(int)})
            trace = pm.sample(draws=args.draws, tune=args.tune, chains=CHAINS, cores=1, target_accept=args.target_accept,
                              random_seed=seed_fit, progressbar=False)

        post, stats = trace.posterior, trace.sample_stats
        true = quantities(simulated.prior, x_sig)
        result = {'sim': sim, 'settings': settings, 'host': socket.gethostname(), 'params': {}}
        for name, d in quantities(post, x_sig).items():
            t, flat = float(true[name].item()), d.ravel()
            thin = flat[np.linspace(0, flat.size - 1, N_RANK).round().astype(int)]
            lo, hi = az.hdi(flat, hdi_prob=0.95)
            result['params'][name] = {'true': t, 'mean': float(flat.mean()), 'sd': float(flat.std()), 'lo': float(lo), 'hi': float(hi),
                                      'rank': int((thin < t).sum())}
        diag = az.summary(trace, var_names=[v.name for v in model.free_RVs] + ['mu_betas', 'sig_betas', 'b2', 'b3', 'gams'],
                          kind='diagnostics', round_to='none')
        h = az.hdi(post[['PSE']], hdi_prob=0.95)['PSE']
        pse_true = simulated.prior['PSE'].isel(chain=0, draw=0)
        inside = (h.sel(hdi='lower') <= pse_true) & (pse_true <= h.sel(hdi='higher'))
        result |= {'pse_in_hdi': {c: float(inside.sel(conditions=c).mean()) for c in ['uni', 'bi']},
                   'divergences': int(stats['diverging'].sum()), 'max_depth': int((stats['tree_depth'] >= 10).sum()),
                   'r_hat': float(diag['r_hat'].max()), 'ess_bulk': float(diag['ess_bulk'].min()), 'ess_tail': float(diag['ess_tail'].min()),
                   'worst_tail': diag['ess_tail'].idxmin(), 'bfmi': float(np.min(az.bfmi(trace))), 'minutes': (time.time() - start) / 60}
        tmp = path.with_suffix('.tmp')                    # written whole or not at all
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        print(f"sim {sim}: {result['minutes']:.1f} min, divergences {result['divergences']}, r_hat {result['r_hat']:.3f}, "
              f"min ESS {result['ess_bulk']:.0f} bulk / {result['ess_tail']:.0f} tail", flush=True)


def summarize(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.stats import binom

    sims = [json.loads(p.read_text()) for p in sorted(args.out.glob('sim_*.json'))]
    if not sims:
        raise SystemExit(f"no saved fits in {args.out}")
    assert all(s['settings'] == sims[0]['settings'] for s in sims), "the saved fits mix different models or settings"
    n, lines = len(sims), []
    def report(text=''):
        print(text)
        lines.append(str(text))

    report(f"Model D calibration: {n} simulated datasets, settings {sims[0]['settings']}")
    d = pd.DataFrame([{k: s[k] for k in ['sim', 'divergences', 'max_depth', 'r_hat', 'ess_bulk', 'ess_tail', 'worst_tail', 'bfmi', 'minutes']} for s in sims])
    report(f"minutes per fit: median {d['minutes'].median():.1f}, max {d['minutes'].max():.1f}")
    flagged = d[(d['divergences'] > 0) | (d['max_depth'] > 0) | (d['r_hat'] > 1.01) | (d['ess_bulk'] < 400) | (d['ess_tail'] < 400) | (d['bfmi'] < 0.3)]
    report(f"fits with a sampling warning (divergences, tree depth 10, r_hat > 1.01, ESS < 400, E-BFMI < 0.3): {len(flagged)}")
    if len(flagged):
        report(flagged.round(3).to_string(index=False))

    names = list(sims[0]['params'])
    bins = 8 if n < 160 else 16
    lo_n, hi_n = binom.ppf([0.005, 0.995], n, 1 / bins)
    rows, ranks, zs, cons = [], {}, {}, {}
    for name in names:
        p = pd.DataFrame([s['params'][name] for s in sims])
        ranks[name], zs[name] = p['rank'].to_numpy(), ((p['mean'] - p['true']) / p['sd']).to_numpy()
        prior_sd = PRIOR_SD.get(name.split()[0])
        cons[name] = None if prior_sd is None else (1 - p['sd']**2 / prior_sd**2).to_numpy()
        counts = np.histogram(ranks[name], bins=bins, range=(0, N_RANK + 1))[0]
        rows.append({'quantity': name, 'in 95% HDI': ((p['lo'] <= p['true']) & (p['true'] <= p['hi'])).mean(), 'mean z': zs[name].mean(),
                     'sd z': zs[name].std(), 'max |z|': np.abs(zs[name]).max(), 'bins outside 99% band': int(((counts < lo_n) | (counts > hi_n)).sum()),
                     'median contraction': np.nan if cons[name] is None else np.median(cons[name])})
    report(f"\nHand-level quantities ({bins} rank bins; about 1% of bins fall outside the band by chance)")
    report(pd.DataFrame(rows).round(3).to_string(index=False))
    report("\nSession PSEs inside their 95% HDI: " + ", ".join(f"{c} {np.mean([s['pse_in_hdi'][c] for s in sims]):.1%}" for c in ['uni', 'bi']))
    args.results.write_text("\n".join(lines) + "\n")

    args.plots.mkdir(parents=True, exist_ok=True)
    BLUE, GRAY = '#2a78d6', '#8a8984'
    fig, axes = plt.subplots(4, 6, figsize=(17, 10), constrained_layout=True)
    for ax, name in zip(axes.ravel(), names):
        ax.axhspan(lo_n, hi_n, color=GRAY, alpha=0.3, linewidth=0)
        ax.axhline(n / bins, color=GRAY, linewidth=1)
        ax.hist(ranks[name], bins=bins, range=(0, N_RANK + 1), color=BLUE, alpha=0.75)
        ax.set_title(name, fontsize=11)
        ax.set_yticks([])
    for ax in axes.ravel()[len(names):]:
        ax.axis('off')
    fig.suptitle(f'Model D SBC ranks, {n} simulated datasets (gray: 99% band if calibrated)', fontsize=13)
    fig.savefig(args.plots / "sbc_ranks.png", dpi=200, bbox_inches='tight')

    shown = [name for name in names if cons[name] is not None]
    fig, axes = plt.subplots(2, 6, figsize=(17, 6), sharex=True, sharey=True, constrained_layout=True)
    for ax, name in zip(axes.T.ravel(), [f'{p} {h}' for p in PRIOR_SD for h in ['left', 'right']]):
        ax.plot(cons[name], zs[name], 'o', color=BLUE, alpha=0.5, markersize=4)
        for v in (-4, 4):
            ax.axhline(v, color=GRAY, linestyle='--', linewidth=1)
        ax.set_title(name, fontsize=11)
    assert len(shown) == axes.size
    fig.supxlabel('contraction (1 = the data decide, 0 = the prior does)')
    fig.supylabel('z-score of the posterior mean')
    fig.suptitle('Model D posterior z-score against contraction', fontsize=13)
    fig.savefig(args.plots / "zscore_contraction.png", dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Calibration of Model D")
    parser.add_argument('mode', choices=['fit', 'summarize'])
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--last', type=int, default=19)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--tune', type=int, default=1000)
    # PyMC's default of 0.8 gave a few divergences in 5 of the first 20 fits (Calibration_D/pilot_accept80)
    parser.add_argument('--target-accept', type=float, default=0.95)
    parser.add_argument('--out', type=Path, default=MODEL_DIR / "Calibration_D")
    parser.add_argument('--results', type=Path, default=MODEL_DIR / "Calibration_D_Results.txt")
    parser.add_argument('--plots', type=Path, default=MODEL_DIR / "Plots_D" / "Calibration_Plots_D")
    args = parser.parse_args()
    fit(args) if args.mode == 'fit' else summarize(args)
