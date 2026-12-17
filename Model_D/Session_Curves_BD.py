#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

Fitted psychometric curves of single sessions under Models B and D, side by side, with
the observed proportions of "high" responses. Lines: posterior mean of the curve; bands:
pointwise 95% HDI.

Model D's posterior comes from Trace_D.nc (Main_Analysis_D.py). Model B's draws were not
saved by its own analysis, so Model B is refit here to the same data and its session
parameters are kept in Trace_B_for_D.nc (not in git).
Outputs: Plots_D/Compare_Plots_D/curves_BD_<session>.png, Session_Curves_BD_Results.txt

@author: vmschroe
"""

import os
import pickle
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path

try:
    MODEL_DIR = Path(__file__).resolve().parent
except NameError:  # __file__ isn't set when cells are run interactively
    MODEL_DIR = Path.cwd()
REPO = MODEL_DIR.parent
PLOT_DIR = MODEL_DIR / "Plots_D" / "Compare_Plots_D"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SESSIONS = ['04-13', '05-12']     # the example session of the earlier reports; the one where B and D differ most
SEED, DRAWS, TUNE = 20261223, 2000, 1000
MP_CTX = None if os.name == 'nt' else 'fork'      # see Main_Analysis_D.py
COLORS, NAMES = {'uni': '#2a78d6', 'bi': '#e34948'}, {'uni': 'unimanual', 'bi': 'bimanual'}
GRAY = '#8a8984'

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)

data_B, data_D = (load(REPO / f"Model_{m}" / f"Data_{m}" / f"ReadyData_Sirius_{m}.pkl") for m in 'BD')
assert np.array_equal(data_B['resp'], data_D['resp']) and np.array_equal(data_B['sess_idx'], data_D['sess_idx'])
assert np.array_equal(data_B['grp_idx'], data_D['grp_idx'] * 2 + data_D['cond_idx'])
names, x_mu, x_sig = list(data_D['dates_sess_idx']), data_D['x_mu'], data_D['x_sig']

lines = []
def report(text=''):
    print(text, flush=True)
    lines.append(str(text))

#%% Posteriors

trace_B_path = MODEL_DIR / "Trace_B_for_D.nc"
if not trace_B_path.exists():
    ns = {v: data_B[v] for v in ['cov_mat', 'grp_idx', 'sess_idx']} | {'sessions': names, 'obs_data': data_B['resp']}
    exec((REPO / "Model_B" / "Build_Model_B.py").read_text(), ns)
    with ns['model_B']:
        trace = pm.sample(draws=DRAWS, tune=TUNE, chains=4, cores=4, mp_ctx=MP_CTX, random_seed=SEED, progressbar=False)
    keep = trace.posterior[['beta_vec', 'gam_h', 'gam_l']]
    keep.attrs['divergences'] = int(trace.sample_stats['diverging'].sum())
    keep.to_netcdf(trace_B_path)
post_B = xr.load_dataset(trace_B_path)
post_D = az.from_netcdf(MODEL_DIR / "Trace_D.nc").posterior
report(f"Model B refit: {post_B.sizes['chain']} chains x {post_B.sizes['draw']} draws, divergences {post_B.attrs['divergences']}, "
       f"max r_hat of the session parameters {float(az.rhat(post_B).to_array().max()):.4f}")
means = load(REPO / "Model_B" / "Results_B.pkl")['az_summary_trace']['mean']
gap = max(abs(float(post_B['beta_vec'].sel(betas=b, groups=g, sessions=s).mean()) - means[f"beta_vec[{b}, {g}, {s}]"])
          for b in ['b0', 'b1'] for g in post_B['groups'].values for s in SESSIONS)
report(f"largest difference from Results_B.pkl in the posterior means of these sessions' beta_0 and beta_1: {gap:.3f}")

#%% Curves

grid = np.linspace(6, 50, 120)
xg = (grid - x_mu) / x_sig
stims = np.unique(data_D['stim_amp'])

def curves(model, hand, cond, session):
    """Posterior draws of the curve, (draws, grid)."""
    flat = lambda a: a.values.reshape(-1, 1)
    if model == 'B':
        p = post_B.sel(groups=f'{hand}_{cond}', sessions=session)
        b0, b1, gh, gl = flat(p['beta_vec'].sel(betas='b0')), flat(p['beta_vec'].sel(betas='b1')), flat(p['gam_h']), flat(p['gam_l'])
    else:
        p = post_D.sel(groups=hand, sessions=session)
        b0, b1 = flat(p['beta_vec'].sel(betas='b0')), flat(p['beta_vec'].sel(betas='b1'))
        b0 = b0 + (flat(p['delta']) if cond == 'bi' else 0)
        gh, gl = flat(p['gam_h'].sel(conditions=cond)), flat(p['gam_l'].sel(conditions=cond))
    return gh + (1 - gh - gl) / (1 + np.exp(-(b0 + b1 * xg)))

for session in SESSIONS:
    s = names.index(session)
    amp = round(float(data_D['sess_x_dist'][s] * x_sig))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharex=True, sharey=True, constrained_layout=True)
    rows = []
    for i, hand in enumerate(['left', 'right']):
        for c, cond in enumerate(['uni', 'bi']):
            cell = (data_D['sess_idx'] == s) & (data_D['grp_idx'] == i) & (data_D['cond_idx'] == c)
            obs = pd.Series(data_D['resp'][cell]).groupby(data_D['stim_amp'][cell]).agg(['mean', 'size'])
            fitted = {}
            for ax, model in zip(axes[i], 'BD'):
                y = curves(model, hand, cond, session)
                h = az.hdi(y[None], hdi_prob=0.95)
                ax.fill_between(grid, h[:, 0], h[:, 1], color=COLORS[cond], alpha=0.2, linewidth=0)
                ax.plot(grid, y.mean(0), color=COLORS[cond], linewidth=2, label=f'{NAMES[cond]}: model')
                ax.plot(obs.index, obs['mean'], 'o', color=COLORS[cond], markersize=8, markeredgecolor='white', clip_on=False, zorder=5, label=f'{NAMES[cond]}: observed')
                at = [int(np.abs(grid - v).argmin()) for v in stims]
                fitted[model] = (y.mean(0)[at], h[at])
            for j, v in enumerate(stims):
                rows.append({'hand': hand, 'condition': cond, 'stimulus': v, 'trials': obs['size'][v], 'observed': obs['mean'][v],
                             **{f'{m} {q}': val for m in 'BD' for q, val in [('mean', fitted[m][0][j]), ('lo', fitted[m][1][j, 0]), ('hi', fitted[m][1][j, 1])]}})
        for ax, model in zip(axes[i], 'BD'):
            ax.axvline(28, color=GRAY, linestyle=':', linewidth=1)
            ax.set_title(f'Model {model}, {hand} hand', fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel(r'stimulus amplitude ($\mu m$)')
    for ax in axes[:, 0]:
        ax.set_ylabel('P(response = "high")')
    axes[0, 0].legend(fontsize=9, frameon=False, loc='upper left')
    fig.suptitle(f'Session {session} ({amp} $\\mu m$ distractor): fitted curves with 95% HDI, and observed proportions', fontsize=12)
    fig.savefig(PLOT_DIR / f"curves_BD_{session}.png", dpi=200, bbox_inches='tight')
    plt.show()
    table = pd.DataFrame(rows)
    report(f"\nSession {session}, {amp} um distractor ({table['trials'].min()}-{table['trials'].max()} trials per point)")
    report(table.round(2).to_string(index=False))
    rmse = {m: np.sqrt(((table[f'{m} mean'] - table['observed'])**2).mean()) for m in 'BD'}
    width = {m: (table[f'{m} hi'] - table[f'{m} lo']).mean() for m in 'BD'}
    report("RMSE of the fitted curve to the observed proportions: " + ", ".join(f"{m} {v:.3f}" for m, v in rmse.items())
           + "; mean HDI width: " + ", ".join(f"{m} {v:.3f}" for m, v in width.items()))
(MODEL_DIR / "Session_Curves_BD_Results.txt").write_text("\n".join(lines) + "\n")
