#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

One fit of Model D to simulated data: a first look at whether the model samples
well, how long a fit takes, and whether it recovers the values that made the data.
It is a trial run before the calibration ensemble, not a calibration.

The true values are one draw from Model D's prior, and the responses are simulated
from them on the real trial design. The real responses are never used.

Outputs: Single_Fit_D_Results.txt, Plots_D/Single_Fit_Plots_D/recovery_hyper.png
and recovery_sessions.png.

@author: vmschroe
"""

import os
import time
import pickle
import numpy as np
import pandas as pd
import arviz as az
import pymc as pm
import matplotlib.pyplot as plt
from pathlib import Path

try:
    MODEL_DIR = Path(__file__).resolve().parent
except NameError:  # __file__ isn't set when cells are run interactively
    MODEL_DIR = Path.cwd()
PLOT_DIR = MODEL_DIR / "Plots_D" / "Single_Fit_Plots_D"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261217          # sets the true values, the responses and the sampler; chosen before any run
DRAWS, TUNE, CHAINS, CORES = 1000, 1000, 4, 4
# Python 3.14's default 'forkserver' re-runs this script in every worker, so fork them instead
# ('fork' doesn't exist on Windows, which keeps its default)
MP_CTX = None if os.name == 'nt' else 'fork'
BLUE, RED, GRAY = '#2a78d6', '#e34948', '#8a8984'

lines = []
def report(text=''):
    print(text, flush=True)
    lines.append(str(text))

#%% Simulate one dataset from the prior, on the real design

with open(MODEL_DIR / "Data_D" / "ReadyData_Sirius_D.pkl", "rb") as f:
    data_dict = pickle.load(f)
x_stim, cond_idx, grp_idx, sess_idx, sess_x_dist = (data_dict[k] for k in ['x_stim', 'cond_idx', 'grp_idx', 'sess_idx', 'sess_x_dist'])
sessions = list(data_dict['dates_sess_idx'])
x_mu, x_sig = data_dict['x_mu'], data_dict['x_sig']
obs_data = np.zeros_like(data_dict['resp'])   # only sets the shape; the responses stay unused
del data_dict

exec(open(MODEL_DIR / "Build_Model_D.py").read())

with model_D:
    simulated = pm.sample_prior_predictive(draws=1, random_seed=SEED)
truth = simulated.prior.isel(chain=0, draw=0)
y_sim = simulated.prior_predictive['resp'].values.reshape(-1).astype(int)

#%% Fit

with model_D:
    pm.set_data({'obs_data': y_sim})
    start = time.time()
    trace = pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, cores=CORES, mp_ctx=MP_CTX, random_seed=SEED, progressbar=False)
minutes = (time.time() - start) / 60
post = trace.posterior

#%% Diagnostics

free = [v.name for v in model_D.free_RVs]
named = ['mu_betas', 'sig_betas', 'b2', 'b3', 'gams', 'beta_vec', 'delta', 'PSE', 'JND']
diag = az.summary(trace, var_names=free + named, kind='diagnostics', round_to='none')
ss = trace.sample_stats
depth_cap = 10
report(f"Model D, one simulated dataset: seed {SEED}, {len(y_sim)} trials, {len(sessions)} sessions")
report(f"{CHAINS} chains x ({TUNE} tune + {DRAWS} draws), {minutes:.1f} min including compilation")
report(f"divergences {int(ss['diverging'].sum())}, draws at tree depth {depth_cap}: {int((ss['tree_depth'] >= depth_cap).sum())}")
report(f"max r_hat {diag['r_hat'].max():.4f}, min bulk ESS {diag['ess_bulk'].min():.0f} ({diag['ess_bulk'].idxmin()}), "
       f"min tail ESS {diag['ess_tail'].min():.0f} ({diag['ess_tail'].idxmin()})")
report(f"E-BFMI by chain: {np.round(az.bfmi(trace), 2)}")

#%% Recovery

PRIOR_SD = {'mu0': 1, 'mu1 (log)': 0.5, 'sig0': 0.6 * np.sqrt(1 - 2 / np.pi), 'sig1 (log)': 0.3 * np.sqrt(1 - 2 / np.pi), 'b2': 0.75, 'b3': 1.5}

def select(ds, name, hand):
    if name in ('b2', 'b3'):
        return ds[name].sel(groups=hand)
    var, beta = {'mu0': ('mu_betas', 'b0'), 'mu1 (log)': ('mu_betas', 'b1'), 'sig0': ('sig_betas', 'b0'), 'sig1 (log)': ('sig_betas', 'b1')}[name]
    return ds[var].sel(betas=beta, groups=hand)

def row(parameter, hand, draws, true, prior_sd=None):
    draws, true = np.asarray(draws).ravel(), float(true)
    lo, hi = az.hdi(draws, hdi_prob=0.95)
    out = {'parameter': parameter, 'hand': hand, 'true': true, 'mean': draws.mean(), 'sd': draws.std(), 'hdi_lo': lo, 'hdi_hi': hi,
           'in_hdi': lo <= true <= hi, 'z': (draws.mean() - true) / draws.std()}
    out['contraction'] = np.nan if prior_sd is None else 1 - draws.var() / prior_sd**2
    return out

rows = [row(p, h, select(post, p, h), select(truth, p, h), PRIOR_SD[p]) for p in PRIOR_SD for h in ['left', 'right']]
for amp in (6, 32):      # logit shift on bimanual trials
    rows += [row(f'shift at {amp} um', h, post['b3'].sel(groups=h) + post['b2'].sel(groups=h) * amp / x_sig,
                 truth['b3'].sel(groups=h) + truth['b2'].sel(groups=h) * amp / x_sig) for h in ['left', 'right']]
rows += [row(f'{g} {c}', h, post[g].sel(groups=h, conditions=c), truth[g].sel(groups=h, conditions=c))
         for g in ['gam_h', 'gam_l'] for c in ['uni', 'bi'] for h in ['left', 'right']]
table = pd.DataFrame(rows)
report("\nRecovery, hand level (95% HDIs; z = (posterior mean - true) / posterior sd; contraction = 1 - posterior var / prior var)")
report(table.round(3).to_string(index=False))
report(f"\ninside the 95% HDI: {table['in_hdi'].sum()} of {len(table)}")
report("posterior correlation of b2 and b3: " + ", ".join(
    f"{h} {np.corrcoef(post['b2'].sel(groups=h).values.ravel(), post['b3'].sel(groups=h).values.ravel())[0, 1]:.2f}" for h in ['left', 'right']))

sess = {'$\\beta_0$': (post['beta_vec'].sel(betas='b0'), truth['beta_vec'].sel(betas='b0')),
        '$\\beta_1$': (post['beta_vec'].sel(betas='b1'), truth['beta_vec'].sel(betas='b1')),
        'PSE, unimanual ($\\mu m$)': tuple(d['PSE'].sel(conditions='uni') * x_sig + x_mu for d in (post, truth)),
        'PSE, bimanual ($\\mu m$)': tuple(d['PSE'].sel(conditions='bi') * x_sig + x_mu for d in (post, truth))}
report("\nRecovery, session level (84 values each: 2 hands x 42 sessions)")
sess_hdi = {}
for name, (p, t) in sess.items():
    h = az.hdi(p.rename('v').to_dataset(), hdi_prob=0.95)['v'].transpose('groups', 'sessions', 'hdi').values
    m, t = p.mean(('chain', 'draw')).transpose('groups', 'sessions').values, t.transpose('groups', 'sessions').values
    sess_hdi[name] = (m, t, h)
    report(f"  {name:28s} in 95% HDI {((h[..., 0] <= t) & (t <= h[..., 1])).mean():.1%}, RMSE {np.sqrt(((m - t)**2).mean()):.3f}, mean error {(m - t).mean():+.3f}")

(MODEL_DIR / "Single_Fit_D_Results.txt").write_text("\n".join(lines) + "\n")

#%% Figures

panels = [('$\\mu_0,\\ \\mu_1$ (log), $\\beta_2,\\ \\beta_3$', ['mu0', 'mu1 (log)', 'b2', 'b3']), ('$\\sigma_0,\\ \\sigma_1$ (log)', ['sig0', 'sig1 (log)']),
          ('lapse rates', [f'{g} {c}' for g in ['gam_h', 'gam_l'] for c in ['uni', 'bi']])]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
for ax, (title, names) in zip(axes, panels):
    sub = table[table['parameter'].isin(names)].reset_index(drop=True)
    pos = -np.arange(len(sub))
    ax.hlines(pos, sub['hdi_lo'], sub['hdi_hi'], color=BLUE, linewidth=2)
    ax.plot(sub['mean'], pos, 'o', color=BLUE, label='posterior mean, 95% HDI')
    ax.plot(sub['true'], pos, 'x', color=RED, markersize=8, markeredgewidth=2, label='true value')
    ax.set_yticks(pos, sub['parameter'] + ', ' + sub['hand'])
    ax.set_title(title, fontsize=11)
axes[0].legend(fontsize=8)
fig.suptitle('Model D, one simulated dataset: hand-level recovery', fontsize=13)
fig.savefig(PLOT_DIR / "recovery_hyper.png", dpi=200, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)
for ax, (name, (m, t, h)) in zip(axes, sess_hdi.items()):
    for i, (hand, color) in enumerate([('left', BLUE), ('right', RED)]):
        ax.errorbar(t[i], m[i], yerr=np.abs(h[i].T - m[i]), fmt='o', markersize=4, linewidth=1, color=color, alpha=0.6, label=hand)
    lims = [min(t.min(), h.min()), max(t.max(), h.max())]
    ax.plot(lims, lims, color=GRAY, linestyle='--', linewidth=1)
    ax.set_xlabel('true'); ax.set_title(name, fontsize=11)
axes[0].set_ylabel('posterior mean, 95% HDI'); axes[0].legend(fontsize=9)
fig.suptitle('Model D, one simulated dataset: session-level recovery', fontsize=13)
fig.savefig(PLOT_DIR / "recovery_sessions.png", dpi=200, bbox_inches='tight')
plt.show()
