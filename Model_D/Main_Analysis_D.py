#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

Fit Model D to the real data (Steps 12 and 13 of the workflow): sample, check the
sampling, and save the posterior and the hand-level estimates. The retrodictive
checks (Step 14) and figures are to follow, from the saved posterior.

Outputs:
    - Trace_D.nc                posterior and sampler statistics (large, not in git)
    - Fit_D_Diagnostics.txt     sampling diagnostics only, no estimates
    - Fit_D_Results.txt         estimates
    - Data_D/LOO_D.pkl          pointwise LOO, for the comparison with Models B and C

@author: vmschroe
"""

import os
import pickle
import time
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from pathlib import Path

try:
    MODEL_DIR = Path(__file__).resolve().parent
except NameError:  # __file__ isn't set when cells are run interactively
    MODEL_DIR = Path.cwd()
DATA_DIR = MODEL_DIR / "Data_D"

#%% SETTINGS

DRAWS = 5000            # as for the real-data fits of Models B and C
TUNE = 1000
CHAINS = 4
CORES = 4
TARGET_ACCEPT = 0.95    # as in Calibration_D.py; PyMC's default of 0.8 gave a few divergences there
# Python 3.14's default 'forkserver' re-runs this script in every worker, so fork them instead
# ('fork' doesn't exist on Windows, which keeps its default)
MP_CTX = None if os.name == 'nt' else 'fork'
SEED = 20261219

#%% LOAD DATA AND BUILD MODEL D

with open(DATA_DIR / "ReadyData_Sirius_D.pkl", "rb") as f:
    data_dict = pickle.load(f)
x_stim, cond_idx, grp_idx, sess_idx, sess_x_dist = (data_dict[k] for k in ['x_stim', 'cond_idx', 'grp_idx', 'sess_idx', 'sess_x_dist'])
obs_data = data_dict['resp']
sessions = list(data_dict['dates_sess_idx'])
x_mu, x_sig = data_dict['x_mu'], data_dict['x_sig']

exec(open(MODEL_DIR / "Build_Model_D.py").read())

#%% Sample

start = time.time()
with model_D:
    trace = pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, cores=CORES, mp_ctx=MP_CTX, target_accept=TARGET_ACCEPT,
                      random_seed=SEED, progressbar=False)
minutes = (time.time() - start) / 60
trace.to_netcdf(MODEL_DIR / "Trace_D.nc")
post, stats = trace.posterior, trace.sample_stats

#%% Sampling diagnostics

diag = az.summary(trace, kind='diagnostics', round_to='none')
lines = [f"Model D, real data: {len(obs_data)} trials, {len(sessions)} sessions, seed {SEED}",
         f"{CHAINS} chains x ({TUNE} tune + {DRAWS} draws), target_accept {TARGET_ACCEPT}, {minutes:.1f} min",
         f"divergences {int(stats['diverging'].sum())}, max tree depth {int(stats['tree_depth'].max())}",
         f"all {len(diag)} variables: max r_hat {diag['r_hat'].max():.4f} ({diag['r_hat'].idxmax()})",
         f"min bulk ESS {diag['ess_bulk'].min():.0f} ({diag['ess_bulk'].idxmin()}), min tail ESS {diag['ess_tail'].min():.0f} ({diag['ess_tail'].idxmin()})",
         f"E-BFMI by chain: {np.round(az.bfmi(trace), 2)}"]
(MODEL_DIR / "Fit_D_Diagnostics.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)

#%% Estimates, hand level (95% HDIs)

def row(name, hand, draws):
    draws = np.asarray(draws).ravel()
    lo, hi = az.hdi(draws, hdi_prob=0.95)
    return {'quantity': name, 'hand': hand, 'mean': draws.mean(), 'sd': draws.std(), 'hdi_lo': lo, 'hdi_hi': hi, 'P(>0)': (draws > 0).mean()}

rows = []
for hand in ['left', 'right']:
    p = post.sel(groups=hand)
    slope = np.exp(p['mu_betas'].sel(betas='b1'))          # typical session
    rows += [row('mu0', hand, p['mu_betas'].sel(betas='b0')), row('typical slope exp(mu1)', hand, slope),
             row('sig0', hand, p['sig_betas'].sel(betas='b0')), row('sig1 (log)', hand, p['sig_betas'].sel(betas='b1')),
             row('b2', hand, p['b2']), row('b3', hand, p['b3'])]
    for amp in (6, 32):
        logit_shift = p['b3'] + p['b2'] * amp / x_sig
        rows += [row(f'logit shift at {amp} um', hand, logit_shift),
                 row(f'PSE shift at {amp} um, typical slope, lapses aside (um)', hand, -logit_shift / slope * x_sig)]
    rows += [row(f'{g} {c}', hand, p[g].sel(conditions=c)) for g in ['gam_h', 'gam_l'] for c in ['uni', 'bi']]
results = lines + ["", "Estimates (95% HDIs; a PSE shift is bimanual - unimanual)", pd.DataFrame(rows).round(3).to_string(index=False)]
for hand in ['left', 'right']:
    p = post.sel(groups=hand)
    results.append(f"posterior correlation of b2 and b3, {hand}: {np.corrcoef(p['b2'].values.ravel(), p['b3'].values.ravel())[0, 1]:.2f}")

#%% Leave-one-out cross-validation

with model_D:
    pm.compute_log_likelihood(trace, progressbar=False)
loo = az.loo(trace, pointwise=True)
with open(DATA_DIR / "LOO_D.pkl", "wb") as f:
    pickle.dump(loo, f)
results += ["", f"LOO: elpd {float(loo.elpd_loo):.1f}, se {float(loo.se):.1f}, p_loo {float(loo.p_loo):.1f}, "
            f"Pareto k > 0.7: {int((loo.pareto_k > 0.7).sum())} trials"]
(MODEL_DIR / "Fit_D_Results.txt").write_text("\n".join(results) + "\n")
print("saved the posterior, diagnostics, estimates and LOO", flush=True)
