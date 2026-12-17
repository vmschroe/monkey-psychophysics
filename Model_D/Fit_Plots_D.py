#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

Figures and numbers of Fit_D_Report.tex, from the posterior saved by Main_Analysis_D.py.
    - fit_curves.png: observed P(high) against replicated data, by hand and condition
    - fit_pse.png: PSE of every session against its distractor amplitude
    - fit_shift_check.png: retrodictive check of the bimanual shift by distractor
      amplitude, with the model-free (Spearman-Karber) shift of Summary_Stats_D.py
    - fit_shift.png: PSE shift of every session and of a typical one, against amplitude
    - fit_b2_b3.png: joint posterior of the two distractor coefficients
    - fit_trace.png: trace plots of the distractor coefficients and lapse rates
Numbers behind them: Fit_Plots_D_Results.txt.

@author: vmschroe
"""

import pickle
import sys
import arviz as az
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

try:
    MODEL_DIR = Path(__file__).resolve().parent
except NameError:  # __file__ isn't set when cells are run interactively
    MODEL_DIR = Path.cwd()
sys.path.insert(0, str(MODEL_DIR))
from Summary_Stats_D import prepare, spearman_karber

PLOT_DIR = MODEL_DIR / "Plots_D" / "Fit_Plots_D"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
SEED, N_REP = 20261221, 2000
COLORS, NAMES, HANDS = {'uni': '#2a78d6', 'bi': '#e34948'}, {'uni': 'unimanual', 'bi': 'bimanual'}, ['left', 'right']
INK, GRAY = '#2b2b29', '#8a8984'

with open(MODEL_DIR / "Data_D" / "ReadyData_Sirius_D.pkl", "rb") as f:
    d = pickle.load(f)
x_mu, x_sig = d['x_mu'], d['x_sig']
prep = prepare(d)
stims, n_cell = prep['stims'], prep['n_cell']                                # (hand, cond, sess, stim)
k_obs = np.bincount(prep['cell'], weights=d['resp'], minlength=n_cell.size).reshape(prep['shape'])
dist = np.round(prep['dist_um']).astype(int)

post = az.from_netcdf(MODEL_DIR / "Trace_D.nc").posterior
rng = np.random.default_rng(SEED)
draws = post.stack(sample=('chain', 'draw')).isel(sample=rng.choice(post.sizes['chain'] * post.sizes['draw'], N_REP, replace=False))
get = lambda name, *dims: draws[name].transpose('sample', *dims).values

#%% Replicated data: counts of "high" in every cell

b = draws['beta_vec'].transpose('betas', 'sample', 'groups', 'sessions').values
shift = np.stack([np.zeros((N_REP, 2, len(dist))), get('delta', 'groups', 'sessions')], axis=2)           # (sample, hand, cond, sess)
eta = (b[0][:, :, None, :] + shift)[..., None] + b[1][:, :, None, :, None] * (stims - x_mu) / x_sig
gh, gl = (get(g, 'groups', 'conditions')[..., None, None] for g in ['gam_h', 'gam_l'])
k_rep = rng.binomial(n_cell, gh + (1 - gh - gl) / (1 + np.exp(-eta)))

lines = []
def report(text=''):
    print(text)
    lines.append(str(text))

#%% Curves pooled over sessions

p_obs, p_rep = k_obs.sum(2) / n_cell.sum(2), k_rep.sum(3) / n_cell.sum(2)
lo, hi = np.percentile(p_rep, [2.5, 97.5], axis=0)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, constrained_layout=True)
for i, (ax, hand) in enumerate(zip(axes, HANDS)):
    for c, cond in enumerate(['uni', 'bi']):
        ax.fill_between(stims, lo[i, c], hi[i, c], color=COLORS[cond], alpha=0.25, linewidth=0)
        ax.plot(stims, p_rep[:, i, c].mean(0), color=COLORS[cond], linewidth=2, label=f'Model D, {NAMES[cond]}')
        ax.plot(stims, p_obs[i, c], 'o', color=COLORS[cond], markeredgecolor='white', markersize=8, label=f'observed, {NAMES[cond]}')
    ax.axvline(28, color=GRAY, linestyle=':', linewidth=1)
    ax.set_title(f'{hand} hand', fontsize=11)
    ax.set_xlabel(r'stimulus amplitude ($\mu m$)')
axes[0].set_ylabel('P(response = "high"), all sessions')
axes[0].legend(fontsize=9, frameon=False)
fig.suptitle('Model D fit to the real data (bands: 95% of replicated datasets)', fontsize=12)
fig.savefig(PLOT_DIR / "fit_curves.png", dpi=200, bbox_inches='tight')
plt.show()
out = [(HANDS[i], cond, s, p_obs[i, c, j], lo[i, c, j], hi[i, c, j]) for i in range(2) for c, cond in enumerate(['uni', 'bi']) for j, s in enumerate(stims)]
out = pd.DataFrame(out, columns=['hand', 'condition', 'stimulus', 'observed', 'rep_lo', 'rep_hi'])
outside = out[(out['observed'] < out['rep_lo']) | (out['observed'] > out['rep_hi'])]
report(f"P(high) outside the 95% interval of replicated data: {len(outside)} of {len(out)} hand x condition x stimulus cells")
if len(outside):
    report(outside.round(3).to_string(index=False))

#%% Session PSEs against distractor amplitude

pse = draws['PSE'].transpose('sample', 'groups', 'conditions', 'sessions').values * x_sig + x_mu
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, constrained_layout=True)
jitter = np.random.default_rng(0).uniform(-0.7, 0.7, len(dist))
for i, (ax, hand) in enumerate(zip(axes, HANDS)):
    for c, cond in enumerate(['uni', 'bi']):
        m, (l, h) = pse[:, i, c].mean(0), az.hdi(pse[None, :, i, c], hdi_prob=0.95).T
        ax.errorbar(dist + jitter, m, yerr=[m - l, h - m], fmt='o', markersize=5, linewidth=1, color=COLORS[cond], alpha=0.75, label=NAMES[cond])
    ax.axhline(28, color=GRAY, linestyle='--', linewidth=1)
    ax.set_title(f'{hand} hand', fontsize=11)
    ax.set_xlabel(r'distractor amplitude of the session ($\mu m$)')
axes[0].set_ylabel(r'session PSE ($\mu m$), 95% HDI')
axes[0].legend(fontsize=9, frameon=False)
fig.suptitle('Session PSEs under Model D (dashed: category boundary, 28 $\\mu m$)', fontsize=12)
fig.savefig(PLOT_DIR / "fit_pse.png", dpi=200, bbox_inches='tight')
plt.show()

edges = {'6': dist == 6, '12': dist == 12, '16-22': (dist >= 16) & (dist <= 22), '24': dist == 24, '26-30': (dist >= 26) & (dist <= 30), '32': dist == 32}
rows = [{'hand': hand, 'distractor (um)': a, 'sessions': int(s.sum()), 'mean PSE uni': pse[:, i, 0][:, s].mean(), 'mean PSE bi': pse[:, i, 1][:, s].mean()}
        for i, hand in enumerate(HANDS) for a, s in edges.items()]
report("\nModel D's session PSEs (um), averaged over the sessions at each distractor amplitude")
report(pd.DataFrame(rows).round(2).to_string(index=False))

#%% Retrodictive check: model-free bimanual shift by distractor amplitude

sk = lambda k: spearman_karber(k / n_cell, stims.astype(float))
s_obs, s_rep = sk(k_obs), sk(k_rep)
s_obs, s_rep = s_obs[:, 1] - s_obs[:, 0], s_rep[:, :, 1] - s_rep[:, :, 0]      # (hand, sess), (sample, hand, sess)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, constrained_layout=True)
rows, pos = [], np.arange(len(edges))
for i, (ax, hand) in enumerate(zip(axes, HANDS)):
    obs = np.array([s_obs[i, s].mean() for s in edges.values()])
    rep = np.array([s_rep[:, i][:, s].mean(1) for s in edges.values()])
    l, h = np.percentile(rep, [2.5, 97.5], axis=1)
    ax.vlines(pos, l, h, color=COLORS['uni'], alpha=0.35, linewidth=12, label='Model D, 95% of replicated datasets')
    ax.plot(pos, obs, 'o', color=INK, markersize=8, markeredgecolor='white', label='observed')
    ax.axhline(0, color=GRAY, linestyle='--', linewidth=1)
    ax.set_xticks(pos, [f'{a}\n(n={s.sum()})' for a, s in edges.items()])
    ax.set_title(f'{hand} hand', fontsize=11)
    ax.set_xlabel(r'distractor amplitude ($\mu m$; n = sessions)')
    rows += [{'hand': hand, 'distractor (um)': a, 'observed': o, 'rep_lo': x, 'rep_hi': y, 'inside': x <= o <= y} for a, o, x, y in zip(edges, obs, l, h)]
    sd_obs = np.sqrt(np.mean([s_obs[i, s].var() for s in edges.values()])); sd_rep = np.sqrt(np.mean([s_rep[:, i][:, s].var(1) for s in edges.values()], axis=0))
    report(f"{hand}: scatter of the shift between sessions of similar amplitude: observed {sd_obs:.2f} um, replicated 95% {np.percentile(sd_rep, 2.5):.2f} to {np.percentile(sd_rep, 97.5):.2f} um")
axes[0].set_ylabel(r'mean PSE shift, bimanual − unimanual ($\mu m$)')
axes[0].legend(fontsize=9, frameon=False)
fig.suptitle('Does Model D reproduce the distractor shift? (model-free estimate)', fontsize=12)
fig.savefig(PLOT_DIR / "fit_shift_check.png", dpi=200, bbox_inches='tight')
plt.show()
report("\nModel-free shift (um) by distractor amplitude: observed against 95% of replicated datasets")
report(pd.DataFrame(rows).round(2).to_string(index=False))
#%% More retrodictive checks: single sessions, and correlations the model does or doesn't build in

inside = (k_obs >= np.percentile(k_rep, 2.5, axis=0)) & (k_obs <= np.percentile(k_rep, 97.5, axis=0))
report(f"\nSingle-session cells (hand x condition x session x stimulus) inside their 95% interval: {inside.sum()} of {inside.size} ({inside.mean():.1%})")

def correlations(k):
    p = sk(k)                                                       # (..., hand, cond, sess)
    r = lambda a, b: ((a - a.mean(-1, keepdims=True)) * (b - b.mean(-1, keepdims=True))).mean(-1) / (a.std(-1) * b.std(-1))
    return {'uni-bi, left': r(p[..., 0, 0, :], p[..., 0, 1, :]), 'uni-bi, right': r(p[..., 1, 0, :], p[..., 1, 1, :]),
            'left-right, uni': r(p[..., 0, 0, :], p[..., 1, 0, :]), 'left-right, bi': r(p[..., 0, 1, :], p[..., 1, 1, :])}
# The replicated sessions keep their fitted parameters, which hides correlations the model does not
# build in. So also draw new sessions from the hand-level distributions ("mixed" replication).
mu_s, sig_s = (get(name, 'betas', 'groups')[..., None] for name in ['mu_betas', 'sig_betas'])
b_new = mu_s + sig_s * rng.standard_normal((N_REP, 2, 2, len(dist)))
eta = (b_new[:, 0][:, :, None, :] + shift)[..., None] + np.exp(b_new[:, 1])[:, :, None, :, None] * (stims - x_mu) / x_sig
k_mix = rng.binomial(n_cell, gh + (1 - gh - gl) / (1 + np.exp(-eta)))
c_obs, c_rep = correlations(k_obs), correlations(k_mix)
report("\nCorrelation over sessions of the model-free PSEs: observed against 95% of replicated datasets with new sessions")
report(pd.DataFrame([{'pair': n, 'observed': c_obs[n], 'rep_lo': np.percentile(c_rep[n], 2.5), 'rep_hi': np.percentile(c_rep[n], 97.5),
                      'P(rep < obs)': (c_rep[n] < c_obs[n]).mean()} for n in c_obs]).round(2).to_string(index=False))

#%% Estimates quoted in the report, from all draws (posterior mean and 95% HDI)

full = post.stack(sample=('chain', 'draw'))
val = lambda name, *dims: full[name].transpose('sample', *dims).values
b2, b3 = val('b2', 'groups'), val('b3', 'groups')
mu, gh_f, gl_f = val('mu_betas', 'betas', 'groups'), val('gam_h', 'groups', 'conditions'), val('gam_l', 'groups', 'conditions')
slope = np.exp(mu[:, 1])
lapse = np.log((1 - 2 * gh_f) / (1 - 2 * gl_f))                      # (sample, hand, cond); the lapse term of the PSE
jnd_num = np.log((3 - 4 * gh_f) * (3 - 4 * gl_f) / ((1 - 4 * gh_f) * (1 - 4 * gl_f))) / 2
est = []
def add(name, hand, v):
    lo_, hi_ = az.hdi(np.asarray(v), hdi_prob=0.95)
    est.append({'quantity': name, 'hand': hand, 'mean': np.mean(v), 'hdi_lo': lo_, 'hdi_hi': hi_, 'P(>0)': np.mean(np.asarray(v) > 0)})
def typical_pse(i, c, amp=0):
    return (-(mu[:, 0, i] + c * (b3[:, i] + b2[:, i] * amp / x_sig)) + lapse[:, i, c]) / slope[:, i] * x_sig + x_mu
for i, hand in enumerate(HANDS):
    add('PSE uni (um)', hand, typical_pse(i, 0))
    for amp in (6, 12, 24, 32):
        add(f'PSE bi at {amp} um (um)', hand, typical_pse(i, 1, amp))
        add(f'PSE shift at {amp} um (um)', hand, typical_pse(i, 1, amp) - typical_pse(i, 0))
    for c, cond in enumerate(['uni', 'bi']):
        add(f'JND {cond} (um)', hand, jnd_num[:, i, c] / slope[:, i] * x_sig)
    for name, g in [('gam_h', gh_f), ('gam_l', gl_f)]:
        add(f'{name} bi - uni', hand, g[:, i, 1] - g[:, i, 0])
add('b2', 'right - left', b2[:, 1] - b2[:, 0])
add('b3', 'right - left', b3[:, 1] - b3[:, 0])
report("\nTypical session (lapses included in the PSE), and differences")
pse_f = val('PSE', 'groups', 'conditions', 'sessions') * x_sig
shift_f = pse_f[:, :, 1] - pse_f[:, :, 0]                            # (sample, hand, sess)
for i, hand in enumerate(HANDS):
    add('PSE shift, mean of 42 sessions (um)', hand, shift_f[:, i].mean(1))
report(pd.DataFrame(est).round(4).to_string(index=False))
sess_hdi = az.hdi(shift_f[None], hdi_prob=0.95)
report("sessions with a shift HDI below 0: " + ", ".join(f"{h} {(sess_hdi[i, :, 1] < 0).sum()} of {len(dist)}" for i, h in enumerate(HANDS)))

#%% Does the unimanual intercept follow the distractor, as a reward-maximizing threshold would?
# With threshold t* = (shift in x units)/2, b0 = -delta/2: a slope of -0.5 over sessions.

b0_f, delta_f = val('beta_vec', 'betas', 'groups', 'sessions')[:, 0], val('delta', 'groups', 'sessions')
rows = []
for i, hand in enumerate(HANDS):
    dc, bc = delta_f[:, i] - delta_f[:, i].mean(1, keepdims=True), b0_f[:, i] - b0_f[:, i].mean(1, keepdims=True)
    sl = (dc * bc).sum(1) / (dc**2).sum(1)
    lo_, hi_ = az.hdi(sl, hdi_prob=0.95)
    rows.append({'hand': hand, 'slope of b0 on delta': sl.mean(), 'hdi_lo': lo_, 'hdi_hi': hi_, 'P(<0)': (sl < 0).mean(),
                 'mean b0': b0_f[:, i].mean(), 'mean -delta/2': -delta_f[:, i].mean() / 2})
report("\nRegression over sessions of b0 on the distractor shift delta (logit); a reward-maximizing threshold predicts -0.5")
report(pd.DataFrame(rows).round(3).to_string(index=False))

#%% Figures: shift against amplitude, joint posterior of b2 and b3, traces

grid = np.linspace(6, 32, 60)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, constrained_layout=True)
for i, (ax, hand) in enumerate(zip(axes, HANDS)):
    line = np.column_stack([typical_pse(i, 1, a) - typical_pse(i, 0) for a in grid])
    h = az.hdi(line[None], hdi_prob=0.95)
    ax.fill_between(grid, h[:, 0], h[:, 1], color=COLORS['bi'], alpha=0.2, linewidth=0, label='typical session, 95% HDI')
    ax.plot(grid, line.mean(0), color=COLORS['bi'], linewidth=2, label='typical session, mean')
    m = shift_f[:, i].mean(0)
    ax.errorbar(dist + jitter, m, yerr=[m - sess_hdi[i, :, 0], sess_hdi[i, :, 1] - m], fmt='o', markersize=5, linewidth=1, color=COLORS['uni'], alpha=0.7, label='sessions, 95% HDI')
    ax.axhline(0, color=GRAY, linestyle='--', linewidth=1)
    ax.set_title(f'{hand} hand', fontsize=11)
    ax.set_xlabel(r'distractor amplitude ($\mu m$)')
axes[0].set_ylabel(r'PSE shift, bimanual − unimanual ($\mu m$)')
axes[0].legend(fontsize=9, frameon=False, loc='lower left')
fig.savefig(PLOT_DIR / "fit_shift.png", dpi=200, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True, constrained_layout=True)
for i, (ax, hand) in enumerate(zip(axes, HANDS)):
    az.plot_kde(b3[:, i], b2[:, i], hdi_probs=[0.5, 0.8, 0.95], ax=ax, contourf_kwargs={'cmap': 'Blues'}, contour_kwargs={'colors': INK, 'linewidths': 0.7})
    ax.axvline(0, color=GRAY, linestyle='--', linewidth=1)
    ax.axhline(0, color=GRAY, linestyle='--', linewidth=1)
    ax.set_title(f'{hand} hand', fontsize=11)
    ax.set_xlabel(r'$\beta_3$ (presence)')
axes[0].set_ylabel(r'$\beta_2$ (amplitude)')
fig.savefig(PLOT_DIR / "fit_b2_b3.png", dpi=200, bbox_inches='tight')
plt.show()

axes = az.plot_trace(post, var_names=['b2', 'b3', 'gam_h', 'gam_l'], compact=True, backend_kwargs={'constrained_layout': True})
axes.ravel()[0].figure.savefig(PLOT_DIR / "fit_trace.png", dpi=150, bbox_inches='tight')
plt.show()

(MODEL_DIR / "Fit_Plots_D_Results.txt").write_text("\n".join(lines) + "\n")
