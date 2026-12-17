#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 2026

Compare Model D with Models A, B and C on the real data, with PSIS-LOO.

elpd_diff is elpd_loo(D) - elpd_loo(other), summed over the same trials, and dse its
standard error from the pointwise differences, as in the earlier comparisons.
Reads Data_D/LOO_D.pkl (from Main_Analysis_D.py) and Results_A/B/C.pkl.
Outputs: Compare_D_Results.txt, Plots_D/Compare_Plots_D/elpd_diff.png.

@author: vmschroe
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

try:
    MODEL_DIR = Path(__file__).resolve().parent
except NameError:  # __file__ isn't set when cells are run interactively
    MODEL_DIR = Path.cwd()
REPO = MODEL_DIR.parent
PLOT_DIR = MODEL_DIR / "Plots_D" / "Compare_Plots_D"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)

data_D, data_B, data_C = (load(REPO / f"Model_{m}" / f"Data_{m}" / f"ReadyData_Sirius_{m}.pkl") for m in 'DBC')
# the models are compared trial by trial, so the trials must be the same and in the same order
# (Model_Recov_BA.py and Main_Analysis_B.py compare Models A and B in this order too)
for other in (data_B, data_C):
    assert np.array_equal(data_D['resp'], other['resp']) and np.array_equal(data_D['sess_idx'], other['sess_idx'])
    assert np.allclose(data_D['x_stim'], other['cov_mat'][:, 1])

loo = {m: load(REPO / f"Model_{m}" / f"Results_{m}.pkl")['az_loo_trace'] for m in 'ABC'} | {'D': load(MODEL_DIR / "Data_D" / "LOO_D.pkl")}
assert all(l.loo_i.size == len(data_D['resp']) for l in loo.values())

lines = []
def report(text=''):
    print(text)
    lines.append(str(text))

table = pd.DataFrame([{'model': m, 'elpd_loo': float(l.elpd_loo), 'se': float(l.se), 'p_loo': float(l.p_loo),
                       'max Pareto k': float(l.pareto_k.max()), 'k > 0.7': int((l.pareto_k > 0.7).sum())} for m, l in loo.items()])
report("PSIS-LOO on the real data, best model first")
report(table.sort_values('elpd_loo', ascending=False).round(2).to_string(index=False))

hand, cond = np.array(['left', 'right'])[data_D['grp_idx']], np.array(['uni', 'bi'])[data_D['cond_idx']]
cells = {'all trials': np.ones(len(hand), bool)} | {f'{h} {c}': (hand == h) & (cond == c) for h in ['left', 'right'] for c in ['uni', 'bi']}
rows = []
for m in 'ABC':
    diff = loo['D'].loo_i.values - loo[m].loo_i.values
    for name, cell in cells.items():
        total, dse = diff[cell].sum(), np.sqrt(cell.sum() * diff[cell].var())
        rows.append({'comparison': f'D - {m}', 'trials': name, 'elpd_diff': total, 'dse': dse, 'z': total / dse})
diffs = pd.DataFrame(rows)
report("\nelpd_loo(D) - elpd_loo(other); positive favors Model D")
report(diffs.round(2).to_string(index=False))

diff = loo['D'].loo_i.values - loo['B'].loo_i.values
by_stim = pd.DataFrame({name: pd.Series(diff[cell]).groupby(data_D['stim_amp'][cell]).sum() for name, cell in cells.items() if name != 'all trials'})
report("\nelpd_loo(D) - elpd_loo(B) summed over the trials at each stimulus amplitude (um)")
report(by_stim.round(1).to_string())
# where Model D loses most: left-hand bimanual trials at the 12 um stimulus, by session
cell = cells['left bi'] & (data_D['stim_amp'] == 12)
sess_names, sess_amp = np.array(list(data_D['dates_sess_idx'])), np.round(data_D['sess_x_dist'] * data_D['x_sig']).astype(int)
t = pd.DataFrame({'s': data_D['sess_idx'][cell], 'diff': diff[cell], 'high': data_D['resp'][cell]}).groupby('s').agg(diff=('diff', 'sum'), high=('high', 'sum'), trials=('high', 'size'))
t.insert(0, 'session', sess_names[t.index]); t.insert(1, 'distractor (um)', sess_amp[t.index])
report("\nLeft bimanual trials at the 12 um stimulus: the sessions with the largest losses to Model B, and all the others")
report(t.sort_values('diff').head(4).round(2).to_string(index=False))
rest = t.sort_values('diff').iloc[4:]
report(f"other {len(rest)} sessions: diff {rest['diff'].sum():.2f}, {rest['high'].sum()} high in {rest['trials'].sum()} trials")
(MODEL_DIR / "Compare_D_Results.txt").write_text("\n".join(lines) + "\n")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, constrained_layout=True)
for ax, m in zip(axes, 'ABC'):
    d = diffs[diffs['comparison'] == f'D - {m}']
    ax.errorbar(d['elpd_diff'], -np.arange(len(d)), xerr=2 * d['dse'], fmt='o', color='#2a78d6')
    ax.axvline(0, color='#8a8984', linestyle='--', linewidth=1)
    ax.set_yticks(-np.arange(len(d)), d['trials'])
    ax.set_title(f'Model D − Model {m}', fontsize=11)
    ax.set_xlabel('elpd difference ± 2 dse (> 0 favors D)')
fig.savefig(PLOT_DIR / "elpd_diff.png", dpi=200, bbox_inches='tight')
plt.show()
