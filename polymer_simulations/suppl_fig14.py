#!/usr/bin/env python3
"""Supplementary Fig. 14: loop length, Tyba inter-array spacing and axis length in polymer simulations of three 15-Mb regions
of one haplotype of each of six species (Tyba arrays as barriers to loop extruders).
(a) measured axis length per Mb (Fig. 4a) against simulated loop length, pachytene-like (500 loop extruders)
(b) inter-array spacing in the simulated region against simulated loop length, pachytene-like
(c) as b, interphase-like (50 loop extruders)
Input: inputs/polymer_regions_digitised.csv (extract_simulation_plots.py); measured axis length per Mb = species mean of
../HoloRECOMB_HiC/data/fig4_inputs/panel_e_source_blocking.csv. Output: Supplementary_Fig_14.{pdf,svg,png}, suppl_fig14_stats.json"""
import json, numpy as np, pandas as pd, scipy.stats as ss, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('inputs/polymer_regions_digitised.csv')
meas = pd.read_csv('../HoloRECOMB_HiC/data/fig4_inputs/panel_e_source_blocking.csv').set_index('species').axis_meas
d['meas'] = d.species.map(meas)
STY = {'cephalotes': ('#D95F02', 'o'), 'corymbosa': ('#7570B3', '^'), 'breviuscula': ('#1B9E77', 'o'), 'colorata': ('#66A61E', 'o'),
       'nervosa': ('#E6AB02', 'o'), 'ciliata': ('#3399FF', 'o')}                     # as in Fig. 4
plt.rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.formatter.use_mathtext': False})
W, H = 180, 58; fig = plt.figure(figsize=(W / 25.4, H / 25.4))
def ax_mm(x, y, w, h): return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
pf = lambda p: '< 0.001' if p < 0.001 else f'= {p:.3f}' if p < 0.01 else f'= {p:.2f}'
panels = [('a', 'loop_beads_pachytene', 'meas', 'Measured axis length per Mbp (µm)', 'Pachytene-like (500 loop extruders, barriers)'),
          ('b', 'loop_beads_pachytene', 'spacing_beads', 'Simulated inter-array spacing\n(nucleosome beads)', 'Pachytene-like (500 loop extruders, barriers)'),
          ('c', 'loop_beads_interphase', 'spacing_beads', 'Simulated inter-array spacing\n(nucleosome beads)', 'Interphase-like (50 loop extruders, barriers)')]
st = {}
for i, (L, x, y, yl, tt) in enumerate(panels):
    ax = ax_mm(13 + i * 50, 7, 34, 40)
    for r in d.itertuples():
        c, m = STY[r.species.replace('R. ', '')]
        ye = getattr(r, y + '_sd') if y != 'meas' else None
        ax.errorbar(getattr(r, x), getattr(r, y), xerr=getattr(r, x + '_sd'), yerr=ye, fmt='none', ecolor=c, elinewidth=0.5, alpha=0.45)
        ax.scatter(getattr(r, x), getattr(r, y), s=16, color=c, marker=m, edgecolor='white', linewidth=0.3, zorder=3)
    rr, pp = ss.pearsonr(d[x], d[y]); st[L] = dict(pearson_r=rr, P=pp, n_regions=len(d))
    ax.text(0.03, 0.98, f'{tt}\nr = {rr:.2f}, P {pf(pp)} (18 regions)', transform=ax.transAxes, va='top', fontsize=5.2)
    ax.set_xlabel('Simulated loop length (nucleosome beads)'); ax.set_ylabel(yl)
    ax.set_ylim(*((0.08, 0.40) if y == 'meas' else (0, 5000)))
    fig.text(i * 50 / W, 1 - 2 / H, L, fontsize=9, fontweight='bold', va='top')
h = [plt.Line2D([], [], marker=STY[k][1], ls='', color=STY[k][0], markersize=3.6, label='R. ' + k) for k in STY]
fig.legend(handles=h, loc='center left', bbox_to_anchor=(155 / W, 0.55), prop={'style': 'italic', 'size': 5.8}, handletextpad=0.2)
s = d.groupby('species').mean(numeric_only=True)
st['species_means'] = dict(loop_pachytene_range=[s.loop_beads_pachytene.min(), s.loop_beads_pachytene.max()],
                           loop_interphase_range=[s.loop_beads_interphase.min(), s.loop_beads_interphase.max()])
for e in ('pdf', 'svg', 'png'): fig.savefig(f'Supplementary_Fig_14.{e}', dpi=600 if e == 'png' else None)
t = open('Supplementary_Fig_14.svg').read().replace("font-family: 'Arial', 'Liberation Sans'", "font-family: 'Arial'"); open('Supplementary_Fig_14.svg', 'w').write(t)
json.dump(st, open('suppl_fig14_stats.json', 'w'), indent=1, default=float); print(json.dumps(st, indent=1, default=float))
