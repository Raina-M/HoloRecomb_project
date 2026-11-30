#!/usr/bin/env python3
"""Supplementary Table 9: polymer simulations of three 15-Mb regions per species.
Inputs: inputs/simulated_axis_length_regions.csv (A. S. Castellani, axis length of each simulated region, nm) and
inputs/polymer_regions_digitised.csv (loop length and spacing, extract_simulation_plots.py). Output: Supplementary_Table_9_polymer_simulations.xlsx"""
import pandas as pd
a = pd.read_csv('inputs/simulated_axis_length_regions.csv'); d = pd.read_csv('inputs/polymer_regions_digitised.csv')
t = a.merge(d, on=['species', 'region'])
t['axis_um_per_Mb_anchoring'] = (t.axis_nm_anchoring / 1000 / 15).round(4); t['axis_um_per_Mb_blocking'] = (t.axis_nm_blocking / 1000 / 15).round(4)
cols = {'species': 'Species', 'assembly': 'Assembly', 'region': 'Region (15 Mb)',
        'axis_nm_anchoring': 'Axis length, Tyba arrays as anchors, 500 LEs (nm)', 'axis_nm_blocking': 'Axis length, Tyba arrays as barriers, 500 LEs (nm)',
        'axis_um_per_Mb_anchoring': 'Axis length per Mb, anchors (µm Mb-1)', 'axis_um_per_Mb_blocking': 'Axis length per Mb, barriers (µm Mb-1)',
        'loop_beads_pachytene': 'Loop length, barriers, 500 LEs, mean (nucleosome beads)', 'loop_beads_pachytene_sd': 'Loop length, barriers, 500 LEs, s.d. (nucleosome beads)',
        'loop_beads_interphase': 'Loop length, barriers, 50 LEs, mean (nucleosome beads)', 'loop_beads_interphase_sd': 'Loop length, barriers, 50 LEs, s.d. (nucleosome beads)',
        'spacing_beads': 'Inter-array spacing in simulated region, mean (nucleosome beads)', 'spacing_beads_sd': 'Inter-array spacing, s.d. (nucleosome beads)'}
notes = pd.DataFrame({'Note': [
    'Supplementary Table 9. Polymer simulations of three 15-Mb regions (75,000 nucleosome beads) of one haplotype per species: axis length with Tyba arrays as anchors (prophase-like) or barriers (pachytene-like) to 500 loop extruders (LEs), loop length with 500 and 50 LEs (barriers), and inter-array spacing. Axis length is the sum of distances between the centres of consecutive Tyba arrays; axis length per Mb = axis length / 15 Mb.',
    'Empty cells: barrier simulation not available for region 1 of R. cephalotes, R. colorata, R. corymbosa and R. nervosa.']})
with pd.ExcelWriter('Supplementary_Table_9_polymer_simulations.xlsx') as w:
    t[list(cols)].rename(columns=cols).to_excel(w, sheet_name='Simulations', index=False); notes.to_excel(w, sheet_name='Notes', index=False)
print('written Supplementary_Table_9_polymer_simulations.xlsx')
