"""Supplementary Table 5: Tyba array statistics for the 19 species of Extended Data Fig. 10, from the same annotation
(Wlodzimierz et al., TRASH; data/tyba/tyba_arrays_merged10kb.tsv; Tyba monomer runs < 10 kb apart merged into one array)
and the same haplotype as the Hi-C reference (config/libraries.tsv, column tyba_annotation).
Chromosome lengths are those of the Hi-C reference (results/chromosome_shoulder.tsv). For R. barbata the annotation comes
from a different assembly than the Hi-C reference, so assembly size, coverage, 1-Mb window occupancy and the terminal parts
of array-free intervals are not given; spacing and array lengths are.
Output: results/Supplementary_Table_5_Tyba_arrays.tsv"""
import os, sys, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hicps import ROOT, LIBRARIES, results
T = pd.read_csv(os.path.join(ROOT, 'data', 'tyba', 'tyba_arrays_merged10kb.tsv'), sep='\t')
SP = pd.read_csv(results('species_shoulder.tsv'), sep='\t').set_index('library'); CH = pd.read_csv(results('chromosome_shoulder.tsv'), sep='\t')
key = lambda n: (lambda m: m.group(1) if m else n)(re.search(r'scaffold_(\d+)', n))
rows = []
for k in SP.index:
    if k == 'filiformis': continue
    pre = LIBRARIES[LIBRARIES.library_id == SP.loc[k, 'library_id']].tyba_annotation.iloc[0]
    g = T[T.file.str.startswith(pre)].copy(); hic = CH[CH.library == k]
    mism = k == 'barbata'
    if k == 'austrobrasiliensis': g['k'] = g.seqID.map(key); L = {key(c): l * 1e6 for c, l in zip(hic.chrom, hic.chr_Mb)}
    else: g['k'] = g.seqID; L = dict(zip(hic.chrom, hic.chr_Mb * 1e6))
    if not mism: g = g[g.k.isin(L)]
    lens = (g.end - g.start + 1).values; sp = []; occ = 0; nwin = 0; free = []
    for c, h in g.groupby('k'):
        h = h.sort_values('start'); mid = ((h.start + h.end) / 2).values
        sp += list(np.diff(mid))
        if mism:
            free.append(max(np.r_[h.start.values[1:] - h.end.values[:-1] - 1, 0])); continue
        occ += len(set((mid // 1e6).astype(int))); s, e = h.start.values, h.end.values
        free.append(max(np.r_[s[0] - 1, s[1:] - e[:-1] - 1, L[c] - e[-1]]))
    if not mism: nwin = sum(int(np.ceil(L[c] / 1e6)) for c in g.k.unique())
    G = sum(L[c] for c in g.k.unique()) if not mism else np.nan
    q1, q3 = np.percentile(sp, [25, 75])
    rows.append(dict(species='R. ' + k, annotation=pre, chromosomes=g.k.nunique(), assembly_Mb=G / 1e6, arrays=len(g),
        arrays_per_Mb=len(g) / (G / 1e6), mean_array_kb=lens.mean() / 1e3, median_array_kb=np.median(lens) / 1e3, max_array_kb=lens.max() / 1e3,
        Tyba_Mb=lens.sum() / 1e6, pct_assembly=100 * lens.sum() / G, median_spacing_kb=np.median(sp) / 1e3, IQR_spacing_kb=f'{q1/1e3:.0f}-{q3/1e3:.0f}',
        windows_1Mb_with_Tyba_pct=100 * occ / nwin if nwin else np.nan,
        largest_Tyba_free_Mb=max(free) / 1e6, largest_internal_only=mism))
S = pd.DataFrame(rows); S.to_csv(results('Supplementary_Table_5_Tyba_arrays.tsv'), sep='\t', index=False, float_format='%.3f')
print(S.round(2).to_string())
