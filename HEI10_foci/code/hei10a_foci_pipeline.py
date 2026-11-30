#!/usr/bin/env python3
"""
HEI10a foci on traced synaptonemal complex (SC) fragments in meiotic spreads.
Marques Lab, MPIPZ Cologne (M. Castellani).

Input
    ZEN .czi images (2D projections). SC fragments are drawn in ZEN as curves
    (graphics saved inside the .czi). Channels: EGFP = ZYP1 (SC), mPlum = HEI10a.

What the pipeline does
    1. Reads pixel data, pixel size and the drawn fragments from each .czi.
    2. Exports raw intensity profiles along every fragment (distance, EGFP, mPlum),
       sampled like the ZEN profile tool (1 px line, nearest pixel, raw values).
    3. Calls HEI10a foci on the traced SC.
    4. Computes per-nucleus summaries and spacing statistics against a null model
       of random positions on the traced SC.
    5. Writes figures (QC overlays, summary) and an Excel results workbook.

Usage
    python hei10a_foci_pipeline.py --samples sample_sheet.csv --out results
    python hei10a_foci_pipeline.py --input folder_with_czi --out results

    sample_sheet.csv has two columns: nucleus,file   (file relative to the sheet).
    Optional flags: --exclude N10   --drop-fragments N04:18   --hei-min 6   --hei-min-nucleus N10:8
                    --rel-egfp 3   --nsim 5000

Requirements
    Python >= 3.9, numpy, scipy, pandas, matplotlib, openpyxl, czifile (+ imagecodecs)
"""
import argparse, glob, json, os, re, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import czifile
from scipy import stats
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates

# =============================================================================
# Parameters
# =============================================================================
CH_SC, CH_HEI = 'EGFP', 'mPlum'   # channel names as stored in the .czi
LABEL_SC, LABEL_HEI = 'EGFP_ZYP1', 'mPlum_HEI10a'   # column names in the profile tables
SIGMA_PX = 1.0                    # Gaussian smoothing of images before peak detection
PEAK_WINDOW_PX = 5                # local-maximum window
MAX_DIST_UM = 0.23                # candidate must lie within this distance of a traced line
HEI_MIN = 6.0                     # mPlum at focus / median mPlum along traced SC
REL_EGFP = 3.0                    # mPlum fold must be >= REL_EGFP x EGFP fold
R_MIN_UM = 0.3                    # minimum separation of random points (optical resolution)
N_SIM = 5000                      # simulations per nucleus for the null model
SEED = 1
PAIR_BIN_UM = 1.0

# =============================================================================
# Reading .czi files and drawn fragments
# =============================================================================
def _catmull_rom(p, n=20):
    """Smooth curve through the ZEN points (reproduces ZEN profiles to <= 1 px)."""
    P = np.vstack([p[0], p, p[-1]]); t = np.linspace(0, 1, n, endpoint=False)[:, None]; out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        m1, m2 = (p2 - p0) / 2, (p3 - p1) / 2
        out.append((2*t**3 - 3*t**2 + 1)*p1 + (t**3 - 2*t**2 + t)*m1 + (-2*t**3 + 3*t**2)*p2 + (t**3 - t**2)*m2)
    out.append(p[-1:])
    return np.vstack(out)

def _resample(q, step_px=1.0):
    """Points at equal arc-length steps (~1 px) along a curve; returns xy and distance (px)."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = max(2, int(np.floor(s[-1] / step_px)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], t

def read_nucleus(path):
    with czifile.CziFile(path) as c:
        img = np.asarray(c.asarray()).squeeze().astype(float)
        md = str(c.metadata())
    chans = re.findall(r'<Channel Id="[^"]*" Name="([^"]*)"', md)[:img.shape[0]]
    px_um = float(re.findall(r'<Distance Id="X">\s*<Value>([^<]*)', md)[0]) * 1e6
    frags = []
    for el in ET.fromstring(md).iter():
        if el.tag not in ('OpenBezier', 'OpenPolyline', 'Line', 'OpenSpline'):
            continue
        pts = el.find('.//Points')
        if pts is None or not pts.text:
            continue
        # ZEN coordinates refer to pixel corners; -0.5 converts to pixel-centre indices
        p = np.array([[float(v) for v in s.split(',')] for s in pts.text.split()]) - 0.5
        if len(p) < 2:
            continue
        xy, s_px = _resample(_catmull_rom(p) if len(p) > 2 else p)
        frags.append(dict(num=len(frags) + 1, zen_id=el.get('Id'), xy=xy, s_um=s_px * px_um, length_um=s_px[-1] * px_um))
    if CH_SC not in chans or CH_HEI not in chans:
        raise ValueError(f'{path}: channels {chans} do not include {CH_SC} and {CH_HEI}')
    return dict(path=path, img=img, chans=chans, px_um=px_um, frags=frags,
                sc=img[chans.index(CH_SC)], hei=img[chans.index(CH_HEI)])

# =============================================================================
# Raw profiles (one table per nucleus)
# =============================================================================
def raw_profiles(nuc):
    """Raw pixel values along each fragment: nearest pixel, 1 px line, ~1 px steps (as ZEN)."""
    rows = []
    for f in nuc['frags']:
        yx = [f['xy'][:, 1], f['xy'][:, 0]]
        rows.append(pd.DataFrame({
            'fragment': f['num'],
            'distance_um': np.round(f['s_um'], 4),
            LABEL_SC: map_coordinates(nuc['sc'], yx, order=0, mode='nearest').astype(int),
            LABEL_HEI: map_coordinates(nuc['hei'], yx, order=0, mode='nearest').astype(int)}))
    return pd.concat(rows, ignore_index=True)

# =============================================================================
# Focus calling
# =============================================================================
def call_foci(nuc, hei_min=HEI_MIN, rel_egfp=REL_EGFP):
    """Local maxima of smoothed mPlum near the traced SC, scored against the SC median.
    status: 'focus' | 'excluded_EGFP_up' | 'below_threshold'."""
    px = nuc['px_um']
    hs, gs = gaussian_filter(nuc['hei'], SIGMA_PX), gaussian_filter(nuc['sc'], SIGMA_PX)
    allxy = np.vstack([f['xy'] for f in nuc['frags']])
    frag_of = np.concatenate([[i] * len(f['xy']) for i, f in enumerate(nuc['frags'])])
    s_of = np.concatenate([f['s_um'] for f in nuc['frags']])
    hei_med = np.median(map_coordinates(hs, [allxy[:, 1], allxy[:, 0]], order=1))
    sc_med = np.median(map_coordinates(gs, [allxy[:, 1], allxy[:, 0]], order=1))
    ys, xs = np.nonzero(hs == maximum_filter(hs, PEAK_WINDOW_PX))
    out = []
    for x, y in zip(xs, ys):
        d = np.hypot(allxy[:, 0] - x, allxy[:, 1] - y); j = int(d.argmin())
        if d[j] * px > MAX_DIST_UM:
            continue
        hr, gr = hs[y, x] / hei_med, gs[y, x] / sc_med
        if hr < hei_min:
            status = 'below_threshold'
        elif hr >= rel_egfp * gr:
            status = 'focus'
        else:
            status = 'excluded_EGFP_up'
        k = int(frag_of[j])
        out.append(dict(x_px=int(x), y_px=int(y), x_um=x * px, y_um=y * px,
                        snap_x_um=allxy[j, 0] * px, snap_y_um=allxy[j, 1] * px,
                        dist_to_line_um=d[j] * px, fragment=nuc['frags'][k]['num'],
                        position_on_fragment_um=s_of[j], fragment_length_um=nuc['frags'][k]['length_um'],
                        mPlum_fold=hr, EGFP_fold=gr, status=status))
    return pd.DataFrame(out)

# =============================================================================
# Null model and spacing statistics
# =============================================================================
def _segments(nuc):
    S = np.vstack([np.c_[f['xy'][:-1], f['xy'][1:]] for f in nuc['frags']])
    w = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    return S, w / w.sum()

def random_on_sc(nuc, n, rng, S=None, w=None):
    """n points uniform along the traced SC (by length), at least R_MIN_UM apart (µm coords)."""
    if S is None:
        S, w = _segments(nuc)
    px, pts = nuc['px_um'], []
    while len(pts) < n:
        k = rng.choice(len(S), p=w); t = rng.random()
        p = (S[k, :2] + t * (S[k, 2:] - S[k, :2])) * px
        if pts and np.min(np.hypot(*(np.array(pts) - p).T)) < R_MIN_UM:
            continue
        pts.append(p)
    return np.array(pts)

def nn_dist(P):
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return d.min(1)

def pair_dist(P):
    i, j = np.triu_indices(len(P), 1)
    return np.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])

def spacing_stats(nuclei, foci, nsim=N_SIM, seed=SEED):
    """Nearest-neighbour index per nucleus and pooled; pair-distance histogram vs null."""
    rng = np.random.default_rng(seed)
    max_d = max(np.ptp(np.vstack([f['xy'] for f in n['frags']]), axis=0).max() * n['px_um'] for n in nuclei.values())
    bins = np.arange(0, np.ceil(max_d) + PAIR_BIN_UM, PAIR_BIN_UM)
    obs_pairs = np.zeros(len(bins) - 1); sim_pairs = np.zeros((nsim, len(bins) - 1))
    per, sim_index = [], []
    for nid, nuc in nuclei.items():
        g = foci[(foci.nucleus == nid) & (foci.status == 'focus')]
        P = g[['snap_x_um', 'snap_y_um']].to_numpy()
        if len(P) < 2:
            continue
        S, w = _segments(nuc)
        obs = nn_dist(P).mean(); sims = np.empty(nsim)
        for s in range(nsim):
            Q = random_on_sc(nuc, len(P), rng, S, w)
            sims[s] = nn_dist(Q).mean()
            sim_pairs[s] += np.histogram(pair_dist(Q), bins)[0]
        obs_pairs += np.histogram(pair_dist(P), bins)[0]
        per.append(dict(nucleus=nid, observed_mean_NN_um=obs, random_mean_NN_um=sims.mean(),
                        NN_index=obs / sims.mean(), p_more_even_than_random=(np.sum(sims >= obs) + 1) / (nsim + 1)))
        sim_index.append(sims / sims.mean())
    per = pd.DataFrame(per)
    pooled_null = np.mean(sim_index, axis=0)
    pooled = per.NN_index.mean()
    pooled_res = dict(pooled_NN_index=pooled, null_2_5=float(np.percentile(pooled_null, 2.5)),
                      null_97_5=float(np.percentile(pooled_null, 97.5)),
                      p_pooled=float((np.sum(pooled_null >= pooled) + 1) / (nsim + 1)))
    pairs = pd.DataFrame(dict(bin_start_um=bins[:-1], bin_end_um=bins[1:], observed_pairs=obs_pairs,
                              expected_random=sim_pairs.mean(0),
                              random_2_5pct=np.percentile(sim_pairs, 2.5, axis=0),
                              random_97_5pct=np.percentile(sim_pairs, 97.5, axis=0)))
    pairs = pairs[(pairs.expected_random > 0) | (pairs.observed_pairs > 0)].reset_index(drop=True)
    return per, pooled_res, pooled_null, pairs

def count_stats(counts, lengths):
    c = np.asarray(counts, float)
    chi = ((c - c.mean())**2).sum() / c.mean()
    rho = stats.spearmanr(lengths, c)
    return dict(n_nuclei=len(c), mean=c.mean(), sd=c.std(ddof=1), median=float(np.median(c)), min=c.min(), max=c.max(),
                var_over_mean=c.var(ddof=1) / c.mean(),
                p_underdispersion=float(stats.chi2.cdf(chi, len(c) - 1)),
                spearman_rho_length=float(rho[0]), spearman_p=float(rho[1]))

# =============================================================================
# Figures
# =============================================================================
def _norm(a, p=(1, 99.8)):
    lo, hi = np.percentile(a, p)
    return np.clip((a - lo) / (hi - lo), 0, 1)

def plot_qc(nuclei, foci, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(nuclei); cols = 5; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 4.3 * rows)); axs = np.atleast_1d(axs).ravel()
    for a, (nid, nuc) in zip(axs, nuclei.items()):
        a.imshow(np.dstack([_norm(nuc['hei']), _norm(nuc['sc']), _norm(nuc['hei'])]))
        for f in nuc['frags']:
            a.plot(f['xy'][:, 0], f['xy'][:, 1], color='yellow', lw=0.5, alpha=0.55)
            m = f['xy'][len(f['xy']) // 2]; a.text(m[0], m[1], str(f['num']), color='yellow', fontsize=4, alpha=0.8)
        g = foci[foci.nucleus == nid]
        for r in g[g.status == 'focus'].itertuples():
            a.add_patch(plt.Circle((r.x_px, r.y_px), 4.5, fill=False, color='cyan', lw=1))
            a.text(r.x_px + 5, r.y_px - 4, '%.0f' % r.mPlum_fold, color='white', fontsize=6)
        for r in g[(g.status != 'focus') & (g.mPlum_fold >= 4)].itertuples():
            a.add_patch(plt.Circle((r.x_px, r.y_px), 4.5, fill=False, color='orange', lw=0.7, ls='--'))
        allxy = np.vstack([f['xy'] for f in nuc['frags']])
        (x0, y0), (x1, y1) = allxy.min(0) - 10, allxy.max(0) + 10
        a.plot([x1 - 6 - 2 / nuc['px_um'], x1 - 6], [y1 - 6, y1 - 6], color='white', lw=2)
        a.set_xlim(x0, x1); a.set_ylim(y1, y0); a.axis('off')
        L = sum(f['length_um'] for f in nuc['frags'])
        a.set_title(f"{nid}: {(g.status == 'focus').sum()} foci, {L:.0f} µm SC\n{os.path.basename(nuc['path'])[:50]}", fontsize=7)
    for a in axs[n:]:
        a.axis('off')
    fig.suptitle('Cyan: called HEI10a foci (number = mPlum fold over SC median). Orange dashed: candidates not called. '
                 'Yellow: traced SC with fragment numbers. Bar = 2 µm.', fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3); plt.savefig(path, dpi=200); plt.close()

def plot_summary(summ, pairs, pooled_res, pooled_null, path_noext):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    INK, ACC, GREY = '#333333', '#B0287A', '#BBBBBB'
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw=dict(width_ratios=[0.7, 1, 1.3, 1]))
    c = summ.n_foci.to_numpy(); rng = np.random.default_rng(0)
    ax[0].scatter(rng.uniform(-0.12, 0.12, len(c)), c, s=22, color=ACC, zorder=3)
    ax[0].errorbar(0.35, c.mean(), yerr=c.std(ddof=1), fmt='_', color=INK, capsize=4, ms=14)
    ax[0].set_xlim(-0.5, 0.7); ax[0].set_xticks([]); ax[0].set_ylim(0, max(c) + 1.5)
    ax[0].set_ylabel('HEI10a foci on traced SC per nucleus'); ax[0].set_title('a  Foci per nucleus', loc='left', fontweight='bold')
    ax[1].scatter(summ.traced_SC_um, summ.n_foci, s=22, color=ACC)
    for r in summ.itertuples():
        ax[1].annotate(r.nucleus, (r.traced_SC_um, r.n_foci), xytext=(3, 3), textcoords='offset points', fontsize=6, color='#666666')
    ax[1].set_xlabel('Traced SC length (µm)'); ax[1].set_ylabel('Foci per nucleus'); ax[1].set_ylim(0, max(c) + 1.5)
    ax[1].set_title('b  Foci vs traced SC length', loc='left', fontweight='bold')
    m = pairs.expected_random > 0.3; x = (pairs.bin_start_um + pairs.bin_end_um)[m] / 2
    ax[2].fill_between(x, pairs.random_2_5pct[m], pairs.random_97_5pct[m], color=GREY, alpha=0.5, lw=0, label='Random on traced SC (95% range)')
    ax[2].plot(x, pairs.expected_random[m], color='#888888', lw=1.5, label='Random, mean')
    ax[2].plot(x, pairs.observed_pairs[m], 'o-', color=ACC, lw=1.5, ms=4, label='Observed')
    ax[2].set_xlabel('Distance between foci in 2D (µm)'); ax[2].set_ylabel('Pairs of foci (all nuclei)')
    ax[2].legend(frameon=False, fontsize=7); ax[2].set_title('c  Pairwise distances', loc='left', fontweight='bold')
    ax[3].hist(pooled_null, bins=40, color=GREY); v = pooled_res['pooled_NN_index']
    ax[3].axvline(v, color=ACC, lw=2); ax[3].text(v + 0.01, ax[3].get_ylim()[1] * 0.9, 'observed\n%.2f' % v, color=INK, fontsize=7)
    ax[3].set_xlabel('Mean nearest-neighbour index\n(observed / random; >1 = more evenly spaced)'); ax[3].set_ylabel('Simulations')
    ax[3].set_title('d  Nearest-neighbour test', loc='left', fontweight='bold')
    plt.tight_layout(); plt.savefig(path_noext + '.png', dpi=300); plt.savefig(path_noext + '.pdf'); plt.close()

# =============================================================================
# Main
# =============================================================================
def load_samples(args):
    if args.samples:
        sh = pd.read_csv(args.samples); base = os.path.dirname(os.path.abspath(args.samples))
        return {r.nucleus: os.path.join(base, r.file) for r in sh.itertuples()}
    files = sorted(glob.glob(os.path.join(args.input, '*.czi')))
    return {f'N{i:02d}': f for i, f in enumerate(files, 1)}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--samples', help='CSV with columns nucleus,file')
    ap.add_argument('--input', help='folder with .czi files (used if --samples is not given)')
    ap.add_argument('--out', default='results')
    ap.add_argument('--exclude', nargs='*', default=[], help='nucleus IDs to leave out of the statistics')
    ap.add_argument('--drop-fragments', nargs='*', default=[], help='fragments to ignore, e.g. N04:18 N10:15')
    ap.add_argument('--hei-min', type=float, default=HEI_MIN)
    ap.add_argument('--hei-min-nucleus', nargs='*', default=[], help='per-nucleus mPlum threshold, e.g. N10:8')
    ap.add_argument('--rel-egfp', type=float, default=REL_EGFP)
    ap.add_argument('--nsim', type=int, default=N_SIM)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'profiles'), exist_ok=True)

    samples = load_samples(args)
    nuclei = {nid: read_nucleus(p) for nid, p in samples.items()}
    thr = {nid: args.hei_min for nid in nuclei}
    for item in args.hei_min_nucleus:
        nid, v = item.split(':'); thr[nid] = float(v)
    for item in args.drop_fragments:
        nid, num = item.split(':')
        nuclei[nid]['frags'] = [f for f in nuclei[nid]['frags'] if f['num'] != int(num)]

    # 1. raw profiles, one CSV per nucleus
    for nid, nuc in nuclei.items():
        raw_profiles(nuc).to_csv(os.path.join(args.out, 'profiles', f'{nid}_profiles.csv'), index=False)

    # 2. foci
    foci = pd.concat([call_foci(nuc, thr[nid], args.rel_egfp).assign(nucleus=nid, mPlum_threshold=thr[nid], file=os.path.basename(nuc['path']))
                      for nid, nuc in nuclei.items()], ignore_index=True)
    foci = foci[['nucleus', 'file'] + [c for c in foci.columns if c not in ('nucleus', 'file')]]
    foci[foci.mPlum_fold >= 4].round(4).to_csv(os.path.join(args.out, 'foci_candidates.csv'), index=False)

    frags = pd.DataFrame([dict(nucleus=nid, fragment=f['num'], zen_graphic_id=f['zen_id'], length_um=f['length_um'])
                          for nid, nuc in nuclei.items() for f in nuc['frags']])

    # 3. per-nucleus summary and statistics (excluded nuclei kept in tables, left out of statistics)
    called = foci[foci.status == 'focus']
    summ = frags.groupby('nucleus').agg(n_fragments=('fragment', 'size'), traced_SC_um=('length_um', 'sum')).reset_index()
    summ['n_foci'] = summ.nucleus.map(called.groupby('nucleus').size()).fillna(0).astype(int)
    summ['foci_per_10um_SC'] = 10 * summ.n_foci / summ.traced_SC_um
    summ['um_SC_per_focus'] = summ.traced_SC_um / summ.n_foci.replace(0, np.nan)
    summ['file'] = summ.nucleus.map({k: os.path.basename(v) for k, v in samples.items()})
    summ['in_statistics'] = ~summ.nucleus.isin(args.exclude)
    use = {k: v for k, v in nuclei.items() if k not in args.exclude}
    per, pooled_res, pooled_null, pairs = spacing_stats(use, foci, args.nsim)
    summ = summ.merge(per, on='nucleus', how='left')
    s_use = summ[summ.in_statistics]
    cs = count_stats(s_use.n_foci, s_use.traced_SC_um)
    within = []
    for (nid, fr), g in called[called.nucleus.isin(use)].groupby(['nucleus', 'fragment']):
        if len(g) > 1:
            pos = np.sort(g.position_on_fragment_um.to_numpy())
            within.append(dict(nucleus=nid, fragment=fr, fragment_length_um=g.fragment_length_um.iloc[0],
                               n_foci=len(g), distances_along_fragment_um=', '.join('%.2f' % v for v in np.diff(pos))))
    within = pd.DataFrame(within, columns=['nucleus', 'fragment', 'fragment_length_um', 'n_foci', 'distances_along_fragment_um'])

    # threshold sensitivity
    sens = []
    for thr in (4, 5, 6, 8, 10):
        for rel in (args.rel_egfp, 0):
            cnt = {nid: int((call_foci(nuc, thr, rel).status == 'focus').sum()) for nid, nuc in use.items()}
            sens.append(dict(mPlum_min=thr, EGFP_rule=f'mPlum fold >= {rel:g} x EGFP fold' if rel else 'none',
                             **cnt, mean=np.mean(list(cnt.values())), sd=np.std(list(cnt.values()), ddof=1)))
    sens = pd.DataFrame(sens)

    # 4. outputs
    plot_qc(nuclei, foci, os.path.join(args.out, 'QC_all_nuclei.png'))
    plot_summary(s_use, pairs, pooled_res, pooled_null, os.path.join(args.out, 'summary_figure'))
    overview = pd.DataFrame([
        ['Nuclei in statistics', f"{cs['n_nuclei']}" + (f" (excluded: {', '.join(args.exclude)})" if args.exclude else '')],
        ['Fragments ignored', ', '.join(args.drop_fragments) or 'none'],
        ['mPlum threshold', f'{args.hei_min:g}x SC median' + (' (per nucleus: ' + ', '.join(args.hei_min_nucleus) + ')' if args.hei_min_nucleus else '')],
        ['HEI10a foci per nucleus, mean ± SD', f"{cs['mean']:.1f} ± {cs['sd']:.1f} (range {cs['min']:.0f}-{cs['max']:.0f}, median {cs['median']:g})"],
        ['Traced SC per nucleus (µm), mean ± SD', f"{s_use.traced_SC_um.mean():.0f} ± {s_use.traced_SC_um.std():.0f}"],
        ['Foci per 10 µm traced SC, mean ± SD', f"{s_use.foci_per_10um_SC.mean():.2f} ± {s_use.foci_per_10um_SC.std():.2f}"],
        ['Variance/mean of foci counts (Poisson = 1)', f"{cs['var_over_mean']:.2f} (P under-dispersion vs Poisson = {cs['p_underdispersion']:.2f})"],
        ['Spearman rho, foci vs traced SC length', f"{cs['spearman_rho_length']:.2f} (P = {cs['spearman_p']:.2f})"],
        ['Pooled nearest-neighbour index', f"{pooled_res['pooled_NN_index']:.2f} (random 95% range {pooled_res['null_2_5']:.2f}-{pooled_res['null_97_5']:.2f}; P = {pooled_res['p_pooled']:.2f})"],
        ['Fragments carrying >= 2 foci', str(len(within))]], columns=['Measure', 'Value'])
    params = pd.DataFrame([[k, v] for k, v in dict(
        SC_channel=CH_SC, HEI10a_channel=CH_HEI, smoothing_sigma_px=SIGMA_PX, peak_window_px=PEAK_WINDOW_PX,
        max_distance_to_line_um=MAX_DIST_UM, mPlum_fold_min=args.hei_min, mPlum_fold_min_per_nucleus=', '.join(args.hei_min_nucleus) or 'none', mPlum_vs_EGFP_fold_ratio_min=args.rel_egfp,
        null_min_separation_um=R_MIN_UM, simulations_per_nucleus=args.nsim, random_seed=SEED,
        profile_sampling='nearest pixel, 1 px line, ~1 px steps along the fragment, raw uint16 values').items()],
        columns=['parameter', 'value'])
    with pd.ExcelWriter(os.path.join(args.out, 'results.xlsx'), engine='openpyxl') as w:
        overview.to_excel(w, sheet_name='Overview', index=False)
        summ.round(3).to_excel(w, sheet_name='Nuclei', index=False)
        called.round(3).to_excel(w, sheet_name='Foci_called', index=False)
        foci[foci.mPlum_fold >= 4].round(3).to_excel(w, sheet_name='Candidates_mPlum_ge4', index=False)
        frags.round(3).to_excel(w, sheet_name='Fragments', index=False)
        within.to_excel(w, sheet_name='Within_fragment_pairs', index=False)
        pairs.round(3).to_excel(w, sheet_name='Pair_distances', index=False)
        sens.round(2).to_excel(w, sheet_name='Threshold_sensitivity', index=False)
        params.to_excel(w, sheet_name='Parameters', index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or '')) for c in col) + 2))
    json.dump(dict(count_stats=cs, spacing=pooled_res, excluded=args.exclude, dropped_fragments=args.drop_fragments, hei_min_nucleus=args.hei_min_nucleus), open(os.path.join(args.out, 'stats.json'), 'w'), indent=1, default=float)
    print(overview.to_string(index=False))

if __name__ == '__main__':
    main()
