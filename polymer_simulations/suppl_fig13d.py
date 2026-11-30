#!/usr/bin/env python3
"""Supplementary Fig. 13d: chromatin loops at the end of polymer simulations of the same 15-Mb region of an R. breviuscula
chromosome (replicate 1) under three conditions (interphase-like, 50 loop extruders, Tyba arrays as barriers; pachytene-like,
500 loop extruders, barriers; prophase-like, 500 loop extruders, Tyba arrays as anchors).

The arc plots are the simulation's raster plots (inputs/arc_plots), cropped to their plotting area and placed on new axes,
so that all text is Arial and each label is one text object. Data coordinates are recovered from the frame and tick marks of
each plot. The schematic cartoons are vector drawings (inputs/schematic_cartoons.pdf).
Output: Suppl_Fig13d.{pdf,svg,png} (180 x 100 mm)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, pymupdf as fitz
from PIL import Image
from matplotlib.patches import FancyBboxPatch, Circle, ConnectionPatch
plt.rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.formatter.use_mathtext': False})
W, H = 180, 100; MM = 72 / 25.4

def frame(png):
    """Plotting frame (top, bottom, left, right; px) and pixel->data maps from the tick marks (x ticks every 10,000 or
    2,000 beads, y ticks every 20 beads)."""
    a = np.array(Image.open(png).convert('RGBA')).astype(int); dark = (a[..., 3] > 200) & (a[..., :3].sum(-1) < 200)
    rows = np.where(dark.sum(1) > 0.6 * a.shape[1])[0]; cols = np.where(dark.sum(0) > 0.5 * a.shape[0])[0]
    t, b, l, r = rows[0], rows[-1], cols[0], cols[-1]
    grp = lambda v: [np.mean(g) for g in np.split(v, np.where(np.diff(v) > 2)[0] + 1)] if len(v) else []
    xt = [x for x in grp(np.where(dark[b + 3:b + 8].all(0))[0]) if x >= l - 1]
    yt = grp(np.where(dark[:, l - 8:l - 3].all(1))[0])
    return a.astype(np.uint8), (t, b, l, r), xt, yt

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
def ax_mm(x, y, w, h): return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
def rich(x, y, parts, size):
    from matplotlib.font_manager import FontProperties
    r = fig.canvas.get_renderer(); ws = [r.get_text_width_height_descent(t, FontProperties(family='Arial', style=s, size=size), ismath=False)[0] for t, s in parts]
    x0 = x / W * fig.bbox.width - sum(ws) / 2
    for (t, s), w in zip(parts, ws):
        fig.text(x0 / fig.bbox.width, 1 - y / H, t, fontsize=size, fontstyle=s, ha='left', va='top'); x0 += w

cols = [('interphase', 'Interphase-like: 50 loop extruders,', 'barriers'), ('pachytene', 'Pachytene-like: 500 loop extruders,', 'barriers'),
        ('prophase', 'Prophase-like: 500 loop extruders,', 'anchors')]
X0, AW = [13, 73, 133], 44
for j, (c, l1, role) in enumerate(cols):
    axs = {}
    for part, y in (('full', 9), ('zoom', 41)):
        a, (t, b, l, r), xt, yt = frame(f'inputs/arc_plots/{c}_{part}.png')
        step = 10000 if part == 'full' else 2000; x0v = 0 if part == 'full' else 30000
        xper = step / (xt[1] - xt[0]); xmin = x0v + (l + 2 - xt[0]) * xper; xmax = x0v + (r - 1 - xt[0]) * xper
        yper = 20 / (yt[-1] - yt[-2]); ymax = (yt[-1] - (t + 2)) * yper; ymin = (yt[-1] - (b - 1)) * yper
        ax = ax_mm(X0[j], y, AW, 22); ax.imshow(a[t + 2:b - 1, l + 2:r - 1], extent=(xmin / 1000, xmax / 1000, ymin, ymax), aspect='auto', interpolation='lanczos')
        ax.set_xlim(xmin / 1000, xmax / 1000); ax.set_ylim(0, 150); ax.set_yticks([0, 50, 100, 150])
        ax.set_xticks([0, 15, 30, 45, 60, 75] if part == 'full' else [30, 32, 34, 36, 38, 40])
        if j == 0: ax.set_ylabel('Loop size\n(nucleosome beads)')
        if part == 'zoom': ax.set_xlabel('Position (thousand nucleosome beads)')
        axs[part] = ax
    fig.text((X0[j] + AW / 2) / W, 1 - 2.5 / H, l1, ha='center', va='top', fontsize=6.2)
    rich(X0[j] + AW / 2, 5.4, [('Tyba', 'italic'), (f' arrays as {role}', 'normal')], 6.2)
    for xv in (30, 40):
        fig.add_artist(ConnectionPatch(xyA=(xv, 0), coordsA=axs['full'].transData, xyB=(xv, 150), coordsB=axs['zoom'].transData, ls='--', lw=0.5, color='0.3'))
fig.text(1.5 / W, 1 - 1.5 / H, 'd', fontsize=9, fontweight='bold', va='top')
ax = ax_mm(0, 90, W, 10); ax.set_xlim(0, W); ax.set_ylim(10, 0); ax.axis('off')
ax.add_patch(Circle((15, 5), 1.1, fc='#FF0000', ec='#C00000', lw=0.6))
rich(35.5, 4.0 + 90, [('Tyba', 'italic'), (' array (centromeric nucleosomes)', 'normal')], 6)
ax.add_patch(FancyBboxPatch((63, 4.35), 3.6, 1.3, boxstyle='round,pad=0,rounding_size=0.65', fc='#FFFF00', ec='#FFC000', lw=0.8)); ax.text(68.5, 5, 'loop extruder', va='center', fontsize=6)
rich(113.5, 4.0 + 90, [('barrier (loop extruders stop at ', 'normal'), ('Tyba', 'italic'), (' arrays)', 'normal')], 6)
ax.text(146.5, 5, 'anchor', va='center', fontsize=6)
fig.savefig('_s13d_base.pdf')
# cartoons and legend symbols as vector clips from inputs/schematic_cartoons.pdf (slide coordinates, pt)
base = fitz.open('_s13d_base.pdf'); p = base[0]; sl = fitz.open('inputs/schematic_cartoons.pdf')
for cl, x in zip([fitz.Rect(36, 476, 194, 557), fitz.Rect(241, 476, 335, 557), fitz.Rect(425, 476, 505, 557)], X0):
    h = 17; w = h * cl.width / cl.height; cx = x + AW / 2
    p.show_pdf_page(fitz.Rect((cx - w / 2) * MM, 71 * MM, (cx + w / 2) * MM, 88 * MM), sl, 0, clip=cl)
for r, x, s in ((fitz.Rect(60, 532, 77, 549), 89, 3.8), (fitz.Rect(434.3, 539.9, 445.2, 550.7), 142.4, 2.85)):
    p.show_pdf_page(fitz.Rect(x * MM, (95 - s / 2) * MM, (x + s) * MM, (95 + s / 2) * MM), sl, 0, clip=r)
base.save('Suppl_Fig13d.pdf'); import os; os.remove('_s13d_base.pdf')
pg = fitz.open('Suppl_Fig13d.pdf')[0]; pg.get_pixmap(dpi=600).save('Suppl_Fig13d.png')
print('written Suppl_Fig13d.pdf/.png; assemble with suppl_fig13_assemble.py')
