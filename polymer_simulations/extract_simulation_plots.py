#!/usr/bin/env python3
"""Recover the polymer-simulation results from the slides supplied with the simulations (A. S. Castellani,
Revisions_figures_tables_asc.pptx). Run once; the outputs are included in inputs/.

The plots of the slides are matplotlib vector graphics embedded in EMF files. Each EMF contains the original PDF, from which
marker centres and error-bar ends are read and converted to data units with the axis tick labels.
  slide 3, plot 1 -> measured axis length per Mb vs loop length (pachytene-like)       [Supplementary Fig. 14a]
  slide 3, plot 2 -> inter-array spacing vs loop length (pachytene-like)               [Supplementary Fig. 14b]
  slide 4         -> inter-array spacing vs loop length (interphase-like, 50 LEs)      [Supplementary Fig. 14c]
  slide 5         -> raster arc plots (copied to inputs/arc_plots) and vector cartoons (redrawn into inputs/schematic_cartoons.pdf)
Markers: three per species (regions 1-3, in drawing order); the fourth marker of each colour is the legend and is ignored.
Values are mean and s.d. per region; loop length and spacing are in nucleosome beads (75,000 beads per 15-Mb region).

Usage: python3 extract_simulation_plots.py Revisions_figures_tables_asc.pptx   (needs pymupdf; LibreOffice for slide 5)
"""
import sys, os, re, zipfile, subprocess, tempfile, collections
import numpy as np, pandas as pd, pymupdf as fitz

COLOURS = {'#4b9c79': 'R. breviuscula', '#ca6627': 'R. cephalotes', '#ddad3b': 'R. ciliata', '#75a43a': 'R. colorata',
           '#7470ae': 'R. corymbosa', '#5297f7': 'R. nervosa'}

def axes_map(p):
    xt, yt = [], []
    for d in p.get_drawings():
        if d['type'] == 'fs' and len(d['items']) == 1 and d['items'][0][0] == 'l':
            a, b = d['items'][0][1], d['items'][0][2]
            if abs(a.x - b.x) < .01 and abs(abs(a.y - b.y) - 3.5) < .2: xt.append(a.x)
            if abs(a.y - b.y) < .01 and abs(abs(a.x - b.x) - 3.5) < .2: yt.append(a.y)
    nums = [(w, float(w[4])) for w in p.get_text('words') if re.fullmatch(r'-?\d+(\.\d+)?', w[4])]
    xl = [(x, [v for w, v in nums if abs((w[0] + w[2]) / 2 - x) < 3 and w[1] > 300][0]) for x in sorted(xt)]
    yl = [(y, [v for w, v in nums if abs((w[1] + w[3]) / 2 - y) < 3 and w[2] < 57][0]) for y in sorted(yt)]
    ax = np.polyfit(*zip(*xl), 1); ay = np.polyfit(*zip(*yl), 1)
    return (lambda v: ax[0] * v + ax[1]), (lambda v: ay[0] * v + ay[1])

def read_plot(pdf):
    p = fitz.open(pdf)[0]; X, Y = axes_map(p); cols = collections.defaultdict(lambda: {'pts': [], 'h': [], 'v': []})
    for d in p.get_drawings():
        c = d.get('color'); r = d['rect']
        if d['type'] == 'fs' and len(d['items']) == 8 and c == d.get('fill') and c != (0, 0, 0) and r.x0 > 57 and r.width < 8:
            cols[c]['pts'].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d['type'] == 's' and len(d['items']) == 1 and d['items'][0][0] == 'l' and c != (0, 0, 0):
            a, b = d['items'][0][1], d['items'][0][2]
            if abs(a.y - b.y) < .01: cols[c]['h'].append((min(a.x, b.x), max(a.x, b.x), a.y))
            elif abs(a.x - b.x) < .01: cols[c]['v'].append((min(a.y, b.y), max(a.y, b.y), a.x))
    rows = []
    for c, dd in cols.items():
        sp = COLOURS['#%02x%02x%02x' % tuple(int(round(v * 255)) for v in c)]
        for i, (px, py) in enumerate(dd['pts'][:3]):
            h = [t for t in dd['h'] if abs(t[2] - py) < .3 and abs((t[0] + t[1]) / 2 - px) < .5][0]
            v = [t for t in dd['v'] if abs(t[2] - px) < .3 and abs((t[0] + t[1]) / 2 - py) < .5]
            row = dict(species=sp, region=i + 1, x=X(px), x_sd=(X(h[1]) - X(h[0])) / 2, y=Y(py))
            row['y_sd'] = (Y(v[0][0]) - Y(v[0][1])) / 2 if v else np.nan
            rows.append(row)
    return pd.DataFrame(rows)

def emf_pdf(z, name, out):
    d = z.read(name); s = d.find(b'%PDF'); e = d.rfind(b'%%EOF'); open(out, 'wb').write(d[s:e + 5]); return out

def main(pptx):
    z = zipfile.ZipFile(pptx); tmp = tempfile.mkdtemp(); os.makedirs('inputs/arc_plots', exist_ok=True)
    rel = lambda n: dict(re.findall(r'Id="(rId\d+)"[^>]*Target="\.\./media/([^"]+)"', z.read(f'ppt/slides/_rels/slide{n}.xml.rels').decode()))
    s3 = [rel(3)[r] for r in re.findall(r'r:embed="(rId\d+)"', z.read('ppt/slides/slide3.xml').decode())]
    s4 = [rel(4)[r] for r in re.findall(r'r:embed="(rId\d+)"', z.read('ppt/slides/slide4.xml').decode())]
    meas = read_plot(emf_pdf(z, 'ppt/media/' + s3[0], f'{tmp}/a.pdf'))
    pach = read_plot(emf_pdf(z, 'ppt/media/' + s3[1], f'{tmp}/b.pdf'))
    intr = read_plot(emf_pdf(z, 'ppt/media/' + s4[0], f'{tmp}/c.pdf'))
    d = pach.rename(columns=dict(x='loop_beads_pachytene', x_sd='loop_beads_pachytene_sd', y='spacing_beads', y_sd='spacing_beads_sd'))
    d = d.merge(intr.rename(columns=dict(x='loop_beads_interphase', x_sd='loop_beads_interphase_sd'))[['species', 'region', 'loop_beads_interphase', 'loop_beads_interphase_sd']], on=['species', 'region'])
    assert np.allclose(d.sort_values(['species', 'region']).loop_beads_pachytene.values, meas.sort_values(['species', 'region']).x.values)
    d.round(3).to_csv('inputs/polymer_regions_digitised.csv', index=False)
    # slide 5: arc plots (raster) and cartoons (vector)
    names = {}
    x5 = z.read('ppt/slides/slide5.xml').decode(); r5 = rel(5)
    for m in re.finditer(r'<p:pic>.*?</p:pic>', x5, re.S):
        e = re.findall(r'r:embed="(rId\d+)"', m.group(0))[0]; off = re.findall(r'<a:off x="(\d+)" y="(\d+)"', m.group(0))[0]
        if r5[e].endswith('.png'): names[(int(off[0]), int(off[1]))] = r5[e]
    for (x, y), f in names.items():                                # three columns (EMU offsets), upper row = whole region
        j = min(range(3), key=lambda k: abs(x - [211085, 2470000, 4620000][k]))
        cond = ['interphase', 'pachytene', 'prophase'][j]; part = 'full' if y < 3000000 else 'zoom'
        open(f'inputs/arc_plots/{cond}_{part}.png', 'wb').write(z.read('ppt/media/' + f))
    subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', pptx, '--outdir', tmp], check=True, capture_output=True)
    src = fitz.open(os.path.join(tmp, os.path.basename(pptx).rsplit('.', 1)[0] + '.pdf'))[4]
    out = fitz.open(); pg = out.new_page(width=src.rect.width, height=src.rect.height)
    for dr in src.get_drawings():                                  # redraw the cartoon vectors only (no text, no images)
        if dr['rect'].y0 < 470 or dr['rect'].y1 > 560: continue
        sh = pg.new_shape()
        for it in dr['items']:
            {'l': lambda: sh.draw_line(it[1], it[2]), 'c': lambda: sh.draw_bezier(*it[1:5]), 're': lambda: sh.draw_rect(it[1]), 'qu': lambda: sh.draw_quad(it[1])}[it[0]]()
        lc = dr.get('lineCap'); lc = max(lc) if isinstance(lc, (list, tuple)) else (lc or 0)
        sh.finish(color=dr.get('color'), fill=dr.get('fill'), width=dr.get('width') or 0, closePath=dr.get('closePath', False),
                  even_odd=dr.get('even_odd', False), lineCap=lc, lineJoin=int(dr.get('lineJoin') or 0)); sh.commit()
    out.save('inputs/schematic_cartoons.pdf')
    print('written: inputs/polymer_regions_digitised.csv, inputs/arc_plots/*.png, inputs/schematic_cartoons.pdf')

if __name__ == '__main__':
    main(sys.argv[1])
