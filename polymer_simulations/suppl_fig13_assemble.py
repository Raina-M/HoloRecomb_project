#!/usr/bin/env python3
"""Supplementary Fig. 13: panels a-c (Tyba inter-array spacing; ../HoloRECOMB_HiC/analysis/05_tyba_spacing.py) above panel d
(suppl_fig13d.py). Output: Supplementary_Fig_13.{pdf,svg,png} (180 x 162 mm). SVG text is kept as text (Arial)."""
import re, pymupdf as fitz
MM = 72 / 25.4
top = fitz.open('../HoloRECOMB_HiC/results/ExtData_Fig_TybaSpacing.pdf'); d = fitz.open('Suppl_Fig13d.pdf')
out = fitz.open(); pg = out.new_page(width=180 * MM, height=162 * MM)
pg.show_pdf_page(fitz.Rect(0, 0, 180 * MM, 62 * MM), top, 0); pg.show_pdf_page(fitz.Rect(0, 62 * MM, 180 * MM, 162 * MM), d, 0)
out.save('Supplementary_Fig_13.pdf', garbage=3, deflate=True)
p = fitz.open('Supplementary_Fig_13.pdf')[0]; p.get_pixmap(dpi=600).save('Supplementary_Fig_13.png')
svg = p.get_svg_image(text_as_path=False)
def fix(m):
    t = m.group(0); f = re.search(r'font-family="([^"]*)"', t).group(1)
    t = t.replace(f'font-family="{f}"', 'font-family="Arial"')
    if 'Bold' in f and 'font-weight' not in t: t = t.replace('font-family="Arial"', 'font-family="Arial" font-weight="bold"')
    if 'Italic' in f and 'font-style' not in t: t = t.replace('font-family="Arial"', 'font-family="Arial" font-style="italic"')
    return t
open('Supplementary_Fig_13.svg', 'w').write(re.sub(r'<[^>]*font-family="[^"]*"[^>]*>', fix, svg))
print('written Supplementary_Fig_13.{pdf,svg,png}')
