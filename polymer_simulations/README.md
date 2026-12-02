# Polymer simulations (Fig. 4e, Extended Data Figs. 10d and 14, Supplementary Table 9)

Simulations by A. S. Castellani, following the model of the companion study (Wlodzimierz et al.). Three 15-Mb regions of one
haplotype of each of six species (*R. breviuscula*, *R. cephalotes*, *R. ciliata*, *R. colorata*, *R. corymbosa*,
*R. nervosa*) were modelled as chains of 75,000 nucleosome beads with *Tyba* arrays as centromeric beads. Loop extruders (LEs,
lifetime 50,000 steps) were anchored at *Tyba* arrays (500 LEs, prophase-like) or stopped by them (barriers; 500 LEs,
pachytene-like; 50 LEs, interphase-like). The simulation code is part of the companion study; this folder contains the
results used here and the scripts that make the figures and the table.

## Inputs (`inputs/`)

| File | Content |
|---|---|
| `simulated_axis_length_regions.csv` | Axis length of each simulated region (nm), anchors and barriers (A. S. Castellani, Supplementary Table X1). Barrier runs are missing for region 1 of *R. cephalotes*, *R. colorata*, *R. corymbosa* and *R. nervosa* |
| `polymer_regions_digitised.csv` | Loop length (pachytene-like and interphase-like) and inter-array spacing per region (mean and s.d., nucleosome beads), read from the vector plots supplied with the simulations |
| `arc_plots/*.png` | Loop-extruder arc plots of the *R. breviuscula* region (replicate 1) for the three conditions, whole region and 30,000-40,000 beads |
| `schematic_cartoons.pdf` | Vector cartoons of the three conditions |

`extract_simulation_plots.py <slides.pptx>` recreates `polymer_regions_digitised.csv`, `arc_plots/` and
`schematic_cartoons.pdf` from the slides supplied with the simulations (the plots are matplotlib PDFs embedded in EMF files;
markers and error-bar ends are converted to data units with the axis tick labels). Re-running it reproduces the included
files exactly.

## Scripts

| Script | Output |
|---|---|
| `suppl_fig13d.py` | `Suppl_Fig13d.{pdf,png}`: panel d of Extended Data Fig. 10 (arc plots placed on Arial axes; vector cartoons) |
| `suppl_fig13_assemble.py` | `Extended_Data_Fig_10.{pdf,svg,png}`: panels a-c (`../HoloRECOMB_HiC/analysis/05_tyba_spacing.py`) above panel d |
| `suppl_fig14.py` | `Supplementary_Fig_14.{pdf,svg,png}` and `suppl_fig14_stats.json` |
| `suppl_table9.py` | `Supplementary_Table_9_polymer_simulations.xlsx` |

Fig. 4e (simulated against measured axis length per Mb) is drawn by `../HoloRECOMB_HiC/analysis/08_fig4.py` from
`../HoloRECOMB_HiC/data/fig4_inputs/panel_e_source_blocking.csv`, which is the mean and range over regions of the barrier
axis lengths in `simulated_axis_length_regions.csv` divided by 15 Mb.

```
python3 suppl_fig13d.py && python3 suppl_fig13_assemble.py   # needs ../HoloRECOMB_HiC/results from run_all.sh
python3 suppl_fig14.py
python3 suppl_table9.py
```

Requirements: Python >= 3.9 with numpy, pandas, scipy, matplotlib, pillow, openpyxl and pymupdf; LibreOffice for
`extract_simulation_plots.py`.

## Check against the original plots (1 December 2026)

The original vector plots supplied by A. S. Castellani on 1 December 2026 (loop length against measured axis length and
against inter-array spacing, pachytene-like and interphase-like; simulated against measured axis length per Mb) give the same
values as `polymer_regions_digitised.csv` and `simulated_axis_length_regions.csv` (largest difference 0.0005 in the plotted
units). The axis labels of the original plots give loop length and spacing in kb; the values are in nucleosome beads
(75,000 beads per 15-Mb region; mean spacing of about 1,250-2,800 beads corresponds to 250-560 kb at 200 bp per bead).
