# HEI10a foci on traced SC fragments: raw profiles, results and code

Marques Lab, MPIPZ Cologne. Data and analysis: Marco Castellani. Generated 23 November 2026.

## Material

- 10 meiotic nuclei (spreads), 2D projections acquired with ApoTome (ZEN). Pixel size 0.0775 µm.
- Channels used: EGFP = ZYP1 (SC), mPlum = HEI10a. DAPI and Cy5 are not used.
- SC fragments were traced by hand in ZEN as curves and saved inside the .czi files. Fragments cannot be assigned to individual chromosomes.
- N03: the image contains two nuclei. Only one is traced and analysed.
- Nucleus IDs and source files: `code/sample_sheet.csv`.

## Contents

| Path | Content |
|---|---|
| `results/profiles/N01_profiles.csv` ... `N10_profiles.csv` | Raw intensity profiles, one table per nucleus |
| `results/foci_candidates.csv` | All mPlum maxima on the traced SC with mPlum >= 4x the SC median, with their classification |
| `results/results.xlsx` | Per-nucleus summary, called foci, fragments, spacing statistics, threshold sensitivity, parameters |
| `results/QC_all_nuclei.png` | Overlays: traced fragments (yellow, numbered), called foci (cyan), candidates not called (orange) |
| `results/summary_figure.pdf/.png` | Foci per nucleus, foci vs SC length, pair distances, nearest-neighbour test |
| `variants_comparison.csv` | Main analysis (first row) and the same statistics under alternative inclusion choices |
| `code/hei10a_foci_pipeline.py` | Complete pipeline (single script) |
| `code/requirements.txt`, `code/sample_sheet.csv` | Python packages; nucleus-to-file table |

## Profile tables (`profiles/Nxx_profiles.csv`)

| Column | Meaning |
|---|---|
| `fragment` | Fragment number within the nucleus (order in which fragments are stored in the .czi; same numbers as in the QC figure and in all other tables) |
| `distance_um` | Distance along the fragment from its first point (µm) |
| `EGFP_ZYP1` | Raw EGFP (ZYP1) pixel value |
| `mPlum_HEI10a` | Raw mPlum (HEI10a) pixel value |

- Sampling matches the ZEN profile tool: 1 px wide line, nearest pixel, steps of about 1 px (0.078 µm), raw 16-bit values without smoothing or background subtraction.
- Checked against ZEN profile exports for N01: 89% of the pixels sampled by ZEN are also sampled here and all are within 1 px. Fragment lengths are 0.3-2% shorter than in ZEN, because the curve between the clicked points is interpolated slightly differently.
- Values of 65535 are saturated pixels (EGFP: 1 point in N01, 2 points in N10; mPlum: 1 point in N01).
- Intensities are not comparable in absolute terms between nuclei. Normalise within each nucleus, for example to the median along its traced SC, as the pipeline does.

## Pipeline (summary)

1. Read pixel data, pixel size and traced fragments from each .czi.
2. Export the raw profiles.
3. Candidate foci: local maxima of mPlum after Gaussian smoothing (sigma 1 px, 5 x 5 px window), within 0.23 µm of a traced line. Maxima away from the traced SC are ignored.
4. Focus call: mPlum >= 6x the median mPlum along all traced SC of the same nucleus (N10: >= 8x, see Notes), and mPlum fold >= 3x EGFP fold, so that the mPlum rise is not explained by SC signal. Counts are stable between thresholds of 5x and 6x (sheet `Threshold_sensitivity`, which applies one threshold to all nuclei).
5. Per nucleus: number of foci, traced SC length, foci per 10 µm SC.
6. Spacing: the observed foci are compared with the same number of points placed uniformly at random along the traced SC of the same nucleus (5000 simulations, minimum separation 0.3 µm). Nearest-neighbour index = observed mean 2D nearest-neighbour distance / random mean (>1: more evenly spaced than random). Pair distances are summed over nuclei in 1 µm bins.
7. Count variability: variance/mean of foci counts with a chi-square dispersion test against Poisson.

## Running the code

```
pip install -r requirements.txt
# put the .czi files next to sample_sheet.csv (file names as listed there)
python hei10a_foci_pipeline.py --samples sample_sheet.csv --out results --hei-min-nucleus N10:8   # main analysis
# options
python hei10a_foci_pipeline.py --samples sample_sheet.csv --out results_noN10 --exclude N10
python hei10a_foci_pipeline.py --samples sample_sheet.csv --out results_strict --drop-fragments N04:18 N10:15 --hei-min 8
```

Alternatively, `--input <folder>` analyses every .czi in a folder (IDs N01, N02, ... in alphabetical order). Running time is about 20 s for 10 nuclei. The .czi files are not included in this package.

## Decisions for the main analysis (M. Castellani)

- **All traced fragments are included**, including N04:18 (0.71 µm) and N10:15 (0.63 µm). Each runs over the brightest mPlum focus of its nucleus (44x and 35x the SC median), next to the SC. ZYP1 is at background level at both foci (0.06x and 0.10x the SC median). These foci are interpreted as crossover protein complexes either detached from the chiasma or still at the chiasma where the SC has disassembled. They are next to the SC and show HEI10b signal: Cy5 is 3.2x and 3.0x the SC median at the two foci, against a median of 4.9x (range 1.0-16) at the other 55 called foci.
- **N10: only bright foci are counted** (mPlum >= 8x the SC median, instead of 6x). N10 also has foci of intermediate intensity (6-8x), interpreted as an earlier stage of HEI10 coarsening. The weakest counted N10 focus is 8.2x, close to this threshold.
- `variants_comparison.csv` gives the statistics without these choices.

## Notes on the data

- **Few fragments carry two foci** (none in the main analysis), so inter-focus distances along single fragments cannot be analysed with these data. The 2D spacing test has low power, because most nearest-neighbour pairs are likely to lie on different bivalents.
- **Count variability** (variance/mean below 1) depends on how N10 is treated (see `variants_comparison.csv`). The mean count and the spacing result do not.
