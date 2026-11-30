# HEI10 foci on the synaptonemal complex (response to referees, point 3.6; Response Fig. 5)

Cytological check of the single-gamete CO data in *R. breviuscula*: ten pachytene nuclei immunostained for ZYP1 (EGFP) and
HEI10 (mPlum), with the synaptonemal complex (SC) traced by hand in ZEN as continuous fragments. Data and pipeline:
M. Castellani (`README_pipeline.md`, `code/`, `results/`). The `.czi` images are not included.

| File | Content |
|---|---|
| `code/hei10a_foci_pipeline.py` | Profiles along traced fragments, focus calling, per-nucleus summaries, nearest-neighbour test (see `README_pipeline.md`) |
| `results/` | Raw profiles, called foci, per-nucleus summary (`results.xlsx`), statistics (`stats.json`), QC overlays |
| `variants_comparison.csv` | The same statistics under alternative inclusion choices |
| `fragment_test.py` | Response Fig. 5: foci per nucleus, and number of traced fragments carrying two or more foci compared with random placement |

`fragment_test.py` reads `results/results.xlsx`. For each nucleus, the observed number of foci is placed at random along its
traced SC (probability proportional to fragment length, minimum separation 0.3 µm on a fragment; 16% of foci placed within
0.3 µm of a fragment end, matching the observed excess of foci at fragment ends), 10,000 times, and the number of fragments
carrying two or more foci is counted. Observed: 0 of 155 fragments; random placement: mean 9.3 (95% range 5-13), P < 0.001.
Foci per nucleus: 5.7 ± 1.3 (mean ± s.d.), compared with 6.06 MLH1 foci per meiocyte.

```
python3 fragment_test.py      # writes Response_Fig_5_HEI10_foci.{pdf,svg,png} and fragment_test_stats.json
```

The SC could not be resolved into individual bivalents, so these data do not give inter-focus distances along bivalents or a
cytological coefficient-of-coincidence curve.
