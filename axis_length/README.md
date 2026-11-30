# ZYP1 axis length (Fig. 4a, b and Supplementary Table 8)

- `per_nucleus/axis_lengths.txt`, `per_nucleus/chrs_lengths.txt`: total ZYP1 axis length of each pachytene nucleus and assembly
  sizes for six species (80 nuclei).
- `per_nucleus/axis_lengths_Rpubera.txt`: the same for *R. pubera* (10 nuclei). Full synapsis was not observed in this species,
  so total ZYP1 length may underestimate total axis length; its assembly is a single haplotype (five chromosomes).
- `per_nucleus/compaction_rate.R`: axis length per Mb against mean chromosome size (submitted version, six species).
- `per_chromosome/axis_length_vs_CO_rate.R`: proportional axis length per chromosome against double-CO frequency (submitted
  version).

The revised Fig. 4a (seven species, 90 nuclei; least-squares fit of log10 species medians) and Fig. 4b (linear mixed model) are
built by `HoloRECOMB_HiC/analysis/08_fig4.py`, which reads copies of these tables in `HoloRECOMB_HiC/data/fig4_inputs/`.
