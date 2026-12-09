# Second (replication) stage

These files reproduce the second stage of the study. Its plan (`EXPERIMENT_PLAN.md`, SHA-256 begins `c44f8fc4f5b43c76`) was
written on 1 December 2026, before any of its results were seen, and was not changed afterwards. It was not preregistered.

| File | Description |
|---|---|
| `EXPERIMENT_PLAN.md` | The analysis plan: models, seeds, test data, the five primary comparisons (Holm-corrected), and all other analyses |
| `New_Experiments.py` | One Google Colab cell (SHA-256 begins `8444730cd9d8b146`). It downloads and checks the data, fetches `code/heartecg.py` from release v1.0.1 unchanged, trains 9 configurations × 5 seeds (10–14), and runs the analysis |
| `new_results.json` | All second-stage results: single-seed values, five-seed ensembles, paired comparisons, angiography-cohort analyses, software environments and run times |
| `example_image_problems.png` | The six simulated image problems used for testing (none was used in training) |

## What the second stage did

- Retrained ConvNeXt-T, ViT-S/16 and TriStream-ECG, each with and without printout randomisation, the two TriStream-ECG ablations,
  and the 1-D signal network, with five new seeds. The training code and hyperparameters were unchanged.
- Tested robustness to six unfamiliar, simulated image problems (crease, shadow, perspective distortion, handwriting, stain, and a
  combined photograph-like change).
- Applied the models without fine-tuning to 17,958 ECGs (17,016 patients; 2679 with acute MI) from a public angiography cohort
  (Du et al., *Sci. Data* 2026, 13, 1009; https://doi.org/10.1038/s41597-026-07278-0; data CC0 at
  https://doi.org/10.6084/m9.figshare.29925314.v1). These ECGs were rendered from digital signals, not printed.

## Main results

- TriStream-ECG minus ConvNeXt-T, PTB-XL macro-AUROC: +0.002 (95% CI 0.000 to +0.004; Holm-adjusted p = 0.094). The small
  first-stage deficit of TriStream-ECG was not reproduced; the fusion network gave no meaningful gain.
- Printout randomisation improved the mean macro-AUROC across the six image problems for ConvNeXt-T (+0.008), TriStream-ECG (+0.032)
  and ViT-S/16 (+0.050); Holm-adjusted p = 0.005 for each.
- Angiography cohort (ConvNeXt-T, five-seed ensemble): AUROC 0.797 for acute MI (STEMI 0.890; NSTEMI 0.688); the probabilities were
  poorly calibrated.

## Notes

- The training-image randomisation in `heartecg.py` is partly time-based, so a seed does not make a run exactly repeatable.
- The runs used three GPU types (NVIDIA L4, A100 40 GB and A100 80 GB) with the same software versions (PyTorch 2.14.1, timm 1.0.31).
- One run (TriStream-ECG without the handcrafted stream, seed 11) produced invalid outputs and, as planned, was repeated once with the
  same seed.
- Messages in the code that say "send this message to Claude" are from the assisted workflow described in the manuscript's
  statement on the use of generative AI. The code is published unchanged because its fingerprint is recorded in the results.
