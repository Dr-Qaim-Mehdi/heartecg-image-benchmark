# Plan for the new experiments (written 1 December 2026, before any of their results were seen)

**Status.** These experiments were planned after the original and first additional results were known. They respond to weaknesses found
in AI-generated practice reviews. They are not preregistered. The PTB-XL test fold (fold 10) and the 928 external images have already been
used for testing, so their results are confirmatory only for new training seeds, not for new data. The angiography dataset has not been used
with any model. Before this plan was written, only its published article, labels, case numbers, file list, and three sample ECG files
(for format checks) were examined. **Every result below will be reported, including any that weaken the paper. If a result contradicts the
current paper, the paper will be changed.** Any change to this plan will be dated and explained.

## 1. Training
- The training code is `heartecg.py` from release v1.0.1, unchanged (SHA-256 starts f500700aa265bc78). Hyperparameters are unchanged, and
  nothing will be tuned. Fold 9 alone selects the epoch, thresholds, and calibration temperature. Fold 10 and all external data are
  used only for testing.
- Five new seeds (10-14) will be used for each model below. All models will be retrained, and results from the original seeds will not be mixed
  in. Software versions will be recorded for every run. Training-image randomisation in the original code is partly time-based, so a
  seed does not make a run exactly repeatable. This will be reported.
- Models: `convnext_t`, `vit_s`, and `tristream` (with printout randomisation); `convnext_t_clean`, `vit_s_clean`, and
  `tristream_cleanaug` (without it); `tristream_nohc` and `tristream_noxattn` (ablations); and `sig1d` (signal-based reference).
- `avg` is an equal-weight average of the probabilities from ConvNeXt-T and ViT-S/16 models with the same seed (no extra training). At the
  single-seed level, it uses the same two backbone types as TriStream-ECG. The five-seed `avg` ensemble has ten networks.
- All 45 runs must be completed before analysis. A failed run will be repeated with the same seed, and the failure will be reported.

## 2. Test data
- **PTB-XL fold 10**, clean images.
- **Unfamiliar image problems** on fold 10, not used in training: crease, shadow, perspective distortion, handwriting, stain, and a combined
  photo-like change. Their settings are fixed in the code, and they are simulated, not real photographs. The summary measure is
  the mean macro-AUROC across the six changes.
- **928 real printouts**: infarction (MI or history of MI) vs normal, vs abnormal heartbeat, and vs both. Bootstrap samples use the paper's
  491 image groups. If the groups cannot be reproduced, individual images will be used, and this will be stated.
- **Angiography cohort** (Du et al., Sci. Data 2026; Figshare 10.6084/m9.figshare.29925314, version 1, CC0): ECGs recorded within 7 days before
  coronary angiography at one hospital in Chongqing, China. Labels for the 1995 ECGs in its test file are not public, so all
  17,960 labelled ECGs (17,018 patients) in `train.csv` will be used, **only for testing**. The 500 Hz signals will be resampled to 100 Hz
  (polyphase, anti-aliased), then filtered and rendered exactly like PTB-XL in the clean style. These are rendered digital signals, not
  real printouts. ECGs without the 12 named leads in mV, 500 Hz, and at least 5000 samples will be excluded and counted.
  - All patients had angiography. The cohort is not an unselected group of patients with suspected MI, and its results may not apply to them.
  - Primary outcome: acute MI (AMI) in the discharge diagnosis vs no AMI. The score is the predicted PTB-XL MI probability. The models were
    trained on ECG-based MI labels that include previous infarction, not on AMI, so the two labels do not match exactly.
  - Other outcomes: STEMI vs no AMI, NSTEMI vs no AMI, AMI vs unstable angina, and occlusion MI (OMI) vs no OMI.

## 3. Primary comparisons (Holm correction across all five)
1. TriStream-ECG minus ConvNeXt-T: fold-10 macro-AUROC.
2. TriStream-ECG minus `avg`: fold-10 macro-AUROC.
3-5. Training with minus without randomisation, for ConvNeXt-T, ViT-S/16, and TriStream-ECG: mean macro-AUROC across the six
   unfamiliar image problems.

Each comparison uses **single-seed models**, not ensembles: the mean of the five same-seed differences. The 95% percentile intervals and
p-values come from 1000 hierarchical bootstrap samples that resample both patients and seeds, using the same patients and seeds for
both models. The p-value is min(1, 2 x smaller tail proportion + 1/1000), as in the paper. Five seeds are still few, so each seed's
result will also be reported. The other comparisons listed in the code are exploratory and will be reported without multiplicity correction.

## 4. Other analyses
- **Single-seed models:** mean, SD (n - 1), and all five values for every model and test.
- **Five-seed ensembles:** AUROCs with 95% intervals. Ensembles will be compared only with ensembles.
- **Angiography cohort**, for the ConvNeXt-T, ViT-S/16, TriStream-ECG, `avg`, and signal-network ensembles. ConvNeXt-T is the main model.
  - AUROC, AUPRC, sensitivity, specificity, PPV, and NPV for AMI, using the fold-9 threshold, with patient-level intervals.
  - Calibration after fold-9 temperature scaling: Brier score, ECE (15 bins), calibration-in-the-large, and slope.
  - Net benefit at thresholds of 0.05 to 0.40, compared with flagging all ECGs or none. This applies only to this angiography cohort.
  - AUROC, sensitivity, and specificity by sex and age (under 50, 50-69, and 70 or over).
  - Sensitivity analyses (AUROC): excluding ECGs marked as VF/VT or paced; excluding patients with previous PCI; ECGs recorded within
    24 hours before angiography; and one ECG per patient (the one closest to angiography).
  - The cohort article reports expert readings for its unlabelled test ECGs. These will not be compared directly with our results.

## 5. Checks
Before training, the code checks the source code, input files, dataset fingerprints, and expected counts. It also runs every model briefly on
a small subset and stops if anything fails. Those brief test results will be discarded. Analysis will start only after all 45 runs are complete.

## 6. Not covered
Real smartphone photographs, a second collection of real printouts, reproducing Setu et al., comparing the models with clinicians, and a
prospective study. These remain limitations.
