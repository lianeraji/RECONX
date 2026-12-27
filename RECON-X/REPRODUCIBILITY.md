# Reproducing the reported comparisons

## Report map

| Report item | Code | Supporting records |
| --- | --- | --- |
| A.1–A.2 and the known-electrode baseline | [reconx_sim.py](src/reconx_sim.py) and [baseline_records.py](src/baseline_records.py) | [160 trials in five conditions](results/baseline_trials.csv), [initial console log](logs/original.log), [map comparison](figures/sim.png) |
| A.3–A.5, Table 4.13 and Figure 4.8 | [reconx_pilot.py](src/reconx_pilot.py) | [Training settings and validation losses](results/summary.json), [experiment design](figures/Fig_4_8.png) |
| A.6 and Table 4.14 | [verify.py](src/verify.py) | [Predictions on 960 test frames](results/heldout.csv) |
| Table 4.15 and Section 4.11 | [extra_tests.py](src/extra_tests.py) and [analyze.py](src/analyze.py) | [Per-image scores](results/image_metrics.csv), [paired effects and intervals](results/metrics.json), [direct model training](results/direct.json) |
| Figures 4.9–4.11 | [figures.py](src/figures.py) | [Selected cases](logs/figures.log), [image comparison](figures/Fig_4_9.png), [detector and image errors](figures/Fig_4_10.png), [losses and voltage check](figures/Fig_4_11.png) |
| Extra test with a conductive disk | [reconx_pilot.py](src/reconx_pilot.py) | [480 additional frames](results/challenge.csv) |
| Processing time | [benchmark.py](src/benchmark.py) | [Measurements](results/latency_ms.csv) and [summary](results/runtime.json) |
| Verification of the appendix excerpts | [validate_snips.py](src/validate_snips.py) and [appendix_listings.json](src/appendix_listings.json) | [Recorded check](logs/listings.log) |

## Baseline

The original program uses two fixed circular inclusions and one noise level of 60 dB. It selects the regularization parameter on the same clean target. Its three faulty conditions share the same corrupted adjacent data. The ten noise seeds for each of the 16 choices of electrode yield 160 trials per condition. The original output reports population standard deviations.

In the CSV, electrode 0 denotes a healthy comparison and 1–16 denote the affected electrode. The Python loop uses zero-based indices. A seed refers to the start of a trial containing multiple noise draws. The five conditions are `clean`, `fault`, `excl`, `excl_alt` and `skip_clean`.

## AI pilot

The random seed is 20261225. Shapes are split before feature normalization and training. Each healthy and faulty pair shares the reference, target and noise realization. The noise level is uniform between 40 and 60 dB. Reference noise has one quarter of the standard deviation of a single frame, modeling a 16-frame average. The test set contains ten cases for each combination of 16 electrodes and three fault types.

The simulation generates two 208-reading patterns with one-position and five-position separations for both injection and sensing. A healthy decision selects the 208 adjacent readings. A fault decision retains 156 readings per pattern that avoid the selected electrode. The 312 retained measurements have a different meaning from the 312 detection features, which combine 104 reciprocity errors and 208 fit residuals.

The backup rule averages 26 reciprocal mismatches per electrode. The limit is the 99th percentile of the maximum score on healthy validation frames. The voltage check uses the 95th percentile of mismatch on healthy validation frames. The quality checks, retry policy and contact monitoring proposed for the hardware are outside the simulation.

FaultNet trains for 30 epochs. LungUNet and the direct comparison network each train for 12 epochs. The checkpoint with lowest validation loss is kept for each. The two image networks share initialization, batch order and architecture. LungUNet trains on correctly repaired and healthy frames. Direct trains on the original fixed-schedule images. The exclusion-only comparison reuses LungUNet trained on combined-pattern repairs. It does not compare two independently optimized repair models.

## Reading the saved files

- In [heldout.csv](results/heldout.csv), `actual`, `rule`, `network` and `selected` use 0 for healthy and 1–16 for the electrode number. The combined detector uses FaultNet first, followed by the backup rule if no electrode was named. Correct identification requires the exact electrode. False alarms use only healthy frames as their denominator.
- The columns `fixed_nre`, `rule_gn`, `selected_gn`, `selected_ai` and `display_nre` are errors at different stages. A voltage flag of 1 triggers fallback to the selected classical image. The higher-error AI cases in the separate challenge are calculated by comparing `ai_nre` and `gn_nre` in [challenge.csv](results/challenge.csv).
- The file `results/pilot_maps.npz` stores reference and reconstructed images, the tank mask, labels, normalization parameters and challenge arrays. The files `results/controls.npz` and `results/direct.npy` contain the known-electrode and direct network comparisons. Values are clipped to ±0.65 for Figure 4.9 only.
- [metrics.json](results/metrics.json) records each condition’s mean NRE, sample standard deviation of NRE, mean Pearson correlation and mean absolute left-share error in percentage points. Left share measures the fraction of total negative contrast on the left side of the simulated image. The entries under `paired_effects` give the mean difference and lower and upper 95% confidence limits.
- [analyze.py](src/analyze.py) uses only pixels inside the tank. Its 5,000 paired bootstrap samples use seed 406 and resample whole test shapes. The intervals reflect variation across 480 shapes, conditional on one training run.
- The recorded timing used an AMD EPYC 9V74 CPU with three PyTorch threads after 20 warm-up frames. It covers single-frame processing of voltage arrays, excluding physical acquisition, USB transfer, dashboard rendering and matrix rebuilding.

## Execution details

[run.py](run.py) preserves the study files by copying them to a new working directory. The full reproduction uses fresh source files only. The script `extra_tests.py` imports `benchmark.py`, which executes the pilot and trains the two primary models once. It then measures single-frame inference. The extra tests compare exclusion with combined-pattern recovery and train the matched Direct model. Avoid starting the pilot separately when using the full launcher.

The recorded experiment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pyEIT 1.2.4 and PyTorch 2.16.0+cpu. The additional dependencies are listed in [requirements.txt](requirements.txt). For a lightweight image-only check, install NumPy and Matplotlib in a virtual environment and use `python3 run.py analyze`. The command `python3 run.py verify` needs only the Python standard library.
