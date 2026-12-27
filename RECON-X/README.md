# RECON-X · Electrical impedance tomography simulation

RECON-X studies how a 16-electrode electrical impedance tomography (EIT) system can reconstruct a two-dimensional image when one electrode fails. This repository contains the simulation code and results for Sections 4.10–4.11 and Appendix A of the project report.

The experiments use synthetic phantoms. No patient measurements, physical prototype tests, STM32 firmware or live acquisition dashboard are included.

![Three simulated electrode faults with the reference image, initial reconstruction, repaired reconstruction, AI enhancement and displayed output](figures/Fig_4_9.png)

*Figure 4.9. Each row is a held-out example near its fault type’s median initial error. Lower normalized reconstruction error (NRE) indicates a closer match to the reference.*

## Check the submitted results

Use Python 3.8 or later. No package installation or model training is needed for this check. On a Mac, open Terminal, type `cd` and a space, drag the extracted project folder into the window, then press Return. Run

```bash
python3 run.py verify
```

The check reads the saved test records, verifies that the frames are paired, and recomputes counts and summary statistics. A successful run prints `PASS: 480 healthy/faulty pairs, 480 additional challenge frames.` It does not rerun the physics model or retrain the networks.

| Test | Recorded result |
| --- | ---: |
| Correct electrode ID, combined detector | 474 of 480 faulty frames (98.75%) |
| False alarms, combined detector | 2 of 480 healthy frames (0.42%) |
| Mean NRE on healthy frames, fixed Gauss–Newton → enhanced | 0.558 → 0.292 |
| Mean NRE on faulty frames, direct AI comparator → displayed output | 0.445 → 0.328 |
| Mean NRE over all 960 frames, fixed Gauss–Newton → displayed output | 1.071 → 0.313 |

## Two experiments

1. **Known faulty electrode.** [reconx_sim.py](src/reconx_sim.py) runs one fixed target with 16 possible fault locations and ten noise seeds per location. Mean NRE fell from 1.018 with the fault retained to 0.572 with exclusion alone, then to 0.529 with extra skip-4 readings. This experiment supplies the fault location as an input.
2. **Automatic detection and reconstruction.** [reconx_pilot.py](src/reconx_pilot.py) generates 1,920 training shapes, 288 validation shapes and 480 test shapes. Each shape contributes one healthy and one faulty frame. FaultNet predicts the electrode. A backup rule uses reciprocal measurements. The solver selects the usable rows, LungUNet estimates a correction and a voltage check chooses which image to display. [extra_tests.py](src/extra_tests.py) adds matched comparisons and runs the timing procedure.

The backup rule added two false alarms and no extra correct identifications in this test. Across the 960 frames, the voltage check increased mean NRE from 0.303 before fallback to 0.313 after fallback. In a separate test with an unfamiliar conductive disk, 127 of the 172 AI images with higher error than the classical image passed the voltage check. Agreement with the selected measurements alone cannot establish image accuracy.

## Rerun the experiments

The recorded environment used CPython 3.12.16 on Linux x86-64 and PyTorch 2.16.0+cpu. [requirements.txt](requirements.txt) records the core package versions. Use Python 3.12 for a close reproduction. The package builds available on Apple silicon may differ. The lightweight check above remains usable without these dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Choose a command from the project root. There is no need to run them in sequence.

| Command | What it does |
| --- | --- |
| `python3 run.py verify` | Check the archived CSV and JSON records using the Python standard library. |
| `python3 run.py analyze` | Recalculate image scores and paired intervals from the saved arrays and regenerate Figures 4.8–4.11. Requires NumPy and Matplotlib. |
| `python3 run.py models` | Check the six Appendix A listings in context. Recreate the synthetic frames, load the two saved main networks and compare predictions and displayed pixels with the recorded run. |
| `python3 run.py baseline` | Rerun the original 160 trials and save a CSV and comparison image. |
| `python3 run.py reproduce` | Regenerate the data, train the three models, run the comparisons and timing, regenerate the figures and verify the new output. |

The launcher creates a fresh subfolder in `runs/` for every command except the temporary quick check. The archived files remain unchanged. The original scripts use relative paths and some of them start training on import. Use the launcher to keep their inputs together. Numerical differences between libraries and processors can affect the exact classifications, training losses and timing. The model check deliberately tests agreement with this particular run.

## Files

| Folder | Contents |
| --- | --- |
| [src](src/) | The nine unmodified Python scripts used for the reported experiments, verification and figures, plus the six Appendix A excerpts. |
| [results](results/) | Trial-level measurements, summary metrics, held-out predictions, timing and reconstructed images. |
| [models](models/) | PyTorch state dictionaries for FaultNet, LungUNet and the comparison network Direct. |
| [figures](figures/) | Five figures including the baseline and the four figures from the AI study. |
| [logs](logs/) | Original console output, training histories, checks and the IDs used for Figure 4.9. |

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the exact file-to-report mapping, evaluation assumptions and metric definitions.

## Project scope and provenance

This repository documents the software simulation stage of a graduation project at Palestine Polytechnic University. The baseline source is the original project script. Claude assisted with the original simulation code. ChatGPT assisted with the separate AI pilot, comparisons, result checks, figures and packaging. The launcher and repository guides were added for distribution. They were not used to generate the recorded numerical results.

The study uses an idealized circular phantom, point electrodes and a single simulated fault at a time. Both measurement patterns use a stationary scene. The data do not validate clinical use, electrical safety, physical switching, real-time acquisition or performance on a hardware prototype.
