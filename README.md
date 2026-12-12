# Early Bearing Fault Detection under Fixed False-Alarm Rate

Reproducible computational pipeline comparing three vibration health indicators for inner-race bearing fault detection on the NASA/IMS bearing run-to-failure dataset (`1st_test`, Bearing 3, Channel 4) under a calibrated family-wise false-alarm rate ($\alpha = 0.05$).

## Research Question

Which vibration indicator—root-mean-square amplitude (**RMS**), excess **kurtosis**, or bandpass **envelope spectrum amplitude** at the ball-pass frequency inner race (**BPFI = 296.9 Hz**)—detects inner-race bearing degradation earliest when all detectors are calibrated to the same false-alarm probability ($\alpha = 0.05$)?

## Repository Structure

```text
repo/
├── README.md
├── LICENSE
├── .gitignore
├── environment.yml
├── config.yaml
├── Snakefile
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── detect.py
│   └── plots.py
├── tests/
│   └── test_core.py
├── data/
│   └── raw/          # IMS dataset (downloaded via Snakemake or placed manually)
└── results/          # Generated CSV tables and PDF figures