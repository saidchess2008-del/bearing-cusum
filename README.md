# Early Detection of Bearing Inner-Race Degradation under Calibrated False-Alarm Control

**Team Syntax Terror** — UFAZ Capstone Project (CSPC)

## 1. Project Overview
This repository provides a reproducible pipeline to evaluate vibration health indicators for rolling-element bearing degradation under a shared family-wise false-alarm rate ($\alpha = 0.05$):
- **Broadband RMS (`rms`)**
- **Fisher Excess Kurtosis (`kurtosis`)**
- **Normalized BPFI Envelope Mean (`env_bpfi`)** across $\mathrm{BPFI}$ and $2\times\mathrm{BPFI}$

A key takeaway of our analysis is that **a detector can be statistically sensitive without being physically specific to localized spalling**: early shifts in broadband statistics can reflect operating-regime or baseline transitions rather than raceway fault onset alone.

## 2. Research Question
How do broadband `rms`, Fisher `kurtosis`, and background-normalized `env_bpfi` compare in post-baseline alarm timing, lead time before run end, and physical interpretability when one-sided CUSUM control charts are calibrated to a shared false-alarm budget ($\alpha = 0.05$) on NASA/IMS `1st_test` (Bearing 3, Channel 4)?

## 3. Dataset and Experimental Setup
- **Dataset:** NASA/IMS bearing run-to-failure dataset (`1st_test`), Rexnord ZA-2115 double-row bearings at $2{,}000\text{ rpm}$ ($f_r \approx 33.33\text{ Hz}$) and $6{,}000\text{ lbs}$ radial load.
- **Channel & Span:** Bearing 3, Channel 4 (0-based index `4`), $2{,}156$ snapshots ($20{,}480$ samples each at $20\text{ kHz}$) over $827.56\text{ hours}$ (with acquisition gaps).
- **Theoretical Fault Frequency:** $\mathrm{BPFI} \approx 296.9\text{ Hz}$ ($N_b = 16$, $d = 0.331\text{ in}$, $D = 2.815\text{ in}$, $\theta = 15.17^\circ$).

## 4. Methodology
1. **Feature Extraction (`src/features.py`):** computes `rms`, Fisher `kurtosis`, and `env_bpfi` (mean peak-to-median ratio in $\pm 2\text{ Hz}$ around $\mathrm{BPFI}$ and $2\times\mathrm{BPFI}$ over $[2000, 8000]\text{ Hz}$ bandpass + Hilbert envelope relative to $[50, 1000]\text{ Hz}$ background).
2. **Baseline Standardization & Joint CUSUM (`src/detect.py`):** applies $\ln(\cdot)$ to `rms` and `env_bpfi`, standardizes against the baseline window, resets post-baseline CUSUM to `0` at the start of the monitoring period, and calibrates a joint threshold $h$ across indicators via bootstrap resampling.
3. **Statistical & Kinetic Checks:** evaluates post-alarm shifts with a one-sided Mann–Whitney $U$ test and fits post-alarm exponential curves ($r(t) = a + b\exp((t - t_0)/\tau)$) with `scipy.optimize.curve_fit`.

## 5. Key Findings
- Broadband `rms` and `kurtosis` react early near inter-segment/run-in transitions ($\approx 218.8\text{ h}$ and $\approx 227.1\text{ h}$ under post-baseline CUSUM reset), whereas `env_bpfi` triggers later ($751.68\text{ h}$, $\approx 75.88\text{ h}$ before run end) near the late-stage impulsive surge.
- Exponential fitting captures late-stage `rms` growth well ($R^2 = 0.943$), while `kurtosis` ($R^2 = 0.207$) and `env_bpfi` ($R^2 = 0.088$) are non-monotonic as spalling progresses.
- Alarm timing and lead times are sensitive to baseline window choice and serial autocorrelation.

## 6. Figures and Results
Generated outputs are stored in `results/`:
- `results/fig_features.pdf` — indicator time series and alarm markers
- `results/fig_cusum.pdf` — threshold-normalized CUSUM trajectories ($S_t / h$)
- `results/fig_fit.pdf` — post-alarm exponential curve fits
- CSV summary tables in `results/`

## 7. Repository Structure
```text
bearing-cusum/
├── src/
│   ├── features.py
│   ├── detect.py
│   └── plots.py
│   └── run_analysis.py
├── tests/
│   └── test_core.py
├── results/
├── Snakefile
├── config.yaml
├── environment.yml
├── pytest.ini
├── .gitignore
├── LICENSE
└── README.md
