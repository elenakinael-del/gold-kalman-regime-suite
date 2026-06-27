# gold-kalman-fairvalue

**Dynamic Kalman Filter fair value model for COMEX Gold Futures (GC)**
Live FRED data · Real yield · DXY · VIX · Regime-switching noise · Psychophysical deviation

---

## Structure

```
gold-kalman-fairvalue/
│
├── kalman_fairvalue.py          # Standard Kalman fair value model
├── requirements.txt
├── README.md
│
└── elena_extension/
    ├── regime_kalman_3d.py      # Elena's extension (regime-switching + psychophysics + 3D animation)
    └── outputs/
        ├── extension_summary.png
        └── kalman_regime_surface_3d.mp4
```

---

## Standard Model — `kalman_fairvalue.py`

A state-space Kalman Filter where:

- **State**: dynamic `[α, β_RealYield]` — intercept and real yield sensitivity evolve as random walks
- **Fixed loadings**: DXY and VIX estimated via OLS pre-pass, held constant
- **Signal**: log-deviation z-score (rolling 252-day) drives a mean-reversion long/short strategy
- **Output**: fair value series, dynamic beta chart, cumulative return vs buy & hold

**Data (live via FRED + yfinance)**
| Series | Source | Description |
|--------|--------|-------------|
| `DFII10` | FRED | 10Y TIPS real yield |
| `DTWEXBGS` | FRED | Trade-weighted USD broad index |
| `VIXCLS` | FRED | CBOE VIX |
| `GC=F` | yfinance | Gold futures front month |

### Run

```bash
pip install -r requirements.txt
python kalman_fairvalue.py
```

Outputs → `outputs/fairvalue_dashboard.png`

---

## Elena's Extension — `elena_extension/regime_kalman_3d.py`

Three innovations not found in the published gold Kalman literature:

### 1. Regime-Switching Noise Parameters
A 3-state HMM (Bull / Neutral / Crisis) detects macro regimes from joint gold returns, real yield changes and VIX changes. The Kalman process noise **Q** and observation noise **R** switch by regime — the filter adapts its uncertainty budget dynamically:

| Regime | Q (process) | R (observation) |
|--------|-------------|-----------------|
| Bull   | 5×10⁻⁶ | 0.005 |
| Neutral | 1×10⁻⁵ | 0.010 |
| Crisis | 5×10⁻⁵ | 0.025 |

Standard models assume constant Q/R, which underweights structural breaks during stress.

### 2. Psychophysical Deviation Scaling (Weber-Fechner)
The raw log-deviation signal is transformed:

```
perceived_deviation = sign(d) × log(1 + |d| / baseline_t)
```

where `baseline_t` is a rolling 252-day mean of absolute deviation. This encodes the psychophysical principle that the same absolute mispricing is perceived differently when the baseline stress level is already elevated — a direct application of Weber-Fechner law to market deviation signals.

### 3. 3D Animated Fair Value Surface
The fair value surface is plotted in `(real_yield_norm, VIX_norm, fair_price)` space and animated over rolling 3-year windows (stepped quarterly). Each frame fits a local bilinear surface to the Kalman outputs in that window. Color scheme switches by dominant regime. The bottom panel shows the Weber-Fechner deviation signal in real time.

### Run

```bash
python elena_extension/regime_kalman_3d.py
```

Outputs:
- `elena_extension/outputs/extension_summary.png` — static 3-panel summary
- `elena_extension/outputs/kalman_regime_surface_3d.mp4` — animated 3D surface

> Requires `ffmpeg` installed on your system for the MP4 export.
> Install: `brew install ffmpeg` (Mac) or `sudo apt install ffmpeg` (Linux)

---

## Theoretical Background

The regime-switching Kalman approach is related to but distinct from:
- Pierdzioch et al. (2020) — switching beta models for gold via Markov switching regression (no dynamic state, no psychophysics)
- Baur & Smales (2022) — regime-conditional gold factor models (OLS-based, no Kalman state evolution)

The Weber-Fechner scaling of financial deviations draws on the GoldPsychophysics framework (Hysa, 2024 — see `gold-psychophysics-cot` repo).

---

## Author

**Elena Hysa**
BSc Psychology · Diploma in Financial & Technical Analysis · CME Group Certified
Independent Quantitative Researcher | COMEX Gold Futures
[GitHub](https://github.com/elenakinael-del) · SSRN forthcoming
