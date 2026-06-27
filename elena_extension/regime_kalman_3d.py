"""
gold-kalman-fairvalue | elena_extension/regime_kalman_3d.py
═══════════════════════════════════════════════════════════════════════════════
ELENA'S EXTENSION — REGIME-CONDITIONAL KALMAN SURFACE
═══════════════════════════════════════════════════════════════════════════════

What makes this different from standard Kalman fair value models:

Standard Kalman:
  - Single process noise Q (assumes constant state volatility)
  - Single observation noise R (assumes homoskedastic errors)
  - Beta sensitivity to real yield is regime-blind

This extension:
  1. REGIME-SWITCHING NOISE PARAMETERS
     Q and R switch across 3 HMM-detected macro regimes
     (Bull / Neutral / Crisis). The filter adapts its uncertainty
     budget dynamically — faster during stress, slower in calm.

  2. PSYCHOPHYSICAL DEVIATION WEIGHTING
     Deviation signal is Weber-Fechner scaled:
     perceived_deviation = log(1 + |deviation| / baseline) × sign
     This encodes that large deviations from an already-stressed
     baseline are perceived differently than the same move at equilibrium.

  3. 3D ANIMATED SURFACE
     The fair value surface is plotted in real_yield × vix space
     with gold fair value on z-axis, animated over rolling 3-year windows
     to show how the surface morphs across macro regimes.
     Each frame = one quarter of data. Color = HMM regime state.

This combination does not exist in the published Kalman gold literature.
Closest papers (Pierdzioch et al. 2020; Baur & Smales 2022) use static
Q/R or OLS-switched betas but not psychophysical deviation scaling
or animated 3D regime surfaces.

Author: Elena Hysa | Psychology × Quantitative Finance
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
import warnings
warnings.filterwarnings('ignore')

from hmmlearn.hmm import GaussianHMM
from fredapi import Fred
import yfinance as yf
from datetime import datetime
from kalman_fairvalue import fetch_data, KalmanFairValue

# ── Config ────────────────────────────────────────────────────────────────────
FRED_KEY  = "f4cc710ee914042b0631cfbd3a4a6c7d"
DARK_BG   = "#000000"
GOLD      = "#FFD700"
GOLD_DIM  = "#B8860B"
WHITE     = "#E8E8E8"
RED       = "#FF4444"
CYAN      = "#00BFFF"
GREY      = "#3A3A4A"
GREEN     = "#00FF88"

REGIME_COLORS = {0: GOLD, 1: CYAN, 2: RED}
REGIME_LABELS = {0: "Bull", 1: "Neutral", 2: "Crisis"}

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


# ── 1. HMM Regime Detection ───────────────────────────────────────────────────

def detect_regimes(df: pd.DataFrame, n_states: int = 3) -> np.ndarray:
    """3-state HMM on [log_ret, real_yield_chg, vix_chg]"""
    feats = np.column_stack([
        np.log(df["gold"]).diff().fillna(0).values,
        df["real_yield"].diff().fillna(0).values,
        df["vix"].diff().fillna(0).values,
    ])
    model = GaussianHMM(n_components=n_states, covariance_type="full",
                        n_iter=200, random_state=42)
    model.fit(feats)
    states = model.predict(feats)

    # Label: highest mean gold return = Bull(0), lowest = Crisis(2)
    means = [feats[states == s, 0].mean() for s in range(n_states)]
    rank  = np.argsort(means)[::-1]          # descending
    remap = {rank[i]: i for i in range(n_states)}
    return np.array([remap[s] for s in states])


# ── 2. Regime-Switching Kalman ────────────────────────────────────────────────

# Noise parameters per regime — tighter during bull, wider during crisis
REGIME_Q = {0: 5e-6, 1: 1e-5, 2: 5e-5}   # process noise
REGIME_R = {0: 0.005, 1: 0.010, 2: 0.025} # observation noise


def regime_kalman(df: pd.DataFrame, regimes: np.ndarray):
    """
    Same state-space structure as KalmanFairValue but Q/R switch by regime.
    Returns fair values, deviations, and psychophysical deviation series.
    """
    gold  = df["gold"].values
    ry    = df["real_yield"].values
    dxy   = df["dxy"].values
    vix   = df["vix"].values
    n     = len(gold)

    # Normalise
    ry_n  = (ry  - ry.mean())  / ry.std()
    dx_n  = (dxy - dxy.mean()) / dxy.std()
    vx_n  = (vix - vix.mean()) / vix.std()
    g     = np.log(gold)

    # OLS init for fixed loadings
    X_ols = np.column_stack([np.ones(n), ry_n, dx_n, vx_n])
    ols   = np.linalg.lstsq(X_ols, g, rcond=None)[0]
    gamma_dxy = ols[2]
    delta_vix = ols[3]
    g_adj = g - gamma_dxy * dx_n - delta_vix * vx_n

    H  = np.column_stack([np.ones(n), ry_n])
    F  = np.eye(2)
    x  = np.array([ols[0], ols[1]])
    P  = np.eye(2)

    fair_vals    = np.zeros(n)
    alpha_series = np.zeros(n)
    beta_series  = np.zeros(n)

    for t in range(n):
        regime = regimes[t]
        Q_t    = np.eye(2) * REGIME_Q[regime]
        R_t    = REGIME_R[regime]
        h      = H[t]

        x_pred  = F @ x
        P_pred  = F @ P @ F.T + Q_t
        y_hat   = h @ x_pred
        innov   = g_adj[t] - y_hat
        S       = h @ P_pred @ h.T + R_t
        K       = P_pred @ h.T / S
        x       = x_pred + K * innov
        P       = (np.eye(2) - np.outer(K, h)) @ P_pred

        fair_vals[t]    = y_hat + gamma_dxy * dx_n[t] + delta_vix * vx_n[t]
        alpha_series[t] = x[0]
        beta_series[t]  = x[1]

    deviation = g - fair_vals

    # Psychophysical Weber-Fechner scaling
    baseline  = pd.Series(np.abs(deviation)).rolling(252, min_periods=60).mean().values
    baseline  = np.where(baseline < 1e-6, 1e-6, baseline)
    wf_dev    = np.sign(deviation) * np.log1p(np.abs(deviation) / baseline)

    return {
        "fair_price": np.exp(fair_vals),
        "fair_log":   fair_vals,
        "deviation":  deviation,
        "wf_dev":     wf_dev,
        "alpha":      alpha_series,
        "beta":       beta_series,
        "ry_norm":    ry_n,
        "vix_norm":   vx_n,
    }


# ── 3. 3D Animated Surface ────────────────────────────────────────────────────

def build_3d_animation(df: pd.DataFrame, res: dict, regimes: np.ndarray,
                       window_years: int = 3,
                       step_months: int = 3,
                       fps: int = 6):
    """
    Animate the Kalman fair value surface over time.
    X = real yield (normalised), Y = VIX (normalised), Z = gold fair value
    Each frame covers a rolling `window_years` window, stepped by `step_months`.
    Color = dominant regime in that window.
    """
    dates = df.index
    n     = len(dates)
    ry_n  = res["ry_norm"]
    vx_n  = res["vix_norm"]
    fv    = res["fair_price"]
    wf    = res["wf_dev"]
    gold  = df["gold"].values

    # Build frame index list
    window_days = window_years * 252
    step_days   = step_months  * 21
    frames      = []
    i = window_days
    while i < n:
        frames.append((i - window_days, i))
        i += step_days
    frames.append((n - window_days, n))

    # Grid for surface
    ry_grid  = np.linspace(-2.5, 2.5, 30)
    vix_grid = np.linspace(-2.0, 2.5, 30)
    RY, VX   = np.meshgrid(ry_grid, vix_grid)

    fig = plt.figure(figsize=(16, 11), facecolor=DARK_BG)
    ax  = fig.add_axes([0.05, 0.22, 0.90, 0.72], projection="3d")
    ax.set_facecolor(DARK_BG)
    fig.patch.set_facecolor(DARK_BG)

    title_obj = fig.suptitle("", color=GOLD, fontsize=13,
                              fontfamily="Times New Roman", fontweight="bold")

    def _dominant_regime(start, end):
        counts = [np.sum(regimes[start:end] == r) for r in range(3)]
        return int(np.argmax(counts))

    def _fit_surface(start, end):
        """Fit local OLS: fair_value ~ a + b*ry + c*vix + d*ry*vix"""
        ry_w  = ry_n[start:end]
        vx_w  = vx_n[start:end]
        fv_w  = fv[start:end]
        X     = np.column_stack([np.ones(end-start), ry_w, vx_w, ry_w*vx_w])
        coef, _, _, _ = np.linalg.lstsq(X, fv_w, rcond=None)
        Z = (coef[0]
             + coef[1] * RY
             + coef[2] * VX
             + coef[3] * RY * VX)
        return Z, coef

    ax_wf = fig.add_axes([0.05, 0.03, 0.90, 0.13], facecolor=DARK_BG)
    ax_wf.set_facecolor(DARK_BG)
    for sp in ax_wf.spines.values():
        sp.set_edgecolor(GREY)
    ax_wf.tick_params(colors=WHITE, labelsize=7)

    surf_holder  = [None]
    wf_line      = [None]

    def update(frame_idx):
        start, end = frames[frame_idx]
        dom  = _dominant_regime(start, end)
        Z, _ = _fit_surface(start, end)

        if surf_holder[0] is not None:
            surf_holder[0].remove()

        cmap_name = {0: "YlOrBr", 1: "Blues", 2: "Reds"}[dom]
        surf = ax.plot_surface(RY, VX, Z, cmap=cmap_name,
                               alpha=0.75, linewidth=0, antialiased=True)
        surf_holder[0] = surf

        # Scatter actual points in window
        ax.scatter(ry_n[start:end:5], vx_n[start:end:5], fv[start:end:5],
                   s=3, c=GOLD, alpha=0.3, zorder=5)

        # Labels — large labelpad so text clears the surface
        ax.set_xlabel("Real Yield (norm)", color=WHITE, fontsize=9,
                      fontfamily="Times New Roman", labelpad=18)
        ax.set_ylabel("VIX (norm)", color=WHITE, fontsize=9,
                      fontfamily="Times New Roman", labelpad=18)
        ax.set_zlabel("Fair Value (USD)", color=WHITE, fontsize=9,
                      fontfamily="Times New Roman", labelpad=18)

        # Tick labels white, Times New Roman
        ax.tick_params(axis="both", colors=WHITE, labelsize=8, pad=6)
        for tl in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
            tl.set_color(WHITE)
            tl.set_fontfamily("Times New Roman")

        # Pure black panes, no fill bleeding over labels
        ax.xaxis.pane.fill = True
        ax.yaxis.pane.fill = True
        ax.zaxis.pane.fill = True
        ax.xaxis.pane.set_facecolor("#000000")
        ax.yaxis.pane.set_facecolor("#000000")
        ax.zaxis.pane.set_facecolor("#000000")
        ax.xaxis.pane.set_edgecolor("#333333")
        ax.yaxis.pane.set_edgecolor("#333333")
        ax.zaxis.pane.set_edgecolor("#333333")
        ax.grid(True, color="#222222", alpha=0.6, linewidth=0.4)

        d_start = dates[start].strftime("%b %Y")
        d_end   = dates[end-1].strftime("%b %Y")
        regime_label = REGIME_LABELS[dom]
        regime_col   = REGIME_COLORS[dom]

        title_obj.set_text(
            f"KALMAN FAIR VALUE SURFACE  |  {d_start} – {d_end}"
            f"  |  Regime: {regime_label}"
        )
        title_obj.set_color(regime_col)

        # Weber-Fechner deviation panel
        ax_wf.cla()
        ax_wf.set_facecolor(DARK_BG)
        wf_slice = wf[max(0, end-756):end]
        dt_slice = dates[max(0, end-756):end]
        ax_wf.plot(dt_slice, wf_slice, color=WHITE, lw=0.7)
        ax_wf.fill_between(dt_slice, wf_slice, 0,
                           where=wf_slice > 0, color=RED,  alpha=0.3)
        ax_wf.fill_between(dt_slice, wf_slice, 0,
                           where=wf_slice < 0, color=CYAN, alpha=0.3)
        ax_wf.axhline(0, color=GREY, lw=0.6)
        ax_wf.text(0.5, 1.08, "Weber-Fechner Psychophysical Deviation Signal",
           transform=ax_wf.transAxes, color=GOLD_DIM, fontsize=8,
           fontfamily="Times New Roman", ha="center", va="bottom")
        ax_wf.tick_params(colors=WHITE, labelsize=6)
        for sp in ax_wf.spines.values():
            sp.set_edgecolor(GREY)

        return surf_holder[0],

    ani = animation.FuncAnimation(
        fig, update, frames=len(frames),
        interval=1000 // fps, blit=False, repeat=True
    )

    out_path = os.path.join(OUT_DIR, "kalman_regime_surface_3d.mp4")
    writer   = animation.FFMpegWriter(fps=fps, bitrate=2000,
                                      extra_args=["-vcodec", "libx264"])
    print(f"Rendering {len(frames)} frames → {out_path} ...")
    ani.save(out_path, writer=writer, dpi=120,
             savefig_kwargs={"facecolor": DARK_BG})
    print(f"Saved → {out_path}")
    plt.close()
    return out_path


# ── 4. Static Summary Plot ────────────────────────────────────────────────────

def plot_extension_summary(df, res, regimes):
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), facecolor=DARK_BG,
                             gridspec_kw={"hspace": 0.4})
    dates = df.index

    # Panel 1: Standard vs Regime-Kalman fair value
    ax = axes[0]
    ax.set_facecolor(DARK_BG)
    ax.plot(dates, df["gold"], color=GOLD, lw=1.0, label="GC Spot")
    ax.plot(dates, res["fair_price"], color=CYAN, lw=1.0,
            linestyle="--", label="Regime-Kalman FV")
    # Shade by regime
    for r, col in REGIME_COLORS.items():
        mask = regimes == r
        for start, end in _get_spans(mask):
            ax.axvspan(dates[start], dates[min(end, len(dates)-1)],
                       alpha=0.07, color=col)
    ax.legend(facecolor="#000000", edgecolor="#333333", labelcolor=WHITE, fontsize=8)
    _style(ax, "Regime-Conditional Kalman Fair Value (Q/R switch by HMM state)", "USD")

    # Panel 2: Weber-Fechner deviation vs standard log deviation
    ax = axes[1]
    ax.set_facecolor(DARK_BG)
    ax.plot(dates, res["deviation"], color=WHITE, lw=0.7, alpha=0.6,
            label="Log Deviation (standard)")
    ax.plot(dates, res["wf_dev"], color=GOLD, lw=1.0,
            label="Weber-Fechner Scaled Deviation")
    ax.axhline(0, color="#333333", lw=0.6)
    ax.legend(facecolor="#000000", edgecolor="#333333", labelcolor=WHITE, fontsize=8)
    _style(ax, "Psychophysical vs Standard Deviation Signal", "Deviation")

    # Panel 3: Dynamic beta coloured by regime
    ax = axes[2]
    ax.set_facecolor(DARK_BG)
    for r, col in REGIME_COLORS.items():
        mask = regimes == r
        ax.scatter(dates[mask], res["beta"][mask], s=1, color=col,
                   alpha=0.6, label=REGIME_LABELS[r])
    ax.axhline(0, color="#333333", lw=0.6)
    ax.legend(facecolor="#000000", edgecolor="#333333", labelcolor=WHITE,
              fontsize=8, markerscale=5)
    _style(ax, "Dynamic β (Real Yield Sensitivity) — Coloured by Regime", "β")

    fig.suptitle("ELENA'S EXTENSION — REGIME-SWITCHING KALMAN + PSYCHOPHYSICAL DEVIATION",
                 color=GOLD, fontsize=13, fontfamily="Times New Roman",
                 fontweight="bold", y=0.98)
    fig.text(0.99, 0.01, "Elena Hysa | Behavioral Finance × Quantitative Research",
             color=GOLD_DIM, fontsize=7, ha="right", fontfamily="Times New Roman")

    path = os.path.join(OUT_DIR, "extension_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    print(f"Saved → {path}")
    plt.close()


def _style(ax, title, ylabel):
    ax.set_title(title, color=GOLD, fontsize=10,
                 fontfamily="Times New Roman", pad=5)
    ax.set_ylabel(ylabel, color=WHITE, fontsize=8,
                  fontfamily="Times New Roman")
    ax.tick_params(colors=WHITE, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(GREY)


def _get_spans(mask):
    spans = []
    in_span = False
    for i, v in enumerate(mask):
        if v and not in_span:
            start = i
            in_span = True
        elif not v and in_span:
            spans.append((start, i))
            in_span = False
    if in_span:
        spans.append((start, len(mask)-1))
    return spans


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data...")
    df = fetch_data()

    print("Detecting HMM regimes...")
    regimes = detect_regimes(df)

    print("Running regime-switching Kalman...")
    res = regime_kalman(df, regimes)

    regime_counts = {REGIME_LABELS[r]: int(np.sum(regimes == r)) for r in range(3)}
    print(f"Regime distribution: {regime_counts}")

    print("Building static summary plot...")
    plot_extension_summary(df, res, regimes)

    print("Building 3D animated surface (this takes a few minutes)...")
    build_3d_animation(df, res, regimes, window_years=3, step_months=3, fps=6)

    print("\n✓ Extension complete.")
    print(f"  Static plot  → elena_extension/outputs/extension_summary.png")
    print(f"  3D animation → elena_extension/outputs/kalman_regime_surface_3d.mp4")
