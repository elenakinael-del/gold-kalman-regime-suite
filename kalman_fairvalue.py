"""
gold-kalman-fairvalue | kalman_fairvalue.py
Standard Kalman Filter dynamic fair value model for gold futures.
Real yield (10Y TIPS) as state variable, DXY and VIX as macro co-variates.
Outputs: fair value estimate, deviation signal, regime-conditional backtest.
Author: Elena Hysa
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import warnings
warnings.filterwarnings('ignore')

from fredapi import Fred
import yfinance as yf
from datetime import datetime, timedelta

# ── Config ────────────────────────────────────────────────────────────────────
FRED_KEY   = "f4cc710ee914042b0631cfbd3a4a6c7d"
START_DATE = "2005-01-01"
END_DATE   = datetime.today().strftime("%Y-%m-%d")

DARK_BG    = "#020818"
GOLD       = "#FFD700"
GOLD_DIM   = "#B8860B"
WHITE      = "#E8E8E8"
RED        = "#FF4444"
CYAN       = "#00BFFF"
GREY       = "#3A3A4A"

FONT = {"family": "Times New Roman", "color": WHITE}

# ── Data ──────────────────────────────────────────────────────────────────────

def fetch_data():
    print("Fetching FRED data...")
    fred = Fred(api_key=FRED_KEY)

    # 10Y TIPS real yield
    tips = fred.get_series("DFII10", observation_start=START_DATE).rename("real_yield")
    # DXY proxy (trade-weighted USD broad index)
    dxy_fred = fred.get_series("DTWEXBGS", observation_start=START_DATE).rename("dxy")
    # VIX
    vix_fred = fred.get_series("VIXCLS", observation_start=START_DATE).rename("vix")

    print("Fetching gold price (GC=F)...")
    raw = yf.download("GC=F", start=START_DATE, end=END_DATE,
                      progress=False, auto_adjust=True)
    # yfinance ≥0.2.31 returns multi-level columns — flatten
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    gc = raw["Close"].copy()
    gc.index = pd.to_datetime(gc.index).tz_localize(None)
    gc.name = "gold"

    # Align on business days
    df = pd.DataFrame({"gold": gc})
    df = df.join(tips, how="left").join(dxy_fred, how="left").join(vix_fred, how="left")
    df = df.ffill().dropna()
    df.index = pd.to_datetime(df.index)
    print(f"Data loaded: {df.index[0].date()} → {df.index[-1].date()} | {len(df)} obs")
    return df


# ── Kalman Filter ─────────────────────────────────────────────────────────────

class KalmanFairValue:
    """
    State-space model:
        gold_t = alpha_t + beta_t * real_yield_t + gamma * dxy_t + delta * vix_t + eps_t
        [alpha_t, beta_t] = [alpha_{t-1}, beta_{t-1}] + eta_t   (random walk state)

    Observation noise R, process noise Q estimated via EM-style initialisation.
    """

    def __init__(self, obs_noise=0.01, proc_noise=1e-5):
        self.R = obs_noise    # observation noise variance
        self.Q = proc_noise   # process noise variance (state)

    def fit(self, gold: np.ndarray, real_yield: np.ndarray,
            dxy: np.ndarray, vix: np.ndarray):
        n = len(gold)

        # Normalise co-variates
        ry  = (real_yield - np.nanmean(real_yield)) / np.nanstd(real_yield)
        dx  = (dxy        - np.nanmean(dxy))        / np.nanstd(dxy)
        vx  = (vix        - np.nanmean(vix))        / np.nanstd(vix)
        g   = np.log(gold)   # model log-gold

        # State: [alpha, beta_ry] — 2-dim
        # Fixed loadings on dxy and vix estimated via OLS pre-pass
        X_ols = np.column_stack([np.ones(n), ry, dx, vx])
        ols   = np.linalg.lstsq(X_ols, g, rcond=None)[0]
        gamma_dxy = ols[2]
        delta_vix = ols[3]

        # Remove fixed component
        g_adj = g - gamma_dxy * dx - delta_vix * vx

        # Kalman state: x = [alpha, beta_ry]
        H = np.column_stack([np.ones(n), ry])   # observation matrix (n x 2)
        F = np.eye(2)                            # state transition (random walk)
        Q = np.eye(2) * self.Q
        R = self.R

        # Init
        x  = np.array([ols[0], ols[1]])
        P  = np.eye(2) * 1.0

        xs = np.zeros((n, 2))
        Ps = np.zeros((n, 2, 2))
        fair_vals = np.zeros(n)
        innovations = np.zeros(n)

        for t in range(n):
            h = H[t]                        # 1x2 obs row

            # Predict
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q

            # Innovation
            y_hat   = h @ x_pred
            innov   = g_adj[t] - y_hat
            S       = h @ P_pred @ h.T + R

            # Kalman gain
            K = P_pred @ h.T / S

            # Update
            x = x_pred + K * innov
            P = (np.eye(2) - np.outer(K, h)) @ P_pred

            xs[t]  = x
            Ps[t]  = P
            fair_vals[t]  = y_hat + gamma_dxy * dx[t] + delta_vix * vx[t]
            innovations[t] = innov

        self.alpha_      = xs[:, 0]
        self.beta_ry_    = xs[:, 1]
        self.fair_log_   = fair_vals
        self.fair_price_ = np.exp(fair_vals)
        self.actual_log_ = g
        self.deviation_  = g - fair_vals          # log deviation
        self.innov_      = innovations
        self.gamma_dxy_  = gamma_dxy
        self.delta_vix_  = delta_vix
        self.ry_norm_    = ry
        self.Ps_         = Ps
        return self


# ── Signal & Backtest ─────────────────────────────────────────────────────────

def build_signal(df: pd.DataFrame, model: KalmanFairValue,
                 z_entry=1.5, z_exit=0.3) -> pd.DataFrame:
    """
    Mean-reversion signal on log-deviation z-score.
    Long when gold << fair value (z < -z_entry), short when >> (z > z_entry).
    """
    dev   = pd.Series(model.deviation_, index=df.index)
    roll  = dev.rolling(252, min_periods=60)
    z     = (dev - roll.mean()) / roll.std()

    position = pd.Series(0.0, index=df.index)
    pos = 0
    for i in range(1, len(z)):
        zi = z.iloc[i]
        if np.isnan(zi):
            continue
        if pos == 0:
            if zi < -z_entry:
                pos = 1
            elif zi > z_entry:
                pos = -1
        elif pos == 1 and zi > -z_exit:
            pos = 0
        elif pos == -1 and zi < z_exit:
            pos = 0
        position.iloc[i] = pos

    rets = np.log(df["gold"]).diff().shift(-1)
    strat_rets = position * rets
    cum_strat  = strat_rets.cumsum().apply(np.exp)
    cum_bh     = rets.cumsum().apply(np.exp)

    sharpe = strat_rets.mean() / strat_rets.std() * np.sqrt(252)
    max_dd = (cum_strat / cum_strat.cummax() - 1).min()

    print(f"\n── Backtest Results ──────────────────────")
    print(f"  Sharpe (annualised) : {sharpe:.2f}")
    print(f"  Max Drawdown        : {max_dd:.1%}")
    print(f"  Total Return        : {cum_strat.iloc[-1]-1:.1%}")
    print(f"  Buy & Hold Return   : {cum_bh.iloc[-1]-1:.1%}")

    return pd.DataFrame({
        "z_score":    z,
        "position":   position,
        "strat_ret":  strat_rets,
        "cum_strat":  cum_strat,
        "cum_bh":     cum_bh,
        "sharpe":     sharpe,
        "max_dd":     max_dd,
    })


# ── Plots ─────────────────────────────────────────────────────────────────────

def style_ax(ax, title="", ylabel=""):
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=WHITE, labelsize=8)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    for sp in ax.spines.values():
        sp.set_edgecolor(GREY)
    if title:
        ax.set_title(title, color=GOLD, fontsize=10,
                     fontfamily="Times New Roman", pad=6)
    if ylabel:
        ax.set_ylabel(ylabel, color=WHITE, fontsize=8,
                      fontfamily="Times New Roman")


def plot_fairvalue(df, model, sig, save_path="outputs/fairvalue_dashboard.png"):
    import os; os.makedirs("outputs", exist_ok=True)

    fig = plt.figure(figsize=(18, 14), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)

    dates = df.index

    # 1. Gold price vs fair value
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, df["gold"], color=GOLD,   lw=1.2, label="GC Spot")
    ax1.plot(dates, model.fair_price_, color=CYAN, lw=1.0,
             linestyle="--", label="Kalman Fair Value")
    ax1.fill_between(dates, df["gold"], model.fair_price_,
                     where=df["gold"] > model.fair_price_,
                     alpha=0.15, color=RED, label="Overvalued")
    ax1.fill_between(dates, df["gold"], model.fair_price_,
                     where=df["gold"] < model.fair_price_,
                     alpha=0.15, color=CYAN, label="Undervalued")
    ax1.legend(facecolor="#0A0A1A", edgecolor=GREY, labelcolor=WHITE,
               fontsize=8, loc="upper left")
    style_ax(ax1, "Gold Futures — Kalman Fair Value vs Spot", "USD / oz")

    # 2. Log deviation z-score
    ax2 = fig.add_subplot(gs[1, :])
    z = sig["z_score"]
    ax2.plot(dates, z, color=WHITE, lw=0.8)
    ax2.axhline( 1.5, color=RED,  lw=0.8, linestyle="--", alpha=0.7)
    ax2.axhline(-1.5, color=CYAN, lw=0.8, linestyle="--", alpha=0.7)
    ax2.axhline( 0,   color=GREY, lw=0.6)
    ax2.fill_between(dates, z, 1.5,  where=(z > 1.5),  color=RED,  alpha=0.25)
    ax2.fill_between(dates, z, -1.5, where=(z < -1.5), color=CYAN, alpha=0.25)
    style_ax(ax2, "Log-Deviation Z-Score (Rolling 252d)", "Z")

    # 3. Dynamic beta (real yield sensitivity)
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(dates, model.beta_ry_, color=GOLD, lw=1.0)
    ax3.axhline(0, color=GREY, lw=0.6)
    style_ax(ax3, "Dynamic β — Real Yield Sensitivity", "β")

    # 4. Dynamic alpha (structural drift)
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.plot(dates, model.alpha_, color=GOLD_DIM, lw=1.0)
    style_ax(ax4, "Dynamic α — Structural Drift Component", "α")

    # 5. Strategy cumulative return
    ax5 = fig.add_subplot(gs[3, 0])
    ax5.plot(dates, sig["cum_strat"], color=GOLD, lw=1.2, label="Kalman Strategy")
    ax5.plot(dates, sig["cum_bh"],    color=WHITE, lw=0.8,
             linestyle="--", label="Buy & Hold")
    ax5.legend(facecolor="#0A0A1A", edgecolor=GREY, labelcolor=WHITE, fontsize=8)
    ax5.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}x"))
    style_ax(ax5, "Cumulative Return — Mean Reversion Signal", "Return (×)")

    # 6. Real yield vs gold scatter (coloured by deviation)
    ax6 = fig.add_subplot(gs[3, 1])
    sc = ax6.scatter(df["real_yield"], df["gold"],
                     c=model.deviation_, cmap="RdYlGn",
                     s=2, alpha=0.5)
    cb = plt.colorbar(sc, ax=ax6)
    cb.ax.tick_params(colors=WHITE, labelsize=7)
    cb.set_label("Log Deviation", color=WHITE, fontsize=8,
                 fontfamily="Times New Roman")
    style_ax(ax6, "Real Yield vs Gold — Coloured by Deviation", "Gold (USD)")
    ax6.set_xlabel("10Y TIPS Real Yield (%)", color=WHITE, fontsize=8,
                   fontfamily="Times New Roman")

    # Title
    fig.suptitle("GOLD FUTURES — KALMAN DYNAMIC FAIR VALUE MODEL",
                 color=GOLD, fontsize=15, fontfamily="Times New Roman",
                 fontweight="bold", y=0.98)

    fig.text(0.99, 0.01, "Elena Hysa | Quantitative Research",
             color=GOLD_DIM, fontsize=7, ha="right",
             fontfamily="Times New Roman")

    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=DARK_BG)
    print(f"Saved → {save_path}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df    = fetch_data()
    model = KalmanFairValue(obs_noise=0.008, proc_noise=8e-6).fit(
                df["gold"].values,
                df["real_yield"].values,
                df["dxy"].values,
                df["vix"].values)
    sig   = build_signal(df, model)
    plot_fairvalue(df, model, sig)
    print("\nDone. Run elena_extension/regime_kalman_3d.py for the 3D animation.")
