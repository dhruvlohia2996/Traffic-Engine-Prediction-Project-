# =============================================================================
# FILE PATH:  main.py  (project root — E:\traffic_prediction_engine\main.py)
# ACTION:     REPLACE your existing main.py entirely with this content
# Run with:   python main.py
# =============================================================================

import os
import math
import random
import io
import base64

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from statsmodels.tsa.arima.model import ARIMA


# ── Colour palette (matches the dark dashboard UI) ────────────────────────────
BG_DARK   = "#080c14"
BG_CARD   = "#0e1521"
GRID_COL  = "#1e2d45"
TEXT_COL  = "#e8f0fe"
MUTED_COL = "#4a6080"

C_ACTUAL  = "#ffd600"   # yellow  — historical / actual
C_ARIMA   = "#7c3aed"   # purple  — ARIMA forecast
C_LSTM    = "#00d4ff"   # cyan    — LSTM forecast
C_PEAK    = "#ff6d00"   # orange  — peak-hour shading
C_GREEN   = "#00e676"
C_RED     = "#ff1744"


# ── Realistic sample data (5-min intervals, morning rush visible) ─────────────
HISTORICAL_DATA = [
    # Pre-dawn (0-5 AM) — low
    45, 42, 40, 38, 36, 38,
    # Early morning (5-7 AM) — rising
    55, 72, 90, 115,
    # Morning peak (7-9 AM)
    148, 165, 175, 180, 170, 158,
    # Mid-morning (9-11 AM) — tapering
    140, 128, 118, 112,
    # Midday plateau
    108, 105, 102, 100, 98, 100,
    # Afternoon build-up
    110, 125, 138, 152,
    # Evening peak (5-7 PM)
    168, 178, 185, 190, 182, 170,
    # Evening wind-down
    150, 130, 112, 92, 75, 60,
]

LABELS_SHORT = [
    "00:00","00:30","01:00","01:30","02:00","02:30",
    "05:00","05:30","06:00","06:30",
    "07:00","07:30","08:00","08:30","09:00","09:30",
    "10:00","10:30","11:00","11:30",
    "12:00","12:30","13:00","13:30","14:00","14:30",
    "15:00","15:30","16:00","16:30",
    "17:00","17:30","18:00","18:30","19:00","19:30",
    "20:00","20:30","21:00","21:30","22:00","22:30",
]


# ── ARIMA forecast ────────────────────────────────────────────────────────────
def arima_forecast(data: list, steps: int = 10):
    """
    Fit ARIMA(1,1,1) on historical data and return forecast + confidence interval.
    Returns (forecast_values, lower_ci, upper_ci).
    """
    try:
        model     = ARIMA(data, order=(1, 1, 1))
        model_fit = model.fit()
        result    = model_fit.get_forecast(steps=steps)
        forecast  = result.predicted_mean.tolist()
        ci        = result.conf_int(alpha=0.20)   # 80 % CI
        lower     = ci.iloc[:, 0].tolist()
        upper     = ci.iloc[:, 1].tolist()
        return forecast, lower, upper
    except Exception as e:
        print(f"[ARIMA] Warning: {e} — using fallback simulation.")
        last = data[-1]
        forecast = [max(10, last + random.gauss(0, 8) * (i + 1) * 0.3) for i in range(steps)]
        lower    = [v - 12 for v in forecast]
        upper    = [v + 12 for v in forecast]
        return forecast, lower, upper


# ── Simulated LSTM forecast ───────────────────────────────────────────────────
def lstm_forecast_sim(data: list, steps: int = 10):
    """
    Simulate LSTM predictions (smoother than ARIMA, tighter CI).
    Replace the body of this function with a real Keras/PyTorch LSTM
    when you have one trained.
    """
    W    = min(24, len(data))
    last = data[-W:]
    prev = data[-2*W:-W] if len(data) >= 2*W else data

    preds = []
    for s in range(steps):
        idx   = s % W
        base  = last[idx] if idx < len(last) else last[-1]
        trend = (last[idx] - prev[idx]) * 0.30 if idx < len(prev) else 0
        val   = max(10, base + trend + random.gauss(0, 4))
        preds.append(round(val, 1))

    lower = [v - 7  for v in preds]
    upper = [v + 7  for v in preds]
    return preds, lower, upper


# ── Density colour helper ─────────────────────────────────────────────────────
def density_color(v):
    if v < 80:  return C_GREEN
    if v < 130: return C_LSTM
    if v < 160: return C_PEAK
    return C_RED


# ── Main graph generator ──────────────────────────────────────────────────────
def generate_graph(
    data=None,
    steps=10,
    out_path="static/traffic_prediction.png",
    return_b64=False,
):
    """
    Generates a 2-panel figure:
      Top panel  — Historical traffic + ARIMA forecast + LSTM forecast
      Bottom panel — Bar chart of density levels (Green / Amber / Red)

    Parameters
    ----------
    data        : list of ints/floats — historical vehicle counts
    steps       : int — how many future steps to forecast
    out_path    : str — where to save the PNG
    return_b64  : bool — if True, also return base64 string for embedding in Flask

    Returns
    -------
    str path of saved file (and base64 string if return_b64=True)
    """
    if data is None:
        data = HISTORICAL_DATA

    n        = len(data)
    x_hist   = list(range(n))
    x_fore   = list(range(n, n + steps))
    x_all    = x_hist + x_fore

    # Forecast from both models
    arima_vals, arima_lo, arima_hi = arima_forecast(data, steps)
    lstm_vals,  lstm_lo,  lstm_hi  = lstm_forecast_sim(data, steps)

    # Tick labels (use subset so they don't overlap)
    tick_step  = max(1, n // 10)
    tick_pos   = list(range(0, n, tick_step)) + x_fore[::2]
    tick_lbl   = [LABELS_SHORT[i] if i < len(LABELS_SHORT) else f"+{i-n}" for i in tick_pos]

    # ── Figure layout ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 6.5), facecolor=BG_DARK)
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.42,
                            left=0.06, right=0.97, top=0.91, bottom=0.1)

    ax1 = fig.add_subplot(gs[0])   # main forecast panel
    ax2 = fig.add_subplot(gs[1])   # density bar panel

    # ── Style both axes ────────────────────────────────────────────────────
    for ax in (ax1, ax2):
        ax.set_facecolor(BG_CARD)
        ax.tick_params(colors=MUTED_COL, labelsize=8)
        ax.grid(color=GRID_COL, linestyle="--", linewidth=0.5, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID_COL)

    # ── TOP PANEL ──────────────────────────────────────────────────────────

    # Morning peak shading
    ax1.axvspan(10, 15, color=C_PEAK, alpha=0.07, label="Morning Peak Band")
    # Evening peak shading
    ax1.axvspan(30, 35, color=C_RED,  alpha=0.07, label="Evening Peak Band")

    # Historical line
    ax1.plot(x_hist, data, color=C_ACTUAL, linewidth=2,
             label="Historical Traffic", zorder=3)
    ax1.fill_between(x_hist, data, alpha=0.12, color=C_ACTUAL)

    # Vertical divider between history and forecast
    ax1.axvline(x=n - 0.5, color=MUTED_COL, linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.text(n - 0.3, max(data) * 0.96, "Now →",
             color=MUTED_COL, fontsize=7, va="top", ha="left")

    # ARIMA forecast + confidence band
    ax1.plot(x_fore, arima_vals, color=C_ARIMA, linewidth=2,
             linestyle="--", marker="^", markersize=4, label="ARIMA Forecast", zorder=4)
    ax1.fill_between(x_fore, arima_lo, arima_hi,
                     color=C_ARIMA, alpha=0.15, label="ARIMA 80% CI")

    # LSTM forecast + confidence band
    ax1.plot(x_fore, lstm_vals, color=C_LSTM, linewidth=2.2,
             marker="s", markersize=4, label="LSTM Forecast", zorder=5)
    ax1.fill_between(x_fore, lstm_lo, lstm_hi,
                     color=C_LSTM, alpha=0.12, label="LSTM 80% CI")

    # Annotate final LSTM prediction
    ax1.annotate(
        f"  {round(lstm_vals[-1])} v/km",
        xy=(x_fore[-1], lstm_vals[-1]),
        color=C_LSTM, fontsize=8, va="center",
        arrowprops=dict(arrowstyle="->", color=C_LSTM, lw=1),
        xytext=(x_fore[-1] + 0.3, lstm_vals[-1]),
    )

    ax1.set_xticks(tick_pos)
    ax1.set_xticklabels(tick_lbl, rotation=40, ha="right",
                        fontsize=7.5, color=MUTED_COL)
    ax1.set_ylabel("Vehicle Density (v/km)", color=MUTED_COL, fontsize=9)
    ax1.set_title(
        "Traffic Prediction Engine — Historical vs ARIMA & LSTM Forecast",
        color=TEXT_COL, fontsize=11, fontweight="bold", pad=10
    )
    ax1.legend(
        facecolor="#131c2e", edgecolor=GRID_COL, labelcolor=TEXT_COL,
        fontsize=8, ncol=3, loc="upper left"
    )
    ax1.set_xlim(-0.5, n + steps + 0.5)

    # ── BOTTOM PANEL — density bar chart ───────────────────────────────────
    bar_colors = [density_color(v) for v in data]
    ax2.bar(x_hist, data, color=bar_colors, alpha=0.75, width=0.85)
    # Add forecast bars (lighter)
    fore_mean = [(a + b) / 2 for a, b in zip(arima_vals, lstm_vals)]
    ax2.bar(x_fore, fore_mean, color=C_ARIMA, alpha=0.35, width=0.85,
            label="Forecast avg")

    ax2.set_xticks([])
    ax2.set_ylabel("Density", color=MUTED_COL, fontsize=8)
    ax2.set_title("Density Level Distribution", color=MUTED_COL,
                  fontsize=8, pad=4)
    ax2.set_xlim(-0.5, n + steps + 0.5)

    # Colour legend for density bands
    for label, col, ypos in [("Low <80", C_GREEN, 0.85),
                               ("Moderate 80-130", C_LSTM, 0.65),
                               ("High 130-160", C_PEAK, 0.45),
                               ("Severe >160", C_RED,  0.25)]:
        ax2.text(n + steps + 0.6, max(data) * ypos * 0.35,
                 f"■ {label}", color=col, fontsize=7,
                 transform=ax2.transData, clip_on=False)

    # ── Timestamp watermark ────────────────────────────────────────────────
    from datetime import datetime
    fig.text(0.97, 0.01,
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             ha="right", va="bottom", color=MUTED_COL, fontsize=7)

    # ── Save ───────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[Graph] Saved → {out_path}")

    b64 = None
    if return_b64:
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=140, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")

    plt.close(fig)
    return (out_path, b64) if return_b64 else out_path


# ── Additional utility: per-route graph ───────────────────────────────────────
def generate_route_graph(route_name: str, arima_v: list, lstm_v: list,
                          actual_v: list, labels: list,
                          out_path="static/route_graph.png",
                          return_b64=False):
    """
    Lightweight single-panel graph used by app.py for the /api/predict endpoint.
    Generates a clean ARIMA vs LSTM vs Actual comparison for one route.
    """
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=BG_DARK)
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=MUTED_COL, labelsize=8)
    ax.grid(color=GRID_COL, linestyle="--", linewidth=0.5)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID_COL)

    x = range(len(labels))
    ax.plot(x, actual_v, color=C_ACTUAL, lw=1.5, ls="--",
            label="Actual / Simulated", marker="o", ms=3, alpha=0.85)
    ax.plot(x, lstm_v,   color=C_LSTM,   lw=2,
            label="LSTM Forecast", marker="s", ms=3)
    ax.plot(x, arima_v,  color=C_ARIMA,  lw=2, ls="--",
            label="ARIMA Forecast", marker="^", ms=3)

    # Peak bands (indices 1-3 = morning, 7-9 = evening in 12-step forecast)
    ax.axvspan(1, 3, alpha=0.09, color=C_ACTUAL)
    ax.axvspan(7, 9, alpha=0.09, color=C_PEAK)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=40, ha="right",
                       fontsize=8, color=MUTED_COL)
    ax.set_ylabel("Density (v/km)", color=MUTED_COL, fontsize=9)
    ax.set_title(f"Traffic Forecast — {route_name}",
                 color=TEXT_COL, fontsize=11, fontweight="bold")
    ax.legend(facecolor="#131c2e", edgecolor=GRID_COL,
              labelcolor=TEXT_COL, fontsize=8, ncol=3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())

    b64 = None
    if return_b64:
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")

    plt.close(fig)
    return (out_path, b64) if return_b64 else out_path


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Traffic Prediction Engine — Graph Generator")
    print("=" * 50)

    # Generate the full overview graph
    path = generate_graph(
        data=HISTORICAL_DATA,
        steps=10,
        out_path="static/traffic_prediction.png",
    )
    print(f"\n✓ Main graph saved   → {path}")

    # Also generate a quick route graph as a demo
    demo_arima  = [v + random.uniform(-8, 8)  for v in HISTORICAL_DATA[-10:]]
    demo_lstm   = [v + random.uniform(-4, 4)  for v in HISTORICAL_DATA[-10:]]
    demo_actual = HISTORICAL_DATA[-10:]
    demo_labels = [f"{(18+i)%24:02d}:00" for i in range(10)]

    path2 = generate_route_graph(
        route_name="Chattarpur Metro → AIIMS Medical",
        arima_v=demo_arima,
        lstm_v=demo_lstm,
        actual_v=demo_actual,
        labels=demo_labels,
        out_path="static/route_graph.png",
    )
    print(f"✓ Route graph saved  → {path2}")
    print("\nOpen static/traffic_prediction.png to view the output.")
    print("=" * 50)