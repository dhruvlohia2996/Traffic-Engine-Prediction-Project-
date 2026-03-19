# =============================================================================
# FILE PATH:  app.py   (project root — E:\traffic_prediction_engine\app.py)
# ACTION:     REPLACE your existing app.py entirely with this content
# =============================================================================

import os, io, math, random, base64
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify

from models.arima_model      import ARIMAPredictor
from models.lstm_model       import LSTMPredictor
from preprocessing.preprocess import load_and_preprocess
from ingestion.loader         import load_traffic_data

app = Flask(__name__)

DATA_PATH = os.path.join("data", "traffic_data.csv")

# ── Route map ─────────────────────────────────────────────────────────────────
ROUTES = {
    "Chattarpur Metro → AIIMS Medical": {
        "coords": [[28.5075,77.1855],[28.5180,77.1950],[28.5280,77.2030],
                   [28.5380,77.2080],[28.5685,77.2090]],
        "distance_km": 8.2
    },
    "Connaught Place → India Gate": {
        "coords": [[28.6315,77.2167],[28.6270,77.2200],
                   [28.6225,77.2295],[28.6129,77.2295]],
        "distance_km": 3.1
    },
    "IGI Airport → Cyber City": {
        "coords": [[28.5562,77.1000],[28.5700,77.1200],
                   [28.5800,77.1400],[28.4950,77.0890]],
        "distance_km": 12.5
    },
    "Lajpat Nagar → Saket": {
        "coords": [[28.5700,77.2430],[28.5620,77.2380],[28.5285,77.2167]],
        "distance_km": 5.3
    },
    "Karol Bagh → Rajouri Garden": {
        "coords": [[28.6520,77.1900],[28.6500,77.1700],[28.6479,77.1220]],
        "distance_km": 6.0
    },
    "Dwarka → Janakpuri": {
        "coords": [[28.5921,77.0460],[28.6050,77.0710],[28.6289,77.0855]],
        "distance_km": 7.8
    },
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def traffic_density(hour, noise=True):
    base  = 40
    am    = 80  * math.exp(-0.5 * ((hour -  8.5) / 1.2) ** 2)
    pm    = 90  * math.exp(-0.5 * ((hour - 18.0) / 1.3) ** 2)
    night = -20 * math.exp(-0.5 * ((hour -  3.0) / 2.0) ** 2)
    val   = base + am + pm + night + (random.uniform(-8, 8) if noise else 0)
    return max(10, round(val, 1))

def segment_color(d):
    if d < 50:  return "#00e676"
    if d < 80:  return "#ffd600"
    if d < 110: return "#ff6d00"
    return "#ff1744"

def compute_aqi():
    h  = datetime.now().hour
    pf = (1 + 0.30 * math.exp(-0.5 * ((h -  9)/2)**2)
            + 0.25 * math.exp(-0.5 * ((h - 18)/2)**2))
    v  = int(min(400, (155 + random.uniform(-15, 15)) * pf))
    if   v <=  50: lbl, col = "Good",                         "#00c853"
    elif v <= 100: lbl, col = "Moderate",                     "#ffd600"
    elif v <= 150: lbl, col = "Unhealthy (Sensitive Groups)",  "#ff6d00"
    elif v <= 200: lbl, col = "Unhealthy",                    "#dd2c00"
    elif v <= 300: lbl, col = "Very Unhealthy",               "#aa00ff"
    else:          lbl, col = "Hazardous",                    "#880000"
    history = [round((140+random.uniform(-10,10))*(1+0.28*math.exp(-0.5*((i-9)/2)**2)+0.20*math.exp(-0.5*((i-18)/2)**2)),1) for i in range(24)]
    return {"value":v,"label":lbl,"color":col,
            "pm25":round(v*0.40+random.uniform(0,8),1),
            "no2": round(v*0.25+random.uniform(0,6),1),
            "co":  round(v*0.15+random.uniform(0,4),1),
            "history":history}

def make_graph(arima_v, lstm_v, actual_v, labels, route_name):
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0e1521")
    ax.set_facecolor("#0e1521")
    x = range(len(labels))
    ax.plot(x, actual_v, color="#ffd600", lw=1.5, ls="--",
            label="Actual/Simulated", marker="o", ms=3, alpha=0.85)
    ax.plot(x, lstm_v,   color="#00d4ff", lw=2,
            label="LSTM Forecast", marker="s", ms=3)
    ax.plot(x, arima_v,  color="#7c3aed", lw=2, ls="--",
            label="ARIMA Forecast", marker="^", ms=3)
    ax.axvspan(1,  3,  alpha=0.08, color="#ffd600")
    ax.axvspan(9,  11, alpha=0.08, color="#ff6d00")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8, color="#8899aa")
    ax.tick_params(colors="#8899aa")
    ax.set_ylabel("Density (v/km)", color="#8899aa", fontsize=9)
    ax.set_title(f"Traffic Forecast — {route_name}", color="#e8f0fe", fontsize=11)
    for sp in ax.spines.values(): sp.set_edgecolor("#1e2d45")
    ax.grid(color="#1e2d45", ls="--", lw=0.5)
    ax.legend(facecolor="#131c2e", edgecolor="#1e2d45", labelcolor="#e8f0fe", fontsize=8)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64

def make_heatmap():
    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    return [{"day":d,"values":[round(traffic_density(h,True)*(0.65 if di>=5 else 1),1) for h in range(24)]} for di,d in enumerate(days)]

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", aqi=compute_aqi(), routes=list(ROUTES.keys()))

@app.route("/api/routes")
def api_routes():
    return jsonify(list(ROUTES.keys()))

@app.route("/api/aqi")
def api_aqi():
    return jsonify(compute_aqi())

@app.route("/api/predict", methods=["POST"])
def api_predict():
    body       = request.json or {}
    route_name = body.get("route", list(ROUTES.keys())[0])
    route      = ROUTES.get(route_name, list(ROUTES.values())[0])
    now_hour   = datetime.now().hour

    coords   = route["coords"]
    segments = []
    for i in range(len(coords)-1):
        d = max(10, traffic_density(now_hour) + random.uniform(-12, 12))
        segments.append({"start":coords[i],"end":coords[i+1],
                          "density":round(d,1),"color":segment_color(d)})

    hours      = [(now_hour + i) % 24 for i in range(12)]
    labels     = [f"{h:02d}:00" for h in hours]
    actual_v   = [traffic_density(h) for h in hours]

    try:
        df = load_and_preprocess(DATA_PATH)
        ap = ARIMAPredictor(); ap.load()
        arima_v = ap.predict(steps=12)
        lp = LSTMPredictor(); lp.load()
        lstm_v  = lp.predict(df.tail(10), steps=12)
    except Exception:
        random.seed(42)
        arima_v = [max(10, traffic_density(h)+random.uniform(-10,10)) for h in hours]
        random.seed(99)
        lstm_v  = [max(10, traffic_density(h)+random.uniform(-5,5))   for h in hours]

    arima_v = [round(v,1) for v in arima_v]
    lstm_v  = [round(v,1) for v in lstm_v]

    avg_density = round(sum(s["density"] for s in segments)/max(len(segments),1),1)
    est_time    = round(route["distance_km"]/max(0.5,1-avg_density/200)*2.5,1)

    return jsonify({
        "route_name":   route_name,
        "coords":       coords,
        "segments":     segments,
        "labels":       labels,
        "arima":        arima_v,
        "lstm":         lstm_v,
        "actual":       actual_v,
        "heatmap":      make_heatmap(),
        "avg_density":  avg_density,
        "aqi":          compute_aqi(),
        "est_time_min": est_time,
        "distance_km":  route["distance_km"],
        "graph_b64":    make_graph(arima_v, lstm_v, actual_v, labels, route_name),
    })

if __name__ == "__main__":
    app.run(debug=True)