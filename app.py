"""
MaintenX AI — Predictive Maintenance & Machine Health Monitoring Dashboard
=========================================================================
Single-file Streamlit application integrating:
- Model 1: FailureMLP (PyTorch binary failure classification, AI4I 2020 features)
- Model 2: RULLSTM (PyTorch Remaining Useful Life regression, NASA C-MAPSS FD001 sequences)
- Derived Machine Health Score (0-100) & Rule-Based Alert Engine
- Dark Premium industrial UI (charcoal/graphite surfaces with amber/gold accents)
"""

import importlib.util
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Windows / Microsoft Store Python DLL path fix before importing torch
if sys.platform == "win32":
    _torch_spec = importlib.util.find_spec("torch")
    if _torch_spec and _torch_spec.submodule_search_locations:
        _torch_lib = Path(_torch_spec.submodule_search_locations[0]) / "lib"
        if _torch_lib.is_dir():
            os.environ["PATH"] = f"{_torch_lib};{os.environ.get('PATH', '')}"
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(_torch_lib))

TORCH_AVAILABLE = False
TORCH_IMPORT_ERROR = None
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except (ImportError, OSError) as exc:
    TORCH_IMPORT_ERROR = str(exc)


# ==============================================================================
# 1. PATHS & PAGE CONFIGURATION
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "model_config.json"
MODELS_DIR = BASE_DIR / "models"
LOGO_PATH = BASE_DIR / "assets" / "logo.png"

st.set_page_config(
    page_title="MaintenX AI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# 2. PYTORCH MODEL ARCHITECTURES (MUST MATCH COLAB NOTEBOOK EXACTLY)
# ==============================================================================
_BaseModule = nn.Module if TORCH_AVAILABLE else object


class FailureMLP(_BaseModule):
    """PyTorch Multilayer Perceptron for binary machine failure prediction (outputs logits)."""

    def __init__(self, input_dim, hidden_dims=(64, 32, 16), dropout=0.2, use_batchnorm=True, output_dim=1):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class RULLSTM(_BaseModule):
    """PyTorch LSTM regression model for Remaining Useful Life (RUL) estimation."""

    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2, fc_dim=32, output_dim=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, output_dim),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        return self.head(last_step)


# ==============================================================================
# 3. CONFIGURATION & MODEL LOADING
# ==============================================================================
@st.cache_data
def load_config():
    """Load inference, threshold, and simulation configuration from JSON."""
    if not CONFIG_PATH.exists():
        return {}
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_trained_models(config: dict):
    """
    Attempt to load MLP and LSTM PyTorch state_dicts from models/.
    Returns (mlp_model, lstm_model, status_dict). Never fakes weights.
    """
    mlp_path = BASE_DIR / config.get("mlp", {}).get("model_file", "models/mlp_model.pth")
    lstm_path = BASE_DIR / config.get("lstm", {}).get("model_file", "models/lstm_model.pth")

    status = {
        "mlp_exists": mlp_path.exists(),
        "lstm_exists": lstm_path.exists(),
        "mlp_loaded": False,
        "lstm_loaded": False,
        "errors": [],
    }

    mlp_model = None
    lstm_model = None

    if not TORCH_AVAILABLE:
        status["errors"].append(f"PyTorch could not be loaded on this system: {TORCH_IMPORT_ERROR}")
        status["live_mode"] = False
        return mlp_model, lstm_model, status

    if status["mlp_exists"]:
        try:
            arch = config["mlp"]["architecture"]
            mlp_model = FailureMLP(**arch)
            mlp_model.load_state_dict(torch.load(mlp_path, map_location="cpu"))
            mlp_model.eval()
            status["mlp_loaded"] = True
        except Exception as exc:
            status["errors"].append(f"Failed to load MLP weights ({mlp_path.name}): {exc}")

    if status["lstm_exists"]:
        try:
            arch = config["lstm"]["architecture"]
            lstm_model = RULLSTM(**arch)
            lstm_model.load_state_dict(torch.load(lstm_path, map_location="cpu"))
            lstm_model.eval()
            status["lstm_loaded"] = True
        except Exception as exc:
            status["errors"].append(f"Failed to load LSTM weights ({lstm_path.name}): {exc}")

    status["live_mode"] = status["mlp_loaded"] and status["lstm_loaded"]
    return mlp_model, lstm_model, status


# ==============================================================================
# 4. PREPROCESSING, INFERENCE, HEALTH SCORE & ALERT ENGINE
# ==============================================================================
def preprocess_mlp_input(snapshot: dict, config: dict) -> np.ndarray:
    """Scale numerical features and one-hot encode Type in the exact Colab feature order."""
    prep = config["mlp"]["preprocessing"]
    num_cols = prep["numerical_features"]
    means = np.array(prep["scaler_mean"], dtype=np.float32)
    scales = np.array(prep["scaler_scale"], dtype=np.float32)
    scales = np.where(scales == 0, 1.0, scales)

    raw_vals = np.array([float(snapshot[c]) for c in num_cols], dtype=np.float32)
    scaled_vals = (raw_vals - means) / scales

    type_cats = prep["type_categories"]
    type_vec = np.array([1.0 if snapshot.get("Type", "M") == c else 0.0 for c in type_cats], dtype=np.float32)
    return np.concatenate([scaled_vals, type_vec]).reshape(1, -1)


def predict_mlp(mlp_model, snapshot: dict, config: dict) -> tuple[float, int, str]:
    """Run MLP inference or clearly labelled demo estimation when weights are absent."""
    thresholds = config["thresholds"]["failure_risk"]
    if mlp_model is not None:
        x_in = preprocess_mlp_input(snapshot, config)
        with torch.no_grad():
            prob = float(torch.sigmoid(mlp_model(torch.tensor(x_in))).item())
    else:
        # Clearly labelled demo fallback based on physical stress heuristics
        wear = float(snapshot.get("Tool wear [min]", 100.0)) / 250.0
        torque = float(snapshot.get("Torque [Nm]", 40.0)) / 75.0
        temp_diff = max(0.0, float(snapshot.get("Process temperature [K]", 310.0)) - 309.0) / 5.0
        prob = float(np.clip(0.15 + 0.40 * wear + 0.30 * torque + 0.15 * temp_diff, 0.02, 0.96))

    pred_class = 1 if prob >= config["mlp"].get("decision_threshold", 0.5) else 0
    if prob >= thresholds["critical_prob"]:
        risk_cat = "Critical"
    elif prob >= thresholds["at_risk_prob"]:
        risk_cat = "High-Risk"
    else:
        risk_cat = "Low"
    return round(prob, 4), pred_class, risk_cat


def predict_lstm_rul(lstm_model, seq_history: np.ndarray, config: dict) -> float:
    """Run LSTM RUL inference on a (seq_len, num_features) scaled sensor history."""
    rul_cap = float(config["lstm"].get("rul_cap", 125))
    if lstm_model is not None:
        with torch.no_grad():
            x_seq = torch.tensor(seq_history, dtype=torch.float32).unsqueeze(0)
            pred = float(lstm_model(x_seq).item())
        return round(max(0.0, pred), 1)
    # Demo fallback: derive RUL from final degradation level in the sequence
    deg_level = float(np.mean(seq_history[-1]))
    return round(max(3.0, rul_cap * (1.0 - deg_level)), 1)


def compute_health_score(failure_prob: float, predicted_rul: float, config: dict) -> tuple[float, str]:
    """
    Compute the derived rule-based Machine Health Score (0-100) and status label.

    Formula:
        health_score = 100 * (0.55 * (1 - failure_prob) + 0.45 * clip(predicted_rul / rul_cap, 0, 1))

    Explicitly separate from direct MLP/LSTM model outputs.
    Status thresholds (from config['thresholds']['health_score']):
        - Healthy: score >= healthy_min (default 70.0)
        - At-Risk: at_risk_min <= score < healthy_min (default 40.0 to <70.0)
        - Critical: score < at_risk_min (default <40.0)
    """
    rul_cap = float(config["lstm"].get("rul_cap", 125))
    h_thresh = config["thresholds"]["health_score"]
    rul_ratio = float(np.clip(predicted_rul / max(rul_cap, 1.0), 0.0, 1.0))
    score = 100.0 * (0.55 * (1.0 - failure_prob) + 0.45 * rul_ratio)
    score = float(np.clip(score, 0.0, 100.0))

    if score >= h_thresh["healthy_min"]:
        status = "Healthy"
    elif score >= h_thresh["at_risk_min"]:
        status = "At-Risk"
    else:
        status = "Critical"
    return round(score, 1), status


def generate_alerts(machine_id: str, machine_name: str, failure_prob: float, predicted_rul: float, health_score: float, config: dict) -> list[dict]:
    """
    Generate structured alerts and maintenance recommendations from configurable thresholds.

    Alert conditions (from config['thresholds']):
        - failure_prob >= critical_prob -> Critical ('Critical failure risk')
        - failure_prob >= at_risk_prob  -> Warning ('Elevated failure risk')
        - predicted_rul <= critical_rul_cycles -> Critical ('Low remaining useful life')
        - predicted_rul <= low_rul_cycles      -> Warning ('Maintenance recommended')
        - No alerts triggered and health_score >= healthy_min -> Healthy ('Normal machine operation')
    """
    t_fail = config["thresholds"]["failure_risk"]
    t_rul = config["thresholds"]["rul"]
    t_health = config["thresholds"]["health_score"]

    alerts = []
    if failure_prob >= t_fail["critical_prob"]:
        alerts.append({
            "machine_id": machine_id,
            "machine_name": machine_name,
            "severity": "Critical",
            "title": "Critical failure risk",
            "recommendation": "Immediate inspection required — halt operation and inspect drive & tooling.",
        })
    elif failure_prob >= t_fail["at_risk_prob"]:
        alerts.append({
            "machine_id": machine_id,
            "machine_name": machine_name,
            "severity": "Warning",
            "title": "Elevated failure risk",
            "recommendation": "Maintenance recommended — schedule preventive check within 24 hours.",
        })

    if predicted_rul <= t_rul["critical_rul_cycles"]:
        alerts.append({
            "machine_id": machine_id,
            "machine_name": machine_name,
            "severity": "Critical",
            "title": "Low remaining useful life",
            "recommendation": "Immediate inspection required — component nearing end-of-life.",
        })
    elif predicted_rul <= t_rul["low_rul_cycles"]:
        alerts.append({
            "machine_id": machine_id,
            "machine_name": machine_name,
            "severity": "Warning",
            "title": "Maintenance recommended",
            "recommendation": f"Plan replacement before {int(predicted_rul)} operating cycles elapse.",
        })

    if not alerts and health_score >= t_health["healthy_min"]:
        alerts.append({
            "machine_id": machine_id,
            "machine_name": machine_name,
            "severity": "Healthy",
            "title": "Normal machine operation",
            "recommendation": "Continue standard telemetry monitoring.",
        })
    return alerts


def simulate_sensor_step(condition: str, config: dict, prev_seq: np.ndarray | None = None, seed_offset: int = 0) -> tuple[dict, np.ndarray]:
    """Generate a realistic AI4I snapshot and update/create the LSTM sensor history buffer."""
    cond_cfg = config["sensor_simulation"]["conditions"][condition]
    rng = np.random.default_rng() if prev_seq is not None else np.random.default_rng(100 + seed_offset)

    snapshot = {k: round(float(rng.uniform(v[0], v[1])), 2) for k, v in cond_cfg["ai4i"].items()}
    snapshot["Type"] = ["L", "M", "H"][seed_offset % 3]

    seq_len = int(config["lstm"]["sequence_length"])
    num_feats = int(config["lstm"]["architecture"]["input_dim"])
    deg = float(cond_cfg["degradation_factor"])

    if prev_seq is None:
        trend = np.linspace(max(0.05, deg - 0.18), deg, seq_len)[:, None]
        noise = rng.normal(0.0, 0.025, size=(seq_len, num_feats))
        new_seq = np.clip(trend + noise, 0.0, 1.0).astype(np.float32)
    else:
        next_row = np.clip(deg + rng.normal(0.0, 0.025, size=(1, num_feats)), 0.0, 1.0).astype(np.float32)
        new_seq = np.vstack([prev_seq[1:], next_row])
    return snapshot, new_seq


# ==============================================================================
# 5. FLEET INITIALIZATION IN SESSION STATE
# ==============================================================================
DEFAULT_FLEET = [
    ("MX-101", "CNC Milling Unit A1", "Normal", "2026-12-18"),
    ("MX-102", "Turbine Compressor B4", "Gradually Deteriorating", "2026-12-09"),
    ("MX-103", "Hydraulic Press C2", "High-Risk", "2026-11-28"),
    ("MX-104", "Industrial Lathe D7", "Normal", "2026-12-21"),
    ("MX-105", "Rotary Extruder E3", "Critical", "2026-11-12"),
    ("MX-106", "Precision Grinder F9", "Normal", "2026-12-19"),
    ("MX-107", "Thermal Blower G5", "Gradually Deteriorating", "2026-12-04"),
    ("MX-108", "Gearbox Assembly H2", "High-Risk", "2026-11-22"),
]


def init_fleet_state(config: dict, mlp_model, lstm_model):
    """Initialize simulated fleet state and historical LSTM sensor buffers."""
    if "fleet" in st.session_state:
        return

    fleet = {}
    for idx, (m_id, m_name, cond, last_maint) in enumerate(DEFAULT_FLEET):
        snap, seq = simulate_sensor_step(cond, config, prev_seq=None, seed_offset=idx)
        fail_prob, fail_cls, risk_cat = predict_mlp(mlp_model, snap, config)
        pred_rul = predict_lstm_rul(lstm_model, seq, config)
        h_score, h_status = compute_health_score(fail_prob, pred_rul, config)

        # Build a 14-point health trend history for dashboard visualization
        base_score = h_score
        rng = np.random.default_rng(42 + idx)
        trend = np.clip(
            base_score + np.linspace(6.0 if cond != "Normal" else 0.0, 0.0, 14) + rng.normal(0, 1.8, 14),
            5.0,
            99.0,
        )

        fleet[m_id] = {
            "machine_id": m_id,
            "machine_name": m_name,
            "condition": cond,
            "last_maintenance": last_maint,
            "snapshot": snap,
            "seq_history": seq,
            "failure_prob": fail_prob,
            "failure_class": fail_cls,
            "risk_category": risk_cat,
            "predicted_rul": pred_rul,
            "health_score": h_score,
            "health_status": h_status,
            "health_trend": [round(float(x), 1) for x in trend],
        }
    st.session_state["fleet"] = fleet
    st.session_state["selected_machine"] = "MX-105"


def update_machine_telemetry(m_id: str, new_condition: str, config: dict, mlp_model, lstm_model):
    """Advance one operating cycle for a machine and recompute MLP, LSTM, and Health Score."""
    m = st.session_state["fleet"][m_id]
    snap, seq = simulate_sensor_step(new_condition, config, prev_seq=m["seq_history"])
    fail_prob, fail_cls, risk_cat = predict_mlp(mlp_model, snap, config)
    pred_rul = predict_lstm_rul(lstm_model, seq, config)
    h_score, h_status = compute_health_score(fail_prob, pred_rul, config)

    m["condition"] = new_condition
    m["snapshot"] = snap
    m["seq_history"] = seq
    m["failure_prob"] = fail_prob
    m["failure_class"] = fail_cls
    m["risk_category"] = risk_cat
    m["predicted_rul"] = pred_rul
    m["health_score"] = h_score
    m["health_status"] = h_status
    m["health_trend"] = m["health_trend"][1:] + [h_score]


# ==============================================================================
# 6. DARK PREMIUM CSS THEME (CHARCOAL / GRAPHITE + AMBER / GOLD — NO BLUE/CYAN)
# ==============================================================================
def inject_dark_premium_css():
    """Inject custom Dark Premium industrial CSS styling into the Streamlit app."""
    st.markdown(
        """
        <style>
        /* Global Background & Typography — Restrained Industrial Graphite */
        .stApp {
            background-color: #17191B;
            color: #E8E8E5;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .block-container {
            padding-top: 3.25rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }
        section[data-testid="stSidebar"] {
            background-color: #1C1F21;
            border-right: 1px solid #353A3D;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(23, 25, 27, 0.92);
            border-bottom: 1px solid #2A2E31;
        }

        /* High-Contrast Labels & Dark Inputs */
        label[data-testid="stWidgetLabel"] p,
        div[data-testid="stSidebar"] div[role="radiogroup"] p,
        div[data-testid="stSidebar"] div[role="radiogroup"] span {
            color: #D6D8D5 !important;
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background-color: #222629 !important;
            border: 1px solid #353A3D !important;
            border-radius: 5px !important;
            color: #E8E8E5 !important;
        }
        div[data-baseweb="input"] input,
        div[data-baseweb="select"] span {
            color: #E8E8E5 !important;
        }

        /* Muted Industrial Bronze/Amber Controls (No Blue/Cyan, No Glows) */
        div.stButton > button {
            background-color: #292D30;
            color: #E8E8E5;
            border: 1px solid #353A3D;
            border-radius: 5px;
            font-weight: 500;
            font-size: 0.86rem;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        div.stButton > button:hover {
            border-color: #C69A48;
            color: #E8E8E5;
            background-color: #2F3438;
        }
        div.stButton > button[kind="primary"] {
            background-color: #C69A48;
            color: #17191B;
            border: 1px solid #C69A48;
            font-weight: 600;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #D1A85B;
            color: #17191B;
        }

        /* Sidebar Navigation Radio Styling (Solid Surface, Clean Left Accent) */
        div[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: transparent;
            border-radius: 5px;
            padding: 7px 12px;
            margin-bottom: 2px;
            border: 1px solid transparent;
            border-left: 2px solid transparent;
            color: #92999D;
            font-size: 0.9rem;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        div[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: #222629;
            color: #E8E8E5;
        }
        div[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        div[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background-color: #292D30;
            border-left: 2px solid #C69A48;
            color: #E8E8E5;
            font-weight: 600;
        }

        /* Industrial Cards & Panels */
        .mx-card {
            background-color: #222629;
            border: 1px solid #353A3D;
            border-radius: 6px;
            padding: 16px 18px;
        }
        .mx-kpi-card {
            background-color: #222629;
            border: 1px solid #353A3D;
            border-radius: 6px;
            padding: 14px 18px;
        }
        .mx-kpi-label {
            color: #92999D;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .mx-kpi-value {
            color: #E8E8E5;
            font-size: 1.85rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            margin: 6px 0 4px 0;
            line-height: 1.1;
        }
        .mx-kpi-trend {
            font-size: 0.78rem;
            color: #92999D;
        }
        .mx-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        .mx-badge-healthy { background-color: rgba(110, 155, 121, 0.14); color: #6E9B79; border: 1px solid rgba(110, 155, 121, 0.35); }
        .mx-badge-atrisk  { background-color: rgba(198, 154, 72, 0.14);  color: #C69A48; border: 1px solid rgba(198, 154, 72, 0.35); }
        .mx-badge-critical{ background-color: rgba(196, 109, 101, 0.14); color: #C46D65; border: 1px solid rgba(196, 109, 101, 0.35); }

        .mx-banner {
            background-color: #25221C;
            border: 1px solid #353A3D;
            border-left: 3px solid #C69A48;
            border-radius: 6px;
            padding: 12px 16px;
            margin-bottom: 16px;
            color: #E8E8E5;
            font-size: 0.86rem;
        }
        .mx-section-title {
            color: #E8E8E5;
            font-size: 0.96rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            padding-bottom: 8px;
            border-bottom: 1px solid #353A3D;
            margin-bottom: 12px;
        }
        .mx-muted { color: #92999D; font-size: 0.83rem; }
        .mx-header-pill {
            background-color: #222629;
            border: 1px solid #353A3D;
            border-radius: 5px;
            padding: 7px 12px;
            font-size: 0.82rem;
            color: #E8E8E5;
            text-align: center;
            font-variant-numeric: tabular-nums;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 7. CHART HELPERS (RESTRAINED INDUSTRIAL GRAPHITE + BRONZE/AMBER PALETTE)
# ==============================================================================
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#222629",
    plot_bgcolor="#1C1F21",
    font=dict(color="#E8E8E5", family="Inter, sans-serif", size=12),
    title_font=dict(color="#E8E8E5", size=14),
    margin=dict(l=22, r=18, t=44, b=22),
    xaxis=dict(gridcolor="#2C3033", zerolinecolor="#353A3D", tickfont=dict(color="#92999D"), title_font=dict(color="#92999D")),
    yaxis=dict(gridcolor="#2C3033", zerolinecolor="#353A3D", tickfont=dict(color="#92999D"), title_font=dict(color="#92999D")),
)


def chart_health_trend(fleet: dict, selected_id: str) -> go.Figure:
    """Build a 14-point health score trend line chart for the selected machine."""
    m = fleet[selected_id]
    days = [f"T-{13-i}d" for i in range(14)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=days,
            y=m["health_trend"],
            mode="lines+markers",
            name=m["machine_id"],
            line=dict(color="#C69A48", width=2.2),
            marker=dict(color="#C69A48", size=5),
            fill="tozeroy",
            fillcolor="rgba(198, 154, 72, 0.10)",
        )
    )
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Machine Health Trend — {m['machine_id']}", height=280)
    fig.update_yaxes(range=[0, 105], title="Health Score")
    return fig


def chart_failure_overview(fleet: dict) -> go.Figure:
    """Build a bar chart comparing MLP failure probabilities across all fleet machines."""
    ids = list(fleet.keys())
    probs = [round(fleet[i]["failure_prob"] * 100, 1) for i in ids]
    colors = [
        "#C46D65" if fleet[i]["risk_category"] == "Critical"
        else "#C69A48" if fleet[i]["risk_category"] == "High-Risk"
        else "#6E9B79"
        for i in ids
    ]
    fig = go.Figure(
        go.Bar(
            x=ids,
            y=probs,
            marker_color=colors,
            text=[f"{p}%" for p in probs],
            textposition="outside",
            textfont=dict(color="#92999D", size=11),
        )
    )
    fig.update_layout(**PLOTLY_LAYOUT, title="Failure Prediction Overview (MLP %)", height=280)
    fig.update_yaxes(range=[0, 112], title="Failure Probability (%)")
    return fig


def chart_risk_distribution(fleet: dict) -> go.Figure:
    """Build a donut chart summarizing fleet counts by health status."""
    statuses = [m["health_status"] for m in fleet.values()]
    counts = [statuses.count("Healthy"), statuses.count("At-Risk"), statuses.count("Critical")]
    fig = go.Figure(
        go.Pie(
            labels=["Healthy", "At-Risk", "Critical"],
            values=counts,
            hole=0.64,
            marker=dict(colors=["#6E9B79", "#C69A48", "#C46D65"], line=dict(color="#222629", width=2)),
            textinfo="label+value",
            textfont=dict(color="#E8E8E5", size=12),
        )
    )
    fig.update_layout(**PLOTLY_LAYOUT, title="Machine Risk Distribution", height=280, showlegend=False)
    return fig


def chart_selected_rul(fleet: dict, selected_id: str, config: dict) -> go.Figure:
    """Build a window degradation chart and display the LSTM RUL estimate for a machine."""
    m = fleet[selected_id]
    rul_cap = float(config["lstm"].get("rul_cap", 125))
    seq_len = int(config["lstm"]["sequence_length"])
    hist_deg = np.mean(m["seq_history"], axis=1) * 100.0
    steps = [f"C-{seq_len - i}" for i in range(seq_len)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=hist_deg,
            mode="lines",
            name="Sensor Degradation (%)",
            line=dict(color="#C69A48", width=2),
            fill="tozeroy",
            fillcolor="rgba(198, 154, 72, 0.09)",
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"Selected Machine RUL: {m['predicted_rul']:.1f} cycles (Cap: {int(rul_cap)})",
        height=280,
    )
    fig.update_yaxes(range=[0, 105], title="Window Degradation (%)")
    return fig


# ==============================================================================
# 8. UI RENDERING HELPERS
# ==============================================================================
def render_sidebar(model_status: dict) -> str:
    """Render sidebar branding, navigation radio, inference mode badge, and user profile."""
    with st.sidebar:
        col_logo, col_title = st.columns([1.1, 2.5])
        with col_logo:
            if LOGO_PATH.exists():
                st.image(Image.open(LOGO_PATH), width=64)
            else:
                st.markdown("## ⚙️")
        with col_title:
            st.markdown(
                "<div style='padding-top:6px;'>"
                "<div style='font-size:1.25rem;font-weight:700;letter-spacing:0.04em;color:#E8E8E5;'>MaintenX <span style='color:#C69A48;'>AI</span></div>"
                "<div style='font-size:0.76rem;color:#92999D;'>Industrial Diagnostics</div>"
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<hr style='border-color:#353A3D;margin:12px 0;'>", unsafe_allow_html=True)

        nav_options = [
            "Dashboard",
            "Machines",
            "Predictions",
            "Maintenance",
            "Alerts",
            "Reports",
            "Settings",
        ]
        page = st.radio("Navigation", nav_options, label_visibility="collapsed")

        st.markdown("<hr style='border-color:#353A3D;margin:16px 0;'>", unsafe_allow_html=True)

        mode_label = "Live PyTorch Models" if model_status["live_mode"] else "Demo Mode (Weights Missing)"
        mode_color = "#6E9B79" if model_status["live_mode"] else "#C69A48"
        st.markdown(
            f"<div style='background:#222629;border:1px solid #353A3D;border-radius:6px;padding:10px 12px;margin-bottom:12px;'>"
            f"<div style='font-size:0.7rem;color:#92999D;text-transform:uppercase;letter-spacing:0.05em;'>Inference Engine</div>"
            f"<div style='font-size:0.82rem;font-weight:600;color:{mode_color};margin-top:3px;'>● {mode_label}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # User Profile at Bottom
        st.markdown(
            "<div style='display:flex;align-items:center;gap:10px;padding:10px 12px;background:#222629;border:1px solid #353A3D;border-radius:6px;'>"
            "<div style='width:32px;height:32px;border-radius:4px;background:#292D30;border:1px solid #C69A48;color:#C69A48;display:flex;align-items:center;justify-content:center;font-size:0.74rem;font-weight:700;'>ENG</div>"
            "<div><div style='font-size:0.84rem;font-weight:600;color:#E8E8E5;'>Plant Engineer</div>"
            "<div style='font-size:0.72rem;color:#92999D;'>Operations Lead</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )
    return page


def render_top_header(fleet: dict, config: dict):
    """Render the top dashboard header with title, date range selector, and critical alert count."""
    all_alerts = []
    for m in fleet.values():
        all_alerts.extend(
            generate_alerts(
                m["machine_id"],
                m["machine_name"],
                m["failure_prob"],
                m["predicted_rul"],
                m["health_score"],
                config,
            )
        )
    crit_count = sum(1 for a in all_alerts if a["severity"] == "Critical")

    c1, c2, c3, c4 = st.columns([3.2, 1.3, 1.0, 0.9])
    with c1:
        st.markdown(
            "<h3 style='margin:0;color:#E8E8E5;font-weight:600;letter-spacing:-0.01em;'>Industrial Machine Health Monitor</h3>"
            "<div class='mx-muted'>MLP failure classification, LSTM RUL estimation &amp; derived health telemetry</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.selectbox("Date Range", ["Last 24 Hours", "Last 7 Days", "Last 30 Days"], label_visibility="collapsed")
    with c3:
        alert_color = "#C46D65" if crit_count > 0 else "#6E9B79"
        st.markdown(
            f"<div class='mx-header-pill'>"
            f"<span style='color:#92999D;'>Alerts:</span> <span style='color:{alert_color};font-weight:600;'>{crit_count} Critical</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            "<div class='mx-header-pill'>"
            "<span style='color:#92999D;'>Role:</span> <span style='color:#E8E8E5;font-weight:600;'>Admin</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    st.markdown("<hr style='border-color:#2C3033;margin:12px 0 16px 0;'>", unsafe_allow_html=True)


def render_missing_models_banner(model_status: dict):
    """Display a Demonstration Mode warning banner when trained PyTorch weights are unavailable."""
    if model_status["live_mode"]:
        return
    missing = []
    if not model_status["mlp_loaded"]:
        missing.append("models/mlp_model.pth")
    if not model_status["lstm_loaded"]:
        missing.append("models/lstm_model.pth")

    err_html = ""
    if model_status["errors"]:
        err_html = "<br><span style='color:#C46D65;'>" + " | ".join(model_status["errors"]) + "</span>"

    st.markdown(
        f"<div class='mx-banner'>"
        f"<strong>Demonstration Mode Active</strong> — Missing trained weights: <code>{', '.join(missing)}</code>. "
        f"Train both models in <code>MaintenX_AI_Complete_Training.ipynb</code> and place the exported <code>.pth</code> files in "
        f"<code>models/</code> alongside <code>config/model_config.json</code>.{err_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_kpi_cards(fleet: dict):
    """Render the 4 top-level fleet KPI summary cards."""
    total = len(fleet)
    healthy = sum(1 for m in fleet.values() if m["health_status"] == "Healthy")
    at_risk = sum(1 for m in fleet.values() if m["health_status"] == "At-Risk")
    critical = sum(1 for m in fleet.values() if m["health_status"] == "Critical")

    cards = [
        ("Total Machines", total, "Active monitored units", "#C69A48"),
        ("Healthy Machines", healthy, f"{round(100*healthy/max(total,1))}% of monitored fleet", "#6E9B79"),
        ("At-Risk Machines", at_risk, "Preventive check recommended", "#C69A48"),
        ("Critical Machines", critical, "Immediate inspection required", "#C46D65"),
    ]
    cols = st.columns(4)
    for col, (label, val, sub, color) in zip(cols, cards):
        with col:
            st.markdown(
                f"<div class='mx-kpi-card' style='border-top:2px solid {color};'>"
                f"<div class='mx-kpi-label'>{label}</div>"
                f"<div class='mx-kpi-value' style='color:#E8E8E5;'>{val}</div>"
                f"<div class='mx-kpi-trend'><span style='color:{color};'>●</span> {sub}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ==============================================================================
# 9. PAGE VIEWS
# ==============================================================================
def view_dashboard(fleet: dict, config: dict, mlp_model, lstm_model):
    """Render the main Dashboard view with KPIs, 2x2 analytics charts, fleet table, and alerts."""
    render_kpi_cards(fleet)
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # Analytics Section (2x2 Grid)
    sel_id = st.session_state.get("selected_machine", "MX-105")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(chart_health_trend(fleet, sel_id), use_container_width=True)
    with r1c2:
        st.plotly_chart(chart_failure_overview(fleet), use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(chart_risk_distribution(fleet), use_container_width=True)
    with r2c2:
        st.plotly_chart(chart_selected_rul(fleet, sel_id, config), use_container_width=True)

    # Machine Monitoring Table with Search & Filter
    st.markdown("<div class='mx-section-title'>Machine Monitoring Fleet</div>", unsafe_allow_html=True)
    fcol1, fcol2, fcol3 = st.columns([2, 1.2, 1.2])
    with fcol1:
        search_q = st.text_input("Search Machine ID or Name", placeholder="e.g. MX-105 or Turbine")
    with fcol2:
        status_filter = st.selectbox("Filter by Health Status", ["All", "Healthy", "At-Risk", "Critical"])
    with fcol3:
        new_sel = st.selectbox("Inspect Machine in Charts", list(fleet.keys()), index=list(fleet.keys()).index(sel_id))
        if new_sel != sel_id:
            st.session_state["selected_machine"] = new_sel
            st.rerun()

    rows = []
    for m in fleet.values():
        if search_q and search_q.lower() not in m["machine_id"].lower() and search_q.lower() not in m["machine_name"].lower():
            continue
        if status_filter != "All" and m["health_status"] != status_filter:
            continue
        rows.append({
            "Machine ID": m["machine_id"],
            "Machine Name": m["machine_name"],
            "Health Status": m["health_status"],
            "Health Score": m["health_score"],
            "Predicted Failure Risk": f"{m['failure_prob']*100:.1f}% ({m['risk_category']})",
            "Estimated RUL (LSTM)": f"{m['predicted_rul']:.1f} cycles",
            "Last Maintenance": m["last_maintenance"],
            "Action": "Inspect Now" if m["health_status"] == "Critical" else ("Schedule Check" if m["health_status"] == "At-Risk" else "Monitor"),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Maintenance & Alerts Section
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    mcol1, mcol2 = st.columns(2)
    with mcol1:
        st.markdown("<div class='mx-section-title'>Recent Alerts & Predicted Failures</div>", unsafe_allow_html=True)
        for m in fleet.values():
            for alert in generate_alerts(
                m["machine_id"],
                m["machine_name"],
                m["failure_prob"],
                m["predicted_rul"],
                m["health_score"],
                config,
            ):
                if alert["severity"] == "Healthy":
                    continue
                badge_cls = "mx-badge-critical" if alert["severity"] == "Critical" else "mx-badge-atrisk"
                st.markdown(
                    f"<div class='mx-card' style='padding:12px 16px;margin-bottom:8px;'>"
                    f"<span class='mx-badge {badge_cls}'>{alert['severity']}</span> "
                    f"<strong>{alert['machine_id']} — {alert['title']}</strong><br>"
                    f"<span class='mx-muted'>{alert['recommendation']}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
    with mcol2:
        st.markdown("<div class='mx-section-title'>Upcoming Maintenance & High-Risk Machines</div>", unsafe_allow_html=True)
        high_risk = [m for m in fleet.values() if m["health_status"] in ("At-Risk", "Critical")]
        for m in sorted(high_risk, key=lambda x: x["health_score"]):
            badge_cls = "mx-badge-critical" if m["health_status"] == "Critical" else "mx-badge-atrisk"
            st.markdown(
                f"<div class='mx-card' style='padding:12px 16px;margin-bottom:8px;'>"
                f"<span class='mx-badge {badge_cls}'>{m['health_status']}</span> "
                f"<strong>{m['machine_id']} ({m['machine_name']})</strong><br>"
                f"<span class='mx-muted'>Health: {m['health_score']}/100 | RUL: {m['predicted_rul']} cycles | Last Maint: {m['last_maintenance']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


def view_machines(fleet: dict, config: dict, mlp_model, lstm_model):
    """Render the Machines view with interactive sensor simulation and maintenance reset."""
    st.markdown("<div class='mx-section-title'>Machine Telemetry Simulator & Individual Diagnostics</div>", unsafe_allow_html=True)
    m_id = st.selectbox("Select Machine", list(fleet.keys()))
    m = fleet[m_id]

    c1, c2, c3 = st.columns([1.6, 1.2, 1.2])
    with c1:
        cond = st.selectbox(
            "Operating Condition Profile",
            list(config["sensor_simulation"]["conditions"].keys()),
            index=list(config["sensor_simulation"]["conditions"].keys()).index(m["condition"]),
        )
    with c2:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("Simulate Next Operating Cycle", type="primary", use_container_width=True):
            update_machine_telemetry(m_id, cond, config, mlp_model, lstm_model)
            st.rerun()
    with c3:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("Log Maintenance Reset", use_container_width=True):
            m["last_maintenance"] = datetime.now().strftime("%Y-%m-%d")
            update_machine_telemetry(m_id, "Normal", config, mlp_model, lstm_model)
            st.rerun()

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    k1, k2, k3 = st.columns(3)
    k1.metric("MLP Failure Probability", f"{m['failure_prob']*100:.1f}%", m["risk_category"])
    k2.metric("LSTM Estimated RUL", f"{m['predicted_rul']:.1f} cycles", f"Seq len: {config['lstm']['sequence_length']}")
    k3.metric("Derived Health Score", f"{m['health_score']} / 100", m["health_status"])

    st.markdown("<div class='mx-section-title'>Current AI4I Sensor Snapshot</div>", unsafe_allow_html=True)
    st.json(m["snapshot"])


def view_predictions(fleet: dict, config: dict, mlp_model, lstm_model):
    """Render the Predictions sandbox for independent MLP and LSTM inference testing."""
    st.markdown("<div class='mx-section-title'>Interactive Dual-Model Inference Sandbox</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='mx-muted'>Test Model 1 (MLP Failure Classification) and Model 2 (LSTM RUL Regression) independently.</div>",
        unsafe_allow_html=True,
    )
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Model 1 — MLP (AI4I Snapshot)")
        m_type = st.selectbox("Product Type", ["L", "M", "H"], index=1)
        air_t = st.slider("Air temperature [K]", 295.0, 306.0, 300.5, 0.1)
        proc_t = st.slider("Process temperature [K]", 305.0, 315.0, 310.8, 0.1)
        rpm = st.slider("Rotational speed [rpm]", 1100.0, 2200.0, 1420.0, 10.0)
        torque = st.slider("Torque [Nm]", 15.0, 80.0, 48.0, 0.5)
        wear = st.slider("Tool wear [min]", 0.0, 250.0, 140.0, 1.0)

        snap = {
            "Type": m_type,
            "Air temperature [K]": air_t,
            "Process temperature [K]": proc_t,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
        }
        prob, cls, risk = predict_mlp(mlp_model, snap, config)
        st.metric("Predicted Failure Probability", f"{prob*100:.2f}%", f"Class: {cls} ({risk})")

    with col_r:
        st.subheader("Model 2 — LSTM (Historical Sequence)")
        m_id = st.selectbox("Use Historical Sensor Buffer From", list(fleet.keys()))
        seq = fleet[m_id]["seq_history"]
        rul = predict_lstm_rul(lstm_model, seq, config)
        st.metric("Predicted Remaining Useful Life", f"{rul:.1f} cycles", f"Window shape: {seq.shape}")
        h_score, h_status = compute_health_score(prob, rul, config)
        st.metric("Combined Derived Health Score", f"{h_score} / 100", h_status)


def view_maintenance(fleet: dict):
    """Render the Maintenance schedule table sorted by machine health priority."""
    st.markdown("<div class='mx-section-title'>Maintenance Schedule & Work Orders</div>", unsafe_allow_html=True)
    schedule_rows = []
    for m in sorted(fleet.values(), key=lambda x: x["health_score"]):
        last_dt = datetime.strptime(m["last_maintenance"], "%Y-%m-%d")
        offset_days = 1 if m["health_status"] == "Critical" else (5 if m["health_status"] == "At-Risk" else 21)
        schedule_rows.append({
            "Machine ID": m["machine_id"],
            "Machine Name": m["machine_name"],
            "Priority": m["health_status"],
            "Health Score": m["health_score"],
            "Est. RUL (cycles)": m["predicted_rul"],
            "Last Maintenance": m["last_maintenance"],
            "Recommended Target Date": (last_dt + timedelta(days=30 if m["health_status"] == "Healthy" else offset_days)).strftime("%Y-%m-%d"),
        })
    st.dataframe(pd.DataFrame(schedule_rows), use_container_width=True, hide_index=True)


def view_alerts(fleet: dict, config: dict):
    """Render the Alerts view with severity filtering."""
    st.markdown("<div class='mx-section-title'>Active System Alerts</div>", unsafe_allow_html=True)
    sev_filter = st.selectbox("Filter Severity", ["All", "Critical", "Warning", "Healthy"])
    for m in fleet.values():
        for a in generate_alerts(
            m["machine_id"],
            m["machine_name"],
            m["failure_prob"],
            m["predicted_rul"],
            m["health_score"],
            config,
        ):
            if sev_filter != "All" and a["severity"] != sev_filter:
                continue
            badge = "mx-badge-critical" if a["severity"] == "Critical" else ("mx-badge-atrisk" if a["severity"] == "Warning" else "mx-badge-healthy")
            st.markdown(
                f"<div class='mx-card' style='margin-bottom:10px;'>"
                f"<span class='mx-badge {badge}'>{a['severity']}</span> "
                f"<strong>{a['machine_id']} ({a['machine_name']}) — {a['title']}</strong><br>"
                f"<span class='mx-muted'>{a['recommendation']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


def view_reports(fleet: dict, config: dict):
    """Render the Reports view with model evaluation metrics and CSV fleet export."""
    st.markdown("<div class='mx-section-title'>Fleet Health & Model Evaluation Report</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Model 1 — MLP (AI4I 2020) Metrics**")
        st.json(config.get("mlp", {}).get("metrics") or {"note": "Train in Colab to populate test metrics."})
    with c2:
        st.markdown("**Model 2 — LSTM (C-MAPSS FD001) Metrics**")
        st.json(config.get("lstm", {}).get("metrics") or {"note": "Train in Colab to populate test metrics."})

    export_df = pd.DataFrame([
        {
            "Machine ID": m["machine_id"],
            "Machine Name": m["machine_name"],
            "Condition": m["condition"],
            "Health Status": m["health_status"],
            "Health Score": m["health_score"],
            "Failure Probability": m["failure_prob"],
            "Predicted RUL": m["predicted_rul"],
        }
        for m in fleet.values()
    ])
    st.download_button(
        "Download Fleet Report (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="maintenx_fleet_report.csv",
        mime="text/csv",
    )


def view_settings(config: dict):
    """Render the Settings view showing active thresholds from model_config.json."""
    st.markdown("<div class='mx-section-title'>Threshold & Inference Configuration</div>", unsafe_allow_html=True)
    st.markdown("<div class='mx-muted'>Active configuration loaded from <code>config/model_config.json</code>.</div>", unsafe_allow_html=True)
    st.json(config.get("thresholds", {}))


# ==============================================================================
# 10. MAIN APPLICATION ENTRYPOINT
# ==============================================================================
def main():
    """Initialize configuration, models, and fleet state, then route to the selected view."""
    inject_dark_premium_css()
    config = load_config()
    if not config:
        st.error("Configuration file `config/model_config.json` not found.")
        return

    mlp_model, lstm_model, model_status = load_trained_models(config)
    init_fleet_state(config, mlp_model, lstm_model)

    page = render_sidebar(model_status)
    render_top_header(st.session_state["fleet"], config)
    render_missing_models_banner(model_status)

    fleet = st.session_state["fleet"]
    if page == "Dashboard":
        view_dashboard(fleet, config, mlp_model, lstm_model)
    elif page == "Machines":
        view_machines(fleet, config, mlp_model, lstm_model)
    elif page == "Predictions":
        view_predictions(fleet, config, mlp_model, lstm_model)
    elif page == "Maintenance":
        view_maintenance(fleet)
    elif page == "Alerts":
        view_alerts(fleet, config)
    elif page == "Reports":
        view_reports(fleet, config)
    elif page == "Settings":
        view_settings(config)


if __name__ == "__main__":
    main()
