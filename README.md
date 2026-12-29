# MaintenX AI — Predictive Maintenance & Machine Health Monitoring System

**MaintenX AI** is a software-based deep learning predictive maintenance and machine health monitoring system. It combines two PyTorch neural networks with a derived health scoring and alert engine inside an interactive **Dark Premium** Streamlit dashboard.

> **Disclaimer:** This is a simulation-based software project using benchmark datasets and simulated telemetry. No physical sensors or industrial hardware are connected.

---

## 1. Project Overview & Objectives

Unplanned industrial equipment failures cause costly downtime and safety risks. MaintenX AI addresses this by providing a unified diagnostics dashboard with the following objectives:

- **Binary Failure Prediction:** Estimate real-time machine failure probability from instantaneous operating parameters using a Multilayer Perceptron (`FailureMLP`).
- **Remaining Useful Life (RUL) Estimation:** Forecast remaining operating cycles from multi-sensor degradation sequences using a Long Short-Term Memory network (`RULLSTM`).
- **Derived Health Scoring & Alerting:** Combine both model outputs into a normalized **0–100 Machine Health Score** (`Healthy`, `At-Risk`, `Critical`) with actionable maintenance recommendations.
- **Interactive Telemetry Simulation:** Simulate machine operating profiles (`Normal`, `Gradually Deteriorating`, `High-Risk`, `Critical`) and test individual or fleet-level predictions.

---

## 2. System Architecture & Workflow

```text
+-------------------------------------------------------------------+
|                   Google Colab Training Pipeline                  |
|                (MaintenX_AI_Complete_Training.ipynb)              |
|                                                                   |
|  AI4I 2020 Dataset  ---> StandardScaler + One-Hot ---> FailureMLP |
|  NASA C-MAPSS FD001 ---> MinMaxScaler + 30-step   ---> RULLSTM    |
|                          Sliding Windows                          |
+-------------------------------------------------------------------+
                 |                                 |
                 v                                 v
      models/mlp_model.pth              models/lstm_model.pth
      config/model_config.json (scalers, thresholds, metrics)
                 |                                 |
                 +----------------+----------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|               Local Streamlit Dashboard (app.py)                  |
|                                                                   |
|  1. Load config/model_config.json & CPU-mapped PyTorch weights    |
|     (Falls back to labelled Demonstration Mode if weights absent) |
|  2. Simulate / accept sensor snapshots & 30-cycle sequences       |
|  3. Run independent MLP & LSTM inference                          |
|  4. Compute Derived Health Score (0-100) & Alert Engine           |
|  5. Render 7-page Dark Premium monitoring UI (Plotly + Streamlit) |
+-------------------------------------------------------------------+
```

### Derived Health Score Formula
The rule-based health score (kept separate from raw model outputs) is computed in `compute_health_score()` as:

```text
Health Score = 100 * (0.55 * (1 - failure_prob) + 0.45 * clip(predicted_rul / rul_cap, 0, 1))
```

- **Healthy:** `Health Score >= 70.0`
- **At-Risk:** `40.0 <= Health Score < 70.0`
- **Critical:** `Health Score < 40.0`

---

## 3. Model Descriptions

### Model 1 — `FailureMLP` (Failure Classification)
- **Architecture:** Feedforward MLP (`input_dim=8` -> `64` -> `32` -> `16` -> `output_dim=1` logit) with `BatchNorm1d`, `ReLU`, and `Dropout(0.2)` between hidden layers.
- **Inference Output:** Applies `sigmoid` to output logits to produce failure probability in `[0, 1]`, with binary decision threshold `0.5`.
- **Recorded Test Metrics (`config/model_config.json`):**
  - Accuracy: `0.9020`
  - Precision: `0.2447`
  - Recall: `0.9020`
  - F1-Score: `0.3849`
  - ROC-AUC: `0.9713`

### Model 2 — `RULLSTM` (Remaining Useful Life Regression)
- **Architecture:** 2-layer `nn.LSTM` (`input_dim=17`, `hidden_dim=64`, `num_layers=2`, `dropout=0.2`, `batch_first=True`) followed by a fully connected head (`64` -> `32` -> `ReLU` -> `Dropout(0.2)` -> `1`).
- **Sequence Window:** Uses the last `30` operating cycles (`sequence_length=30`) and caps target RUL at `125` cycles (`rul_cap=125`).
- **Recorded Test Metrics (`config/model_config.json`):**
  - MAE: `9.77` cycles
  - RMSE: `13.95` cycles

---

## 4. Dataset Information & Preprocessing Summary

| Model | Dataset | Key Features | Preprocessing Summary |
| :--- | :--- | :--- | :--- |
| **FailureMLP** | **AI4I 2020 Predictive Maintenance** (`ai4i2020.csv`) | 5 numerical (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) + 3 one-hot `Type` categories (`H`, `L`, `M`) | Deduplicated; dropped IDs (`UDI`, `Product ID`) and target leakage columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`); stratified split; `StandardScaler` fit on training split only. |
| **RULLSTM** | **NASA C-MAPSS FD001** (`CMAPSSData.zip`) | 17 non-constant features (`op_setting_1`, `op_setting_2`, and 15 active sensors) | Engine-ID 80/20 train/validation split to prevent sequence leakage; RUL capped at `125` cycles; `MinMaxScaler` fit on training engines; 30-step sliding windows. |

---

## 5. Project Folder Structure

```text
MaintenX_AI/
├── app.py                              # Single-file Streamlit dashboard & inference engine
├── MaintenX_AI_Complete_Training.ipynb # End-to-end Google Colab training & export notebook
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation & setup guide
├── CHANGELOG.md                        # Development history & version log
├── .gitignore                          # Git exclusion rules
├── assets/
│   └── logo.png                        # Dashboard sidebar logo
├── config/
│   └── model_config.json               # Scaler parameters, thresholds, architectures & metrics
├── models/
│   ├── mlp_model.pth                   # Trained FailureMLP PyTorch weights
│   └── lstm_model.pth                  # Trained RULLSTM PyTorch weights
└── Docs/
    ├── MaintenX_AI PBL Report.pdf      # Project report
    ├── MaintenX_AI PBL Presentation.pptx # Project presentation
    ├── README.md                       # Reference documentation
    └── requirements.txt                # Reference dependency list
```

---

## 6. Software & Dependency Requirements

- **Operating System:** Windows 10/11 (or Linux/macOS with Python 3.10+)
- **Python:** Python 3.10 or 3.11+ (verified on Python `3.11.9`)
- **Core Packages (`requirements.txt`):**
  - `streamlit>=1.32.0`
  - `torch>=2.1.0`
  - `numpy>=1.24.0`
  - `pandas>=2.0.0`
  - `plotly>=5.18.0`
  - `Pillow>=10.0.0`

---

## 7. Windows Setup & Installation

Open **PowerShell** or **Command Prompt** inside the `MaintenX_AI/` directory:

### 1. Create a Virtual Environment
```powershell
python -m venv .venv
```

### 2. Activate the Virtual Environment
- **PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)*
- **Command Prompt (`cmd.exe`):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

---

## 8. Model Files & Configuration Requirements

The dashboard expects the following files to be present relative to the project root:
- `models/mlp_model.pth`
- `models/lstm_model.pth`
- `config/model_config.json`

Both `.pth` files are included in `models/` and are loaded on CPU (`map_location="cpu"`). If you retrain in Google Colab using `MaintenX_AI_Complete_Training.ipynb`, replace **all three files** together from the same training run so architectures and scaler parameters stay synchronized.

---

## 9. Launching the Dashboard

With your virtual environment activated inside `MaintenX_AI/`, run:

```powershell
python -m streamlit run app.py
```

- **Local Dashboard URL:** [http://localhost:8501](http://localhost:8501)
- **Pages Included:** `Dashboard`, `Machines`, `Predictions`, `Maintenance`, `Alerts`, `Reports`, and `Settings`.

---

## 10. Demonstration Mode

If `models/mlp_model.pth` or `models/lstm_model.pth` is missing (or PyTorch cannot be loaded), `app.py` does **not** crash or fabricate live model outputs:
- A prominent **Demonstration Mode Active** banner is displayed at the top of the dashboard.
- The sidebar inference badge switches from `Live PyTorch Models` to `Demo Mode (Weights Missing)`.
- Fallback heuristic estimates are used solely to keep UI charts, tables, and workflows interactive for demonstration purposes.

---

## 11. Known Limitations

- **Simulated Sensor Readings:** Fleet telemetry (`MX-101` through `MX-108`) is generated by `simulate_sensor_step()` using configured parameter ranges rather than live PLC/SCADA feeds.
- **No Physical Hardware Integration:** This is a software-only academic/PBL prototype; no physical sensors, edge gateways, or industrial actuators are connected.
- **C-MAPSS FD001 Scope:** The LSTM model is trained specifically on the `FD001` subset (single operating condition, single fault mode) with a 30-cycle sequence window.
- **CPU Inference:** Local inference is configured for CPU (`map_location="cpu"`) and is intended for single-machine/small-fleet interactive diagnostics rather than high-throughput streaming.
