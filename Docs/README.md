# MaintenX AI — Predictive Maintenance & Machine Health Monitoring System

## 1. Project Introduction
**MaintenX AI** is a software-based deep learning predictive maintenance and machine health monitoring system. It combines two PyTorch neural networks with a derived health scoring and alert engine inside an interactive **Dark Premium** Streamlit dashboard:

- **Model 1 — MLP (`FailureMLP`):** Binary classification on the **AI4I 2020** dataset to predict machine failure probability and failure status.
- **Model 2 — LSTM (`RULLSTM`):** Sequence regression on the **NASA C-MAPSS (FD001)** dataset to estimate Remaining Useful Life (RUL) in operating cycles.

> **Note:** This is a simulation-based project; no physical sensors or hardware are required.

---

## 2. Project Features
- Dual-model predictive maintenance (failure classification + RUL estimation kept cleanly separate)
- Derived rule-based **Machine Health Score (0–100)** (`Healthy`, `At-Risk`, `Critical`)
- Configurable alert engine (`Normal machine operation`, `Elevated failure risk`, `Critical failure risk`, `Low remaining useful life`, `Maintenance recommended`, `Immediate inspection required`)
- Interactive **Sensor Simulator** supporting Normal, Gradually Deteriorating, High-Risk, and Critical operating conditions
- Graceful **Demonstration Mode** when trained `.pth` weights are not yet placed locally

---

## 3. Technologies Used
- **Deep Learning:** PyTorch (`FailureMLP`, `RULLSTM`)
- **Training Environment:** Google Colab (CPU compatible; optional GPU)
- **Dashboard & UI:** Streamlit, Plotly, Pillow
- **Data Processing:** NumPy, Pandas, Scikit-Learn (in Colab)

---

## 4. Exact Project Folder Structure
```text
MaintenX_AI/
│
├── MaintenX_AI_Complete_Training.ipynb
├── app.py
│
├── models/
│   ├── mlp_model.pth          (exported by you from Google Colab)
│   └── lstm_model.pth         (exported by you from Google Colab)
│
├── config/
│   └── model_config.json      (updated with Colab export)
│
├── assets/
│   └── logo.png
│
├── requirements.txt
└── README.md
```

---

## 5. Dataset Upload & Training Workflow (Google Colab)
1. Open [Google Colab](https://colab.research.google.com/) and upload `MaintenX_AI_Complete_Training.ipynb`.
2. Run **Section 1** to create the upload folders (`/content/data/ai4i/` and `/content/data/cmapss/`).
3. In the **Colab Files panel** (left sidebar):
   - Upload `ai4i2020.csv` into `/content/data/ai4i/`.
   - Upload `CMAPSSData.zip` into `/content/data/cmapss/`.
4. Run the remaining notebook cells from top to bottom (`Runtime -> Run all`).
   - The notebook validates your files, extracts `CMAPSSData.zip`, trains both **MLP** and **LSTM (FD001)**, evaluates them, runs end-to-end verification, and exports the deployment files.

---

## 6. Downloading & Placing Exported Model Files
After the notebook finishes, download these **3 files** from the Colab Files panel:
1. `/content/models/mlp_model.pth` -> save to `MaintenX_AI/models/mlp_model.pth`
2. `/content/models/lstm_model.pth` -> save to `MaintenX_AI/models/lstm_model.pth`
3. `/content/config/model_config.json` -> replace `MaintenX_AI/config/model_config.json`

---

## 7. Installing Dependencies on Windows (VS Code Terminal)
Open PowerShell or Command Prompt inside `MaintenX_AI/` and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use Command Prompt with `.venv\Scripts\activate.bat`.)*

---

## 8. Running the Streamlit Dashboard
With your virtual environment activated inside `MaintenX_AI/`, run:

```powershell
streamlit run app.py
```

Your browser will open automatically (typically at `http://localhost:8501`).
- **Before placing `.pth` files:** The dashboard displays a clear **Demonstration Mode** banner with simulated sample values.
- **After placing `.pth` files and `model_config.json`:** The sidebar switches to **Live PyTorch Models** and runs real inference.

---

## 9. Troubleshooting Common Errors
- **`Trained Model Weights Not Found` banner:** Make sure `mlp_model.pth` and `lstm_model.pth` are inside `MaintenX_AI/models/` with those exact filenames.
- **State dict / shape mismatch error:** Always copy **both** the `.pth` weights and the matching `config/model_config.json` from the same Colab training run.
- **`Missing AI4I 2020 CSV` / `Missing NASA C-MAPSS ZIP` in Colab:** Double-check that the files were uploaded into `/content/data/ai4i/` and `/content/data/cmapss/` (not just `/content/`).
- **`streamlit` command not found:** Ensure your `.venv` is activated before running `streamlit run app.py`.
