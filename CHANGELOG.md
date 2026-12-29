# Changelog

All notable changes and development milestones for **MaintenX AI** are documented in this file.

## [1.1.0] - 2026-12-29 (Submission Readiness & Repository Audit)
### Added
- Root `README.md` with complete Windows setup, architecture, dataset, model, and Demonstration Mode documentation.
- Root `requirements.txt` matching verified runtime dependencies.
- Root `CHANGELOG.md` documenting project development history.
- `.gitignore` configured for Python, virtual environments, VS Code, Streamlit, cache files, credentials, and raw dataset archives.
- Initialized local Git repository with structured project tracking.

### Changed
- Added comprehensive docstrings to `app.py` documenting `compute_health_score()`, `generate_alerts()`, chart helpers, UI rendering helpers, and all 7 page views.
- Removed unused `model_status` parameter from `view_reports()` in `app.py` without altering application behavior or model logic.

### Verified
- Confirmed CPU loading (`map_location="cpu"`) and live inference for `models/mlp_model.pth` and `models/lstm_model.pth`.
- Confirmed Demonstration Mode fallback when model weights are absent.
- Verified `python -m streamlit run app.py` launches cleanly on `http://localhost:8501`.

---

## [1.0.0] - 2026-12-28 (Core Implementation, Training & Dashboard)
### Added
- **Model Training Pipeline (`MaintenX_AI_Complete_Training.ipynb`):**
  - Leakage-free preprocessing for AI4I 2020 (`StandardScaler`, one-hot `Type`, removal of `UDI`, `Product ID`, and failure-mode leakage columns `TWF`, `HDF`, `PWF`, `OSF`, `RNF`).
  - Preprocessing for NASA C-MAPSS FD001 (engine-level 80/20 split, `RUL_CAP = 125`, `MinMaxScaler`, 30-step sliding windows over 17 non-constant features).
  - Implemented and trained `FailureMLP` (ROC-AUC `0.9713`, Recall `0.9020`) and `RULLSTM` (MAE `9.77` cycles, RMSE `13.95` cycles).
  - Exported `models/mlp_model.pth`, `models/lstm_model.pth`, and `config/model_config.json`.
- **Streamlit Dashboard (`app.py`):**
  - Single-file Dark Premium industrial UI (charcoal/graphite surfaces with amber/gold accents) and `assets/logo.png` branding.
  - Integrated dual-model CPU inference (`FailureMLP` + `RULLSTM`) with Windows DLL path handling for PyTorch.
  - Derived rule-based Machine Health Score (`0–100`) and configurable alert engine (`Normal`, `Warning`, `Critical`).
  - Seven interactive views: `Dashboard`, `Machines` (telemetry simulator & maintenance reset), `Predictions` (dual-model sandbox), `Maintenance`, `Alerts`, `Reports` (CSV export), and `Settings`.
  - Graceful Demonstration Mode fallback when `.pth` weights are unavailable.
- **Project Deliverables (`Docs/`):**
  - Added PBL Report (`Docs/MaintenX_AI PBL Report.pdf`), Presentation (`Docs/MaintenX_AI PBL Presentation.pptx`), reference `Docs/README.md`, and `Docs/requirements.txt`.

---

## [0.1.0] - 2026-11-13 (Project Proposal)
### Added
- Initial project proposal (`Proposal & Datasets/ANN&DL_PBL-Proposal.pdf`) defining the dual-model predictive maintenance architecture using AI4I 2020 and NASA C-MAPSS datasets.
