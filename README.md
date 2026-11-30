# CampusMart — AI-Ready Data Engineering & Visualization Capstone

**Course:** AML001 · Data Handling, Visualization & Feature Engineering  
**Author:** Utkarsh Verma · Roll Number: 2601060046  
**GitHub profile:** https://github.com/uv-latent  
**Coverage:** all 45 sessions across Units 1–4  
**Data policy:** 100% synthetic data generated locally — no real customer, student or transaction data  
**Deliverables:** scripts, 8 notebooks, sample data, dashboards, exported model, tests, PDF report, Git history

---

## 1. Business problem

CampusMart is a fictional campus online store. Its managers need to:

1. understand revenue trend, weekly seasonality, campaign effect and category mix;
2. identify customers likely to become **high-value repeat buyers** in the next 30 days;
3. receive a reusable, leakage-free, tracked ML pipeline that can score new customers.

The raw data is deliberately messy: nested API JSON, duplicates, inconsistent text, missing values, invalid prices/discounts, plausible-but-extreme outliers, an imbalanced target and one post-outcome column that must not be used as a feature.

---

## 2. Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python run_all.py
.\.venv\Scripts\python -m pytest -q
```

`run_all.py` performs: synthetic generation → multi-source loading → cleaning → schema validation → profiling → EDA → charts → dashboard → feature engineering → selection → 3 tracked model experiments → joblib export → Dask demo → PDF report.

Optional REST API demo (separate terminal):

```powershell
.\.venv\Scripts\python scripts\start_mock_api.py
```

Then run `notebooks/01_acquisition_unit1.ipynb`; the loader checks `status_code == 200` and flattens the nested response with `pd.json_normalize()`. If the server is not running, the notebook falls back to the saved JSON snapshot.

MLflow UI:

```powershell
.\.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 3. Repository map

| Path | Contents |
|---|---|
| `config/config.yaml` | seed, paths, dates, model and API settings |
| `src/data/` | synthetic generator, loaders, cleaning, validation, outliers, versioning |
| `src/api/mock_api.py` | local REST server (no external data) |
| `src/eda/` | EDA summaries and HTML profiling fallback |
| `src/viz/` | Matplotlib/Seaborn charts, Plotly dashboard, ethics audit |
| `src/features/` | customer table, encoding, scaling-safe transforms, dates, text, balancing |
| `src/models/` | pipelines, selection, training/MLflow, prediction |
| `src/tracking/` | MLflow helpers with CSV fallback |
| `src/scale/` | Dask demo and PySpark/production notes |
| `scripts/` | runner, mock API, notebook generator, PDF builder, screenshot generator, local Git helper |
| `notebooks/` | 8 ordered notebooks (01–08) |
| `data/raw|processed|interim/` | generated sample data and versioned outputs |
| `dashboards/` | interactive HTML dashboard, PNG charts and preview |
| `reports/` | validation, EDA, profiling, experiments, manifest, audit, metrics |
| `models/` | serialized best pipeline |
| `docs/` | PDF report, session mapping, architecture, data dictionary |
| `tests/` | pytest evidence checks |

---

## 4. Notebooks

1. `01_acquisition_unit1.ipynb` — CSV/Excel/JSON/SQL/REST acquisition.
2. `02_cleaning_validation_unit1.ipynb` — inspection, cleaning, validation, outliers, profiling.
3. `03_eda_visualization_unit2.ipynb` — uni/bi/multivariate EDA and static charts.
4. `04_dashboard_storytelling.ipynb` — interactive dashboard, storytelling, ethics.
5. `05_feature_engineering_unit3.ipynb` — encoding, scaling, dates, lag/rolling, text, SMOTE.
6. `06_selection_pipeline_unit4.ipynb` — filter/RFE/embedded/PCA/t-SNE, pipelines, joblib.
7. `07_mlflow_tracking.ipynb` — tracked runs and comparison.
8. `08_scalability_production.ipynb` — Dask, PySpark notes, production checklist.

---

## 5. Key results

After running the pipeline, see `reports/pipeline_summary.json` and `reports/experiments.csv`. The report `docs/CAPSTONE_REPORT.pdf` is regenerated with those numbers. Highlights:

- schema validation gate passes on all cleaned datasets;
- leakage column `future_order_flag` is detected and excluded;
- three MLflow runs compared by F1 and ROC-AUC;
- best full pipeline exported to `models/campusmart_high_value_pipeline.joblib`.

---

## 6. Evidence for all 45 sessions

See [`docs/session_mapping.md`](docs/session_mapping.md) for the complete S1–S45 matrix, and [`docs/CAPSTONE_REPORT.md`](docs/CAPSTONE_REPORT.md) / `docs/CAPSTONE_REPORT.pdf` for the full narrative.

---

## 7. Git history and GitHub push

The repository includes a real local Git history created with the pure-Python `dulwich` helper (the course machine did not have the Git CLI installed). Create a repository under the author profile `https://github.com/uv-latent` (suggested name: `campusmart-capstone`), then push from a machine with Git:

```bash
git remote add origin https://github.com/uv-latent/<your-repo>.git
git branch -M main
git push -u origin main
```

To add another commit locally without the Git CLI:

```bash
python -m pip install dulwich
python scripts/local_git_commit.py -m "docs: update report"
```

Do not commit `.venv/`, `mlruns/` or `__pycache__/`; these are already excluded by the helper and `.gitignore`.

---

## 8. Notes and limitations

- All findings are illustrative because the data is synthetic.
- The target definition is a synthetic spend threshold; replace it with a business-approved definition in production.
- `umap-learn` is optional; the code uses t-SNE with a documented fallback.
- `ydata-profiling` is optional; the profiler falls back to a pandas-generated HTML report.
