# Session-to-Evidence Mapping (S1–S45)

This matrix shows exactly where every class session is demonstrated in the capstone repository.

| Session | Topic | Evidence in repository |
|---|---|---|
| S1 | Modern data pipelines / GIGO | `README.md`, `docs/CAPSTONE_REPORT.md`, `scripts/run_pipeline.py` |
| S2 | Data sources | `src/data/loaders.py`, `data/raw/` (CSV, XLSX, JSON, DB) |
| S3 | REST APIs | `src/api/mock_api.py`, `src/data/loaders.py::fetch_api_customers`, Notebook 01 |
| S4 | Pandas + SQL | `src/data/loaders.py::load_sql`, generated `campusmart.db` |
| S5 | Dataset inspection | `src/data/cleaning.py`, `src/eda/profiling.py`, Notebook 02 |
| S6 | Missing/duplicates/text | `src/data/cleaning.py`, `reports/cleaning_log.json` |
| S7 | Validation/schema | `src/data/validation.py`, `reports/validation_report.json` |
| S8 | Outliers IQR/z-score | `src/data/outliers.py`, outlier columns in processed CSVs |
| S9 | Transformation | `src/data/cleaning.py`, `src/features/build_features.py` |
| S10 | Automated EDA | `src/eda/profiling.py`, `reports/profile.html` |
| S11 | Versioning/reproducibility | `src/data/versioning.py`, `reports/data_manifest.json`, seed 42 |
| S12 | Unit 1 lab | Notebooks 01–02, `scripts/run_pipeline.py` stages generate/load/clean/validate |
| S13 | EDA introduction | `src/eda/analysis.py` question list, Notebook 03 |
| S14 | Uni/bi/multivariate | `src/eda/analysis.py`, `reports/eda_summary.json` |
| S15 | Histogram/box/scatter | `src/viz/static_plots.py`, `dashboards/static/01–03` |
| S16 | Matplotlib/Seaborn | `src/viz/static_plots.py` styling, all PNG exports |
| S17 | Plotly dashboards | `src/viz/dashboard.py`, `dashboards/campusmart_dashboard.html` |
| S18 | Time series | `src/eda/analysis.py::time_series_summary`, `dashboards/static/05` |
| S19 | Data storytelling | Finding-led titles and captions in `dashboards/campusmart_dashboard.html` |
| S20 | Dashboard design | KPI cards, 2×2 layout, 5-second rule in `src/viz/dashboard.py` |
| S21 | Bias/leakage/ethics | `src/viz/ethics_checks.py`, `reports/ethics_audit.json` |
| S22 | Power BI/Tableau concepts | `docs/session_mapping.md` notes + `docs/architecture.md` comparison |
| S23 | Unit 2 lab | Notebook 04, exported dashboard HTML and PNGs |
| S24 | Revision Units 1–2 | `tests/test_pipeline.py`, validation gate in `scripts/run_pipeline.py` |
| S25 | Feature engineering basics | `src/features/build_features.py`, Notebook 05 |
| S26 | Categorical encoding | `src/features/build_features.py::manual_encode`, ordinal tier map |
| S27 | Scaling | `src/models/pipelines.py` StandardScaler path |
| S28 | Log/Box-Cox | `src/features/build_features.py::engineer_features`, `reports/feature_artifacts.json` |
| S29 | Datetime features | signup year/month/weekday/weekend features |
| S30 | Lag/rolling features | traffic lag-1, rolling 3/7 features joined at signup |
| S31 | Text features | `src/features/text_features.py`, `reports/tfidf_vocabulary.json` (Notebook 05) |
| S32 | Imbalanced data | `src/features/balance.py`, SMOTE inside training pipelines |
| S33 | sklearn pipelines | `src/models/pipelines.py`, serialized full pipeline |
| S34 | Image/multimedia | `src/features/multimedia_demo.py`, `reports/multimedia_features.json`, `reports/synthetic_thumbnail.png`, Notebook 05 |
| S35 | Unit 3 lab | Notebook 05, `data/processed/customer_features_v1.0_seed42.csv` |
| S36 | Feature selection basics | `src/models/feature_selection.py`, Notebook 06 |
| S37 | Filter methods | `filter_selection()` in `reports/feature_selection.json` |
| S38 | Wrapper RFE | `rfe_selection()` in `reports/feature_selection.json` |
| S39 | Embedded importance | `embedded_selection()` in `reports/feature_selection.json` |
| S40 | PCA | `pca_projection()` explained variance in `reports/feature_selection.json` |
| S41 | t-SNE/UMAP | `tsne_projection()` with fallback, Notebook 06 |
| S42 | Pipeline + ColumnTransformer | `src/models/pipelines.py`, Notebook 06 |
| S43 | Serialization | `models/campusmart_high_value_pipeline.joblib`, `src/models/predict.py` |
| S44 | MLflow tracking | `src/tracking/mlflow_utils.py`, `reports/experiments.csv`, `mlflow.db` (SQLite backend) |
| S45 | Dask/PySpark/production | `src/scale/dask_demo.py`, `src/scale/pyspark_notes.py`, `scripts/run_pipeline.py` |

## BI-tool concept note (Session 22)

| BI concept | Power BI / Tableau | Capstone equivalent |
|---|---|---|
| Connect to data | Get Data button | `src/data/loaders.py` |
| Drag field to axis | Drag `revenue` to Y | `px.bar(... y="revenue")` |
| Slicer | On-screen filter | Plotly legend toggles / `query()` filters |
| Publish | Cloud workspace | `dashboards/campusmart_dashboard.html` |
| Refresh | Scheduled gateway | `scripts/run_pipeline.py` entry point |
