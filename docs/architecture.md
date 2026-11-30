# Architecture Notes

## Layers

1. **Generation layer** — `src/data/generate_synthetic.py` creates all raw artifacts deterministically.
2. **Acquisition layer** — `src/data/loaders.py` and `src/api/mock_api.py` normalize CSV, Excel, JSON, SQLite and REST responses into DataFrames.
3. **Quality layer** — inspection, cleaning, schema validation, outlier flags and version manifests.
4. **Insight layer** — EDA summaries, static Matplotlib/Seaborn charts and the interactive Plotly dashboard.
5. **AI layer** — customer-level feature table, balancing, `ColumnTransformer`, selection experiments, MLflow tracking and joblib export.
6. **Operations layer** — Dask demo, PySpark notes, logging runner, tests and PDF report builder.

## Data flow contract

Every stage writes to one of four folders:

- `data/raw/` — immutable generated inputs.
- `data/interim/` — validation and diagnostic outputs.
- `data/processed/` — versioned clean and feature tables.
- `reports/` / `dashboards/` / `models/` — evidence, visuals and deployable artifacts.

## Leakage boundary

The cutoff date is the boundary between features and label. Any column whose value is only known after the cutoff (`outcome_orders`, `outcome_spend`, `future_order_flag`) is excluded from the model matrix. SMOTE, imputation, scaling and encoding live inside the fitted pipeline, so they learn only from the training split.
