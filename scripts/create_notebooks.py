"""Generate the eight execution-ready capstone notebooks."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def write(name: str, cells: list[dict]) -> None:
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NB_DIR / name).write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def bootstrap() -> str:
    return """
import sys
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
from src.config import load_config
cfg = load_config()
print('Project root:', ROOT)
"""


write("01_acquisition_unit1.ipynb", [
    md("# 01 — Data Acquisition (Unit 1, Sessions 1–4)\nAll data is synthetic and generated locally."),
    code(bootstrap()),
    code("from src.data.generate_synthetic import generate_all\nfiles = generate_all(cfg)\nfiles"),
    code("from src.data.loaders import load_all_sources, fetch_api_customers\nsources = load_all_sources(cfg, try_api=False)\n{k: getattr(v, 'shape', 'dict') for k, v in sources.items()}"),
    code("# Session 3: local REST API with status-code check and query parameters\napi = fetch_api_customers(cfg['api']['base_url'], cfg['paths']['raw_abs'] / 'api_customers.json')\nprint(api.attrs['source'])\napi.head()"),
    code("# Session 4: SQL filtering\nsources['orders_sql'].head()"),
    md("**Takeaway:** five different source types become the same pandas table shape, which is the foundation of the rest of the workflow."),
])

write("02_cleaning_validation_unit1.ipynb", [
    md("# 02 — Inspection, Cleaning, Validation and Outliers (Sessions 5–12)"),
    code(bootstrap()),
    code("from src.data.loaders import load_all_sources\nfrom src.data.cleaning import clean_all\nfrom src.data.validation import validate_all\nraw = load_all_sources(cfg, try_api=False)\nframes, log = clean_all(raw, cfg)\nlog"),
    code("frames['customers'].head(); frames['orders'].shape; frames['daily_traffic'].shape"),
    code("report = validate_all(frames)\nreport['all_passed'], [c for d in report['datasets'] for c in d['checks'] if not c['passed']]"),
    code("from src.eda.profiling import build_profile\nbuild_profile(frames, cfg['paths']['reports_abs'] / 'profile.html')"),
    code("from src.data.versioning import create_manifest\nmanifest = create_manifest(log['processed_paths'].values(), cfg['project']['seed'], cfg['project']['version'])\nlen(manifest['files'])"),
])

write("03_eda_visualization_unit2.ipynb", [
    md("# 03 — EDA and Static Visualization (Sessions 13–16, 18)\nQuestions first, charts second."),
    code(bootstrap()),
    code("from src.data.loaders import load_all_sources\nfrom src.data.cleaning import clean_all\nfrom src.eda.analysis import run_eda\nframes, _ = clean_all(load_all_sources(cfg, try_api=False), cfg)\neda = run_eda(frames, cfg['paths']['reports_abs'])\neda['takeaways']"),
    code("from src.viz.static_plots import generate_all_static\npaths = generate_all_static(frames, cfg['paths']['dashboards_abs'])\npaths"),
    code("from IPython.display import Image, display\ndisplay(Image(paths['time_series']))"),
    md("**Takeaway:** the line chart confirms trend and seasonality; the heatmap shows which numeric variables actually move together."),
])

write("04_dashboard_storytelling.ipynb", [
    md("# 04 — Interactive Dashboard and Ethics (Sessions 17–24)"),
    code(bootstrap()),
    code("from src.data.loaders import load_all_sources\nfrom src.data.cleaning import clean_all\nfrom src.viz.dashboard import build_dashboard\nframes, _ = clean_all(load_all_sources(cfg, try_api=False), cfg)\nresult = build_dashboard(frames, cfg['paths']['dashboards_abs'] / 'campusmart_dashboard.html')\nresult['takeaways']"),
    code("from IPython.display import HTML, display\ndisplay(HTML('<iframe src=\"../dashboards/campusmart_dashboard.html\" width=\"100%\" height=\"900\"></iframe>'))"),
    code("from src.viz.ethics_checks import audit_ethics\naudit_ethics(['age', 'campus_zone'], frames['daily_traffic'], takeaway_count=4)"),
    md("**BI mapping:** Power BI/Tableau slicers correspond to Plotly legend filters; drag-and-drop fields correspond to `px.bar(x=..., y=...)`."),
])

write("05_feature_engineering_unit3.ipynb", [
    md("# 05 — Feature Engineering (Sessions 25–35)"),
    code(bootstrap()),
    code("from src.data.loaders import load_all_sources\nfrom src.data.cleaning import clean_all\nfrom src.features.build_features import build_customer_modelling_table, engineer_features, manual_encode\nframes, _ = clean_all(load_all_sources(cfg, try_api=False), cfg)\ntable, meta = build_customer_modelling_table(frames['orders'], frames['customers'], cfg)\nmeta"),
    code("engineered, artifacts = engineer_features(table, frames['daily_traffic'], str(cfg['paths']['reports_abs']))\nengineered[['total_spend_log', 'total_spend_boxcox', 'signup_month', 'store_visitors_rolling3']].head()"),
    code("manual_encode(engineered).filter(like='campus_zone').head()"),
    code("from src.features.text_features import bag_of_words, tfidf_features\nmatrix, vocab = bag_of_words(engineered['review_text'].fillna(''))\ntfidf_matrix, tfidf = tfidf_features(engineered['review_text'].fillna(''), vocabulary_path=str(cfg['paths']['reports_abs'] / 'tfidf_vocabulary.json'))\nprint('BoW:', matrix.shape, 'TF-IDF:', tfidf_matrix.shape)\nvocab[:10]"),
    code("from src.features.balance import balance_classes\nX = engineered[['order_count', 'total_spend_log', 'avg_rating']]\ny = engineered['is_high_value_next_30d']\nfor method in ['oversample', 'undersample', 'smote']:\n    _, _, info = balance_classes(X, y, method=method)\n    print(method, info)"),
    md("Session 34: pixels can be treated as features. A CNN would learn them automatically; audio can become a spectrogram."),
    code("from src.features.multimedia_demo import run_multimedia_demo\nrun_multimedia_demo(cfg['paths']['reports_abs'], cfg['project']['seed'])"),
])

write("06_selection_pipeline_unit4.ipynb", [
    md("# 06 — Feature Selection, Pipelines and Serialization (Sessions 36–43)"),
    code(bootstrap()),
    code("import pandas as pd, json\nfrom src.models.train import build_modelling_data\nfrom src.data.loaders import load_all_sources\nfrom src.data.cleaning import clean_all\nframes, _ = clean_all(load_all_sources(cfg, try_api=False), cfg)\nX, y, meta = build_modelling_data(frames, cfg, cfg['paths']['reports_abs'])\nX.shape, y.mean()"),
    code("from src.models.feature_selection import filter_selection, rfe_selection, embedded_selection, pca_projection, tsne_projection\nprint(filter_selection(X.assign(is_high_value_next_30d=y))['variance_kept'][:8])\nprint(rfe_selection(X, y, 8)['selected'])\nprint(list(embedded_selection(X, y)['importances'].items())[:5])"),
    code("components, pca_meta = pca_projection(X, 2)\nproj, tsne_meta = tsne_projection(X)\npca_meta, tsne_meta"),
    code("from src.models.pipelines import make_pipeline, make_preprocessor\nfrom sklearn.linear_model import LogisticRegression\nprep = make_preprocessor(meta['numeric_features'], meta['categorical_features'])\npipe = make_pipeline(prep, LogisticRegression(solver='liblinear', max_iter=5000))\npipe.fit(X, y)\npipe.score(X, y)"),
    code("import joblib\njoblib.dump(pipe, cfg['paths']['models_abs'] / 'notebook_pipeline_demo.joblib')\nprint('Saved demo pipeline')"),
])

write("07_mlflow_tracking.ipynb", [
    md("# 07 — Experiment Tracking (Session 44)"),
    code(bootstrap()),
    code("from src.tracking.mlflow_utils import setup_mlflow\nprint('MLflow available:', setup_mlflow(cfg))"),
    code("import mlflow\nruns = mlflow.search_runs(experiment_names=[cfg['tracking']['experiment_name']])\nruns[['params.model', 'metrics.f1', 'metrics.roc_auc']].sort_values('metrics.f1', ascending=False)"),
    code("import pandas as pd\npd.read_csv(cfg['paths']['reports_abs'] / 'experiments.csv')"),
    md("Open the UI with `mlflow ui --backend-store-uri sqlite:///mlflow.db` to compare runs visually."),
])

write("08_scalability_production.ipynb", [
    md("# 08 — Scalability and Production Workflow (Session 45)"),
    code(bootstrap()),
    code("from src.scale.dask_demo import run_dask_demo\nfrom src.scale.pyspark_notes import write_pyspark_notes\nresult = run_dask_demo(cfg, cfg['paths']['reports_abs'])\nresult"),
    code("from pathlib import Path\nprint(Path(cfg['paths']['reports_abs']) / 'pyspark_production_notes.md')"),
    code("import json\nsummary = json.loads((cfg['paths']['reports_abs'] / 'pipeline_summary.json').read_text())\nsummary['best_model'], summary['best_metrics']"),
    md("**Production checklist:** deterministic seed, validation gate, structured logging, versioned outputs, serialized pipeline, tracked experiments and scheduled execution via `scripts/run_pipeline.py`."),
])

print(f"Wrote {len(list(NB_DIR.glob('*.ipynb')))} notebooks to {NB_DIR}")
