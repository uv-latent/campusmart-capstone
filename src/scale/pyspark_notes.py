"""Write a short PySpark/production note for the final session."""
from __future__ import annotations

from pathlib import Path
from typing import Dict


def write_pyspark_notes(config: Dict, reports_dir: str | Path) -> str:
    path = Path(reports_dir) / "pyspark_production_notes.md"
    path.write_text(
        """# PySpark and Production Pipeline Notes (Session 45)

The Dask demo shows the same pandas-style API working on a larger generated file.
For cluster-scale data, the same logic maps to PySpark:

```python
from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("CampusMart").getOrCreate()
df = spark.read.csv("data/raw/traffic_hourly_large.csv", header=True, inferSchema=True)
df.groupBy("store_id").sum("revenue").show()
```

## Differences from the notebook workflow

| Notebook | Production |
|---|---|
| Run by hand | Scheduled (cron/Airflow) |
| Print statements | Structured logging |
| Silent failures | Alerts and retries |
| Local files | Data lake / warehouse |
| Manual validation | Schema checks on every batch |

`scripts/run_pipeline.py` is the production-style entry point: deterministic seed,
explicit logging, validation gates, versioned outputs and a serialized pipeline.
""",
        encoding="utf-8",
    )
    return str(path)
