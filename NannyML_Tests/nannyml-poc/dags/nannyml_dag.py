from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Projektordner nannyml-poc in sys.path aufnehmen, damit nannyml_job importierbar ist
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _execute_nannyml_job() -> str:
    from nannyml_job import run_nannyml_job

    output_file = PROJECT_ROOT / "outputs" / "nannyml_report.md"
    written_path = run_nannyml_job(output_file=output_file)
    return str(written_path.resolve())


with DAG(
    dag_id="nannyml_drift_and_perf_poc",
    description="Führt den exemplarischen NannyML Drift- & DLE-Job aus und schreibt den Markdown-Report.",
    start_date=datetime(2026, 12, 14, tzinfo=timezone.utc),
    schedule=None,  # Manuell über Airflow-UI, CLI oder aus dem Notebook triggerbar
    catchup=False,
    tags=["nannyml", "drift", "dle", "poc", "metric_report"],
) as dag:
    run_nannyml_task = PythonOperator(
        task_id="run_nannyml_drift_and_dle_report",
        python_callable=_execute_nannyml_job,
    )