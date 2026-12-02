from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Projektordner drift-poc in sys.path aufnehmen, damit drift_job importierbar ist
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _execute_drift_job() -> str:
    from drift_job import run_drift_job

    output_file = PROJECT_ROOT / "outputs" / "drift_report.md"
    written_path = run_drift_job(output_file=output_file)
    return str(written_path.resolve())


with DAG(
    dag_id="evidentlyAI_data_drift_poc",
    description="Führt den exemplarischen Evidently Data-Drift-Job aus und schreibt den Markdown-Report.",
    start_date=datetime(2026, 12, 1),
    schedule=None,  # Manuell über Airflow-UI, CLI oder aus dem Notebook triggerbar
    catchup=False,
    tags=["evidently", "drift", "poc", "metric_report"],
) as dag:
    run_drift_task = PythonOperator(
        task_id="run_evidently_drift_report",
        python_callable=_execute_drift_job,
    )
