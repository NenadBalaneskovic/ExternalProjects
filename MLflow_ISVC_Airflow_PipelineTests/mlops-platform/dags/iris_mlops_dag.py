"""End-to-End MLOps-DAG: train -> register -> promote -> reload.
ML-Code laeuft im separaten venv (/home/airflow/mlenv); Daten zwischen Tasks per XCom
(letzte stdout-Zeile des Skripts)."""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PY = "/home/airflow/mlenv/bin/python"
SCRIPTS = "/opt/airflow/scripts"

default_args = {"retries": 2, "retry_delay": timedelta(seconds=20)}

with DAG(
    dag_id="iris_mlops_end_to_end",
    start_date=datetime(2024, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args=default_args,
    tags=["mlops", "iris"],
) as dag:

    train = BashOperator(
        task_id="train_model",
        bash_command=f"{PY} {SCRIPTS}/train_model.py",
    )
    register = BashOperator(
        task_id="register_model",
        bash_command=f"{PY} {SCRIPTS}/register_model.py "
                     "{{ ti.xcom_pull(task_ids='train_model') }}",
    )
    promote = BashOperator(
        task_id="promote_model",
        bash_command=f"{PY} {SCRIPTS}/promote_model.py "
                     "{{ ti.xcom_pull(task_ids='register_model') }}",
    )
    reload_server = BashOperator(
        task_id="reload_model_server",
        bash_command=f"{PY} {SCRIPTS}/reload_server.py",
    )

    train >> register >> promote >> reload_server
