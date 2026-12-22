"""Daily pipeline: load one day's file, rebuild features, check quality and drift.

Each run processes the file named for its logical date ({{ ds }}), for
example data/landing/2022-09-01.csv.

- Retries: a failed task runs again, waiting longer each time. That covers
  short problems, like a file that arrives a few minutes late.
- Backfills: re-running past days is safe, because ingest replaces a file's
  rows instead of adding them again. Runs go one at a time, because each
  rebuilds the whole features table.

Airflow lives in its own virtual environment; tasks call the project's own
Python, so the two never share libraries.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PROJECT = os.environ.get("RISK_PROJECT_DIR", str(Path(__file__).resolve().parents[1]))
WAREHOUSE = os.environ.get("RISK_WAREHOUSE", "warehouse-daily")
RUN = f"cd {PROJECT} && .venv/bin/python -m riskplatform"
DAY_FILE = "{{ ds }}.csv"

with DAG(
    dag_id="risk_pipeline",
    schedule="@daily",
    start_date=datetime(2022, 9, 1),
    catchup=False,            # past days run only when we ask for a backfill
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
        "retry_exponential_backoff": True,
        "execution_timeout": timedelta(minutes=30),
    },
    tags=["risk"],
) as dag:
    ingest = BashOperator(
        task_id="ingest",
        bash_command=f"{RUN}.ingest data/landing/{DAY_FILE} --warehouse {WAREHOUSE}",
    )
    features = BashOperator(
        task_id="build_features",
        bash_command=f"{RUN}.features --warehouse {WAREHOUSE}",
    )
    quality = BashOperator(
        task_id="check_quality",
        bash_command=f"{RUN}.quality {DAY_FILE} --warehouse {WAREHOUSE}",
        retries=0,            # bad data will not fix itself by retrying
    )
    # Last step: compare the day with normal data (PSI). A red task here is
    # the drift alert; it runs after the data is loaded, so nothing is lost.
    drift = BashOperator(
        task_id="check_drift",
        bash_command=f"{RUN}.drift check {{{{ ds }}}} --warehouse {WAREHOUSE} --fail",
        retries=0,
    )
    ingest >> features >> quality >> drift
