"""Checks the Airflow DAG. Runs only where Airflow is installed:

    .venv-airflow/bin/python -m pytest --noconftest tests/test_dag.py
"""

from pathlib import Path

import pytest


def test_dag_structure():
    pytest.importorskip("airflow")
    import importlib.util

    path = Path(__file__).parents[1] / "dags" / "risk_pipeline.py"
    spec = importlib.util.spec_from_file_location("risk_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)       # fails here if the DAG file is broken
    dag = module.dag
    assert dag.dag_id == "risk_pipeline"
    order = {t.task_id: {d.task_id for d in t.downstream_list} for t in dag.tasks}
    assert order == {
        "ingest": {"build_features"},
        "build_features": {"check_quality"},
        "check_quality": {"check_drift"},
        "check_drift": set(),
    }
    assert dag.max_active_runs == 1 and not dag.catchup
    assert dag.get_task("ingest").retries == 2
    assert dag.get_task("check_quality").retries == 0
    assert dag.get_task("check_drift").retries == 0
    assert "--fail" in dag.get_task("check_drift").bash_command
    assert "{{ ds }}.csv" in dag.get_task("ingest").bash_command
