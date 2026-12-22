# Transaction Risk Platform

Scores bank payments for money-laundering risk: Spark and Iceberg for data,
XGBoost for the model, Airflow for the daily pipeline, and a FastAPI service
on Docker and Kubernetes. Trained and tested on the synthetic IBM AML dataset,
so results describe that simulator, not real-world fraud.

## Setup

Needs Python 3.12 and Java 17 (CI uses 17; Java 21 has also worked locally).
On a Mac, XGBoost also needs OpenMP: `brew install libomp`.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    python -m pytest

The first run downloads the Iceberg jar, so it needs internet access.

## Run

    python -m riskplatform.make_sample
    python -m riskplatform.ingest data/raw/sample.csv --warehouse data/sample-warehouse
    python -m riskplatform.features --warehouse data/sample-warehouse

The sample is fake and only checks that the pipeline runs. For real work,
download `HI-Small_Trans.csv` from "IBM Transactions for Anti Money Laundering"
on Kaggle into `data/raw/` and run the same two steps on it without
`--warehouse`, so fake and real rows never mix.

## Benchmark: pandas vs. Spark

Time to compute the three window count features (`sent_count_1h`,
`sent_count_24h`, `received_count_24h`) on the earliest N transactions.
Both read the same Parquet file. Median of 3 runs, on a MacBook (Apple
Silicon, 8 cores, 8 GB RAM), Spark in local mode:

| rows | pandas (s) | Spark (s) | same answers |
|---:|---:|---:|:---:|
| 100,000 | 3.3 | 0.3 | yes |
| 1,000,000 | 15.5 | 1.2 | yes |
| 5,078,345 | 23.7 | 8.3 | yes |

The pandas version uses `groupby().rolling()`, the usual way to write this.
Its cost depends a lot on how many accounts there are, not only on rows.

    python -m riskplatform.benchmark --rows 100000 1000000 5078345

## Model results

    python -m riskplatform.dataset
    python -m riskplatform.train

Labels are synthetic (IBM AML simulator), so these numbers say how well the
models find this simulator's laundering, not real-world fraud.

Rows after 2022-09-10 are dropped (1,108 rows, mostly laundering, so a
model could learn the date). The rest is split by time: train Sept 1-6,
validation Sept 6-8, test Sept 8-10. Test has 1,015,418 payments, 1,143 of
them laundering, so random guessing scores 0.0011.

| model | val PR-AUC | test PR-AUC | test precision in top 1,000 |
|---|---:|---:|---:|
| baseline: laundering rate of the payment format | 0.007 | 0.007 | 0.007 |
| Isolation Forest (no labels) | 0.002 | 0.002 | 0.002 |
| XGBoost | 0.406 | 0.382 | 0.420 |
| XGBoost + account embeddings | 0.312 | 0.267 | 0.317 |
| ensemble (0.8 XGBoost, 0.2 with embeddings) | 0.410 | 0.390 | 0.429 |

- Isolation Forest is barely above random: this simulator's laundering does
  not look unusual without labels.
- Embeddings hurt, most likely by memorizing training-period accounts.
- The ensemble passed the "beats XGBoost on validation" rule by 0.004, which
  is within noise, and XGBoost's early stopping used the same validation
  data. The API serves plain XGBoost.

## Daily pipeline (Airflow)

`dags/risk_pipeline.py` runs once per day: ingest that day's file, rebuild
features, check quality. Failed tasks retry twice, waiting longer each time;
the quality check never retries, since bad data does not fix itself.
Re-running a day replaces its rows, so backfills are safe.

Airflow gets its own virtual environment so its pinned libraries never
clash with Spark or PyTorch. Its tasks call the project's `.venv`.

    python -m riskplatform.split_days data/raw/HI-Small_Trans.csv   # data/landing/YYYY-MM-DD.csv

    python3.12 -m venv .venv-airflow
    .venv-airflow/bin/pip install "apache-airflow==3.4.1" \
      --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.1/constraints-3.12.txt
    export PATH=$PWD/.venv-airflow/bin:$PATH AIRFLOW_HOME=$PWD/airflow-home \
      AIRFLOW__CORE__DAGS_FOLDER=$PWD/dags AIRFLOW__CORE__LOAD_EXAMPLES=False

    airflow dags test risk_pipeline 2022-09-01          # one run, no scheduler
    airflow standalone                                   # scheduler + UI on :8080
    airflow dags unpause risk_pipeline
    airflow backfill create --dag-id risk_pipeline \
      --from-date 2022-09-01 --to-date 2022-09-02 --reprocess-behavior completed

The pipeline writes to `warehouse-daily/`, separate from the full load in
`warehouse/`. A backfill of Sept 1-2 that re-ran Sept 1 left exactly
1,869,370 rows (1,114,921 + 754,449), with no duplicates.

## Scoring API

`POST /score` takes one payment's features and returns a score from 0 to 1,
whether it passes the alert threshold, and the features that raised the
score most. `GET /health` reports the model version (a hash of the model
file). The model in `models/` is the XGBoost from the results above; after
retraining, copy `data/model/xgboost*.json` there.

    uvicorn riskplatform.api:main --factory --port 8000     # docs at /docs
    curl -X POST localhost:8000/score -H 'content-type: application/json' \
      -d @tests/example_payment.json

The image holds only the API, the model, XGBoost (CPU build) and pandas: no
Spark, PyTorch or scikit-learn.

    docker build -t risk-api:dev .
    docker run -p 8000:8000 risk-api:dev

Local Kubernetes with kind (two replicas, health probes, settings in a
ConfigMap):

    kind create cluster --name risk
    kind load docker-image risk-api:dev --name risk
    kubectl apply -f k8s/api.yaml
    kubectl port-forward service/risk-api 8080:80

On a Mac, Docker can run in Colima (`brew install colima docker kind
kubectl`, then `colima start --cpu 4 --memory 4`).

GitHub Actions (`.github/workflows/ci.yml`) runs the tests, checks the DAG,
builds and smoke-tests the image, deploys it to a throwaway kind cluster,
and on `main` publishes it to the GitHub container registry.

## Alerts service (Java, Spring Boot)

`alerts-service/` receives payments, asks the scoring API for a score, and
stores an alert for each flagged payment so analysts can review it.

| endpoint | what it does |
|---|---|
| `POST /payments` | score one payment; returns the score, reasons and `alert_id` if flagged |
| `GET /alerts?status=OPEN` | list alerts, highest score first |
| `GET /alerts/{id}` | one alert |
| `PATCH /alerts/{id}` | review: `{"status": "CONFIRMED" or "DISMISSED", "note": "..."}` |

Sending the same payment twice returns the same alert. If the scoring API is
down, the service answers 503 instead of hanging. Alerts are kept in an
in-memory H2 database, so they are lost on restart; a real deployment would
use PostgreSQL.

    cd alerts-service
    ./mvnw test                                     # 8 tests, with a fake scoring API
    SCORING_URL=http://localhost:8000 ./mvnw spring-boot:run   # port 8080

On Kubernetes it finds the scoring API by its Service name, `risk-api`:

    docker build -t alerts-service:dev alerts-service
    kind load docker-image alerts-service:dev --name risk
    kubectl apply -f k8s/alerts.yaml

## Drift monitoring

`riskplatform.drift` compares each day with normal data using the Population
Stability Index (PSI) on every feature, the amount, the payment format and
the model's scores. Under 0.1 is stable, 0.1-0.25 worth watching, over 0.25
drift. In Airflow, `check_drift` is the last task and fails on drift, so a
red run is the alert; the day's data is already loaded by then.

    python -m riskplatform.drift reference    # from training days since Sept 2
    python -m riskplatform.drift check        # every day; or give dates

What it found on the real data:

| days | worst PSI | why |
|---|---:|---|
| Sept 1 | 3.87 (payment format) | simulator warm-up: all 481,056 "Reinvestment" payments happen this day, and 37% of receivers are new |
| Sept 2-10 | 0.07-0.40 | normal days; the Sunday (Sept 4) has fewer payments, so 24-hour counts run low |
| Sept 11-18 | 8.59 (payment format) | the 1,108 late rows: all ACH, 59% laundering |

Because Sept 1 looks nothing like a normal day, the reference uses training
days from Sept 2 on.

## Roadmap

Core

- [x] 1. Ingest and validate into Iceberg, safe to re-run
- [x] 2. Per-account features in Spark, using past data only; pandas vs. Spark benchmark
- [x] 3. Models: time-based split, PR-AUC, compared against a simple baseline
  - Isolation Forest (scikit-learn) for unsupervised anomaly scores
  - XGBoost for classification, with SHAP reasons for each flag
  - Account embeddings from the transaction graph (PyTorch)
  - Ensemble of the above, kept only if it beats XGBoost alone
- [x] 4. Airflow DAG with retries and backfills
- [x] 5. FastAPI scoring service, Docker, Kubernetes, GitHub Actions CI/CD
- [x] 6. Drift monitoring and alerts

Extensions

- [x] 7. Java Spring Boot alerts API that calls the scoring service
- [ ] 8. Neo4j account graph, with queries for circular money flows
- [ ] 9. LLM investigator: calls tools for scores, history and graph queries,
      and returns a structured JSON report
