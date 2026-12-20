# Transaction Risk Platform

Flags suspicious accounts in financial transactions, using Spark and Iceberg.

## Setup

Needs Python 3.10-3.12 and Java 11 or 17.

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

## Roadmap

Core

- [ ] 1. Ingest and validate into Iceberg, safe to re-run (written, Iceberg write not yet tested)
- [ ] 2. Per-account features in Spark, using past data only; pandas vs. Spark benchmark
- [ ] 3. Models: time-based split, PR-AUC, compared against a simple baseline
  - Isolation Forest (scikit-learn) for unsupervised anomaly scores
  - XGBoost on Spark for classification
  - Account embeddings from the transaction graph (PyTorch)
  - Ensemble of the above, kept only if it beats XGBoost alone
- [ ] 4. Airflow DAG with retries and backfills
- [ ] 5. FastAPI scoring service, Docker, Kubernetes, GitHub Actions CI/CD
- [ ] 6. Drift monitoring and alerts

Extensions

- [ ] 7. Java Spring Boot alerts API that calls the scoring service
- [ ] 8. Neo4j account graph, with queries for circular money flows
- [ ] 9. LLM investigator: calls tools for scores, history and graph queries,
      and returns a structured JSON report
