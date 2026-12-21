# Scoring API image: the trained model plus the code needed to serve it.
FROM python:3.12-slim

# XGBoost needs the OpenMP runtime on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Install libraries first: this layer is reused until requirements change.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY models/ models/
# The alert threshold comes from models/threshold.json unless ALERT_THRESHOLD is set.
ENV PYTHONPATH=/app/src MODEL_DIR=/app/models

# Do not run the server as root.
RUN useradd --create-home --uid 10001 app
USER 10001

EXPOSE 8000
CMD ["uvicorn", "riskplatform.api:main", "--factory", "--host", "0.0.0.0", "--port", "8000"]
