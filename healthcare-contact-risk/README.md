# Healthcare Contact Risk & Triage (NLP + Risk Prediction)

An end-to-end ML pipeline that ingests call-center transcripts, extracts intents/sentiment, and predicts **escalation risk**.  
Designed to align with experience in **Python, NLP, sklearn, Spark, Airflow, AWS/GCP**, and dashboarding.

> ⚠️ For demo only — synthetic data, no PHI. Suitable for GitHub portfolios and interviews.

## Architecture
- **Data**: JSONL transcripts with labels (synthetic).
- **NLP**: TF‑IDF + Logistic Regression for intent classification; VADER sentiment.
- **Risk Model**: GradientBoosting on engineered features (text + aggregate counts).
- **Batch**: Spark job to aggregate per-customer features (PySpark).
- **Orchestration**: Airflow DAG template to run Spark → train → evaluate → deploy.
- **Serving**: FastAPI with `/classify`, `/risk`, and `/classify_and_risk` endpoints.
- **CI**: pytest for unit and HTTP tests.
- **Docker**: Build runnable API container.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Train models
python -m medtriage.scripts.train_intent_model
python -m medtriage.scripts.train_risk_model

# Run API
uvicorn medtriage.service.api:app --reload
```

### Example curl
```bash
curl -s -X POST http://localhost:8000/classify_and_risk   -H "Content-Type: application/json"   -d '{"transcripts":["member upset about claim denial; supervisor mentioned; long wait times"]}' | jq
```

## Project Layout
```
src/medtriage/
  config.py                # settings
  data_models.py           # Pydantic schemas
  nlp/text.py              # clean, tokenize, sentiment
  models/intent.py         # TF-IDF + LR classifier
  models/risk.py           # features + risk model
  service/api.py           # FastAPI app
  scripts/train_intent_model.py
  scripts/train_risk_model.py
  scripts/infer_batch.py
spark/feature_job.py       # PySpark aggregation job
airflow/dags/contact_risk_dag.py   # DAG template
tests/...
docker/Dockerfile
docker-compose.yml
```

## Resume Alignment
- **NLP & ML**: Logistic Regression, Random Forest/GB, Naive Bayes, SVM-friendly data prep.
- **Big Data**: PySpark job for feature aggregation over transcripts.
- **Cloud-ready**: Configurable env vars for AWS S3/GCP GCS paths; runs locally by default.
- **Visualization**: Notebook-ready outputs (CSV/JSON) usable in Tableau/Power BI.

## Notes
- Replace synthetic data with your own (de-identified).
- For SageMaker/Vertex AI, add jobs that call the training scripts in `scripts/`.
- See `airflow/dags/contact_risk_dag.py` for an end-to-end orchestration template.
