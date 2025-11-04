from fastapi import FastAPI
from ..data_models import (
    ClassifyRequest, ClassifyResponse,
    RiskRequest, RiskResponse,
    ClassifyRiskRequest, ClassifyRiskResponse
)
from ..models.intent import load_intent, IntentModel, save_intent
from ..models.risk import load_risk, RiskModel, engineer_features
from ..nlp.text import batch_sentiment
from ..config import settings
import os

app = FastAPI(title="Healthcare Contact Risk & Triage", version="0.1.0")

intent_model = None
risk_model = None

@app.on_event("startup")
def _load_models():
    global intent_model, risk_model
    ipath = os.path.join(settings.model_dir, "intent_lr.joblib")
    rpath = os.path.join(settings.model_dir, "risk_gb.joblib")
    os.makedirs(settings.model_dir, exist_ok=True)
    if os.path.exists(ipath):
        intent_model = load_intent(ipath)
    else:
        intent_model = IntentModel.train_demo()
        save_intent(intent_model, ipath)
    if os.path.exists(rpath):
        risk_model = load_risk(rpath)
    else:
        risk_model = RiskModel.train_demo()
        from ..models.risk import save_risk as _save_risk
        _save_risk(risk_model, rpath)

@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    intents = intent_model.predict(req.transcripts)
    sentiments = batch_sentiment(req.transcripts)
    return ClassifyResponse(intents=intents, sentiments=sentiments)

@app.post("/risk", response_model=RiskResponse)
def risk(req: RiskRequest):
    score = risk_model.predict_proba(req.features)
    return RiskResponse(risk_score=score)

@app.post("/classify_and_risk", response_model=ClassifyRiskResponse)
def classify_and_risk(req: ClassifyRiskRequest):
    intents = intent_model.predict(req.transcripts)
    sentiments = batch_sentiment(req.transcripts)
    feats = engineer_features(intents, sentiments)
    score = risk_model.predict_proba(feats)
    return ClassifyRiskResponse(intents=intents, sentiments=sentiments, risk_score=score)
