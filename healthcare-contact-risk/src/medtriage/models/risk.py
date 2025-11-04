import os
from dataclasses import dataclass
from typing import List, Dict
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from joblib import dump, load
from ..nlp.text import batch_sentiment
from ..config import settings

RISK_MODEL_PATH = os.path.join(settings.model_dir, "risk_gb.joblib")
INTENT_ORDER = ["billing","claim_status","coverage","appeal_escalation","other"]

def engineer_features(intents: List[str], sentiments: List[float]) -> Dict[str, float]:
    # Simple interpretable features
    feats = {f"intent_{k}": 0.0 for k in INTENT_ORDER}
    for it in intents:
        if it in feats:
            feats[f"intent_{it}"] += 1.0
    feats["sentiment_avg"] = float(sum(sentiments)/max(1,len(sentiments)))
    feats["num_msgs"] = float(len(intents))
    return feats

def vectorize(feats: Dict[str, float]) -> np.ndarray:
    cols = [f"intent_{k}" for k in INTENT_ORDER] + ["sentiment_avg","num_msgs"]
    return np.array([[feats.get(c,0.0) for c in cols]], dtype=float)

@dataclass
class RiskModel:
    pipe: Pipeline

    @staticmethod
    def train_demo():
        # Tiny synthetic dataset
        X = np.array([
            # billing-heavy negative
            [2,0,0,0,0, -0.4, 2],
            # claim status neutral
            [0,2,0,0,0, 0.0, 2],
            # appeal escalations negative
            [0,0,0,2,0, -0.6, 2],
            # coverage questions positive
            [0,0,2,0,0, 0.3, 2],
            # other mixed
            [0,0,0,0,2, 0.1, 2],
        ], dtype=float)
        y = np.array([1,0,1,0,0])  # 1 = high escalation risk
        pipe = Pipeline([("scaler", StandardScaler()), ("gb", GradientBoostingClassifier())])
        pipe.fit(X,y)
        return RiskModel(pipe)

    def predict_proba(self, feats: Dict[str, float]) -> float:
        X = vectorize(feats)
        return float(self.pipe.predict_proba(X)[0,1])

def save_risk(model: RiskModel, path: str = RISK_MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump(model.pipe, path)

def load_risk(path: str = RISK_MODEL_PATH) -> RiskModel:
    pipe = load(path)
    return RiskModel(pipe)
