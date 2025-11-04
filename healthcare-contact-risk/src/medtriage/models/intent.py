import os
from dataclasses import dataclass
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from joblib import dump, load
from ..nlp.text import clean_text, batch_clean
from ..config import settings

INTENT_MODEL_PATH = os.path.join(settings.model_dir, "intent_lr.joblib")

INTENTS = ["billing", "claim_status", "coverage", "appeal_escalation", "other"]

@dataclass
class IntentModel:
    pipe: Pipeline

    @staticmethod
    def train_demo():
        # Tiny synthetic dataset
        X = [
            "why is my bill so high",
            "how much do i owe and copay",
            "was my claim denied",
            "status of my claim and eob",
            "is this service covered under my plan",
            "coverage for mri and surgery",
            "need to escalate appeal to supervisor",
            "want to speak to manager appeal process",
            "hello need help finding id card",
            "i have a new address update profile",
        ]
        y = [
            "billing","billing",
            "claim_status","claim_status",
            "coverage","coverage",
            "appeal_escalation","appeal_escalation",
            "other","other"
        ]
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1,2), min_df=1)),
            ("clf", LogisticRegression(max_iter=300))
        ])
        pipe.fit(X, y)
        return IntentModel(pipe)

    def predict(self, texts: List[str]) -> List[str]:
        return list(self.pipe.predict(batch_clean(texts)))

def save_intent(model: IntentModel, path: str = INTENT_MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump(model.pipe, path)

def load_intent(path: str = INTENT_MODEL_PATH) -> IntentModel:
    pipe = load(path)
    return IntentModel(pipe)
