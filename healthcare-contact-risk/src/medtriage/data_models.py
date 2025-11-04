from pydantic import BaseModel
from typing import List, Dict

class ClassifyRequest(BaseModel):
    transcripts: List[str]

class ClassifyResponse(BaseModel):
    intents: List[str]
    sentiments: List[float]

class RiskRequest(BaseModel):
    features: Dict[str, float]

class RiskResponse(BaseModel):
    risk_score: float

class ClassifyRiskRequest(BaseModel):
    transcripts: List[str]

class ClassifyRiskResponse(BaseModel):
    intents: List[str]
    sentiments: List[float]
    risk_score: float
