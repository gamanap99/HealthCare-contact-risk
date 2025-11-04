import json, argparse
from ..models.intent import load_intent
from ..models.risk import engineer_features, load_risk
from ..nlp.text import batch_sentiment
from ..config import settings

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSONL with {'text': '...'} per line")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    texts = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])

    intent_model = load_intent()
    intents = intent_model.predict(texts)
    sentiments = batch_sentiment(texts)
    feats = engineer_features(intents, sentiments)
    risk_model = load_risk()
    score = risk_model.predict_proba(feats)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"intents": intents, "sentiments": sentiments, "features": feats, "risk_score": score}) + "\n")
    print(f"Wrote {args.out}")
