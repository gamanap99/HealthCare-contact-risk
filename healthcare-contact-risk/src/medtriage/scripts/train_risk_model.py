from ..models.risk import RiskModel, save_risk
from ..config import settings
import os

if __name__ == "__main__":
    os.makedirs(settings.model_dir, exist_ok=True)
    model = RiskModel.train_demo()
    save_risk(model)
    print("Saved risk model.")
