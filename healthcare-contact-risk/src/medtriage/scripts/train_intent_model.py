from ..models.intent import IntentModel, save_intent
from ..config import settings
import os

if __name__ == "__main__":
    os.makedirs(settings.model_dir, exist_ok=True)
    model = IntentModel.train_demo()
    save_intent(model)
    print("Saved intent model.")
