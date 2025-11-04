from pydantic import BaseModel
import os

class Settings(BaseModel):
    data_root: str = os.getenv("DATA_ROOT", "./data")
    model_dir: str = os.getenv("MODEL_DIR", "./model_artifacts")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    api_key: str = os.getenv("API_KEY", "dev-local")

settings = Settings()
