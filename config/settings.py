
"""Application defaults, with environment variables available for overrides."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_NAME = os.getenv("FORGEAI_MODEL", "qwen2.5:3b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv(
	"FORGEAI_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
try:
	OLLAMA_TIMEOUT_SECONDS = max(10.0, float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")))
except ValueError:
	OLLAMA_TIMEOUT_SECONDS = 120.0
PROJECT_NAME = "ForgeAI"
PROJECT_VERSION = "1.0.0"
DEBUG = os.getenv("FORGEAI_DEBUG", "false").lower() == "true"
