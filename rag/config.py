"""Configuration lue dans l'environnement (fichier .env facultatif)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CORPUS_DIR = ROOT / os.getenv("CORPUS_DIR", "corpus_X")
INDEX_DIR = ROOT / os.getenv("INDEX_DIR", ".index")
LINKS_FILE = ROOT / "data" / "links.json"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" ou "openai"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

TOP_K = int(os.getenv("TOP_K", "6"))
# Valeur prudente, non calibrée : à ajuster avec les scores réels de votre modèle.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.35"))
