import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
CHROMA_DIR = DATA / "chroma"
PROFILES = DATA / "profiles"
GRAPH_FILE = DATA / "graph.json"
AUDIT_FILE = DATA / "audit.jsonl"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

CHUNK_WORDS = 180
CHUNK_OVERLAP = 40
TOP_K = 5

MIN_RETRIEVAL = 0.30   # best chunk must be at least this similar
SUPPORT_SIM = 0.50     # a sentence counts as supported above this
MIN_CONFIDENCE = 0.40  # below this the agent abstains

MAX_UPLOAD_MB = 20
MAX_PAGES = 200
LOG_QUESTIONS = os.getenv("LOG_QUESTIONS", "1") != "0"   # 0 = do not store question text
API_KEY = os.getenv("API_KEY", "")   # empty = API open (local use only)

for p in (UPLOADS, CHROMA_DIR, PROFILES):
    p.mkdir(parents=True, exist_ok=True)