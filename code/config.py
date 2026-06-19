import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TICKETS_DIR = BASE_DIR / "support_tickets"

# Corpus paths
CORPUS_PATHS = {
    "HackerRank": DATA_DIR / "hackerrank",
    "Claude": DATA_DIR / "claude",
    "Visa": DATA_DIR / "visa"
}

# Output path
OUTPUT_CSV = TICKETS_DIR / "output.csv"
SAMPLE_CSV = TICKETS_DIR / "sample_support_tickets.csv"
INPUT_CSV = TICKETS_DIR / "support_tickets.csv"
LOG_FILE = BASE_DIR / "log.txt"

# Model info
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Valid fields mapping
VALID_STATUS = ["replied", "escalated"]
VALID_REQUEST_TYPES = ["product_issue", "feature_request", "bug", "invalid"]
VALID_RISK_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


