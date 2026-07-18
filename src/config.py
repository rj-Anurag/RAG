import os
from dotenv import load_dotenv

load_dotenv()  # reads the .env file and loads it into os.environ

GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]  # raises a clear error if missing
CHAT_MODEL = "gemini-flash-latest"   # was: "gemini-2.5-flash" — auto-tracks the current GA Flash model
EMBEDDING_MODEL = "gemini-embedding-2-preview"   # was: "models/embedding-001"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
DATA_DIR = "data"
PERSIST_DIR = "chroma_db"

RETRIEVAL_K = 4