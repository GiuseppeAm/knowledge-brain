import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent

DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
INDEXES_DIR = DATA_DIR / "indexes"
SETTINGS_FILE = DATA_DIR / "settings.json"
CORPUS_INDEX_FILE = INDEXES_DIR / "corpus_index.json"
KNOWLEDGE_TREE_FILE = INDEXES_DIR / "knowledge_tree.json"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_DRIVE_FOLDER_ID = os.getenv("GOOGLE_DRIVE_FOLDER_ID", "")
GOOGLE_CREDENTIALS_PATH = os.getenv("GOOGLE_CREDENTIALS_PATH", "./credentials.json")
GOOGLE_TOKEN_PATH = os.getenv("GOOGLE_TOKEN_PATH", "./token.json")

GOOGLE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}

# --- Models (two roles: indexing vs retrieval) ---
TREE_MODEL      = "claude-sonnet-4-6"   # PageIndex tree building + summaries (high volume)
RETRIEVAL_MODEL = "claude-sonnet-4-6"   # R1-R4 reasoning (fewer, higher-stakes calls)

# --- Retrieval ---
TEMPERATURE  = 0.30
MAX_SECTIONS = 5     # max nodes selected in R2 tree search per document
MAX_DEPTH    = 3     # tree recursion depth in R2

# --- System prompt ---
SYSTEM_PROMPT = (
    "Sei un assistente esperto che risponde alle domande basandosi "
    "esclusivamente sui documenti forniti. Rispondi nella lingua della "
    "domanda. Cita sempre documento, sezione e pagina."
)

# --- PageIndex tree building ---
MAX_TOKENS_PER_NODE = 20000  # R3 extraction cap; also passed to PageIndex
MAX_PAGES_PER_NODE  = 10
TOC_CHECK_PAGES     = 20
ADD_NODE_SUMMARY    = True   # mandatory: enables tree-based reasoning in R2
ADD_DOC_DESCRIPTION = True   # mandatory: enables corpus navigation in R1

# --- Summary post-processing (summarize.py) ---
SUMMARY_CONCURRENCY = 4
SUMMARY_MAX_RETRIES = 6
SUMMARY_TEMPERATURE = 0

# --- Agentic RAG (Phase 2) ---
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
RAG_CHUNK_SIZE = 500        # target tokens per chunk
RAG_CHUNK_OVERLAP = 50      # overlap tokens between consecutive chunks
RAG_N_RESULTS = 5           # default number of results from vector search
RAG_MAX_ROUNDS = 3          # max agent loop iterations
RAG_CONFIDENCE_THRESHOLD = 0.50  # min cosine score to consider a chunk sufficient
RAG_MIN_CONFIDENT_CHUNKS = 2     # how many chunks above threshold trigger early stop
CHROMA_DB_PATH = "data/chroma"
