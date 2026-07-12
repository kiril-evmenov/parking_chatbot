import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
DOCS_DIR    = Path("./data/docs")
SQLITE_PATH = "./data/sql/parking.db"
CHROMA_DIR  = "./data/chroma_db"
MCP_SERVER_MODULE = "src.mcp_server"
CHECKPOINT_PATH = "./data/sql/checkpoints.sqlite"
CONFIRMED_RESERVATIONS_PATH = "./data/confirmed_reservations.txt"

# Embedding / chunking
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE      = 1000
CHUNK_OVERLAP   = 100

K = 5

# Azure OpenAI
API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME")
API_VERSION     = os.getenv("API_VERSION")

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")

ADMIN_GROUP_ID = os.getenv("TELEGRAM_ADMIN")