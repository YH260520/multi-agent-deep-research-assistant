"""全局配置：环境变量读取与常量定义。"""

import os

from dotenv import load_dotenv

load_dotenv()

# --- LLM ---
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# --- Tavily ---
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# --- PostgreSQL ---
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "research_memory")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")

# --- Chroma ---
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME", "research_memory_vectors"
)

# --- Embedding ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_BASE_URL = os.getenv(
    "EMBEDDING_BASE_URL", ""
)

# --- Memory ---
MEMORY_SIMILARITY_THRESHOLD = float(
    os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.75")
)

# --- Critic 循环上限 ---
MAX_CRITIC_ITERATIONS = 2

# --- LangSmith ---
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
