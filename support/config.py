"""Chooses the LLM provider and the storage backend from environment variables."""
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from .store import RedisStore, SqliteStore

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# provider: (base URL, API key variable, default model)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "gemini": (None, "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
    "openai": (None, "OPENAI_API_KEY", None),
}


def make_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider not in PROVIDERS:
        raise RuntimeError("LLM_PROVIDER must be groq, gemini or openai")
    base_url, key_var, default = PROVIDERS[provider]
    model = os.getenv("LLM_MODEL") or default
    if not os.getenv(key_var) or not model:
        raise RuntimeError(f"Set {key_var}" + ("" if default else " and LLM_MODEL"))
    if provider == "gemini":
        # Google's own class keeps the "thought signature" Gemini needs after a tool call;
        # the OpenAI-compatible route drops it and the request is rejected.
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, google_api_key=os.environ[key_var], timeout=45)
    return ChatOpenAI(model=model, base_url=base_url, api_key=os.environ[key_var], timeout=45)


def make_storage():
    """Returns (business store, LangGraph checkpointer)."""
    url = os.getenv("REDIS_URL")
    if url:
        from langgraph.checkpoint.redis import RedisSaver

        saver = RedisSaver(redis_url=url)
        saver.setup()  # creates the search indexes (needs Redis 8 or Redis Stack)
        return RedisStore(url), saver
    if os.getenv("VERCEL"):
        raise RuntimeError("Set REDIS_URL: SQLite files do not persist on Vercel")
    from langgraph.checkpoint.sqlite import SqliteSaver

    folder = ROOT / "data"
    saver = SqliteSaver(sqlite3.connect(folder / "checkpoints.sqlite", check_same_thread=False))
    return SqliteStore(folder / "support.sqlite"), saver
