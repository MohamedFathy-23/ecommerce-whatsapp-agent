"""Central configuration. All values come from environment variables / .env.

Values are read through functions (not frozen at import time) so tests and
the simulator can change them at runtime.
"""
import os

from dotenv import load_dotenv

load_dotenv()


def gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "").strip() or "gemini-2.5-flash"


def backend_base_url() -> str:
    return (os.getenv("BACKEND_BASE_URL", "").strip() or "http://127.0.0.1:8000").rstrip("/")


def request_timeout() -> float:
    try:
        return float(os.getenv("BACKEND_TIMEOUT", "10"))
    except ValueError:
        return 10.0


def store_currency() -> str:
    """Currency label shown next to prices (the backend stores bare numbers)."""
    return os.getenv("STORE_CURRENCY", "").strip() or "EGP"


def whatsapp_session_db() -> str:
    return os.getenv("WHATSAPP_SESSION_DB", "").strip() or "whatsapp_session.db"
