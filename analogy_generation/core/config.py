"""Configuration and constants for analogy generation."""
import os
from typing import Dict, Any, Optional

# Canonical column order (will be extended by methods)
CANONICAL_COLS = [
    "question_uid",
    "generator_model",
    "created_at",
    "High-level domain",
    "Subdomain",
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
    "choices",
    "pag_concepts_json",
    "pag_analogy_text",
    "sag_concept",
    "sag_analogy_text",
    "hint_text",
    "mcsag_concepts_json",
    "mcsag_analogies_text",
    "lsag_concept",
    "lsag_analogy_text",
]

# Debug settings
DEBUG_SAVE_RAW = bool(int(os.environ.get("PAG_DEBUG_SAVE_RAW", "0")))
DEBUG_DIR = "./gpqa_raw_logs"
if DEBUG_SAVE_RAW:
    os.makedirs(DEBUG_DIR, exist_ok=True)

# Global configuration storage
_config: Dict[str, Any] = {}


def get_config(key: str, default: Any = None) -> Any:
    """Get a configuration value."""
    return _config.get(key, default)


def set_config(key: str, value: Any) -> None:
    """Set a configuration value."""
    _config[key] = value


def require_config(keys: list[str]) -> None:
    """Check that required config keys are set."""
    missing = [k for k in keys if k not in _config]
    if missing:
        raise RuntimeError(f"Missing required configuration: {missing}")

