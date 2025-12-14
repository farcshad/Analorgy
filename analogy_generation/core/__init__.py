"""Core utilities for analogy generation."""
from .csv_utils import safe_upsert_rows, ensure_canonical_cols
from .csv_lookup import lookup_existing_fields
from .json_utils import (
    _extract_json_block,
    _parse_with_fallback,
    _maybe_save_raw,
)
from .model_utils import get_model_instance, get_model_name, ModelType
from .column_mapping import (
    get_column_map,
    get_column_name,
    get_required_columns,
    extract_row_data,
    build_output_row,
)
from .config import (
    CANONICAL_COLS,
    DEBUG_SAVE_RAW,
    DEBUG_DIR,
    get_config,
    set_config,
)

__all__ = [
    "safe_upsert_rows",
    "ensure_canonical_cols",
    "lookup_existing_fields",
    "_extract_json_block",
    "_parse_with_fallback",
    "_maybe_save_raw",
    "get_model_instance",
    "get_model_name",
    "ModelType",
    "get_column_map",
    "get_column_name",
    "get_required_columns",
    "extract_row_data",
    "build_output_row",
    "CANONICAL_COLS",
    "DEBUG_SAVE_RAW",
    "DEBUG_DIR",
    "get_config",
    "set_config",
]

