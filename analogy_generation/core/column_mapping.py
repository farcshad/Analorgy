"""Column mapping utilities for flexible dataset support."""
from typing import Dict, Optional, List
from .config import get_config


# Default GPQA column names
DEFAULT_COLUMN_MAP = {
    "question": "Question",
    "correct_answer": "Correct Answer",
    "incorrect_answer_1": "Incorrect Answer 1",
    "incorrect_answer_2": "Incorrect Answer 2",
    "incorrect_answer_3": "Incorrect Answer 3",
    "domain": "High-level domain",
    "subdomain": "Subdomain",
}


def get_column_map() -> Dict[str, str]:
    """
    Get the column mapping configuration.
    Returns a dict mapping logical names to actual column names.
    """
    custom_map = get_config("COLUMN_MAP", None)
    if custom_map:
        # Merge with defaults, custom takes precedence
        result = DEFAULT_COLUMN_MAP.copy()
        result.update(custom_map)
        return result
    return DEFAULT_COLUMN_MAP.copy()


def get_column_name(logical_name: str) -> str:
    """
    Get the actual column name for a logical name.
    
    Args:
        logical_name: One of: question, correct_answer, incorrect_answer_1, 
                     incorrect_answer_2, incorrect_answer_3, domain, subdomain
        
    Returns:
        The actual column name from the dataset
    """
    col_map = get_column_map()
    return col_map.get(logical_name, logical_name)


def get_required_columns() -> List[str]:
    """
    Get the list of required columns for the dataset.
    """
    col_map = get_column_map()
    return [
        col_map["question"],
        col_map["correct_answer"],
        col_map["incorrect_answer_1"],
        col_map["incorrect_answer_2"],
        col_map["incorrect_answer_3"],
    ]


def extract_row_data(row, col_map: Optional[Dict[str, str]] = None) -> Dict[str, any]:
    """
    Extract data from a row using the column mapping.
    Returns a dict with logical column names.
    """
    if col_map is None:
        col_map = get_column_map()
    
    return {
        "question": row.get(col_map["question"], ""),
        "correct_answer": row.get(col_map["correct_answer"], ""),
        "incorrect_answer_1": row.get(col_map["incorrect_answer_1"], ""),
        "incorrect_answer_2": row.get(col_map["incorrect_answer_2"], ""),
        "incorrect_answer_3": row.get(col_map["incorrect_answer_3"], ""),
        "domain": row.get(col_map.get("domain"), ""),
        "subdomain": row.get(col_map.get("subdomain"), ""),
        # Also preserve all original columns
        "_original_row": row.to_dict() if hasattr(row, "to_dict") else dict(row),
    }


def build_output_row(
    qid: str,
    model_name: str,
    src_row_data: Dict,
    col_map: Optional[Dict[str, str]] = None,
    **extra_fields
) -> Dict[str, any]:
    """
    Build an output row preserving original columns and adding generated fields.
    
    Args:
        qid: Question UID
        model_name: Model name string
        src_row_data: Data extracted from source row (from extract_row_data)
        col_map: Optional column map (uses config if None)
        **extra_fields: Additional fields to include (e.g., pag_concepts_json, etc.)
    """
    if col_map is None:
        col_map = get_column_map()
    
    from datetime import datetime
    
    row = {
        "question_uid": qid,
        "generator_model": model_name,
        "created_at": datetime.utcnow().isoformat(),
    }
    
    # Add original dataset columns (preserve original column names from mapping)
    if "domain" in col_map and col_map["domain"]:
        row[col_map["domain"]] = src_row_data.get("domain", "")
    if "subdomain" in col_map and col_map["subdomain"]:
        row[col_map["subdomain"]] = src_row_data.get("subdomain", "")
    
    row[col_map["question"]] = src_row_data.get("question", "")
    row[col_map["correct_answer"]] = src_row_data.get("correct_answer", "")
    row[col_map["incorrect_answer_1"]] = src_row_data.get("incorrect_answer_1", "")
    row[col_map["incorrect_answer_2"]] = src_row_data.get("incorrect_answer_2", "")
    row[col_map["incorrect_answer_3"]] = src_row_data.get("incorrect_answer_3", "")
    
    # Add all extra fields (like choices, pag_concepts_json, etc.)
    row.update(extra_fields)
    
    # Preserve any other original columns that aren't already in the row
    original = src_row_data.get("_original_row", {})
    for key, value in original.items():
        if key not in row:
            row[key] = value
    
    return row

