"""Column mapping utilities for flexible dataset support."""
from typing import Dict, Optional, List
import json
from .config import get_config


# Default column names - supports both old and new formats
DEFAULT_COLUMN_MAP = {
    "question": "question",
    "correct_answer": "correct answer",
    "options": "options",  # JSON array of all options
    "domain": "macro subject",
    "subdomain": "micro subject",
    # Legacy support for old format
    "legacy_question": "Question",
    "legacy_correct_answer": "Correct Answer",
    "legacy_incorrect_1": "Incorrect Answer 1",
    "legacy_incorrect_2": "Incorrect Answer 2",
    "legacy_incorrect_3": "Incorrect Answer 3",
    "legacy_domain": "High-level domain",
    "legacy_subdomain": "Subdomain",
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
    Supports both new format (options as JSON) and legacy format (separate incorrect answer columns).
    """
    col_map = get_column_map()
    # Check if using new format (options column) or legacy format
    if "options" in col_map and col_map["options"]:
        return [
            col_map["question"],
            col_map["correct_answer"],
            col_map["options"],
        ]
    else:
        # Legacy format
        return [
            col_map.get("legacy_question", col_map["question"]),
            col_map.get("legacy_correct_answer", col_map["correct_answer"]),
            col_map.get("legacy_incorrect_1", "Incorrect Answer 1"),
            col_map.get("legacy_incorrect_2", "Incorrect Answer 2"),
            col_map.get("legacy_incorrect_3", "Incorrect Answer 3"),
        ]


def parse_options_json(options_str: str) -> List[str]:
    """
    Parse options from JSON string or return empty list.
    Handles both JSON array strings and already-parsed lists.
    """
    if not options_str or (isinstance(options_str, str) and options_str.strip() == ""):
        return []
    
    # If already a list, return as is
    if isinstance(options_str, list):
        return options_str
    
    # Try to parse as JSON
    try:
        parsed = json.loads(options_str)
        if isinstance(parsed, list):
            return parsed
        return []
    except (json.JSONDecodeError, TypeError):
        # If parsing fails, try to extract from string representation
        try:
            # Handle cases where it might be a string representation of a list
            import ast
            parsed = ast.literal_eval(options_str)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass
        return []


def build_choices_from_row(row, col_map: Optional[Dict[str, str]] = None) -> str:
    """
    Build choices string from a row, supporting both new format (options JSON) and legacy format.
    This is a helper that can be used as a default build_choices function.
    
    Returns a pipe-separated string of all options.
    """
    if col_map is None:
        col_map = get_column_map()
    
    # Check if row has options column (new format)
    options_col = col_map.get("options", "")
    if options_col and hasattr(row, "index") and options_col in row.index:
        options_str = row.get(options_col, "")
        all_options = parse_options_json(options_str)
        if all_options:
            return " | ".join(all_options)
    
    # Check for legacy format
    legacy_correct = col_map.get("legacy_correct_answer", "Correct Answer")
    legacy_incorrect_1 = col_map.get("legacy_incorrect_1", "Incorrect Answer 1")
    legacy_incorrect_2 = col_map.get("legacy_incorrect_2", "Incorrect Answer 2")
    legacy_incorrect_3 = col_map.get("legacy_incorrect_3", "Incorrect Answer 3")
    
    if hasattr(row, "index"):
        # pandas Series
        if legacy_correct in row.index:
            choices = [
                row.get(legacy_correct, ""),
                row.get(legacy_incorrect_1, ""),
                row.get(legacy_incorrect_2, ""),
                row.get(legacy_incorrect_3, ""),
            ]
            # Filter out empty choices
            choices = [c for c in choices if c]
            return " | ".join(choices)
    
    # Try new format column names
    correct_col = col_map.get("correct_answer", "correct answer")
    if hasattr(row, "get"):
        options_str = row.get("options", row.get(col_map.get("options", "options"), ""))
        if options_str:
            all_options = parse_options_json(options_str)
            if all_options:
                return " | ".join(all_options)
    
    # Fallback: return empty or try to extract from row dict
    if isinstance(row, dict):
        if "options" in row:
            all_options = parse_options_json(row["options"])
            if all_options:
                return " | ".join(all_options)
        # Try legacy keys
        legacy_keys = ["Correct Answer", "correct answer", "Correct Answer"]
        for key in legacy_keys:
            if key in row:
                parts = [row.get(key, "")]
                for i in range(1, 4):
                    inc_key = f"Incorrect Answer {i}"
                    if inc_key in row:
                        parts.append(row[inc_key])
                parts = [p for p in parts if p]
                if parts:
                    return " | ".join(parts)
    
    return ""


def extract_row_data(row, col_map: Optional[Dict[str, str]] = None) -> Dict[str, any]:
    """
    Extract data from a row using the column mapping.
    Returns a dict with logical column names.
    Supports both new format (options as JSON) and legacy format.
    """
    if col_map is None:
        col_map = get_column_map()
    
    # Determine if using new format (options column) or legacy format
    options_col = col_map.get("options", "")
    has_options_col = options_col and options_col in row.index if hasattr(row, "index") else False
    
    if has_options_col:
        # New format: parse options JSON array
        options_str = row.get(options_col, "")
        all_options = parse_options_json(options_str)
        correct_answer = row.get(col_map["correct_answer"], "")
        
        # Separate correct answer from incorrect answers
        incorrect_answers = [opt for opt in all_options if opt != correct_answer]
        
        # Ensure we have at least 3 incorrect answers (pad with empty strings if needed)
        while len(incorrect_answers) < 3:
            incorrect_answers.append("")
        
        return {
            "question": row.get(col_map["question"], ""),
            "correct_answer": correct_answer,
            "incorrect_answer_1": incorrect_answers[0] if len(incorrect_answers) > 0 else "",
            "incorrect_answer_2": incorrect_answers[1] if len(incorrect_answers) > 1 else "",
            "incorrect_answer_3": incorrect_answers[2] if len(incorrect_answers) > 2 else "",
            "all_options": all_options,  # Store all options for flexible use
            "domain": row.get(col_map.get("domain", ""), ""),
            "subdomain": row.get(col_map.get("subdomain", ""), ""),
            # Also preserve all original columns
            "_original_row": row.to_dict() if hasattr(row, "to_dict") else dict(row),
        }
    else:
        # Legacy format: use separate incorrect answer columns
        legacy_question = col_map.get("legacy_question", col_map.get("question", "Question"))
        legacy_correct = col_map.get("legacy_correct_answer", col_map.get("correct_answer", "Correct Answer"))
        legacy_incorrect_1 = col_map.get("legacy_incorrect_1", "Incorrect Answer 1")
        legacy_incorrect_2 = col_map.get("legacy_incorrect_2", "Incorrect Answer 2")
        legacy_incorrect_3 = col_map.get("legacy_incorrect_3", "Incorrect Answer 3")
        legacy_domain = col_map.get("legacy_domain", col_map.get("domain", "High-level domain"))
        legacy_subdomain = col_map.get("legacy_subdomain", col_map.get("subdomain", "Subdomain"))
        
        return {
            "question": row.get(legacy_question, ""),
            "correct_answer": row.get(legacy_correct, ""),
            "incorrect_answer_1": row.get(legacy_incorrect_1, ""),
            "incorrect_answer_2": row.get(legacy_incorrect_2, ""),
            "incorrect_answer_3": row.get(legacy_incorrect_3, ""),
            "all_options": [],  # Not available in legacy format
            "domain": row.get(legacy_domain, ""),
            "subdomain": row.get(legacy_subdomain, ""),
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
        "generator_model": model_name,
        "created_at": datetime.utcnow().isoformat(),
    }
    
    # Determine format and preserve original column names
    original = src_row_data.get("_original_row", {})
    all_options = src_row_data.get("all_options", [])
    
    # If we have all_options, we're using new format - preserve ONLY new format columns
    if all_options:
        # Preserve original column names from the source data (new format only)
        for key in ["macro subject", "micro subject", "question", "options", "correct answer"]:
            if key in original:
                row[key] = original[key]
    else:
        # Legacy format - use mapped column names
        # Check if original row has legacy columns
        has_legacy = any(k in original for k in ["High-level domain", "Subdomain", "Question", "Correct Answer"])
        
        if has_legacy:
            # Legacy format detected - use legacy column names
            if "domain" in col_map and col_map["domain"]:
                row[col_map["domain"]] = src_row_data.get("domain", "")
            if "subdomain" in col_map and col_map["subdomain"]:
                row[col_map["subdomain"]] = src_row_data.get("subdomain", "")
            
            question_col = col_map.get("legacy_question", col_map.get("question", "Question"))
            correct_col = col_map.get("legacy_correct_answer", col_map.get("correct_answer", "Correct Answer"))
            row[question_col] = src_row_data.get("question", "")
            row[correct_col] = src_row_data.get("correct_answer", "")
            
            # Add incorrect answers (for backward compatibility)
            for i in range(1, 4):
                incorrect_key = f"incorrect_answer_{i}"
                legacy_key = col_map.get(f"legacy_incorrect_{i}", f"Incorrect Answer {i}")
                row[legacy_key] = src_row_data.get(incorrect_key, "")
        else:
            # No legacy columns in original - use new format column names
            for key in ["macro subject", "micro subject", "question", "options", "correct answer"]:
                if key in original:
                    row[key] = original[key]
    
    # Add all extra fields (like choices, pag_concepts_json, etc.)
    # Only add fields that have non-empty values to avoid creating empty columns
    for key, value in extra_fields.items():
        # Only add if value is not empty (skip empty strings, None, empty lists/dicts)
        if value is not None:
            if isinstance(value, str):
                if value.strip():  # Only add non-empty strings
                    row[key] = value
            elif isinstance(value, (list, dict)):
                if value:  # Only add non-empty lists/dicts
                    row[key] = value
            else:
                # For other types (numbers, etc.), always add
                row[key] = value
    
    # Preserve any other original columns that aren't already in the row
    for key, value in original.items():
        if key not in row:
            row[key] = value
    
    return row

