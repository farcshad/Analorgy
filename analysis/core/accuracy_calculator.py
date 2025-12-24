"""Accuracy calculation utilities."""
from typing import Dict, List, Optional, Tuple
import pandas as pd
import json
from question_answering.core.accuracy import compute_accuracy_series
from analogy_generation.core.column_mapping import parse_options_json


def _index_to_letter(index: int) -> Optional[str]:
    """
    Convert an index (0-based) to a letter (A=0, B=1, ..., Z=25).
    
    Args:
        index: 0-based index
        
    Returns:
        Lowercase letter ('a' through 'z') or None if index is out of range
    """
    if index < 0 or index > 25:
        return None
    return chr(ord('a') + index)


def _get_correct_answer_letter(row: pd.Series, correct_answer_column: str) -> Optional[str]:
    """
    Extract the correct answer letter from a row by matching the correct answer text
    with the options/choices.
    
    Supports both new format (options JSON + correct answer) and legacy format
    (separate answer columns).
    
    Args:
        row: DataFrame row (pandas Series)
        correct_answer_column: Column name with correct answer text
        
    Returns:
        Lowercase letter ('a' through 'z') or None if not found
    """
    # Get correct answer text
    correct_val = row.get(correct_answer_column, "")
    if pd.isna(correct_val):
        return None
    correct_text = str(correct_val).strip()
    if not correct_text:
        return None
    
    # Try new format: options JSON array
    if "options" in row.index:
        options_str = row.get("options", "")
        if options_str and not pd.isna(options_str):
            options_list = parse_options_json(options_str)
            if options_list:
                # Find which option matches the correct answer text
                for idx, option_text in enumerate(options_list):
                    option_text_clean = str(option_text).strip()
                    # Try exact match first
                    if option_text_clean == correct_text:
                        return _index_to_letter(idx)
                    # Try case-insensitive match
                    if option_text_clean.lower() == correct_text.lower():
                        return _index_to_letter(idx)
                    # Try substring match (in case of whitespace differences)
                    if correct_text in option_text_clean or option_text_clean in correct_text:
                        return _index_to_letter(idx)
    
    # Try choices column (pipe-separated)
    if "choices" in row.index:
        choices_str = str(row.get("choices", "")).strip()
        if choices_str and choices_str != "":
            # Split by pipe separator (with spaces: " | ")
            # Also handle cases without spaces: "|"
            if " | " in choices_str:
                choices_list = [c.strip() for c in choices_str.split(" | ")]
            else:
                choices_list = [c.strip() for c in choices_str.split("|")]
            if choices_list:
                # Find which choice matches the correct answer text
                for idx, choice_text in enumerate(choices_list):
                    choice_text_clean = choice_text.strip()
                    # Try exact match first
                    if choice_text_clean == correct_text:
                        return _index_to_letter(idx)
                    # Try case-insensitive match
                    if choice_text_clean.lower() == correct_text.lower():
                        return _index_to_letter(idx)
                    # Try substring match
                    if correct_text in choice_text_clean or choice_text_clean in correct_text:
                        return _index_to_letter(idx)
    
    # Try legacy format: separate answer columns
    # Assumes order: Correct Answer = A, Incorrect Answer 1 = B, etc.
    legacy_columns = [
        "Correct Answer",
        "Incorrect Answer 1",
        "Incorrect Answer 2",
        "Incorrect Answer 3",
    ]
    
    # Also try lowercase versions
    legacy_columns_lower = [
        "correct answer",
        "incorrect answer 1",
        "incorrect answer 2",
        "incorrect answer 3",
    ]
    
    for idx, col_name in enumerate(legacy_columns):
        if col_name in row.index:
            answer_text = str(row.get(col_name, "")).strip()
            if answer_text == correct_text or answer_text.lower() == correct_text.lower():
                return _index_to_letter(idx)
    
    # Fallback: if correct_answer_column is one of the legacy columns, return its index
    for idx, col_name in enumerate(legacy_columns):
        if correct_answer_column == col_name or correct_answer_column.lower() == col_name.lower():
            return _index_to_letter(idx)
    
    # Last resort: assume Correct Answer is always option A (index 0)
    # This is the typical case for GPQA and similar datasets
    return "a"


def ensure_correct_letter_column(
    df: pd.DataFrame,
    correct_answer_column: str = "Correct Answer",
    out_column: str = "correct_letter",
) -> str:
    """
    Ensure the DataFrame has a column with the correct answer letter per row.

    This computes the letter once (using `_get_correct_answer_letter`) and stores it
    in `out_column`, so that all methods can compare their final answers directly
    against this column.

    Args:
        df: DataFrame with answer texts/options.
        correct_answer_column: Column name with correct answer text.
        out_column: Name of the column to store the correct answer letter.

    Returns:
        The name of the column containing the correct answer letters.
    """
    # Try multiple possible column names for correct answer
    possible_correct_cols = [
        correct_answer_column,
        "correct answer",
        "Correct Answer",
        "correct_answer",
    ]

    correct_answer_col = None
    for col in possible_correct_cols:
        if col in df.columns:
            correct_answer_col = col
            break

    if correct_answer_col is None:
        # Nothing we can do; return the requested out_column name but don't create it
        return out_column

    # Always (re)compute – cheap compared to model calls, and keeps things consistent
    df[out_column] = df.apply(
        lambda row: _get_correct_answer_letter(row, correct_answer_col),
        axis=1,
    )
    return out_column


def calculate_accuracy(
    df: pd.DataFrame,
    pred_column: str,
    correct_answer_column: str = "Correct Answer",
    incorrect_answer_1_column: str = "Incorrect Answer 1",
    incorrect_answer_2_column: str = "Incorrect Answer 2",
    incorrect_answer_3_column: str = "Incorrect Answer 3",
) -> float:
    """
    Calculate accuracy for a prediction column.
    
    The correct answer is determined by finding which letter (A, B, C, D, ..., Z) corresponds
    to the "Correct Answer" text by matching it with the options/choices.
    
    Args:
        df: DataFrame with predictions and correct answers
        pred_column: Column name with predicted answer letters ('a', 'b', 'c', 'd', ..., 'z', 'n')
        correct_answer_column: Column name with correct answer text
        incorrect_answer_1_column: Column name with first incorrect answer text (legacy format)
        incorrect_answer_2_column: Column name with second incorrect answer text (legacy format)
        incorrect_answer_3_column: Column name with third incorrect answer text (legacy format)
        
    Returns:
        Accuracy percentage (0-100)
    """
    if pred_column not in df.columns:
        return 0.0

    # Ensure we have a column with the correct answer letter
    correct_col = ensure_correct_letter_column(
        df,
        correct_answer_column=correct_answer_column,
        out_column="correct_letter",
    )
    if correct_col not in df.columns:
        return 0.0

    correct_letters = df[correct_col].astype(str).str.lower().str.strip()
    pred_letters = df[pred_column].astype(str).str.lower().str.strip()

    # Filter to rows where we have both a valid correct letter and prediction
    mask = (
        correct_letters.notna()
        & (correct_letters != "nan")
        & (correct_letters != "")
        & (pred_letters != "nan")
        & (pred_letters != "")
        & (pred_letters != "n")
    )
    if mask.sum() == 0:
        return 0.0

    correct = (pred_letters[mask] == correct_letters[mask])
    accuracy = 100.0 * (correct.sum() / mask.sum())
    return accuracy


def calculate_method_accuracies(
    df: pd.DataFrame,
    methods: Optional[List[str]] = None,
    correct_answer_column: str = "Correct Answer",
) -> Dict[str, float]:
    """
    Calculate accuracies for multiple QA methods.
    
    Args:
        df: DataFrame with answer predictions
        methods: List of method suffixes (e.g., ['baseline', 'pag', 'sag', 'hint', 'mcsag', 'lsag'])
                 If None, uses all available methods
        correct_answer_column: Column name with correct answer text (not letter)
        
    Returns:
        Dict mapping method name -> accuracy percentage
    """
    if methods is None:
        # Auto-detect available methods
        methods = []
        for col in df.columns:
            if col.startswith("final_answer_") and col != "final_answer_column":
                method = col.replace("final_answer_", "")
                methods.append(method)
    
    results = {}
    for method in methods:
        col = f"final_answer_{method}"
        if col in df.columns:
            results[method] = calculate_accuracy(df, col, correct_answer_column)
        else:
            results[method] = 0.0
    
    return results


def calculate_all_accuracies(
    answer_dfs: Dict[str, pd.DataFrame],
    methods: Optional[List[str]] = None,
    correct_answer_column: str = "Correct Answer",
) -> pd.DataFrame:
    """
    Calculate accuracies for all model combinations across all subjects.
    
    Args:
        answer_dfs: Dict mapping (student_model, generator_model, subject) -> DataFrame
                    Or Dict mapping identifier -> DataFrame (will extract model info from DataFrame)
        methods: List of method suffixes to calculate. If None, uses all available.
        correct_answer_column: Column name with correct answer text (not letter)
        
    Returns:
        DataFrame with columns: student_model, generator_model, subject, method, accuracy
    """
    rows = []
    
    for key, df in answer_dfs.items():
        # Try to extract model info from DataFrame or key
        if isinstance(key, tuple) and len(key) == 3:
            student_model, generator_model, subject = key
        else:
            # Extract from DataFrame columns
            student_model = df.get("student_model", "").iloc[0] if len(df) > 0 else ""
            generator_model = df.get("generator_model", "").iloc[0] if len(df) > 0 else ""
            subject = str(key)  # Use key as subject identifier
        
        method_accs = calculate_method_accuracies(df, methods, correct_answer_column)
        
        for method, accuracy in method_accs.items():
            rows.append({
                "student_model": student_model,
                "generator_model": generator_model,
                "subject": subject,
                "method": method,
                "accuracy": accuracy,
            })
    
    return pd.DataFrame(rows)

