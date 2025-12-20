"""Accuracy calculation utilities."""
from typing import Dict, List, Optional, Tuple
import pandas as pd
from question_answering.core.accuracy import compute_accuracy_series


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
    
    The correct answer is determined by finding which letter (A, B, C, D) corresponds
    to the "Correct Answer" text. Typically:
    - A = Correct Answer
    - B = Incorrect Answer 1
    - C = Incorrect Answer 2
    - D = Incorrect Answer 3
    
    Args:
        df: DataFrame with predictions and correct answers
        pred_column: Column name with predicted answer letters ('a', 'b', 'c', 'd', 'n')
        correct_answer_column: Column name with correct answer text
        incorrect_answer_1_column: Column name with first incorrect answer text
        incorrect_answer_2_column: Column name with second incorrect answer text
        incorrect_answer_3_column: Column name with third incorrect answer text
        
    Returns:
        Accuracy percentage (0-100)
    """
    if pred_column not in df.columns:
        return 0.0
    
    if correct_answer_column not in df.columns:
        return 0.0
    
    # Determine correct answer letter by comparing answer texts
    # Standard assumption: A=Correct, B=Incorrect1, C=Incorrect2, D=Incorrect3
    # But we verify by checking if the answer text matches
    def get_correct_letter(row):
        correct_text = str(row.get(correct_answer_column, "")).strip()
        if not correct_text or pd.isna(row.get(correct_answer_column)):
            return None
        
        # Check if correct answer matches any of the choices
        # Try to extract from choices column if available
        if "choices" in row.index:
            choices_str = str(row["choices"])
            # Look for the correct answer text in choices
            if correct_text in choices_str:
                # Find which letter it corresponds to
                if "A)" in choices_str or choices_str.startswith("A"):
                    if correct_text in choices_str.split("A)")[1].split("B)")[0] if "B)" in choices_str else choices_str.split("A)")[1]:
                        return "a"
                if "B)" in choices_str:
                    if correct_text in choices_str.split("B)")[1].split("C)")[0] if "C)" in choices_str else choices_str.split("B)")[1]:
                        return "b"
                if "C)" in choices_str:
                    if correct_text in choices_str.split("C)")[1].split("D)")[0] if "D)" in choices_str else choices_str.split("C)")[1]:
                        return "c"
                if "D)" in choices_str:
                    if correct_text in choices_str.split("D)")[1]:
                        return "d"
        
        # Fallback: assume standard order (A=Correct, B=Incorrect1, etc.)
        # This is the typical case for GPQA
        return "a"  # Default assumption
    
    correct_letters = df.apply(get_correct_letter, axis=1)
    pred_letters = df[pred_column].astype(str).str.lower().str.strip()
    
    # Filter to rows where we have both
    mask = correct_letters.notna() & (pred_letters != "nan") & (pred_letters != "") & (pred_letters != "n")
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
        correct_answer_column: Column name with correct answer letters
        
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
        correct_answer_column: Column name with correct answer letters
        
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

