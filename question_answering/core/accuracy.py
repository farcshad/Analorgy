"""Accuracy computation utilities."""
from typing import Dict, List, Optional
import pandas as pd


def compute_accuracy_series(pred_series: pd.Series, correct_letter: str = "d") -> float:
    """
    Compute accuracy (%) for a column of predictions.
    Counts every row (including 'n') in the denominator.
    
    Args:
        pred_series: Series of predicted answer letters
        correct_letter: The correct answer letter (default 'd')
        
    Returns:
        Accuracy percentage (0-100)
    """
    s = pred_series.astype(str).str.lower()
    attempts = s.notna()
    if attempts.sum() == 0:
        return 0.0
    correct = (s == correct_letter.lower())
    acc = 100.0 * (correct.sum() / attempts.sum())
    return acc


def append_accuracy_row(df: pd.DataFrame, pred_cols: List[str], correct_letter: str = "d") -> pd.DataFrame:
    """
    Append one row at the end with accuracy (%) for each prediction column.
    Other columns are left blank.
    
    Args:
        df: DataFrame with prediction columns
        pred_cols: List of column names to compute accuracy for
        correct_letter: The correct answer letter (default 'd')
        
    Returns:
        DataFrame with accuracy row appended
    """
    acc_values: Dict[str, Optional[float]] = {}
    for col in df.columns:
        if col in pred_cols:
            acc_values[col] = round(compute_accuracy_series(df[col], correct_letter=correct_letter), 2)
        else:
            acc_values[col] = ""  # keep other columns blank

    # Try to label the row for readability
    if "Question" in df.columns:
        acc_values["Question"] = "accuracy"
    else:
        # If no 'Question', try to put a label in the first column
        first_col = df.columns[0]
        if first_col not in pred_cols:  # don't overwrite a pred col value
            acc_values[first_col] = "accuracy"

    # Append the row
    df_out = pd.concat([df, pd.DataFrame([acc_values], columns=df.columns)], ignore_index=True)
    return df_out

