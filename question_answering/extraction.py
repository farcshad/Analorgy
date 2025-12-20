"""Answer extraction utilities - re-extract final answers from raw answers."""
import os
from typing import Optional, List
import pandas as pd

from .core.answer_extraction import extract_final_letter
from .core.accuracy import append_accuracy_row
from .core.csv_utils import ANSWER_COLS, ensure_answer_cols
from analogy_generation.core.config import get_config


# Mapping from raw answer columns to final answer columns
_RAW_TO_FINAL = {
    "raw_answer_baseline": "final_answer_baseline",
    "raw_answer_pag": "final_answer_pag",
    "raw_answer_sag": "final_answer_sag",
    "raw_answer_hint": "final_answer_hint",
    "raw_answer_mcsag": "final_answer_mcsag",
    "raw_answer_lsag": "final_answer_lsag",
}


def extract_final_answers_inplace(
    input_csv: str,
    output_csv: Optional[str] = None,
    overwrite_only_when_empty: bool = False,
    append_accuracy: bool = False,
    correct_letter: str = "d",
) -> str:
    """
    Re-extract final answer letters from raw answers in-place.
    
    Args:
        input_csv: Path to input CSV file
        output_csv: Path to output CSV (if None, overwrites input_csv)
        overwrite_only_when_empty: Only fill blank/NA finals if True
        append_accuracy: Append accuracy row if True
        correct_letter: The correct answer letter for accuracy computation
        
    Returns:
        Path to the output CSV file
    """
    df = pd.read_csv(input_csv)
    df = ensure_answer_cols(df)

    for raw_col, fin_col in _RAW_TO_FINAL.items():
        if raw_col in df.columns:
            parsed = df[raw_col].apply(extract_final_letter)
            if fin_col not in df.columns:
                # If missing, create it right after raw_col
                insert_at = df.columns.get_loc(raw_col) + 1
                df.insert(insert_at, fin_col, parsed)
            else:
                if overwrite_only_when_empty:
                    mask = df[fin_col].isna() | (df[fin_col].astype(str).str.strip() == "")
                    df.loc[mask, fin_col] = parsed[mask]
                else:
                    df[fin_col] = parsed

    if append_accuracy:
        # Compute accuracies over the final_* columns we actually have
        final_cols_present = [fin for fin in _RAW_TO_FINAL.values() if fin in df.columns]
        df = append_accuracy_row(df, final_cols_present, correct_letter=correct_letter)

    out_path = output_csv or input_csv
    df = ensure_answer_cols(df)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[extract] Wrote finals to: {out_path}")
    return out_path

