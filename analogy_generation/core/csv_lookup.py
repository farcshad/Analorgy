"""CSV lookup utilities for preserving existing fields."""
import os
from typing import Dict, Any
import pandas as pd
from .config import get_config


def lookup_existing_fields(subject_name: str, question_text: str, model_name: str, fields: list[str]) -> Dict[str, Any]:
    """
    Returns existing values for (question_text, model) if present, else placeholder row values,
    else empty defaults. Prevents overwriting non-empty outputs.
    Matches based on question text, not question_uid.
    """
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    out_path = SUBJECT_TO_FILENAME[subject_name]
    keep = {f: "" for f in fields}
    
    if not os.path.exists(out_path):
        return keep

    df = pd.read_csv(out_path)
    if "generator_model" not in df.columns:
        df["generator_model"] = ""
    
    # Find question column for matching (prefer new format, fallback to legacy)
    question_col = None
    for col in ["question", "Question"]:
        if col in df.columns:
            question_col = col
            break
    
    if question_col is None:
        # No question column found - return empty defaults
        return keep

    question_text = str(question_text).strip()
    if not question_text:
        return keep

    # Prefer exact (question_text, model)
    m_exact = (df[question_col].astype(str).str.strip() == question_text) & (df["generator_model"].astype(str) == str(model_name))
    # Else fallback to placeholder (question_text, "")
    m_placeholder = (df[question_col].astype(str).str.strip() == question_text) & (df["generator_model"].astype(str).str.strip() == "")

    if m_exact.any():
        row = df[m_exact].iloc[-1]
    elif m_placeholder.any():
        row = df[m_placeholder].iloc[-1]
    else:
        return keep

    for k in keep.keys():
        if k in row and isinstance(row[k], str):
            keep[k] = row[k]
    return keep

