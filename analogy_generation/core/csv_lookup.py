"""CSV lookup utilities for preserving existing fields."""
import os
from typing import Dict, Any
import pandas as pd
from .config import get_config


def lookup_existing_fields(subject_name: str, qid: str, model_name: str, fields: list[str]) -> Dict[str, Any]:
    """
    Returns existing values for (qid, model) if present, else placeholder row values,
    else empty defaults. Prevents overwriting non-empty outputs.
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

    # Prefer exact (qid, model)
    m_exact = (df["question_uid"] == qid) & (df["generator_model"].astype(str) == str(model_name))
    # Else fallback to placeholder (qid, "")
    m_placeholder = (df["question_uid"] == qid) & (df["generator_model"].astype(str).str.strip() == "")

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

