"""Utilities for loading analogy contexts from subject CSVs."""
import os
from typing import Dict
import pandas as pd
from analogy_generation.core.config import get_config
from analogy_generation.core.column_mapping import get_column_name, get_column_map


def load_context_map(subject_name: str, generator_model: str) -> Dict[str, Dict[str, str]]:
    """
    Load analogy contexts from subject CSV for a given generator model.
    
    Matches by question text (not question_uid) to align with analogy generation changes.
    
    Returns: question_text -> {
        'pag_concepts_json': ...,
        'pag_analogy_text': ...,
        'sag_concept': ...,
        'sag_analogy_text': ...,
        'hint_text': ...,
        'mcsag_concepts_json': ...,
        'mcsag_analogies_text': ...,
        'lsag_concept': ...,
        'lsag_analogy_text': ...,
    }
    """
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    path = SUBJECT_TO_FILENAME[subject_name]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Subject CSV not found: {path}")

    df = pd.read_csv(path)
    if "generator_model" not in df.columns:
        df["generator_model"] = ""
    df = df[df["generator_model"].astype(str) == str(generator_model)].copy()

    # Get question column name (supports both new and legacy formats)
    col_map = get_column_map()
    question_col = col_map.get("question", "question")
    # Fallback to legacy if new format column doesn't exist
    if question_col not in df.columns:
        question_col = col_map.get("legacy_question", "Question")
    if question_col not in df.columns:
        # Try common variations
        for col in df.columns:
            if col.lower() in ["question", "questions"]:
                question_col = col
                break

    context_cols = [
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
    
    for c in context_cols:
        if c not in df.columns:
            df[c] = ""

    ctx = {}
    for _, r in df.iterrows():
        question_text = str(r.get(question_col, "")).strip()
        if not question_text:
            continue  # Skip rows without question text
        
        ctx[question_text] = {
            "pag_concepts_json": str(r.get("pag_concepts_json", "") or ""),
            "pag_analogy_text": str(r.get("pag_analogy_text", "") or ""),
            "sag_concept": str(r.get("sag_concept", "") or ""),
            "sag_analogy_text": str(r.get("sag_analogy_text", "") or ""),
            "hint_text": str(r.get("hint_text", "") or ""),
            "mcsag_concepts_json": str(r.get("mcsag_concepts_json", "") or ""),
            "mcsag_analogies_text": str(r.get("mcsag_analogies_text", "") or ""),
            "lsag_concept": str(r.get("lsag_concept", "") or ""),
            "lsag_analogy_text": str(r.get("lsag_analogy_text", "") or ""),
        }
    return ctx

