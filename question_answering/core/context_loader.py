"""Utilities for loading analogy contexts from subject CSVs."""
import os
from typing import Dict
import pandas as pd
from analogy_generation.core.config import get_config


def load_context_map(subject_name: str, generator_model: str) -> Dict[str, Dict[str, str]]:
    """
    Load analogy contexts from subject CSV for a given generator model.
    
    Returns: qid -> {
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

    context_cols = [
        "question_uid",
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
        ctx[str(r["question_uid"])] = {
            "pag_concepts_json": r["pag_concepts_json"] or "",
            "pag_analogy_text": r["pag_analogy_text"] or "",
            "sag_concept": r["sag_concept"] or "",
            "sag_analogy_text": r["sag_analogy_text"] or "",
            "hint_text": r["hint_text"] or "",
            "mcsag_concepts_json": r["mcsag_concepts_json"] or "",
            "mcsag_analogies_text": r["mcsag_analogies_text"] or "",
            "lsag_concept": r["lsag_concept"] or "",
            "lsag_analogy_text": r["lsag_analogy_text"] or "",
        }
    return ctx

