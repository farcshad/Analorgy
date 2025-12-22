"""Retry utilities for failed answer extractions."""
import os
from typing import Set, Dict
import pandas as pd
from analogy_generation.core.config import get_config
from analogy_generation.core.column_mapping import get_column_name
from .core.csv_utils import answers_csv_path, sanitize_model_name


def load_bad_qids_for_subject(
    subject_name: str,
    student_model: str,
    generator_model: str,
    method_suffix: str,
) -> Set[str]:
    """
    Load question UIDs that have 'n' (no answer extracted) for a given method.
    
    Args:
        subject_name: Name of the subject
        student_model: Student model name
        generator_model: Generator model name
        method_suffix: Method suffix (e.g., 'pag', 'sag', 'mcsag', 'lsag', 'hint')
        
    Returns:
        Set of question UIDs that need retry
    """
    path = answers_csv_path(student_model, subject_name)
    if not os.path.exists(path):
        print(f"[WARN] Answers CSV not found for {subject_name}: {path}")
        return set()

    df = pd.read_csv(path)
    final_col = f"final_answer_{method_suffix}"

    # Ensure required columns exist
    for c in ["student_model", "generator_model", "question_uid", final_col]:
        if c not in df.columns:
            df[c] = ""

    # Filter to the right student + generator + 'n' predictions
    mask = (
        (df["student_model"].astype(str) == str(student_model)) &
        (df["generator_model"].astype(str) == str(generator_model)) &
        (df[final_col].astype(str).str.lower().str.strip() == "n")
    )
    bad_rows = df.loc[mask].copy()

    if bad_rows.empty:
        print(
            f"[info] No {final_col}='n' rows for {subject_name} "
            f"(student={student_model}, generator={generator_model})"
        )
        return set()

    # Save the subset for inspection
    OUTPUT_DIR = get_config("OUTPUT_DIR", "output")
    out_bad_path = os.path.join(
        OUTPUT_DIR,
        f"{sanitize_model_name(student_model)}_{subject_name}_answers_{method_suffix}_retry.csv"
    )
    bad_rows.to_csv(out_bad_path, index=False, encoding="utf-8")
    print(f"[save] {subject_name}: {len(bad_rows)} rows with {final_col}='n' -> {out_bad_path}")

    # Return the set of qids needing retry
    return set(bad_rows["question_uid"].astype(str).unique())


def filter_subject_df_by_qids(subject_df: pd.DataFrame, bad_qids: Set[str]) -> pd.DataFrame:
    """
    Filter subject DataFrame to only include rows with question UIDs in bad_qids.
    
    Args:
        subject_df: Original subject DataFrame
        bad_qids: Set of question UIDs to keep
        
    Returns:
        Filtered DataFrame
    """
    if not bad_qids:
        # Return an empty df with same columns
        return subject_df.iloc[0:0].copy()

    question_uid = get_config("question_uid")
    if question_uid is None:
        raise RuntimeError("question_uid must be set via set_config()")
    
    question_col = get_column_name("question")
    mask = subject_df[question_col].apply(lambda q: question_uid(q) in bad_qids)
    return subject_df.loc[mask].reset_index(drop=True)


def load_bad_qids_all_subjects(
    student_model: str,
    generator_model: str,
    method_suffix: str,
) -> Dict[str, Set[str]]:
    """
    Load bad QIDs for all subjects.
    
    Returns:
        Dict mapping subject_name -> set of bad QIDs
    """
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    result = {}
    for subject_name in SUBJECT_TO_FILENAME.keys():
        result[subject_name] = load_bad_qids_for_subject(
            subject_name, student_model, generator_model, method_suffix
        )
    return result

