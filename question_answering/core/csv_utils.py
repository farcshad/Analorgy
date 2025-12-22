"""CSV utilities for question answering results."""
import os
from typing import List, Dict, Any
import pandas as pd
from analogy_generation.core.config import get_config

# Core answer columns (always present)
CORE_ANSWER_COLS = [
    "question_uid",
    "student_model",
    "generator_model",
    "created_at",
    "choices",
    # Context echoes for provenance
    "pag_concepts_json",
    "pag_analogy_text",
    "sag_concept",
    "sag_analogy_text",
    "hint_text",
    "mcsag_concepts_json",
    "mcsag_analogies_text",
    "lsag_concept",
    "lsag_analogy_text",
    # Raw & final answers
    "raw_answer_baseline",
    "final_answer_baseline",
    "raw_answer_pag",
    "final_answer_pag",
    "raw_answer_sag",
    "final_answer_sag",
    "raw_answer_hint",
    "final_answer_hint",
    "raw_answer_mcsag",
    "final_answer_mcsag",
    "raw_answer_lsag",
    "final_answer_lsag",
]

# Legacy column names (for backward compatibility)
LEGACY_DATA_COLS = [
    "High-level domain",
    "Subdomain",
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
]

# New format column names
NEW_DATA_COLS = [
    "macro subject",
    "micro subject",
    "question",
    "correct answer",
    "options",
]

# Combined list for reference (but we'll be flexible)
ANSWER_COLS = CORE_ANSWER_COLS + LEGACY_DATA_COLS + NEW_DATA_COLS


def sanitize_model_name(name: str) -> str:
    """Sanitize model name for use in filenames."""
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in str(name))


def answers_csv_path(student_model: str, subject_name: str) -> str:
    """Get the path for an answers CSV file."""
    OUTPUT_DIR = get_config("OUTPUT_DIR", "output")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_name = sanitize_model_name(student_model)
    return os.path.join(OUTPUT_DIR, f"{safe_name}_{subject_name}_answers.csv")


def ensure_answer_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure DataFrame has all core answer columns.
    Preserves all existing columns (including flexible data format columns).
    """
    # Ensure core columns exist
    for c in CORE_ANSWER_COLS:
        if c not in df.columns:
            df[c] = ""
    
    # Reorder: core columns first, then data columns, then any extras
    core_cols = [c for c in CORE_ANSWER_COLS if c in df.columns]
    data_cols = [c for c in df.columns if c not in CORE_ANSWER_COLS]
    
    return df[core_cols + data_cols]


def safe_upsert_answers(subject_name: str, student_model: str, new_rows: List[Dict[str, Any]]):
    """
    Upsert answer rows into the answers CSV.
    Deduplicates by (question_uid, generator_model, student_model), keeping the last.
    Supports flexible column structures (new and legacy formats).
    """
    out_path = answers_csv_path(student_model, subject_name)
    inc = pd.DataFrame(new_rows)
    inc = ensure_answer_cols(inc)

    if os.path.exists(out_path):
        cur = pd.read_csv(out_path)
        cur = ensure_answer_cols(cur)
    else:
        cur = pd.DataFrame()

    # Ensure required columns exist
    for col in ["generator_model", "student_model", "question_uid"]:
        if col not in cur.columns:
            cur[col] = ""
        cur[col] = cur[col].fillna("").astype(str)
    
    for col in ["generator_model", "student_model", "question_uid"]:
        if col not in inc.columns:
            inc[col] = ""
        inc[col] = inc[col].fillna("").astype(str)

    # Match by question_uid, generator_model, and student_model
    for _, nr in inc.iterrows():
        qid = str(nr.get("question_uid", "")).strip()
        g = str(nr.get("generator_model", "")).strip()
        s = str(nr.get("student_model", "")).strip()
        
        if not qid or not g or not s:
            # Skip rows without required matching fields
            continue
        
        mask = (
            (cur["question_uid"].astype(str).str.strip() == qid) &
            (cur["generator_model"].astype(str).str.strip() == g) &
            (cur["student_model"].astype(str).str.strip() == s)
        )
        
        if mask.any():
            idx = cur.index[mask][0]
            # Update existing row - only update if new value is non-empty
            for c in nr.index:
                if pd.notna(nr[c]) and str(nr[c]).strip():
                    cur.at[idx, c] = nr[c]
        else:
            # Add new row
            cur = pd.concat([cur, pd.DataFrame([nr])], ignore_index=True)

    # Remove duplicates
    cur = cur.sort_values("created_at", na_position="last").drop_duplicates(
        subset=["question_uid", "generator_model", "student_model"], keep="last"
    ).reset_index(drop=True)

    cur = ensure_answer_cols(cur)
    cur.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[save] {out_path}  (rows={len(cur)})")

