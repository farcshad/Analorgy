"""CSV utilities for reading and writing analogy data."""
import os
from typing import List, Dict
import pandas as pd
from .config import CANONICAL_COLS, get_config


def ensure_canonical_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure DataFrame has core required columns (not all optional analogy columns).
    Only adds columns that are actually needed, not all possible analogy columns.
    """
    # Core required columns that should always exist
    core_cols = [
        "generator_model",
        "created_at",
    ]
    
    # Only add core columns if missing - don't force all analogy columns
    for col in core_cols:
        if col not in df.columns:
            df[col] = ""
    
    # Reorder: core cols first, then other columns in their original order
    existing_core = [c for c in core_cols if c in df.columns]
    other_cols = [c for c in df.columns if c not in core_cols]
    return df[existing_core + other_cols]


def safe_upsert_rows(subject_name: str, new_rows: List[Dict]):
    """
    Upsert logic:
      - If a row exists with the same (question_text, generator_model), update it.
      - ELSE if a placeholder exists for the same question (generator_model == "" or NaN), update that row in-place
        and set its generator_model to the incoming one.
      - ELSE append as a new row.
    Then we still dedupe by (question_text, generator_model), keeping the last.
    Matches based on question text, not question_uid.
    """
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    out_path = SUBJECT_TO_FILENAME[subject_name]
    incoming = pd.DataFrame(new_rows)
    incoming = ensure_canonical_cols(incoming)

    if os.path.exists(out_path):
        current = pd.read_csv(out_path)
        # Don't force canonical cols - just ensure core columns exist
        current = ensure_canonical_cols(current)
    else:
        # Start with empty DataFrame - columns will be added as needed
        current = pd.DataFrame()

    # Normalize generator_model empties for robust matching
    if "generator_model" not in current.columns:
        current["generator_model"] = ""
    current["generator_model"] = current["generator_model"].fillna("").astype(str)

    for _, new_row in incoming.iterrows():
        # Find question column for matching (prefer new format, fallback to legacy)
        question_col = None
        for col in ["question", "Question"]:
            if col in new_row.index and pd.notna(new_row.get(col, "")):
                question_col = col
                break
        
        if question_col is None:
            print(f"⚠️  Warning: Cannot find question column in row, skipping")
            continue
        
        question_text = str(new_row.get(question_col, "")).strip()
        if not question_text:
            print(f"⚠️  Warning: Row has empty question, skipping")
            continue
        
        model = str(new_row.get("generator_model", ""))

        # Match based on question text, not question_uid
        # 1) Exact match row? (same question text and generator_model)
        if question_col in current.columns:
            mask_exact = (current[question_col].astype(str).str.strip() == question_text) & (current["generator_model"] == model)
            if mask_exact.any():
                idx = current.index[mask_exact][0]
                # Only update columns that exist in new_row (don't force all canonical cols)
                for c in new_row.index:
                    if pd.notna(new_row[c]) or c in ["generator_model", "created_at"]:
                        current.at[idx, c] = new_row[c]
                continue

            # 2) Placeholder row for same question? (same question text but empty generator_model)
            mask_placeholder = (current[question_col].astype(str).str.strip() == question_text) & (current["generator_model"].astype(str).str.strip() == "")
            if mask_placeholder.any():
                idx = current.index[mask_placeholder][0]
                # Only update columns that exist in new_row (don't force all canonical cols)
                for c in new_row.index:
                    if pd.notna(new_row[c]) or c in ["generator_model", "created_at"]:
                        current.at[idx, c] = new_row[c]
                # ensure we set the model on the placeholder to the incoming model
                current.at[idx, "generator_model"] = model
                continue

        # 3) No match: append
        current = pd.concat([current, pd.DataFrame([new_row])], ignore_index=True)

    # Final dedupe safety net - use question text for matching
    question_col_for_dedup = None
    for col in ["question", "Question"]:
        if col in current.columns:
            question_col_for_dedup = col
            break
    
    if question_col_for_dedup and "generator_model" in current.columns:
        if "created_at" in current.columns:
            current = current.sort_values("created_at")
        current = current.drop_duplicates(
            subset=[question_col_for_dedup, "generator_model"], keep="last"
        ).reset_index(drop=True)
    
    # Remove rows that are completely empty (no question data)
    # A valid row should have at least one of the question columns
    question_cols = ["question", "Question", "macro subject", "micro subject"]
    has_question_cols = [col for col in question_cols if col in current.columns]
    if has_question_cols:
        # Keep rows that have question data
        mask = current[has_question_cols[0]].notna()
        current = current[mask].reset_index(drop=True)

    current = ensure_canonical_cols(current)
    current.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[save] {subject_name}: total rows now {len(current)} -> {out_path}")

