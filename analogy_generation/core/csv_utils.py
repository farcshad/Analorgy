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
        "question_uid",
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
      - If a row exists with the same (question_uid, generator_model), update it.
      - ELSE if a placeholder exists for the same question (generator_model == "" or NaN), update that row in-place
        and set its generator_model to the incoming one.
      - ELSE append as a new row.
    Then we still dedupe by (question_uid, generator_model), keeping the last.
    """
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    out_path = SUBJECT_TO_FILENAME[subject_name]
    incoming = pd.DataFrame(new_rows)
    incoming = ensure_canonical_cols(incoming)

    if os.path.exists(out_path):
        current = pd.read_csv(out_path)
        current = ensure_canonical_cols(current)
    else:
        current = pd.DataFrame(columns=CANONICAL_COLS)

    # Normalize generator_model empties for robust matching
    if "generator_model" not in current.columns:
        current["generator_model"] = ""
    current["generator_model"] = current["generator_model"].fillna("").astype(str)

    for _, new_row in incoming.iterrows():
        qid = new_row["question_uid"]
        model = str(new_row["generator_model"])

        # 1) Exact match row?
        mask_exact = (current["question_uid"] == qid) & (current["generator_model"] == model)
        if mask_exact.any():
            idx = current.index[mask_exact][0]
            for c in CANONICAL_COLS:
                if c in new_row.index:
                    current.at[idx, c] = new_row[c]
            continue

        # 2) Placeholder row for same question?
        mask_placeholder = (current["question_uid"] == qid) & (current["generator_model"].astype(str).str.strip() == "")
        if mask_placeholder.any():
            idx = current.index[mask_placeholder][0]
            for c in CANONICAL_COLS:
                if c in new_row.index:
                    current.at[idx, c] = new_row[c]
            # ensure we set the model on the placeholder to the incoming model
            current.at[idx, "generator_model"] = model
            continue

        # 3) No match: append
        current = pd.concat([current, pd.DataFrame([new_row])], ignore_index=True)

    # Final dedupe safety net
    current = current.sort_values("created_at").drop_duplicates(
        subset=["question_uid", "generator_model"], keep="last"
    ).reset_index(drop=True)

    current = ensure_canonical_cols(current)
    current.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[save] {subject_name}: total rows now {len(current)} -> {out_path}")

