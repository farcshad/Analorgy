"""CSV utilities for question answering results."""
import os
from typing import List, Dict, Any
import pandas as pd
from analogy_generation.core.config import get_config


# Answer CSV column order
ANSWER_COLS = [
    "question_uid",
    "student_model",
    "generator_model",
    "created_at",
    "High-level domain",
    "Subdomain",
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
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
    """Ensure DataFrame has all answer columns in the right order."""
    for c in ANSWER_COLS:
        if c not in df.columns:
            df[c] = ""
    # Reorder to match canonical order
    existing_cols = [c for c in ANSWER_COLS if c in df.columns]
    extra_cols = [c for c in df.columns if c not in ANSWER_COLS]
    return df[existing_cols + extra_cols]


def safe_upsert_answers(subject_name: str, student_model: str, new_rows: List[Dict[str, Any]]):
    """
    Upsert answer rows into the answers CSV.
    Deduplicates by (question_uid, generator_model, student_model), keeping the last.
    """
    out_path = answers_csv_path(student_model, subject_name)
    inc = pd.DataFrame(new_rows)
    inc = ensure_answer_cols(inc)

    if os.path.exists(out_path):
        cur = pd.read_csv(out_path)
        cur = ensure_answer_cols(cur)
    else:
        cur = pd.DataFrame(columns=ANSWER_COLS)

    for col in ["generator_model", "student_model"]:
        if col not in cur.columns:
            cur[col] = ""
        cur[col] = cur[col].fillna("").astype(str)

    for _, nr in inc.iterrows():
        qid = nr["question_uid"]
        g = str(nr["generator_model"])
        s = str(nr["student_model"])
        mask = (cur["question_uid"] == qid) & (cur["generator_model"] == g) & (cur["student_model"] == s)
        if mask.any():
            idx = cur.index[mask][0]
            for c in ANSWER_COLS:
                if c in nr.index:
                    cur.at[idx, c] = nr[c]
        else:
            cur = pd.concat([cur, pd.DataFrame([nr])], ignore_index=True)

    cur = cur.sort_values("created_at").drop_duplicates(
        subset=["question_uid", "generator_model", "student_model"], keep="last"
    ).reset_index(drop=True)

    cur = ensure_answer_cols(cur)
    cur.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[save] {out_path}  (rows={len(cur)})")

