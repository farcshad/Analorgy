"""
Question Answering Pipeline

A system for evaluating how well models answer questions with and without analogies.

Main Components:
- Core utilities: Answer extraction, accuracy computation, CSV handling
- Runner: Main orchestrator for all QA methods
- Wrappers: High-level APIs for running across all subjects
- Extraction: Re-extract final answers from raw answers

Usage:
    from model_loader import load_model_openrouter
    from question_answering import run_qa_all_subjects_async
    
    # Load student model
    student_model = load_model_openrouter("openai/gpt-4o-mini")
    
    # Run QA for all subjects
    await run_qa_all_subjects_async(
        generator_model="openai/gpt-4o",  # Model that generated analogies
        student_model=student_model,      # Model answering questions
    )
"""
from .runner import run_qa_for_subject_async, run_qa_for_subject
from .wrappers import run_qa_all_subjects_async, run_qa_all_subjects
from .extraction import extract_final_answers_inplace
from .retry import (
    load_bad_qids_for_subject,
    filter_subject_df_by_qids,
    load_bad_qids_all_subjects,
)
from .core import (
    extract_final_letter,
    compute_accuracy_series,
    append_accuracy_row,
    ANSWER_COLS,
    safe_upsert_answers,
    answers_csv_path,
)

__all__ = [
    # Main APIs
    "run_qa_for_subject_async",
    "run_qa_for_subject",
    "run_qa_all_subjects_async",
    "run_qa_all_subjects",
    # Extraction
    "extract_final_answers_inplace",
    # Retry utilities
    "load_bad_qids_for_subject",
    "filter_subject_df_by_qids",
    "load_bad_qids_all_subjects",
    # Core utilities
    "extract_final_letter",
    "compute_accuracy_series",
    "append_accuracy_row",
    "ANSWER_COLS",
    "safe_upsert_answers",
    "answers_csv_path",
]

