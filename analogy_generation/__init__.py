"""
Analogy Generation Pipeline

A modular system for generating different types of analogies for scientific questions.

Main Components:
- Core utilities: CSV handling, JSON parsing, configuration
- Methods: PAG, SAG, HINT, MCSAG, LSAG
- Wrappers: High-level APIs for running across all subjects
- Archiver: Export and archive utilities

Setup:
    from analogy_generation import set_config
    
    set_config("SUBJECT_TO_FILENAME", {
        "Physics": "data/gpqa_main/gpqa_physics.csv",
        "Biology": "data/gpqa_main/gpqa_biology.csv",
        "Chemistry": "data/gpqa_main/gpqa_chemistry.csv",
    })
    set_config("BASE_URL", "https://api.openrouter.ai/api/v1")
    set_config("OPENAI_API_KEY", "your-key")
    set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest())
    set_config("build_choices", lambda row: f"{row['Correct Answer']} | {row['Incorrect Answer 1']} | ...")
    set_config("OUTPUT_DIR", "output")

Usage:
    # In notebooks (async):
    await generate_pag_async("openai/gpt-4")
    await generate_all_async("openai/gpt-4")
    
    # In scripts:
    generate_pag("openai/gpt-4")
    generate_all("openai/gpt-4")
"""
from .core import (
    set_config,
    get_config,
    safe_upsert_rows,
    ensure_canonical_cols,
    CANONICAL_COLS,
    ModelType,
    get_model_name,
)

from .methods import (
    run_pag_for_subject_async,
    run_pag_for_subject,
    run_sag_for_subject_async,
    run_sag_for_subject,
    run_hint_for_subject_async,
    run_hint_for_subject,
    run_mcsag_for_subject_async,
    run_mcsag_for_subject,
    run_lsag_for_subject_async,
    run_lsag_for_subject,
)

from .wrappers import (
    generate_pag_async,
    generate_pag,
    generate_sag_async,
    generate_sag,
    generate_hint_async,
    generate_hint,
    generate_mcsag_async,
    generate_mcsag,
    generate_lsag_async,
    generate_lsag,
    generate_all_async,
    generate_all,
    generate_analogies_async,
    generate_analogies,
)

from .archiver import (
    build_full_corpus_manifest,
    write_full_corpus_zip,
    export_merged_corpus_csv,
)

__all__ = [
    # Configuration
    "set_config",
    "get_config",
    "CANONICAL_COLS",
    "ModelType",
    "get_model_name",
    # Core utilities
    "safe_upsert_rows",
    "ensure_canonical_cols",
    # Method APIs
    "run_pag_for_subject_async",
    "run_pag_for_subject",
    "run_sag_for_subject_async",
    "run_sag_for_subject",
    "run_hint_for_subject_async",
    "run_hint_for_subject",
    "run_mcsag_for_subject_async",
    "run_mcsag_for_subject",
    "run_lsag_for_subject_async",
    "run_lsag_for_subject",
    # High-level wrappers
    "generate_pag_async",
    "generate_pag",
    "generate_sag_async",
    "generate_sag",
    "generate_hint_async",
    "generate_hint",
    "generate_mcsag_async",
    "generate_mcsag",
    "generate_lsag_async",
    "generate_lsag",
    "generate_all_async",
    "generate_all",
    "generate_analogies_async",
    "generate_analogies",
    # Archiver
    "build_full_corpus_manifest",
    "write_full_corpus_zip",
    "export_merged_corpus_csv",
]

