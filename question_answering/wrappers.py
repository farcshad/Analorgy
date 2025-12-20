"""High-level wrappers for running QA across all subjects."""
import asyncio
from typing import Dict, Optional
import pandas as pd

from .runner import run_qa_for_subject_async
from analogy_generation.core.model_utils import ModelType


def _default_subject_dfs():
    """Helper: pick subject→df mapping from globals (fs/bs/cs)."""
    import builtins
    globals_dict = builtins.__dict__
    missing = [name for name in ["fs", "bs", "cs"] if name not in globals_dict]
    if missing:
        raise RuntimeError(f"Missing subject DataFrames {missing}. Make sure fs/bs/cs are defined.")
    return {
        "Physics": globals_dict["fs"],
        "Biology": globals_dict["bs"],
        "Chemistry": globals_dict["cs"],
    }


async def run_qa_all_subjects_async(
    generator_model: str,
    student_model: ModelType,
    subject_dfs: Optional[Dict[str, pd.DataFrame]] = None,
):
    """
    Run QA for all subjects using all methods.
    
    Args:
        generator_model: Model name that generated the analogies
        student_model: Model instance or name to use for answering
        subject_dfs: Optional dict of subject name -> DataFrame
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    
    tasks = [
        run_qa_for_subject_async(df, subject, generator_model, student_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] QA complete across all subjects for student='{student_model}' with generator='{generator_model}'.")


def run_qa_all_subjects(
    generator_model: str,
    student_model: ModelType,
    subject_dfs: Optional[Dict[str, pd.DataFrame]] = None,
):
    """Script-friendly API."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "In Jupyter, call:\n"
            "  await run_qa_all_subjects_async(generator_model, student_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(run_qa_all_subjects_async(generator_model, student_model, subject_dfs))

