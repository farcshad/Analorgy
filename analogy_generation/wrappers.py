"""High-level wrappers for running analogy generation across all subjects."""
import asyncio
import hashlib
from typing import Dict, Optional
import pandas as pd

from .methods import (
    run_pag_for_subject_async,
    run_sag_for_subject_async,
    run_hint_for_subject_async,
    run_mcsag_for_subject_async,
    run_lsag_for_subject_async,
)
from .core.model_utils import ModelType
from .core.config import set_config, get_config
from .core.column_mapping import build_choices_from_row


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


# ---------- PAG ----------
async def generate_pag_async(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """
    Notebook-friendly: await generate_pag_async("provider/model")
    Runs PAG for all subjects concurrently (or the provided subset in `subject_dfs`).
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_pag_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] PAG complete for all subjects with model='{generator_model}'.")


def generate_pag(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """Script-friendly wrapper. In notebooks, call generate_pag_async instead."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_pag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_pag_async(generator_model, subject_dfs))


# ---------- SAG ----------
async def generate_sag_async(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """
    Notebook-friendly: await generate_sag_async("provider/model")
    Runs SAG for all subjects concurrently.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_sag_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] SAG complete for all subjects with model='{generator_model}'.")


def generate_sag(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """Script-friendly wrapper. In notebooks, call generate_sag_async instead."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_sag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_sag_async(generator_model, subject_dfs))


# ---------- HINT ----------
async def generate_hint_async(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """
    Notebook-friendly: await generate_hint_async("provider/model")
    Runs HINT for all subjects concurrently.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_hint_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] HINT complete for all subjects with model='{generator_model}'.")


def generate_hint(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """Script-friendly wrapper. In notebooks, call generate_hint_async instead."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_hint_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_hint_async(generator_model, subject_dfs))


# ---------- MCSAG ----------
async def generate_mcsag_async(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """
    Notebook-friendly: await generate_mcsag_async("provider/model")
    Runs Multi-Concept SAG for all subjects concurrently.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_mcsag_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] MCSAG complete for all subjects with model='{generator_model}'.")


def generate_mcsag(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """Script-friendly wrapper. In notebooks, call generate_mcsag_async instead."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_mcsag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_mcsag_async(generator_model, subject_dfs))


# ---------- LSAG ----------
async def generate_lsag_async(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """
    Notebook-friendly: await generate_lsag_async("provider/model")
    Runs LSAG for all subjects concurrently.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_lsag_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] LSAG complete for all subjects with model='{generator_model}'.")


def generate_lsag(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """Script-friendly wrapper. In notebooks, call generate_lsag_async instead."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_lsag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_lsag_async(generator_model, subject_dfs))


# ---------- UNIFIED FUNCTION ----------
async def generate_analogies_async(
    data: pd.DataFrame,
    method: str,
    generator_model: ModelType,
    subject_name: str,
    output_csv_path: Optional[str] = None
):
    """
    Unified function to generate analogies for any dataset and method.
    
    This function automatically sets up all required configuration and calls
    the appropriate analogy generation method.
    
    Args:
        data: DataFrame containing the questions and options
        method: One of "pag", "sag", "hint", "mcsag", "lsag" (case-insensitive)
        generator_model: Model identifier (e.g., "openai/gpt-4o-mini")
        subject_name: Name of the subject/dataset (used for logging and CSV mapping)
        output_csv_path: Optional path to output CSV. If not provided, uses
                        SUBJECT_TO_FILENAME config or defaults to f"data/{subject_name}_data.csv"
    
    Example:
        import pandas as pd
        from analogy_generation import generate_analogies_async
        
        df = pd.read_csv("data/MMLU_data.csv")
        await generate_analogies_async(
            data=df,
            method="pag",
            generator_model="openai/gpt-4o-mini",
            subject_name="MMLU",
            output_csv_path="data/MMLU_data.csv"
        )
    """
    method = method.lower().strip()
    valid_methods = {"pag", "sag", "hint", "mcsag", "lsag"}
    if method not in valid_methods:
        raise ValueError(f"Invalid method '{method}'. Must be one of: {valid_methods}")
    
    # Set up question_uid if not already configured
    if get_config("question_uid") is None:
        set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest()[:16])
    
    # Set up build_choices if not already configured
    if get_config("build_choices") is None:
        set_config("build_choices", lambda row: build_choices_from_row(row))
    
    # Set up SUBJECT_TO_FILENAME if output_csv_path is provided
    if output_csv_path:
        current_mapping = get_config("SUBJECT_TO_FILENAME", {})
        current_mapping[subject_name] = output_csv_path
        set_config("SUBJECT_TO_FILENAME", current_mapping)
    
    # Map method name to function
    method_functions = {
        "pag": run_pag_for_subject_async,
        "sag": run_sag_for_subject_async,
        "hint": run_hint_for_subject_async,
        "mcsag": run_mcsag_for_subject_async,
        "lsag": run_lsag_for_subject_async,
    }
    
    method_func = method_functions[method]
    
    # Call the appropriate method
    await method_func(data, subject_name, generator_model)
    print(f"[done] {method.upper()} complete for {subject_name} with model='{generator_model}'.")


def generate_analogies(
    data: pd.DataFrame,
    method: str,
    generator_model: ModelType,
    subject_name: str,
    output_csv_path: Optional[str] = None
):
    """
    Script-friendly wrapper. In notebooks, call generate_analogies_async instead.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_analogies_async(data, method, generator_model, subject_name, output_csv_path)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_analogies_async(data, method, generator_model, subject_name, output_csv_path))


# ---------- ALL METHODS ----------
async def generate_all_async(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """
    Run PAG → SAG → MCSAG → HINT for all subjects (await in notebooks).
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    await generate_pag_async(generator_model, subject_dfs)
    await generate_sag_async(generator_model, subject_dfs)
    await generate_mcsag_async(generator_model, subject_dfs)
    await generate_hint_async(generator_model, subject_dfs)
    print(f"[done] PAG+SAG+MCSAG+HINT complete for all subjects with model='{generator_model}'.")


def generate_all(generator_model: ModelType, subject_dfs: Optional[Dict[str, pd.DataFrame]] = None):
    """Script-friendly: run all four stages sequentially."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_all_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_all_async(generator_model, subject_dfs))

