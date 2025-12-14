"""High-level wrappers for running analogy generation across all subjects."""
import asyncio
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

