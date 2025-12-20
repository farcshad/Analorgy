"""Data loading utilities for analysis."""
import os
import glob
from typing import Dict, List, Tuple, Optional
import pandas as pd
from question_answering.core.csv_utils import sanitize_model_name
from analogy_generation.core.config import get_config


def load_answer_csvs(
    output_dir: Optional[str] = None,
    pattern: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load all answer CSV files from a directory.
    
    Args:
        output_dir: Directory containing answer CSVs. If None, uses OUTPUT_DIR from config.
        pattern: Glob pattern to match files (default: "*_answers.csv")
        
    Returns:
        Dict mapping filename -> DataFrame
    """
    if output_dir is None:
        output_dir = get_config("OUTPUT_DIR", "output")
    
    if pattern is None:
        pattern = "*_answers.csv"
    
    csv_files = glob.glob(os.path.join(output_dir, pattern))
    
    results = {}
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            filename = os.path.basename(csv_file)
            results[filename] = df
        except Exception as e:
            print(f"Warning: Could not load {csv_file}: {e}")
    
    return results


def filter_by_models(
    df: pd.DataFrame,
    student_model: Optional[str] = None,
    generator_model: Optional[str] = None,
) -> pd.DataFrame:
    """
    Filter DataFrame by student and/or generator model.
    
    Args:
        df: DataFrame with student_model and generator_model columns
        student_model: Filter by this student model (if None, no filter)
        generator_model: Filter by this generator model (if None, no filter)
        
    Returns:
        Filtered DataFrame
    """
    mask = pd.Series([True] * len(df))
    
    if student_model is not None and "student_model" in df.columns:
        mask = mask & (df["student_model"].astype(str) == str(student_model))
    
    if generator_model is not None and "generator_model" in df.columns:
        mask = mask & (df["generator_model"].astype(str) == str(generator_model))
    
    return df[mask].copy()


def get_model_combinations(
    answer_dfs: Dict[str, pd.DataFrame],
) -> List[Tuple[str, str, str]]:
    """
    Extract all unique (student_model, generator_model, subject) combinations.
    
    Args:
        answer_dfs: Dict mapping identifier -> DataFrame
        
    Returns:
        List of (student_model, generator_model, subject) tuples
    """
    combinations = set()
    
    for key, df in answer_dfs.items():
        if len(df) == 0:
            continue
        
        student_models = df["student_model"].unique() if "student_model" in df.columns else [""]
        generator_models = df["generator_model"].unique() if "generator_model" in df.columns else [""]
        
        # Try to infer subject from filename if key is a filename
        subject = str(key)
        if isinstance(key, str) and "_" in key:
            # Try to extract subject from filename like "model_Physics_answers.csv"
            parts = key.replace("_answers.csv", "").split("_")
            if len(parts) >= 2:
                # Assume last part before "_answers.csv" is subject
                subject = parts[-1]
        
        for student in student_models:
            for generator in generator_models:
                combinations.add((str(student), str(generator), subject))
    
    return sorted(list(combinations))

