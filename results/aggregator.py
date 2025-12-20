"""Aggregate question answering results by student model."""
import os
import glob
from typing import Dict, List, Optional
import pandas as pd
from question_answering.core.csv_utils import sanitize_model_name, ANSWER_COLS, ensure_answer_cols
from analogy_generation.core.config import get_config


def get_results_folder() -> str:
    """Get the results folder path."""
    results_dir = get_config("RESULTS_DIR", "results")
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


def aggregate_by_student(
    student_model: str,
    output_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
) -> str:
    """
    Aggregate all answer CSVs for a specific student model into a single CSV.
    
    Args:
        student_model: Student model name to aggregate
        output_dir: Directory containing answer CSVs (default: OUTPUT_DIR from config)
        results_dir: Directory to save aggregated results (default: RESULTS_DIR from config or "results")
        
    Returns:
        Path to the aggregated CSV file
    """
    if output_dir is None:
        output_dir = get_config("OUTPUT_DIR", "output")
    
    if results_dir is None:
        results_dir = get_results_folder()
    
    # Find all answer CSVs for this student model
    safe_student_name = sanitize_model_name(student_model)
    pattern = os.path.join(output_dir, f"{safe_student_name}_*_answers.csv")
    csv_files = glob.glob(pattern)
    
    if not csv_files:
        print(f"[warning] No answer CSVs found for student model: {student_model}")
        return None
    
    # Load and combine all CSVs
    all_dfs = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            # Filter to only this student model (in case of naming collisions)
            if "student_model" in df.columns:
                df = df[df["student_model"].astype(str) == str(student_model)].copy()
            if len(df) > 0:
                all_dfs.append(df)
        except Exception as e:
            print(f"[warning] Could not load {csv_file}: {e}")
    
    if not all_dfs:
        print(f"[warning] No data found for student model: {student_model}")
        return None
    
    # Combine all DataFrames
    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df = ensure_answer_cols(combined_df)
    
    # Sort by created_at, then by subject, then by question_uid
    sort_columns = []
    if "created_at" in combined_df.columns:
        sort_columns.append("created_at")
    if "High-level domain" in combined_df.columns:
        sort_columns.append("High-level domain")
    if "question_uid" in combined_df.columns:
        sort_columns.append("question_uid")
    
    if sort_columns:
        combined_df = combined_df.sort_values(sort_columns).reset_index(drop=True)
    
    # Remove duplicates (keep last)
    if "question_uid" in combined_df.columns and "generator_model" in combined_df.columns:
        combined_df = combined_df.drop_duplicates(
            subset=["question_uid", "generator_model"],
            keep="last"
        ).reset_index(drop=True)
    
    # Save to results folder
    output_filename = f"{safe_student_name}_all_answers.csv"
    output_path = os.path.join(results_dir, output_filename)
    combined_df.to_csv(output_path, index=False, encoding="utf-8")
    
    print(f"[aggregate] Created {output_path} with {len(combined_df)} rows from {len(csv_files)} files")
    return output_path


def aggregate_all_students(
    output_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
) -> Dict[str, str]:
    """
    Aggregate all answer CSVs for all student models.
    
    Args:
        output_dir: Directory containing answer CSVs (default: OUTPUT_DIR from config)
        results_dir: Directory to save aggregated results (default: RESULTS_DIR from config or "results")
        
    Returns:
        Dict mapping student_model -> output_csv_path
    """
    if output_dir is None:
        output_dir = get_config("OUTPUT_DIR", "output")
    
    # Find all answer CSV files
    pattern = os.path.join(output_dir, "*_answers.csv")
    csv_files = glob.glob(pattern)
    
    # Extract unique student models
    student_models = set()
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        # Format: {student_model}_{subject}_answers.csv
        if "_answers.csv" in filename:
            parts = filename.replace("_answers.csv", "").split("_")
            # Try to extract student model (everything except last part which is subject)
            # This is a heuristic - might need adjustment based on actual naming
            if len(parts) >= 2:
                # Assume last part is subject, rest is student model
                # But student model might have underscores, so we need to check the CSV
                try:
                    df = pd.read_csv(csv_file, nrows=1)
                    if "student_model" in df.columns and len(df) > 0:
                        student_model = str(df["student_model"].iloc[0])
                        if student_model:
                            student_models.add(student_model)
                except:
                    pass
    
    # Also try to get from existing CSVs more reliably
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            if "student_model" in df.columns:
                unique_students = df["student_model"].unique()
                for student in unique_students:
                    if student and str(student) != "nan":
                        student_models.add(str(student))
        except:
            pass
    
    if not student_models:
        print("[warning] No student models found in answer CSVs")
        return {}
    
    # Aggregate each student model
    results = {}
    for student_model in sorted(student_models):
        output_path = aggregate_by_student(student_model, output_dir, results_dir)
        if output_path:
            results[student_model] = output_path
    
    print(f"[aggregate] Aggregated {len(results)} student models")
    return results


def list_student_models(output_dir: Optional[str] = None) -> List[str]:
    """
    List all unique student models found in answer CSVs.
    
    Args:
        output_dir: Directory containing answer CSVs (default: OUTPUT_DIR from config)
        
    Returns:
        List of student model names
    """
    if output_dir is None:
        output_dir = get_config("OUTPUT_DIR", "output")
    
    pattern = os.path.join(output_dir, "*_answers.csv")
    csv_files = glob.glob(pattern)
    
    student_models = set()
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            if "student_model" in df.columns:
                unique_students = df["student_model"].unique()
                for student in unique_students:
                    if student and str(student) != "nan" and str(student).strip():
                        student_models.add(str(student).strip())
        except:
            pass
    
    return sorted(list(student_models))

