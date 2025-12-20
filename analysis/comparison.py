"""Comparison and aggregation utilities."""
from typing import Dict, List, Optional
import pandas as pd
from .core.accuracy_calculator import calculate_all_accuracies
from .core.data_loader import load_answer_csvs, filter_by_models, get_model_combinations


def compare_methods(
    answer_dfs: Dict[str, pd.DataFrame],
    methods: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compare accuracy across different methods.
    
    Args:
        answer_dfs: Dict mapping identifier -> DataFrame
        methods: List of method suffixes to compare
        
    Returns:
        DataFrame with comparison results
    """
    acc_df = calculate_all_accuracies(answer_dfs, methods)
    
    # Pivot to have methods as columns
    pivot_df = acc_df.pivot_table(
        index=["student_model", "generator_model", "subject"],
        columns="method",
        values="accuracy",
        aggfunc="first"
    ).reset_index()
    
    return pivot_df


def compare_students(
    answer_dfs: Dict[str, pd.DataFrame],
    generator_model: str,
    subject: Optional[str] = None,
    methods: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compare different student models for a given generator model.
    
    Args:
        answer_dfs: Dict mapping identifier -> DataFrame
        generator_model: Generator model to filter by
        subject: Subject to filter by (if None, aggregates across all)
        methods: List of method suffixes to compare
        
    Returns:
        DataFrame with student_model as rows and methods as columns
    """
    # Filter by generator model
    filtered = {}
    for key, df in answer_dfs.items():
        filtered_df = filter_by_models(df, generator_model=generator_model)
        if len(filtered_df) > 0:
            if subject is None:
                filtered[key] = filtered_df
            else:
                # Filter by subject if specified (would need subject column in DataFrame)
                filtered[key] = filtered_df
    
    acc_df = calculate_all_accuracies(filtered, methods)
    
    if subject is not None:
        acc_df = acc_df[acc_df["subject"] == subject]
    
    # Pivot to have methods as columns
    pivot_df = acc_df.pivot_table(
        index="student_model",
        columns="method",
        values="accuracy",
        aggfunc="mean"  # Average across subjects if multiple
    ).reset_index()
    
    return pivot_df


def compare_generators(
    answer_dfs: Dict[str, pd.DataFrame],
    student_model: str,
    subject: Optional[str] = None,
    methods: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compare different generator models for a given student model.
    
    Args:
        answer_dfs: Dict mapping identifier -> DataFrame
        student_model: Student model to filter by
        subject: Subject to filter by (if None, aggregates across all)
        methods: List of method suffixes to compare
        
    Returns:
        DataFrame with generator_model as rows and methods as columns
    """
    # Filter by student model
    filtered = {}
    for key, df in answer_dfs.items():
        filtered_df = filter_by_models(df, student_model=student_model)
        if len(filtered_df) > 0:
            filtered[key] = filtered_df
    
    acc_df = calculate_all_accuracies(filtered, methods)
    
    if subject is not None:
        acc_df = acc_df[acc_df["subject"] == subject]
    
    # Pivot to have methods as columns
    pivot_df = acc_df.pivot_table(
        index="generator_model",
        columns="method",
        values="accuracy",
        aggfunc="mean"  # Average across subjects if multiple
    ).reset_index()
    
    return pivot_df


def generate_summary_table(
    answer_dfs: Dict[str, pd.DataFrame],
    methods: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Generate a comprehensive summary table with all model combinations.
    
    Args:
        answer_dfs: Dict mapping identifier -> DataFrame
        methods: List of method suffixes to include
        
    Returns:
        DataFrame with all combinations and their accuracies
    """
    acc_df = calculate_all_accuracies(answer_dfs, methods)
    
    # Add summary statistics
    summary = acc_df.groupby(["student_model", "generator_model", "method"]).agg({
        "accuracy": ["mean", "std", "count"]
    }).reset_index()
    
    summary.columns = ["student_model", "generator_model", "method", "mean_accuracy", "std_accuracy", "count"]
    
    return summary

