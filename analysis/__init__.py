"""
Analysis Pipeline

A system for analyzing question answering results and comparing different model combinations.

Main Components:
- Core utilities: Accuracy calculation, data loading
- Comparison: Compare methods, students, and generators
- Reports: Generate summary tables and reports

Usage:
    from analysis import load_answer_csvs, compare_methods, compare_students
    
    # Load all answer CSVs
    answer_dfs = load_answer_csvs()
    
    # Compare methods
    comparison = compare_methods(answer_dfs)
    
    # Compare different student models
    student_comparison = compare_students(
        answer_dfs,
        generator_model="openai/gpt-4o",
        methods=["baseline", "pag", "sag"]
    )
"""
from .core import (
    calculate_accuracy,
    calculate_method_accuracies,
    calculate_all_accuracies,
    load_answer_csvs,
    filter_by_models,
    get_model_combinations,
)
from .comparison import (
    compare_methods,
    compare_students,
    compare_generators,
    generate_summary_table,
)

__all__ = [
    # Core utilities
    "calculate_accuracy",
    "calculate_method_accuracies",
    "calculate_all_accuracies",
    "load_answer_csvs",
    "filter_by_models",
    "get_model_combinations",
    # Comparison
    "compare_methods",
    "compare_students",
    "compare_generators",
    "generate_summary_table",
]

