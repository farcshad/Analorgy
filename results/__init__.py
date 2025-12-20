"""
Results Aggregation

Utilities for aggregating question answering results by student model.
"""
from .aggregator import (
    aggregate_by_student,
    aggregate_all_students,
    get_results_folder,
    list_student_models,
)

__all__ = [
    "aggregate_by_student",
    "aggregate_all_students",
    "get_results_folder",
    "list_student_models",
]

