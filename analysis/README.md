# Analysis Pipeline

A system for analyzing question answering results and comparing different model combinations.

## Overview

The analysis pipeline helps you:
- Calculate accuracies for different QA methods (baseline, PAG, SAG, HINT, MCSAG, LSAG)
- Compare different student models
- Compare different generator models
- Generate summary tables and reports

## Structure

```
analysis/
├── __init__.py          # Main API exports
├── core/                # Core utilities
│   ├── accuracy_calculator.py  # Accuracy calculation functions
│   └── data_loader.py          # Data loading utilities
└── comparison.py        # Comparison and aggregation utilities
```

## Usage

### Basic Setup

```python
from analysis import load_answer_csvs, compare_methods

# Load all answer CSVs from output directory
answer_dfs = load_answer_csvs()

# Compare methods across all model combinations
comparison = compare_methods(answer_dfs)
print(comparison)
```

### Compare Student Models

Compare how different student models perform with the same generator:

```python
from analysis import compare_students

# Compare student models for a specific generator
student_comparison = compare_students(
    answer_dfs,
    generator_model="openai/gpt-4o",
    subject="Physics",  # Optional: filter by subject
    methods=["baseline", "pag", "sag", "hint"]
)
print(student_comparison)
```

### Compare Generator Models

Compare how different generator models help the same student:

```python
from analysis import compare_generators

# Compare generator models for a specific student
generator_comparison = compare_generators(
    answer_dfs,
    student_model="openai/gpt-4o-mini",
    subject="Biology",  # Optional: filter by subject
    methods=["baseline", "pag", "sag"]
)
print(generator_comparison)
```

### Calculate Accuracies for Specific Data

```python
from analysis import calculate_method_accuracies
import pandas as pd

# Load a specific answer CSV
df = pd.read_csv("output/gpt-4o-mini_Physics_answers.csv")

# Calculate accuracies for all methods
accuracies = calculate_method_accuracies(df)
print(accuracies)
# Output: {'baseline': 45.2, 'pag': 52.3, 'sag': 50.1, ...}
```

### Generate Summary Table

```python
from analysis import generate_summary_table

# Generate comprehensive summary
summary = generate_summary_table(
    answer_dfs,
    methods=["baseline", "pag", "sag", "hint", "mcsag", "lsag"]
)

# Save to CSV
summary.to_csv("analysis_summary.csv", index=False)
```

### Filter by Models

```python
from analysis import filter_by_models
import pandas as pd

df = pd.read_csv("output/gpt-4o-mini_Physics_answers.csv")

# Filter to specific student/generator combination
filtered = filter_by_models(
    df,
    student_model="openai/gpt-4o-mini",
    generator_model="openai/gpt-4o"
)

# Calculate accuracy for filtered data
from analysis import calculate_accuracy
acc = calculate_accuracy(filtered, "final_answer_pag")
print(f"PAG accuracy: {acc:.2f}%")
```

## Accuracy Calculation

The accuracy calculation:
1. Extracts predicted answer letters ('a', 'b', 'c', 'd', or 'n') from `final_answer_*` columns
2. Extracts correct answer letters from the "Correct Answer" column
3. Computes percentage of correct predictions
4. Only counts rows where both prediction and correct answer are available

## Output Format

Comparison DataFrames typically have:
- **Rows**: Model combinations (student_model, generator_model, subject)
- **Columns**: Methods (baseline, pag, sag, etc.)
- **Values**: Accuracy percentages (0-100)

## Examples

### Example 1: Compare All Methods

```python
from analysis import load_answer_csvs, compare_methods

answer_dfs = load_answer_csvs()
comparison = compare_methods(answer_dfs)

# Display results
print(comparison.to_string())
```

### Example 2: Find Best Student Model

```python
from analysis import compare_students

# Compare students for GPT-4o generator
results = compare_students(
    answer_dfs,
    generator_model="openai/gpt-4o",
    methods=["baseline", "pag"]
)

# Find best student for PAG
best_student = results.loc[results["pag"].idxmax()]
print(f"Best student: {best_student['student_model']}")
print(f"PAG accuracy: {best_student['pag']:.2f}%")
```

### Example 3: Analyze by Subject

```python
from analysis import calculate_all_accuracies

# Calculate accuracies for all combinations
acc_df = calculate_all_accuracies(answer_dfs)

# Filter to Physics only
physics_acc = acc_df[acc_df["subject"] == "Physics"]

# Group by method and calculate average
avg_by_method = physics_acc.groupby("method")["accuracy"].mean()
print(avg_by_method)
```

