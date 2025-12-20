# Results Aggregation

Utilities for aggregating question answering results by student model.

## Overview

The results module aggregates all answer CSVs from the question answering pipeline and organizes them by student model. Each student model gets a single CSV file containing all their answers across all subjects and generator models.

## Usage

### Aggregate All Students

```python
from results import aggregate_all_students

# Aggregate all student models into results folder
results = aggregate_all_students()

# Results is a dict: {student_model: csv_path}
for student_model, csv_path in results.items():
    print(f"{student_model}: {csv_path}")
```

### Aggregate Single Student

```python
from results import aggregate_by_student

# Aggregate answers for a specific student model
csv_path = aggregate_by_student("openai/gpt-4o-mini")
print(f"Aggregated CSV: {csv_path}")
```

### List Available Student Models

```python
from results import list_student_models

# Get list of all student models that have answer CSVs
students = list_student_models()
print(f"Found {len(students)} student models: {students}")
```

## Configuration

Set the results directory (optional, defaults to "results"):

```python
from analogy_generation import set_config

set_config("RESULTS_DIR", "results")
```

## Output Format

Each aggregated CSV file contains:
- All columns from the original answer CSVs
- Answers from all subjects (Physics, Biology, Chemistry, etc.)
- Answers from all generator models
- Sorted by `created_at`, then by subject, then by `question_uid`
- Duplicates removed (keeps most recent)

## File Naming

Aggregated files are named: `{sanitized_student_model}_all_answers.csv`

For example:
- `openai_gpt-4o-mini_all_answers.csv`
- `meta-llama_llama-3-1-405b-instruct_all_answers.csv`

## Example Workflow

```python
from question_answering import run_qa_all_subjects_async
from results import aggregate_all_students
import pandas as pd

# 1. Run QA for multiple student models
student_models = [
    load_model_openrouter("openai/gpt-4o-mini"),
    load_model_openrouter("openai/gpt-4o"),
]

for student_model in student_models:
    await run_qa_all_subjects_async(
        generator_model="openai/gpt-4o",
        student_model=student_model,
        subject_dfs=subject_dfs
    )

# 2. Aggregate all results
results = aggregate_all_students()

# 3. Load and analyze a specific student's results
student_df = pd.read_csv(results["openai/gpt-4o-mini"])
print(f"Total answers: {len(student_df)}")
print(f"Subjects: {student_df['High-level domain'].unique()}")
```

