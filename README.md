# Analogy Generation and Question Answering Pipeline

A modular Python system for generating different types of analogies for scientific questions and evaluating how well models answer questions with and without analogies. Supports multiple datasets through flexible column mapping and works with various LLM providers via model loaders.

## Features

### Analogy Generation
- **Multiple Analogy Types**:
  - **PAG** (Progressive Analogy Generation): Builds analogies step-by-step, with each step extending previous ones
  - **SAG** (Single-Concept Analogy Generation): Concise analogies for a single central concept
  - **HINT**: Short non-analogy hints
  - **MCSAG** (Multi-Concept SAG): Independent analogies for multiple concepts
  - **LSAG** (Long Single-Concept Analogy Generation): Extended analogies for a single concept

### Question Answering
- **Multiple QA Methods**: Evaluate models answering questions with baseline (no analogy), PAG, SAG, HINT, MCSAG, and LSAG
- **Answer Extraction**: Robust extraction of final answer letters from raw model outputs
- **Concurrent Processing**: Async processing with configurable concurrency

### Analysis
- **Accuracy Calculation**: Calculate accuracies for different methods and model combinations
- **Model Comparison**: Compare different student models and generator models
- **Summary Reports**: Generate comprehensive summary tables

### System Features
- **Flexible Dataset Support**: Works with any dataset structure through configurable column mapping
  - **New Format**: Supports datasets with `options` as JSON array (GPQA, MMLU, ARC) - handles variable number of options
  - **Legacy Format**: Supports datasets with separate `Incorrect Answer 1/2/3` columns
- **Multiple Model Providers**: Supports OpenRouter, Avalai, HuggingFace, and any OpenAI-compatible API
- **Async/Sync APIs**: Works in both Jupyter notebooks and Python scripts
- **CSV Management**: Automatic upsert logic preserves existing data and handles placeholders

## Installation

```bash
# Install required packages
pip install pandas langchain langchain-openai langchain-huggingface langgraph pydantic
```

## Project Structure

```
Analorgy/
├── analogy_generation/      # Analogy generation pipeline
│   ├── core/               # Core utilities (CSV, JSON, config, column mapping)
│   ├── methods/            # Individual analogy generation methods
│   ├── wrappers.py         # High-level APIs for all subjects
│   └── archiver.py         # Archive and export utilities
├── question_answering/      # Question answering pipeline
│   ├── core/               # Core utilities (prompts, extraction, CSV)
│   ├── runner.py           # Main orchestrator for all QA methods
│   ├── wrappers.py         # High-level APIs
│   ├── extraction.py       # Re-extract final answers
│   └── retry.py            # Retry utilities for failed extractions
├── analysis/               # Analysis and comparison utilities
│   ├── core/               # Accuracy calculation and data loading
│   └── comparison.py       # Comparison and aggregation functions
├── results/                # Results aggregation
│   └── aggregator.py       # Aggregate answers by student model
├── data/                   # Dataset files
│   └── gpqa_main/         # GPQA dataset files
├── model_loader.py         # Model loading utilities
├── test1.ipynb            # Test notebook
└── README.md              # This file
```

## Quick Start

### 1. Basic Setup

```python
import pandas as pd
import hashlib
from model_loader import load_model_openrouter
from analogy_generation import set_config, generate_pag_async
from question_answering import run_qa_all_subjects_async
from analysis import load_answer_csvs, compare_methods

# Load your data
df = pd.read_csv("data/gpqa_main/gpqa_physics.csv")

# Configure the system
set_config("SUBJECT_TO_FILENAME", {
    "Physics": "data/gpqa_main/gpqa_physics.csv",
    "Biology": "data/gpqa_main/gpqa_biology.csv",
    "Chemistry": "data/gpqa_main/gpqa_chemistry.csv",
})

set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest()[:16])
set_config("build_choices", lambda row: f"{row['Correct Answer']} | {row['Incorrect Answer 1']} | {row['Incorrect Answer 2']} | {row['Incorrect Answer 3']}")
set_config("OUTPUT_DIR", "output")
```

### 2. Generate Analogies

```python
# Load generator model
generator_model = load_model_openrouter("openai/gpt-4o-mini", temperature=0)

# Load data (new format with options as JSON array)
import pandas as pd
gpqa_df = pd.read_csv("data/GPQA_data.csv")
mmlu_df = pd.read_csv("data/MMLU_data.csv")
arc_df = pd.read_csv("data/ARC_data.csv")

# Generate analogies for all datasets
subject_dfs = {
    "GPQA": gpqa_df.head(10),  # Test with 10 rows
    "MMLU": mmlu_df.head(10),
    "ARC": arc_df.head(10),
}

await generate_pag_async(generator_model, subject_dfs=subject_dfs)
```

### 3. Run Question Answering

```python
# Load student model
student_model = load_model_openrouter("openai/gpt-4o-mini", temperature=0)

# Run QA for all subjects
await run_qa_all_subjects_async(
    generator_model="openai/gpt-4o-mini",  # Model that generated analogies
    student_model=student_model,           # Model answering questions
    subject_dfs=subject_dfs
)
```

### 4. Aggregate Results by Student

```python
from results import aggregate_all_students

# Aggregate all student models into results folder
results = aggregate_all_students()
# Creates: results/{student_model}_all_answers.csv for each student
```

### 5. Analyze Results

```python
# Load answer CSVs
answer_dfs = load_answer_csvs()

# Compare methods
comparison = compare_methods(answer_dfs)
print(comparison)

# Compare student models
student_comparison = compare_students(
    answer_dfs,
    generator_model="openai/gpt-4o-mini",
    methods=["baseline", "pag", "sag"]
)
print(student_comparison)
```

## Configuration

### Required Configuration

```python
from analogy_generation import set_config

# Map subject names to output CSV paths
# For new format (GPQA, MMLU, ARC with options as JSON array):
set_config("SUBJECT_TO_FILENAME", {
    "GPQA": "data/GPQA_data.csv",
    "MMLU": "data/MMLU_data.csv",
    "ARC": "data/ARC_data.csv",
})

# For legacy format (separate incorrect answer columns):
# set_config("SUBJECT_TO_FILENAME", {
#     "Physics": "data/gpqa_main/gpqa_physics.csv",
#     "Biology": "data/gpqa_main/gpqa_biology.csv",
#     "Chemistry": "data/gpqa_main/gpqa_chemistry.csv",
# })

# Question UID generator (creates unique ID for each question)
set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest()[:16])

# Choices builder (optional - defaults to parsing options JSON array)
# For new format, you can omit this and it will auto-parse the options column
# For custom formatting:
# set_config("build_choices", lambda row: " | ".join(json.loads(row['options'])))
```

### Optional Configuration

```python
# Output directory for archives/exports
set_config("OUTPUT_DIR", "output")

# API configuration (if using model name strings)
set_config("BASE_URL", "https://api.openrouter.ai/api/v1")
set_config("OPENAI_API_KEY", "your-api-key")

# Custom column mapping (for non-standard datasets)
# The system automatically detects the format:
# - New format: columns "question", "options" (JSON array), "correct answer", "macro subject", "micro subject"
# - Legacy format: columns "Question", "Correct Answer", "Incorrect Answer 1/2/3", "High-level domain", "Subdomain"

# If your dataset uses different column names, you can customize:
set_config("COLUMN_MAP", {
    "question": "your_question_column",
    "correct_answer": "your_answer_column",
    "options": "your_options_column",  # JSON array for new format
    "domain": "subject",      # Optional
    "subdomain": "topic",     # Optional
})
```

## Usage Examples

### Example 1: Complete Pipeline

```python
from model_loader import load_model_openrouter
from analogy_generation import generate_all_async
from question_answering import run_qa_all_subjects_async
from results import aggregate_all_students
from analysis import load_answer_csvs, compare_methods

# 1. Generate all analogy types
generator_model = load_model_openrouter("openai/gpt-4o", temperature=0)
await generate_all_async(generator_model, subject_dfs=subject_dfs)

# 2. Run QA with multiple student models
student_models = [
    load_model_openrouter("openai/gpt-4o-mini", temperature=0),
    load_model_openrouter("openai/gpt-4o", temperature=0),
]

for student_model in student_models:
    await run_qa_all_subjects_async(
        generator_model="openai/gpt-4o",
        student_model=student_model,
        subject_dfs=subject_dfs
    )

# 3. Aggregate results by student model
aggregated = aggregate_all_students()
# Creates: results/{student_model}_all_answers.csv for each student

# 4. Analyze results
answer_dfs = load_answer_csvs()
comparison = compare_methods(answer_dfs)
comparison.to_csv("results_comparison.csv", index=False)
```

### Example 2: Custom Column Mapping

```python
# For datasets with different column names
set_config("COLUMN_MAP", {
    "question": "question_text",
    "correct_answer": "answer",
    "incorrect_answer_1": "distractor_1",
    "incorrect_answer_2": "distractor_2",
    "incorrect_answer_3": "distractor_3",
})

# Now use the pipeline as normal
await generate_pag_async(model, subject_dfs=subject_dfs)
```

### Example 3: Compare Different Generator Models

```python
from analysis import compare_generators

# Generate analogies with different models
generators = ["openai/gpt-4o", "openai/gpt-4o-mini"]
for gen_model in generators:
    model = load_model_openrouter(gen_model, temperature=0)
    await generate_pag_async(model, subject_dfs=subject_dfs)

# Run QA with same student model
student_model = load_model_openrouter("openai/gpt-4o-mini", temperature=0)
for gen_model in generators:
    await run_qa_all_subjects_async(
        generator_model=gen_model,
        student_model=student_model,
        subject_dfs=subject_dfs
    )

# Compare which generator helps most
answer_dfs = load_answer_csvs()
comparison = compare_generators(
    answer_dfs,
    student_model="openai/gpt-4o-mini",
    methods=["baseline", "pag"]
)
print(comparison)
```

## Module Documentation

### Analogy Generation (`analogy_generation/`)

See `analogy_generation/README.md` for detailed documentation.

**Main APIs:**
- `generate_pag_async(model, subject_dfs)` - Generate PAG for all subjects
- `generate_sag_async(model, subject_dfs)` - Generate SAG for all subjects
- `generate_hint_async(model, subject_dfs)` - Generate hints for all subjects
- `generate_mcsag_async(model, subject_dfs)` - Generate MCSAG for all subjects
- `generate_lsag_async(model, subject_dfs)` - Generate LSAG for all subjects
- `generate_all_async(model, subject_dfs)` - Generate all methods sequentially

### Question Answering (`question_answering/`)

See `question_answering/README.md` for detailed documentation.

**Main APIs:**
- `run_qa_for_subject_async(subject_df, subject_name, generator_model, student_model)` - Run QA for one subject
- `run_qa_all_subjects_async(generator_model, student_model, subject_dfs)` - Run QA for all subjects
- `extract_final_answers_inplace(csv_path)` - Re-extract final answers from raw answers

### Analysis (`analysis/`)

See `analysis/README.md` for detailed documentation.

**Main APIs:**
- `load_answer_csvs(output_dir)` - Load all answer CSV files
- `compare_methods(answer_dfs)` - Compare accuracy across methods
- `compare_students(answer_dfs, generator_model)` - Compare different student models
- `compare_generators(answer_dfs, student_model)` - Compare different generator models
- `generate_summary_table(answer_dfs)` - Generate comprehensive summary

### Results Aggregation (`results/`)

See `results/README.md` for detailed documentation.

**Main APIs:**
- `aggregate_by_student(student_model)` - Aggregate all answers for one student model
- `aggregate_all_students()` - Aggregate all student models into results folder
- `list_student_models()` - List all available student models

## Input Data Format

### Required Columns
- **Question**: The question text (required)
- **Correct Answer**: The correct answer (required)
- **Incorrect Answer 1/2/3**: Distractor answers (required)

### Optional Columns
- **High-level domain**: Subject/domain (optional)
- **Subdomain**: Topic/subdomain (optional)

### Custom Column Mapping

If your dataset uses different column names, configure the mapping:

```python
set_config("COLUMN_MAP", {
    "question": "your_question_col",
    "correct_answer": "your_answer_col",
    "incorrect_answer_1": "distractor_1",
    "incorrect_answer_2": "distractor_2",
    "incorrect_answer_3": "distractor_3",
    "domain": "subject",      # Optional
    "subdomain": "topic",     # Optional
})
```

## Output Files

### Analogy Generation Output

CSV files with columns:
- All original columns from your dataset
- `question_uid`: Unique identifier
- `generator_model`: Model used for generation
- `created_at`: Timestamp
- `choices`: Formatted answer choices
- `pag_concepts_json`, `pag_analogy_text`: PAG outputs
- `sag_concept`, `sag_analogy_text`: SAG outputs
- `hint_text`: Hint outputs
- `mcsag_concepts_json`, `mcsag_analogies_text`: MCSAG outputs
- `lsag_concept`, `lsag_analogy_text`: LSAG outputs

### Question Answering Output

CSV files named: `{student_model}_{subject}_answers.csv`

Columns include:
- Metadata: `question_uid`, `student_model`, `generator_model`, `created_at`
- Original data: Question, answers, domain, subdomain, choices
- Context provenance: All analogy texts used
- Raw answers: `raw_answer_baseline`, `raw_answer_pag`, etc.
- Final answers: `final_answer_baseline`, `final_answer_pag`, etc. (extracted letters: 'a', 'b', 'c', 'd', or 'n')

## Concurrency Control

Control concurrency with environment variables:

```bash
# Analogy generation concurrency
export PAG_CONCURRENCY=4
export SAG_CONCURRENCY=8

# Question answering concurrency
export QA_CONCURRENCY=8
```

## Model Support

The pipeline works with any model instance that can be loaded via `model_loader`:

- **OpenRouter models**: `load_model_openrouter("openai/gpt-4o")`
- **HuggingFace models**: `load_model_huggingface("meta-llama/Llama-2-7b-chat-hf")`
- **Avalai models**: `load_model_avalai("model-name")`
- **Any LangChain-compatible chat model**

Just pass the loaded model instance to the generation/QA functions.

## Troubleshooting

### Import Errors

If you encounter import errors in Jupyter notebooks, try:

```python
# Force reload modules
import importlib
import sys
modules_to_remove = [k for k in sys.modules.keys() if k.startswith('analogy_generation')]
for mod in modules_to_remove:
    del sys.modules[mod]
```

### Missing Analogies

If QA fails because analogies are missing:

1. Make sure you've run analogy generation first
2. Verify `SUBJECT_TO_FILENAME` points to the correct CSV files
3. Check that `generator_model` name matches what was used for generation

### Accuracy Calculation Issues

If accuracy calculation seems incorrect:

1. Verify the "Correct Answer" column format
2. Check that `final_answer_*` columns contain valid letters ('a', 'b', 'c', 'd', or 'n')
3. Ensure answer extraction ran successfully

## License

[Add your license here]

## Citation

[Add citation information here]
