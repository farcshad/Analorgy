# Analogy Generation Pipeline

A modular system for generating different types of analogies for scientific questions. Works with any dataset structure through configurable column mapping.

## Structure

```
analogy_generation/
├── __init__.py          # Main API exports
├── core/                 # Core utilities
│   ├── config.py        # Configuration and constants
│   ├── csv_utils.py     # CSV reading/writing utilities
│   ├── csv_lookup.py    # CSV field lookup utilities
│   ├── column_mapping.py # Flexible column mapping for different datasets
│   ├── json_utils.py    # JSON parsing with fallbacks
│   └── model_utils.py   # Model instance handling
├── methods/             # Individual analogy generation methods
│   ├── pag.py          # Progressive Analogy Generation
│   ├── sag.py          # Single-Concept Analogy Generation
│   ├── hint.py         # Hint Generation
│   ├── mcsag.py        # Multi-Concept SAG
│   └── lsag.py         # Long Single-Concept Analogy Generation
├── wrappers.py          # High-level wrappers for all subjects
└── archiver.py          # Archive and export utilities
```

## Setup

Before using the pipeline, you need to configure it with your settings:

### Basic Configuration

```python
from analogy_generation import set_config
import hashlib

# Map subject names to CSV file paths
set_config("SUBJECT_TO_FILENAME", {
    "Physics": "data/gpqa_main/gpqa_physics.csv",
    "Biology": "data/gpqa_main/gpqa_biology.csv",
    "Chemistry": "data/gpqa_main/gpqa_chemistry.csv",
})

# API configuration (if using string model names)
set_config("BASE_URL", "https://api.openrouter.ai/api/v1")
set_config("OPENAI_API_KEY", "your-api-key-here")

# Helper functions
set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest()[:16])
set_config("build_choices", lambda row: f"{row['Correct Answer']} | {row['Incorrect Answer 1']} | {row['Incorrect Answer 2']} | {row['Incorrect Answer 3']}")

# Output directory (optional, defaults to current directory)
set_config("OUTPUT_DIR", "output")
```

### Custom Column Mapping (for non-GPQA datasets)

If your dataset uses different column names, configure the mapping:

```python
# Example: Custom dataset with different column names
set_config("COLUMN_MAP", {
    "question": "question_text",           # Your dataset's question column
    "correct_answer": "answer",            # Your dataset's correct answer column
    "incorrect_answer_1": "distractor_1", # Your dataset's first distractor
    "incorrect_answer_2": "distractor_2", # Your dataset's second distractor
    "incorrect_answer_3": "distractor_3", # Your dataset's third distractor
    "domain": "subject",                   # Optional: domain/subject column
    "subdomain": "topic",                 # Optional: subdomain/topic column
})

# If your dataset doesn't have domain/subdomain columns, you can omit them:
set_config("COLUMN_MAP", {
    "question": "question_text",
    "correct_answer": "answer",
    "incorrect_answer_1": "distractor_1",
    "incorrect_answer_2": "distractor_2",
    "incorrect_answer_3": "distractor_3",
    # domain and subdomain are optional
})
```

## Usage

### Using Model Loader (Recommended)

```python
from model_loader import load_model_openrouter
from analogy_generation import set_config, generate_pag_async
import pandas as pd

# Load your data
df = pd.read_csv("your_data.csv")

# Configure (with custom column mapping if needed)
set_config("COLUMN_MAP", {
    "question": "your_question_col",
    "correct_answer": "your_answer_col",
    # ... etc
})

# Load model
model = load_model_openrouter("openai/gpt-4o-mini", temperature=0)

# Generate analogies
subject_dfs = {"YourSubject": df.head(10)}  # Test with 10 rows
await generate_pag_async(model, subject_dfs=subject_dfs)
```

### Using Model Name String (Backward Compatible)

```python
from analogy_generation import generate_pag_async

# Generate PAG for all subjects
await generate_pag_async("openai/gpt-4")

# Generate all methods sequentially
await generate_all_async("openai/gpt-4")
```

## Methods Overview

1. **PAG (Progressive Analogy Generation)**: Builds analogies step by step, with each step extending the previous ones
2. **SAG (Single-Concept Analogy Generation)**: Generates concise analogies for a single central concept
3. **HINT**: Generates short non-analogy hints
4. **MCSAG (Multi-Concept SAG)**: Generates independent analogies for multiple concepts
5. **LSAG (Long Single-Concept Analogy Generation)**: Generates extended analogies for a single concept

## Column Mapping Details

The system uses logical column names internally and maps them to your actual column names:

- `question`: The question text (required)
- `correct_answer`: The correct answer (required)
- `incorrect_answer_1`, `incorrect_answer_2`, `incorrect_answer_3`: Distractors (required)
- `domain`: Subject/domain (optional)
- `subdomain`: Topic/subdomain (optional)

All original columns from your dataset are preserved in the output CSV.
