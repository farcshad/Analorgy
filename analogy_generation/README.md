# Analogy Generation Pipeline

A modular system for generating different types of analogies for scientific questions from the GPQA dataset.

## Structure

```
analogy_generation/
├── __init__.py          # Main API exports
├── core/                 # Core utilities
│   ├── config.py        # Configuration and constants
│   ├── csv_utils.py     # CSV reading/writing utilities
│   ├── csv_lookup.py    # CSV field lookup utilities
│   └── json_utils.py    # JSON parsing with fallbacks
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

```python
from analogy_generation import set_config
import hashlib

# Map subject names to CSV file paths
set_config("SUBJECT_TO_FILENAME", {
    "Physics": "data/gpqa_main/gpqa_physics.csv",
    "Biology": "data/gpqa_main/gpqa_biology.csv",
    "Chemistry": "data/gpqa_main/gpqa_chemistry.csv",
})

# API configuration
set_config("BASE_URL", "https://api.openrouter.ai/api/v1")
set_config("OPENAI_API_KEY", "your-api-key-here")

# Helper functions
set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest()[:16])
set_config("build_choices", lambda row: f"{row['Correct Answer']} | {row['Incorrect Answer 1']} | {row['Incorrect Answer 2']} | {row['Incorrect Answer 3']}")

# Output directory (optional, defaults to current directory)
set_config("OUTPUT_DIR", "output")
```

## Usage

### In Jupyter Notebooks (Async API)

```python
from analogy_generation import generate_pag_async, generate_all_async

# Generate PAG for all subjects
await generate_pag_async("openai/gpt-4")

# Generate all methods sequentially
await generate_all_async("openai/gpt-4")

# Generate for specific subjects
subject_dfs = {
    "Physics": physics_df,
    "Chemistry": chemistry_df,
}
await generate_pag_async("openai/gpt-4", subject_dfs=subject_dfs)
```

### In Python Scripts (Sync API)

```python
from analogy_generation import generate_pag, generate_all

# Generate PAG for all subjects
generate_pag("openai/gpt-4")

# Generate all methods sequentially
generate_all("openai/gpt-4")
```

### Individual Methods

Each method can be run individually:

- `generate_pag_async()` / `generate_pag()` - Progressive Analogy Generation
- `generate_sag_async()` / `generate_sag()` - Single-Concept Analogy Generation
- `generate_hint_async()` / `generate_hint()` - Hint Generation
- `generate_mcsag_async()` / `generate_mcsag()` - Multi-Concept SAG
- `generate_lsag_async()` / `generate_lsag()` - Long Single-Concept Analogy Generation

### Per-Subject APIs

You can also run methods for individual subjects:

```python
from analogy_generation import run_pag_for_subject_async

await run_pag_for_subject_async(
    subject_df=physics_df,
    subject_name="Physics",
    generator_model="openai/gpt-4"
)
```

## Archiving and Export

```python
from analogy_generation import write_full_corpus_zip, export_merged_corpus_csv

# Create a ZIP archive with all subject CSVs
zip_info = write_full_corpus_zip(include_logs=False, tag="v1")
print(zip_info["local_path"])

# Export merged CSV with all subjects
merged_info = export_merged_corpus_csv(output_filename="gpqa_all_subjects.csv")
print(merged_info["local_path"])
```

## Methods Overview

1. **PAG (Progressive Analogy Generation)**: Builds analogies step by step, with each step extending the previous ones
2. **SAG (Single-Concept Analogy Generation)**: Generates concise analogies for a single central concept
3. **HINT**: Generates short non-analogy hints
4. **MCSAG (Multi-Concept SAG)**: Generates independent analogies for multiple concepts
5. **LSAG (Long Single-Concept Analogy Generation)**: Generates extended analogies for a single concept

## Migration from Old Code

The old `analogy_generation_base_old.py` file has been refactored into this modular structure. The main changes:

1. **Configuration**: Instead of global variables, use `set_config()` and `get_config()`
2. **Imports**: Import from `analogy_generation` instead of using global functions
3. **Structure**: Code is now organized into logical modules

The functionality remains the same, but the code is now more maintainable and easier to extend.

