# Analogy Generation Pipeline

A modular Python system for generating different types of analogies for scientific questions. Supports multiple datasets through flexible column mapping and works with various LLM providers via model loaders.

## Features

- **Multiple Analogy Types**:
  - **PAG** (Progressive Analogy Generation): Builds analogies step-by-step, with each step extending previous ones
  - **SAG** (Single-Concept Analogy Generation): Concise analogies for a single central concept
  - **HINT**: Short non-analogy hints
  - **MCSAG** (Multi-Concept SAG): Independent analogies for multiple concepts
  - **LSAG** (Long Single-Concept Analogy Generation): Extended analogies for a single concept

- **Flexible Dataset Support**: Works with any dataset structure through configurable column mapping
- **Multiple Model Providers**: Supports OpenRouter, Avalai, HuggingFace, and any OpenAI-compatible API
- **Async/Sync APIs**: Works in both Jupyter notebooks and Python scripts
- **CSV Management**: Automatic upsert logic preserves existing data and handles placeholders

## Installation

```bash
# Install required packages
pip install pandas langchain langchain-openai langchain-huggingface langgraph pydantic
```

## Quick Start

### 1. Basic Setup

```python
import pandas as pd
import hashlib
from model_loader import load_model_openrouter
from analogy_generation import set_config, generate_pag_async

# Load your data
df = pd.read_csv("data/gpqa_main/gpqa_physics.csv")

# Configure the system
set_config("SUBJECT_TO_FILENAME", {
    "Physics": "data/gpqa_main/gpqa_physics.csv",
})

set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest()[:16])
set_config("build_choices", lambda row: f"{row['Correct Answer']} | {row['Incorrect Answer 1']} | {row['Incorrect Answer 2']} | {row['Incorrect Answer 3']}")

# Load model
model = load_model_openrouter("openai/gpt-4o-mini", temperature=0)

# Generate analogies
await generate_pag_async(model, subject_dfs={"Physics": df.head(10)})
```

### 2. Using Model Name String (Alternative)

```python
from analogy_generation import set_config, generate_pag_async

# Configure API credentials
set_config("BASE_URL", "https://api.openrouter.ai/api/v1")
set_config("OPENAI_API_KEY", "your-api-key")

# Use model name string
await generate_pag_async("openai/gpt-4o-mini", subject_dfs={"Physics": df})
```

## Project Structure

```
Analorgy/
├── analogy_generation/          # Main package
│   ├── __init__.py              # Public API
│   ├── core/                    # Core utilities
│   │   ├── config.py           # Configuration management
│   │   ├── csv_utils.py        # CSV reading/writing
│   │   ├── csv_lookup.py       # Field lookup utilities
│   │   ├── column_mapping.py   # Flexible column mapping
│   │   ├── json_utils.py       # JSON parsing with fallbacks
│   │   └── model_utils.py      # Model instance handling
│   ├── methods/                 # Analogy generation methods
│   │   ├── pag.py              # Progressive Analogy Generation
│   │   ├── sag.py              # Single-Concept Analogy Generation
│   │   ├── hint.py             # Hint Generation
│   │   ├── mcsag.py            # Multi-Concept SAG
│   │   └── lsag.py             # Long Single-Concept Analogy Generation
│   ├── wrappers.py              # High-level wrappers
│   ├── archiver.py              # Archive and export utilities
│   └── README.md                # Detailed documentation
├── model_loader.py              # Model loading utilities
├── data/                        # Dataset files
│   └── gpqa_main/
│       ├── gpqa_physics.csv
│       ├── gpqa_biology.csv
│       └── gpqa_chemistry.csv
└── README.md                    # This file
```

## Configuration

### Required Configuration

```python
from analogy_generation import set_config

# Map subject names to output CSV paths
set_config("SUBJECT_TO_FILENAME", {
    "Physics": "data/gpqa_main/gpqa_physics.csv",
    "Biology": "data/gpqa_main/gpqa_biology.csv",
    "Chemistry": "data/gpqa_main/gpqa_chemistry.csv",
})

# Question UID generator (creates unique ID for each question)
set_config("question_uid", lambda q: hashlib.md5(q.encode()).hexdigest()[:16])

# Choices builder (formats answer choices for display)
set_config("build_choices", lambda row: f"{row['Correct Answer']} | {row['Incorrect Answer 1']} | {row['Incorrect Answer 2']} | {row['Incorrect Answer 3']}")
```

### Optional Configuration

```python
# Output directory for archives/exports
set_config("OUTPUT_DIR", "output")

# API configuration (if using model name strings)
set_config("BASE_URL", "https://api.openrouter.ai/api/v1")
set_config("OPENAI_API_KEY", "your-api-key")

# Custom column mapping (for non-GPQA datasets)
set_config("COLUMN_MAP", {
    "question": "your_question_column",
    "correct_answer": "your_answer_column",
    "incorrect_answer_1": "distractor_1",
    "incorrect_answer_2": "distractor_2",
    "incorrect_answer_3": "distractor_3",
    "domain": "subject",      # Optional
    "subdomain": "topic",     # Optional
})
```

## Usage Examples

### Example 1: Generate PAG for All Subjects

```python
from model_loader import load_model_openrouter
from analogy_generation import generate_pag_async
import pandas as pd

# Load data
fs = pd.read_csv("data/gpqa_main/gpqa_physics.csv")
bs = pd.read_csv("data/gpqa_main/gpqa_biology.csv")
cs = pd.read_csv("data/gpqa_main/gpqa_chemistry.csv")

# Load model
model = load_model_openrouter("openai/gpt-4o-mini", temperature=0)

# Generate for all subjects
subject_dfs = {
    "Physics": fs,
    "Biology": bs,
    "Chemistry": cs,
}

await generate_pag_async(model, subject_dfs=subject_dfs)
```

### Example 2: Generate All Methods Sequentially

```python
from analogy_generation import generate_all_async

# Run PAG → SAG → MCSAG → HINT for all subjects
await generate_all_async(model, subject_dfs=subject_dfs)
```

### Example 3: Custom Dataset

```python
# Load your custom dataset
custom_df = pd.read_csv("your_custom_data.csv")

# Configure column mapping
set_config("COLUMN_MAP", {
    "question": "question_text",
    "correct_answer": "answer",
    "incorrect_answer_1": "wrong_1",
    "incorrect_answer_2": "wrong_2",
    "incorrect_answer_3": "wrong_3",
})

# Update build_choices to match your column names
set_config("build_choices", lambda row: f"{row['answer']} | {row['wrong_1']} | {row['wrong_2']} | {row['wrong_3']}")

# Generate
await generate_pag_async(model, subject_dfs={"CustomSubject": custom_df})
```

### Example 4: Single Subject

```python
from analogy_generation import run_pag_for_subject_async

await run_pag_for_subject_async(
    subject_df=fs.head(10),
    subject_name="Physics",
    generator_model=model
)
```

## Model Loaders

The system supports multiple model providers through `model_loader.py`:

### OpenRouter

```python
from model_loader import load_model_openrouter

model = load_model_openrouter(
    model_name="openai/gpt-4o-mini",
    temperature=0,
    extra={"response_format": {"type": "json_object"}}
)
```

### Avalai

```python
from model_loader import load_model_avalai

model = load_model_avalai(
    model_name="your-model",
    temperature=0
)
```

### HuggingFace

```python
from model_loader import load_model_huggingface

model = load_model_huggingface(
    model_name="meta-llama/Llama-2-7b-chat-hf",
    device="cuda",  # or "cpu"
    load_in_8bit=True
)
```

## Data Format

### Input CSV Format

Your input CSV should have these columns (or configure `COLUMN_MAP`):

- **Question**: The question text (required)
- **Correct Answer**: The correct answer (required)
- **Incorrect Answer 1/2/3**: Distractor answers (required)
- **High-level domain**: Subject/domain (optional)
- **Subdomain**: Topic/subdomain (optional)

### Output CSV Format

The output CSV includes:
- All original columns from your dataset
- `question_uid`: Unique identifier for each question
- `generator_model`: Model used for generation
- `created_at`: Timestamp
- `choices`: Formatted answer choices
- `pag_concepts_json`: PAG concepts (JSON)
- `pag_analogy_text`: PAG analogy text
- `sag_concept`: SAG concept
- `sag_analogy_text`: SAG analogy text
- `hint_text`: Hint text
- `mcsag_concepts_json`: MCSAG concepts (JSON)
- `mcsag_analogies_text`: MCSAG analogies text
- `lsag_concept`: LSAG concept
- `lsag_analogy_text`: LSAG analogy text

## Archiving and Export

```python
from analogy_generation import write_full_corpus_zip, export_merged_corpus_csv

# Create ZIP archive with all subject CSVs
zip_info = write_full_corpus_zip(include_logs=False, tag="v1")
print(f"Archive created: {zip_info['local_path']}")

# Export merged CSV with all subjects
merged_info = export_merged_corpus_csv(output_filename="all_subjects.csv")
print(f"Merged CSV: {merged_info['local_path']}")
```

## API Reference

### High-Level Wrappers

- `generate_pag_async(model, subject_dfs)` - Generate PAG for all subjects
- `generate_sag_async(model, subject_dfs)` - Generate SAG for all subjects
- `generate_hint_async(model, subject_dfs)` - Generate hints for all subjects
- `generate_mcsag_async(model, subject_dfs)` - Generate MCSAG for all subjects
- `generate_lsag_async(model, subject_dfs)` - Generate LSAG for all subjects
- `generate_all_async(model, subject_dfs)` - Generate all methods sequentially

### Per-Subject APIs

- `run_pag_for_subject_async(subject_df, subject_name, generator_model)`
- `run_sag_for_subject_async(subject_df, subject_name, generator_model)`
- `run_hint_for_subject_async(subject_df, subject_name, generator_model)`
- `run_mcsag_for_subject_async(subject_df, subject_name, generator_model)`
- `run_lsag_for_subject_async(subject_df, subject_name, generator_model)`

### Configuration

- `set_config(key, value)` - Set configuration value
- `get_config(key, default=None)` - Get configuration value

## Environment Variables

Set these environment variables for API keys:

```bash
export OPENROUTER_API_KEY="your-key"
export AVALAI_API_KEY="your-key"
export HUGGINGFACE_API_KEY="your-key"
```

## Troubleshooting

### Import Errors

If you get import errors in Jupyter, restart the kernel or reload modules:

```python
import importlib
import sys
if 'analogy_generation' in sys.modules:
    importlib.reload(sys.modules['analogy_generation'])
```

### Missing Columns

If you get column errors, configure `COLUMN_MAP` to match your dataset:

```python
set_config("COLUMN_MAP", {
    "question": "your_question_column",
    # ... etc
})
```

### Model Name Extraction

If model names aren't extracted correctly, you can manually set them:

```python
from analogy_generation.core import get_model_name
model_name = get_model_name(model)  # Will extract from model instance
```

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

