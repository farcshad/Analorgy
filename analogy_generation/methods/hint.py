"""Hint Generation - short non-analogy hints."""
import os
import asyncio
from datetime import datetime
from typing import List, Dict, Any

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from ..core.csv_utils import safe_upsert_rows
from ..core.json_utils import _parse_with_fallback, _maybe_save_raw
from ..core.csv_lookup import lookup_existing_fields
from ..core.config import get_config

# Configs
HINT_CONCURRENCY = int(os.environ.get("HINT_CONCURRENCY", "4"))


# Schema
class HintOut(BaseModel):
    hint_text: str = Field(
        ...,
        description="Brief hint nudging the method/idea, not the answer."
    )


# Prompt
hint_prompt = """
You are given a science question{concept_clause}.
Write a concise HINT (not an analogy) that nudges how to think about solving it.

Rules:
- ≤ 40 words.
- No numbers, equations, or final answer.
- Focus on the method/idea to recall or apply.
- Avoid revealing the full solution.
- DO NOT REVEAL THE ANSWER IN THE HINT.

{concept_block}
Question:
{question}

Return ONLY valid JSON for this schema:
{format_instructions}
""".strip()

# Parser
hint_parser = PydanticOutputParser(pydantic_object=HintOut)


# LLM factory
def _get_llm_hint(model_name: str) -> ChatOpenAI:
    """Build a ChatOpenAI client bound to BASE_URL/OPENAI_API_KEY."""
    BASE_URL = get_config("BASE_URL")
    OPENAI_API_KEY = get_config("OPENAI_API_KEY")
    if BASE_URL is None or OPENAI_API_KEY is None:
        raise RuntimeError("BASE_URL and OPENAI_API_KEY must be set via set_config()")
    
    extra = {}
    try:
        extra["response_format"] = {"type": "json_object"}
    except Exception:
        extra = {}
    return ChatOpenAI(
        model=model_name,
        temperature=0,
        api_key=OPENAI_API_KEY,
        base_url=BASE_URL,
        **extra,
    )


# Core LLM call
def _build_hint(question: str, concept: str, llm: ChatOpenAI, model_name: str, qid: str) -> HintOut:
    c_clause = " and an associated concept" if concept.strip() else ""
    c_block = f"Concept: {concept.strip()}\n" if concept.strip() else ""
    prompt = hint_prompt.format(
        concept_clause=c_clause,
        concept_block=c_block,
        question=question,
        format_instructions=hint_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("HINT_text", model_name, qid, raw)
    # Fall back to empty text rather than throwing
    return _parse_with_fallback(raw, hint_parser, default_value={"hint_text": ""})


# Graph
def _build_hint_graph(llm: ChatOpenAI, model_name: str):
    class HINTState(dict):
        question: str
        qid: str
        concept: str
        hint_text: str

    def generate_hint_node(state: HINTState):
        h = _build_hint(state["question"], state["concept"], llm, model_name, state["qid"])
        state["hint_text"] = (h.hint_text or "").strip()
        return state

    builder = StateGraph(HINTState)
    builder.add_node("generate_hint", generate_hint_node)
    builder.set_entry_point("generate_hint")
    builder.add_edge("generate_hint", END)
    return builder.compile()


# Async runner
async def _run_hint_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    - Loads SAG concept (if present) from the subject CSV for each question/model
    - Generates hint
    - Upserts into the same CSV (preserving existing PAG/SAG fields)
    """
    question_uid = get_config("question_uid")
    build_choices = get_config("build_choices")
    if question_uid is None or build_choices is None:
        raise RuntimeError("question_uid and build_choices must be set via set_config()")
    
    llm = _get_llm_hint(generator_model)
    graph = _build_hint_graph(llm, generator_model)

    # Prepare inputs with existing concept (if any)
    inputs, qids, existing_fields = [], [], []
    for _, row in subject_df.iterrows():
        qid = question_uid(row["Question"])
        qids.append(qid)
        exist = lookup_existing_fields(
            subject_name, qid, generator_model,
            ["pag_concepts_json", "pag_analogy_text", "sag_concept", "sag_analogy_text", "hint_text"]
        )
        existing_fields.append(exist)
        concept = exist.get("sag_concept", "").strip()
        inputs.append({"question": row["Question"], "qid": qid, "concept": concept, "hint_text": ""})

    outputs = await graph.abatch(inputs, max_concurrency=HINT_CONCURRENCY)

    rows_to_upsert: List[Dict[str, Any]] = []
    for (idx, (_, src_row)) in enumerate(subject_df.iterrows()):
        out = outputs[idx] if idx < len(outputs) else {}
        qid = qids[idx]
        exist = existing_fields[idx]

        hint_text = (out.get("hint_text", "") if isinstance(out, dict) else "").strip()
        if not hint_text:
            # preserve existing if ours is empty
            hint_text = exist.get("hint_text", "")

        rows_to_upsert.append({
            "question_uid": qid,
            "generator_model": generator_model,
            "created_at": datetime.utcnow().isoformat(),

            # Original dataset columns
            "High-level domain": src_row["High-level domain"],
            "Subdomain": src_row.get("Subdomain", ""),
            "Question": src_row["Question"],
            "Correct Answer": src_row["Correct Answer"],
            "Incorrect Answer 1": src_row["Incorrect Answer 1"],
            "Incorrect Answer 2": src_row["Incorrect Answer 2"],
            "Incorrect Answer 3": src_row["Incorrect Answer 3"],

            "choices": build_choices(src_row),

            # Preserve prior PAG/SAG fields
            "pag_concepts_json": exist.get("pag_concepts_json", ""),
            "pag_analogy_text": exist.get("pag_analogy_text", ""),
            "sag_concept": exist.get("sag_concept", ""),
            "sag_analogy_text": exist.get("sag_analogy_text", ""),

            # Write hint
            "hint_text": hint_text,
        })

    # Upsert (updates placeholder or exact rows; dedup by (qid, model))
    safe_upsert_rows(subject_name, rows_to_upsert)


# Async-safe entry points
async def run_hint_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Notebook-friendly API (await me)."""
    required = [
        "High-level domain", "Subdomain", "Question",
        "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
    ]
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_hint_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    print(f"[done] HINT finished for {subject_name} with model='{generator_model}'.")


def run_hint_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Script-friendly API."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Please call the async API instead:\n"
            "    await run_hint_for_subject_async(subject_df, subject_name, generator_model)"
        )
    except RuntimeError:
        pass

    asyncio.run(_run_hint_async(subject_df.reset_index(drop=True), subject_name, generator_model))
    print(f"[done] HINT finished for {subject_name} with model='{generator_model}'.")

