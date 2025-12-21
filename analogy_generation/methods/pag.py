"""Progressive Analogy Generation (PAG) - builds analogies step by step."""
import os
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import StateGraph, END

from ..core.csv_utils import safe_upsert_rows
from ..core.json_utils import _parse_with_fallback, _maybe_save_raw
from ..core.model_utils import get_model_instance, get_model_name, ModelType
from ..core.column_mapping import get_column_name, get_required_columns, extract_row_data, build_output_row, build_choices_from_row
from ..core.config import get_config

# Configs
PAG_CONCURRENCY = int(os.environ.get("PAG_CONCURRENCY", "4"))


# Schemas
class ConceptList(BaseModel):
    concept_list: List[str] = Field(
        ...,
        description="Ordered list of the key scientific concepts, starting from the most fundamental to the most advanced. names only (no explanations)",
    )


class AnalogyStep(BaseModel):
    concept: str = Field(..., description="The concept being explained.")
    analogy: str = Field(
        ...,
        description="An analogy that extends and incorporates all previous analogies, adding this new concept naturally.",
    )


class AnalogyChain(BaseModel):
    steps: List[AnalogyStep] = Field(..., description="A list of analogies, each extending the previous ones.")


# Prompts
concept_extraction_prompt = """
Given a scientific question, you should extract the key scientific concepts required to answer it.
Instead of a single concept, produce a **list of concepts (concept_list)** arranged in logical order:
- The first item should be the simplest or most fundamental concept.
- Each following item should build upon the previous one, leading step by step to the final, more complex concept needed to answer the question.
- There should be at most 10 concepts

This is a scientific question:
{question}

Return your output in JSON format that fits the schema:
{format_instructions}
""".strip()

analogy_prompt = """
You are given an ordered list of scientific concepts.
Create a progressive sequence of analogies where each step builds on the previous ones:

- Begin with a simple analogy for the first concept.
- For the i-th concept, extend the analogy you have been building so far.
- Each new analogy must **reuse elements from the previous analogies** so the story grows naturally.
- Do NOT reveal, directly name, or hint at the actual scientific concepts in the analogy.
- Do NOT insert actual numbers, equations, or the final computed answer.
- Analogies should describe the *idea or method* (e.g., finding a shared rhythm), not the final solution.
- The analogy must stand alone as a coherent story (no scientific words, no technical jargon).
- The final analogy should stop at describing the method for combining cycles, but must NOT give the actual numerical answer.
- Each analogy should be concise (≤100 tokens). DO NOT OVER PASS 100 TOKENS.


Concept list: {concepts}

Return your output only as valid JSON matching this schema, with no extra explanations:
{format_instructions}
""".strip()

# Parsers
concepts_parser = PydanticOutputParser(pydantic_object=ConceptList)
analogy_parser = PydanticOutputParser(pydantic_object=AnalogyChain)


# Core LLM calls
def _extract_concepts(question: str, llm: BaseChatModel, model_name: str, qid: str) -> ConceptList:
    prompt = concept_extraction_prompt.format(
        question=question,
        format_instructions=concepts_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("PAG_concepts", model_name, qid, raw)
    return _parse_with_fallback(
        raw, concepts_parser, schema_key_hint="concept_list", default_value={"concept_list": []}
    )


def _build_progressive_analogy(concepts: List[str], llm: BaseChatModel, model_name: str, qid: str) -> AnalogyChain:
    prompt = analogy_prompt.format(
        concepts=concepts,
        format_instructions=analogy_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("PAG_analogy", model_name, qid, raw)
    return _parse_with_fallback(
        raw,
        analogy_parser,
        default_value={"steps": [{"concept": "(unspecified)", "analogy": ""}]},
    )


# LangGraph graph
def _build_pag_graph(llm: BaseChatModel, model_name: str):
    class PAGState(dict):
        question: str
        qid: str
        concepts: List[str]
        analogy_text: str

    def extract_concepts_node(state: PAGState):
        cl = _extract_concepts(state["question"], llm, model_name, state["qid"])
        state["concepts"] = cl.concept_list or []
        return state

    def generate_analogies_node(state: PAGState):
        chain = _build_progressive_analogy(state["concepts"], llm, model_name, state["qid"])
        parts = []
        for step in (chain.steps or []):
            parts.append(f"Concept: {step.concept}\nAnalogy: {step.analogy}")
        state["analogy_text"] = "\n\n".join(parts).strip()
        return state

    builder = StateGraph(PAGState)
    builder.add_node("extract_concepts", extract_concepts_node)
    builder.add_node("generate_analogies", generate_analogies_node)
    builder.set_entry_point("extract_concepts")
    builder.add_edge("extract_concepts", "generate_analogies")
    builder.add_edge("generate_analogies", END)
    return builder.compile()


# Async runner
async def _run_pag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: ModelType):
    """Builds a LangGraph with the given model and processes all rows concurrently."""
    question_uid = get_config("question_uid")
    build_choices = get_config("build_choices")
    if question_uid is None or build_choices is None:
        raise RuntimeError("question_uid and build_choices must be set via set_config()")
    
    llm = get_model_instance(generator_model)
    model_name = get_model_name(generator_model)
    graph = _build_pag_graph(llm, model_name)

    # Build inputs & qids
    inputs, qids = [], []
    question_col = get_column_name("question")
    for _, row in subject_df.iterrows():
        question_text = row[question_col]
        qid = question_uid(question_text)
        qids.append(qid)
        inputs.append({"question": question_text, "qid": qid, "concepts": [], "analogy_text": ""})

    # Run with bounded concurrency
    total = len(inputs)
    if total > 0:
        print(f"  Processing {total} questions (concurrency={PAG_CONCURRENCY})...")
    
    outputs = await graph.abatch(inputs, max_concurrency=PAG_CONCURRENCY)
    
    if total > 0:
        print(f"  ✓ Completed all {total} questions")

    # Convert states to CSV rows
    rows_to_append: List[Dict[str, Any]] = []
    for (idx, (_, src_row)) in enumerate(subject_df.iterrows()):
        out = outputs[idx] if idx < len(outputs) else {}
        qid = qids[idx]
        concepts = out.get("concepts", []) if isinstance(out, dict) else []
        analogy_text = out.get("analogy_text", "") if isinstance(out, dict) else ""

        try:
            concepts_json = json.dumps(concepts, ensure_ascii=False)
        except Exception:
            concepts_json = json.dumps([str(x) for x in concepts], ensure_ascii=False)

        # Extract row data using column mapping
        row_data = extract_row_data(src_row)
        
        # Build choices - use configured function or fallback to helper
        build_choices_func = get_config("build_choices")
        if build_choices_func:
            try:
                choices_text = build_choices_func(src_row)
            except Exception:
                choices_text = build_choices_from_row(src_row)
        else:
            choices_text = build_choices_from_row(src_row)
        
        # Build output row - only include PAG fields (not other methods)
        output_row = build_output_row(
            qid=qid,
            model_name=model_name,
            src_row_data=row_data,
            choices=choices_text,
            pag_concepts_json=concepts_json,
            pag_analogy_text=(analogy_text or "").strip(),
            # Don't add empty fields for other methods - they'll be added when those methods run
        )
        rows_to_append.append(output_row)

    # Upsert (dedupe by (question_uid, generator_model))
    safe_upsert_rows(subject_name, rows_to_append)


# Async-safe entry points
async def run_pag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: ModelType):
    """Notebook-friendly API: await this in Jupyter/Colab."""
    required = get_required_columns()
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_pag_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    model_name = get_model_name(generator_model)
    print(f"[done] PAG finished for {subject_name} with model='{model_name}'.")


def run_pag_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: ModelType):
    """Script-friendly API: call this in plain .py files."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Please call the async API instead:\n"
            "    await run_pag_for_subject_async(subject_df, subject_name, generator_model)"
        )
    except RuntimeError:
        pass

    asyncio.run(_run_pag_async(subject_df.reset_index(drop=True), subject_name, generator_model))
    model_name = get_model_name(generator_model)
    print(f"[done] PAG finished for {subject_name} with model='{model_name}'.")

