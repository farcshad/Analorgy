"""Progressive Analogy Generation (PAG) - builds analogies step by step."""
import os
import json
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


# LLM factory
def _get_llm(model_name: str) -> ChatOpenAI:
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


# Core LLM calls
def _extract_concepts(question: str, llm: ChatOpenAI, model_name: str, qid: str) -> ConceptList:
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


def _build_progressive_analogy(concepts: List[str], llm: ChatOpenAI, model_name: str, qid: str) -> AnalogyChain:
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
def _build_pag_graph(llm: ChatOpenAI, model_name: str):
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
async def _run_pag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Builds a LangGraph with the given model and processes all rows concurrently."""
    question_uid = get_config("question_uid")
    build_choices = get_config("build_choices")
    if question_uid is None or build_choices is None:
        raise RuntimeError("question_uid and build_choices must be set via set_config()")
    
    llm = _get_llm(generator_model)
    graph = _build_pag_graph(llm, generator_model)

    # Build inputs & qids
    inputs, qids = [], []
    for _, row in subject_df.iterrows():
        qid = question_uid(row["Question"])
        qids.append(qid)
        inputs.append({"question": row["Question"], "qid": qid, "concepts": [], "analogy_text": ""})

    # Run with bounded concurrency
    outputs = await graph.abatch(inputs, max_concurrency=PAG_CONCURRENCY)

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

        rows_to_append.append({
            # identity / metadata
            "question_uid": qid,
            "generator_model": generator_model,
            "created_at": datetime.utcnow().isoformat(),

            # original dataset columns (exact names preserved)
            "High-level domain": src_row["High-level domain"],
            "Subdomain": src_row.get("Subdomain", ""),
            "Question": src_row["Question"],
            "Correct Answer": src_row["Correct Answer"],
            "Incorrect Answer 1": src_row["Incorrect Answer 1"],
            "Incorrect Answer 2": src_row["Incorrect Answer 2"],
            "Incorrect Answer 3": src_row["Incorrect Answer 3"],

            # convenience display
            "choices": build_choices(src_row),

            # PAG outputs
            "pag_concepts_json": concepts_json,
            "pag_analogy_text": (analogy_text or "").strip(),

            # leave these for later phases (SAG/HINT)
            "sag_concept": "",
            "sag_analogy_text": "",
            "hint_text": "",
        })

    # Upsert (dedupe by (question_uid, generator_model))
    safe_upsert_rows(subject_name, rows_to_append)


# Async-safe entry points
async def run_pag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Notebook-friendly API: await this in Jupyter/Colab."""
    required = [
        "High-level domain", "Subdomain", "Question",
        "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
    ]
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_pag_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    print(f"[done] PAG finished for {subject_name} with model='{generator_model}'.")


def run_pag_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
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
    print(f"[done] PAG finished for {subject_name} with model='{generator_model}'.")

