"""Single-Concept Analogy Generation (SAG) - concise single-concept analogies."""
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
SAG_CONCURRENCY = int(os.environ.get("SAG_CONCURRENCY", "4"))


# Schemas
class SAGConcept(BaseModel):
    concept: str = Field(..., description="The single most central scientific concept for answering the question.")


class SAGAnalogy(BaseModel):
    sag_analogy: str = Field(..., description="Analogy explaining the concept (concise, max ~150 words).")


# Prompts
single_concept_extraction_prompt = """
Given a scientific question, identify the single **most central** scientific concept needed to answer it.

This is the scientific question:
{question}

Return your output in JSON that fits this schema:
{format_instructions}
""".strip()

sag_analogy_prompt = """
Write an analogy that explains the concept to a student at a high level.

Rules:
- Keep it concise (≤ 150 words).
- No equations, numbers, or the final answer.
- Do not name other scientific terms beyond the given concept.
- Focus on intuition and the *method* one would use.
- THE MOST IMPORTANT RULE: DO NOT REVEAL THE ANSWER IN THE ANALOGY.
- DO NOT REVEAL THE ANSWER IN THE ANALOGY.
Concept: {concept}

Return ONLY valid JSON for this schema:
{format_instructions}
""".strip()

# Parsers
sag_concept_parser = PydanticOutputParser(pydantic_object=SAGConcept)
sag_analogy_parser = PydanticOutputParser(pydantic_object=SAGAnalogy)


# LLM factory
def _get_llm_sag(model_name: str) -> ChatOpenAI:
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
def _extract_sag_concept(question: str, llm: ChatOpenAI, model_name: str, qid: str) -> SAGConcept:
    prompt = single_concept_extraction_prompt.format(
        question=question,
        format_instructions=sag_concept_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("SAG_concept", model_name, qid, raw)
    return _parse_with_fallback(raw, sag_concept_parser, default_value={"concept": ""})


def _build_sag_analogy(concept: str, llm: ChatOpenAI, model_name: str, qid: str) -> SAGAnalogy:
    prompt = sag_analogy_prompt.format(
        concept=concept,
        format_instructions=sag_analogy_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("SAG_analogy", model_name, qid, raw)
    return _parse_with_fallback(raw, sag_analogy_parser, default_value={"sag_analogy": ""})


# Graph
def _build_sag_graph(llm: ChatOpenAI, model_name: str):
    class SAGState(dict):
        question: str
        qid: str
        concept: str
        analogy_text: str

    def extract_concept_node(state: SAGState):
        c = _extract_sag_concept(state["question"], llm, model_name, state["qid"])
        state["concept"] = (c.concept or "").strip()
        return state

    def generate_sag_analogy_node(state: SAGState):
        a = _build_sag_analogy(state["concept"], llm, model_name, state["qid"])
        state["analogy_text"] = (a.sag_analogy or "").strip()
        return state

    builder = StateGraph(SAGState)
    builder.add_node("extract_concept", extract_concept_node)
    builder.add_node("generate_sag_analogy", generate_sag_analogy_node)
    builder.set_entry_point("extract_concept")
    builder.add_edge("extract_concept", "generate_sag_analogy")
    builder.add_edge("generate_sag_analogy", END)
    return builder.compile()


# Async runner
async def _run_sag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Builds a LangGraph with the given model and processes all rows concurrently."""
    question_uid = get_config("question_uid")
    build_choices = get_config("build_choices")
    if question_uid is None or build_choices is None:
        raise RuntimeError("question_uid and build_choices must be set via set_config()")
    
    llm = _get_llm_sag(generator_model)
    graph = _build_sag_graph(llm, generator_model)

    inputs, qids = [], []
    for _, row in subject_df.iterrows():
        qid = question_uid(row["Question"])
        qids.append(qid)
        inputs.append({"question": row["Question"], "qid": qid, "concept": "", "analogy_text": ""})

    outputs = await graph.abatch(inputs, max_concurrency=SAG_CONCURRENCY)

    rows_to_upsert: List[Dict[str, Any]] = []
    for (idx, (_, src_row)) in enumerate(subject_df.iterrows()):
        out = outputs[idx] if idx < len(outputs) else {}
        qid = qids[idx]
        sag_concept = (out.get("concept", "") if isinstance(out, dict) else "").strip()
        sag_analogy_text = (out.get("analogy_text", "") if isinstance(out, dict) else "").strip()

        # Preserve existing fields (esp. PAG) so we don't overwrite with blanks
        existing = lookup_existing_fields(
            subject_name, qid, generator_model,
            ["pag_concepts_json", "pag_analogy_text", "sag_concept", "sag_analogy_text", "hint_text"]
        )

        rows_to_upsert.append({
            "question_uid": qid,
            "generator_model": generator_model,
            "created_at": datetime.utcnow().isoformat(),

            # original dataset columns
            "High-level domain": src_row["High-level domain"],
            "Subdomain": src_row.get("Subdomain", ""),
            "Question": src_row["Question"],
            "Correct Answer": src_row["Correct Answer"],
            "Incorrect Answer 1": src_row["Incorrect Answer 1"],
            "Incorrect Answer 2": src_row["Incorrect Answer 2"],
            "Incorrect Answer 3": src_row["Incorrect Answer 3"],

            "choices": build_choices(src_row),

            # keep prior PAG columns (if any)
            "pag_concepts_json": existing.get("pag_concepts_json", ""),
            "pag_analogy_text": existing.get("pag_analogy_text", ""),

            # write SAG outputs
            "sag_concept": sag_concept or existing.get("sag_concept", ""),
            "sag_analogy_text": sag_analogy_text or existing.get("sag_analogy_text", ""),

            # keep prior hint (if any)
            "hint_text": existing.get("hint_text", ""),
        })

    # Upsert (updates placeholder or exact rows; dedup by (qid, model))
    safe_upsert_rows(subject_name, rows_to_upsert)


# Async-safe entry points
async def run_sag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Notebook-friendly API (await me)."""
    required = [
        "High-level domain", "Subdomain", "Question",
        "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
    ]
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_sag_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    print(f"[done] SAG finished for {subject_name} with model='{generator_model}'.")


def run_sag_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Script-friendly API."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Please call the async API instead:\n"
            "    await run_sag_for_subject_async(subject_df, subject_name, generator_model)"
        )
    except RuntimeError:
        pass

    asyncio.run(_run_sag_async(subject_df.reset_index(drop=True), subject_name, generator_model))
    print(f"[done] SAG finished for {subject_name} with model='{generator_model}'.")

