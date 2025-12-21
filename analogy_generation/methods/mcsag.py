"""Multi-Concept SAG (MCSAG) - independent analogies for each concept."""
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
from ..core.csv_lookup import lookup_existing_fields
from ..core.config import get_config
from ..core.column_mapping import extract_row_data, build_output_row, build_choices_from_row, get_required_columns
from .pag import _extract_concepts  # Reuse concept extraction from PAG

# Configs
MCSAG_CONCURRENCY = int(os.environ.get("MCSAG_CONCURRENCY", "8"))


# Schemas
class McSAGItem(BaseModel):
    concept: str = Field(..., description="The concept this analogy explains (as provided).")
    analogy: str = Field(
        ...,
        description="A concise, standalone analogy for this single concept. No equations, numbers, or the final answer."
    )


class McSAGList(BaseModel):
    items: List[McSAGItem] = Field(..., description="One item per concept, in the same order as the input list.")


# Parser
mcsag_parser = PydanticOutputParser(pydantic_object=McSAGList)


# Prompt
independent_analogies_prompt = """
You are given an ordered list of scientific concepts. For EACH concept, write a concise analogy that stands on its own.

Rules for each analogy:
- Explain only the single concept in everyday terms.
- Do NOT build on or refer to previous analogies; each analogy must be independent.
- Do NOT reveal scientific terms beyond the concept name itself.
- No equations, no numbers, and do NOT give the final problem answer.
- Focus on intuition and the method one would use related to that concept.
- Keep each analogy ≤ 100 tokens.

Concept list (ordered): {concepts}

Return ONLY valid JSON matching this schema:
{format_instructions}
""".strip()


# LLM factory
def _get_llm_mcsag(model_name: str) -> ChatOpenAI:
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
def _generate_independent_analogies(concepts: List[str], llm: ChatOpenAI, model_name: str, qid: str) -> McSAGList:
    prompt = independent_analogies_prompt.format(
        concepts=concepts,
        format_instructions=mcsag_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("MCSAG_analogies", model_name, qid, raw)

    # Try strict parse, then fallbacks
    obj = _parse_with_fallback(
        raw,
        mcsag_parser,
        default_value={"items": [{"concept": c, "analogy": ""} for c in (concepts or [])]},
    )

    # Ensure order matches the input concept order; if provider reorders, re-map
    items_by_concept = {(it.concept or "").strip(): it for it in obj.items}
    normalized = []
    for c in concepts:
        it = items_by_concept.get(c) or items_by_concept.get(c.strip()) or None
        if it is None:
            it = McSAGItem(concept=c, analogy="")
        normalized.append(it)
    return McSAGList(items=normalized)


# Graph
def _build_mcsag_graph(llm: ChatOpenAI, model_name: str):
    class MCSAGState(dict):
        question: str
        qid: str
        concepts: List[str]
        analogies_text: str

    def extract_concepts_node(state: MCSAGState):
        cl = _extract_concepts(state["question"], llm, model_name, state["qid"])
        state["concepts"] = cl.concept_list or []
        return state

    def generate_independent_node(state: MCSAGState):
        items = _generate_independent_analogies(state["concepts"], llm, model_name, state["qid"]).items
        # Pretty text block (one per line, or short paragraphs)
        blocks = []
        for it in items:
            if (it.concept or "").strip() or (it.analogy or "").strip():
                blocks.append(f"Concept: {it.concept}\nAnalogy: {it.analogy}".strip())
        state["analogies_text"] = "\n\n".join(blocks).strip()
        return state

    builder = StateGraph(MCSAGState)
    builder.add_node("extract_concepts", extract_concepts_node)
    builder.add_node("generate_independent", generate_independent_node)
    builder.set_entry_point("extract_concepts")
    builder.add_edge("extract_concepts", "generate_independent")
    builder.add_edge("generate_independent", END)
    return builder.compile()


# Async runner
async def _run_mcsag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Builds a LangGraph with the given model and processes all rows concurrently."""
    question_uid = get_config("question_uid")
    build_choices = get_config("build_choices")
    if question_uid is None or build_choices is None:
        raise RuntimeError("question_uid and build_choices must be set via set_config()")
    
    llm = _get_llm_mcsag(generator_model)
    graph = _build_mcsag_graph(llm, generator_model)

    inputs, qids = [], []
    for _, row in subject_df.iterrows():
        row_data = extract_row_data(row)
        qid = question_uid(row_data["question"])
        qids.append(qid)
        inputs.append({"question": row_data["question"], "qid": qid, "concepts": [], "analogies_text": ""})

    outputs = await graph.abatch(inputs, max_concurrency=MCSAG_CONCURRENCY)

    rows_to_upsert: List[Dict[str, Any]] = []
    for (idx, (_, src_row)) in enumerate(subject_df.iterrows()):
        out = outputs[idx] if idx < len(outputs) else {}
        qid = qids[idx]
        concepts = out.get("concepts", []) if isinstance(out, dict) else []
        analogies_text = out.get("analogies_text", "") if isinstance(out, dict) else ""

        # Extract row data to get question text
        row_data = extract_row_data(src_row)
        existing = lookup_existing_fields(
            subject_name, row_data["question"], generator_model,
            [
                "pag_concepts_json", "pag_analogy_text",
                "sag_concept", "sag_analogy_text",
                "hint_text",
                "mcsag_concepts_json", "mcsag_analogies_text",
            ]
        )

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
        
        # Build output row - only include MCSAG and preserve existing fields
        extra_fields = {
            "choices": choices_text,
            "mcsag_concepts_json": concepts_json or existing.get("mcsag_concepts_json", ""),
            "mcsag_analogies_text": (analogies_text or existing.get("mcsag_analogies_text", "")).strip(),
        }
        # Preserve existing fields if they have values
        for field in ["pag_concepts_json", "pag_analogy_text", "sag_concept", "sag_analogy_text", "hint_text"]:
            val = existing.get(field, "")
            if val and str(val).strip():
                extra_fields[field] = val
        
        output_row = build_output_row(
            qid=qid,
            model_name=generator_model,
            src_row_data=row_data,
            **extra_fields
        )
        rows_to_upsert.append(output_row)

    # Upsert (placeholder or exact row) and dedupe by (qid, model)
    safe_upsert_rows(subject_name, rows_to_upsert)


# Async-safe entry points
async def run_mcsag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Notebook-friendly API: await this."""
    required = get_required_columns()
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_mcsag_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    print(f"[done] MCSAG finished for {subject_name} with model='{generator_model}'.")


def run_mcsag_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """Script-friendly API."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Please call the async API instead:\n"
            "    await run_mcsag_for_subject_async(subject_df, subject_name, generator_model)"
        )
    except RuntimeError:
        pass

    asyncio.run(_run_mcsag_async(subject_df.reset_index(drop=True), subject_name, generator_model))
    print(f"[done] MCSAG finished for {subject_name} with model='{generator_model}'.")

