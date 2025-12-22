"""Single-Concept Analogy Generation (SAG) - concise single-concept analogies."""
import os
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
from ..core.csv_lookup import lookup_existing_fields
from ..core.model_utils import get_model_instance, get_model_name, ModelType
from ..core.config import get_config
from ..core.column_mapping import extract_row_data, build_output_row, build_choices_from_row, get_required_columns

# Configs
SAG_CONCURRENCY = int(os.environ.get("SAG_CONCURRENCY", "8"))


# Schemas
class SAGConcept(BaseModel):
    concept: str = Field(..., description="The single most central scientific concept for answering the question.")


class SAGAnalogy(BaseModel):
    sag_analogy: str = Field(..., description="Analogy explaining the concept (concise, max ~150 words).")


# Prompts
# Given a scientific question, identify the single **most central** scientific concept needed to answer it.

# This is the scientific question:
# {question}



#Given one scientific concept, you should use another concept as an analogy to explain this concept. Moreover, you should use other concepts that are related to these two concept to explain the analogy:

# Example:
# Concept: Thermal Equilibrium
# Analogy: Thermal Equilibrium can be analogous to a Balancing Scale

# Hot and cold objects correspond to weights on a scale: Just as a hot object and a cold object interact to reach thermal equilibrium, weights on a scale interact to reach a balanced state. The hot object, like a heavier weight, has an excess (of heat or weight) that it transfers to the cold object or lighter weight.

# Heat transfer corresponds to weight redistribution: In thermal equilibrium, heat transfers from the hot object to the cold object until they reach the same temperature. Similarly, on a balancing scale, weight redistributes from the heavier side to the lighter side until they reach the same level.

# The point of equilibrium corresponds to the balance point on a scale: In thermal equilibrium, the point of equilibrium is when both objects reach the same temperature. On a balancing scale, the balance point is reached when both sides of the scale are at the same level, indicating that the weights are equal.

# The cessation of heat flow corresponds to the stillness of the scale: Once thermal equilibrium is reached, there is no more heat flow because there's no temperature difference to drive it. Similarly, once a scale is balanced, there is no more movement because there's no weight difference to drive it.

# Concept: {concept}
# Analogy:

# Rules:
# - No equations, numbers, or the final answer.
# - THE MOST IMPORTANT RULE: DO NOT REVEAL THE ANSWER IN THE ANALOGY.
# - DO NOT REVEAL THE ANSWER IN THE ANALOGY.

#Exactly the same as SCUA
single_concept_extraction_prompt = """
Given a scientific question , you should show the key scientific concept related to this scientific question . This is a scientific question :
{question}
The key scientific concept:

Return your output in JSON that fits this schema:
{format_instructions}
""".strip()

sag_analogy_prompt = """

Please use an analogy with no more than 100 words to explain the scientific concept:

Example:

Concept: Thermal Equilibrium
Analogy: Imagine you're making a cup of hot chocolate on a cold winter day. You heat up the milk on the stove until it's steaming hot, then you pour it into your favorite mug that's been sitting at room temperature. When you first pour the hot milk into the mug, there's a big temperature difference between the two – the milk is hot, and the mug is relatively cold. But if you wait a few minutes before taking a sip, you'll notice that the mug has warmed up, and the milk has cooled down a bit. This is because heat has transferred from the hot milk to the cooler mug until they've reached a point where they're the same temperature. This is thermal equilibrium. Just like the hot milk and the mug, when two objects at different temperatures come into contact, heat will always flow from the hotter object to the cooler one. This continues until they reach thermal equilibrium, or the same temperature. Once they're at the same temperature, there's no more heat flow because there's no temperature difference to drive it.

Concept: {concept}
Analogy:


Return ONLY valid JSON for this schema:
{format_instructions}
""".strip()

# Parsers
sag_concept_parser = PydanticOutputParser(pydantic_object=SAGConcept)
sag_analogy_parser = PydanticOutputParser(pydantic_object=SAGAnalogy)


# Core LLM calls
def _extract_sag_concept(question: str, llm: BaseChatModel, model_name: str, qid: str) -> SAGConcept:
    prompt = single_concept_extraction_prompt.format(
        question=question,
        format_instructions=sag_concept_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("SAG_concept", model_name, qid, raw)
    return _parse_with_fallback(raw, sag_concept_parser, default_value={"concept": ""})


def _build_sag_analogy(concept: str, llm: BaseChatModel, model_name: str, qid: str) -> SAGAnalogy:
    prompt = sag_analogy_prompt.format(
        concept=concept,
        format_instructions=sag_analogy_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("SAG_analogy", model_name, qid, raw)
    return _parse_with_fallback(raw, sag_analogy_parser, default_value={"sag_analogy": ""})


# Graph
def _build_sag_graph(llm: BaseChatModel, model_name: str):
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
async def _run_sag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: ModelType):
    """Builds a LangGraph with the given model and processes all rows concurrently."""
    question_uid = get_config("question_uid")
    build_choices = get_config("build_choices")
    if question_uid is None or build_choices is None:
        raise RuntimeError("question_uid and build_choices must be set via set_config()")
    
    llm = get_model_instance(generator_model)
    model_name = get_model_name(generator_model)
    graph = _build_sag_graph(llm, model_name)

    inputs, qids = [], []
    for _, row in subject_df.iterrows():
        row_data = extract_row_data(row)
        qid = question_uid(row_data["question"])
        qids.append(qid)
        inputs.append({"question": row_data["question"], "qid": qid, "concept": "", "analogy_text": ""})

    outputs = await graph.abatch(inputs, max_concurrency=SAG_CONCURRENCY)

    rows_to_upsert: List[Dict[str, Any]] = []
    for (idx, (_, src_row)) in enumerate(subject_df.iterrows()):
        out = outputs[idx] if idx < len(outputs) else {}
        qid = qids[idx]
        sag_concept = (out.get("concept", "") if isinstance(out, dict) else "").strip()
        sag_analogy_text = (out.get("analogy_text", "") if isinstance(out, dict) else "").strip()

        # Extract row data using column mapping
        row_data = extract_row_data(src_row)

        # Preserve existing fields (esp. PAG) so we don't overwrite with blanks
        existing = lookup_existing_fields(
            subject_name, row_data["question"], generator_model,
            ["pag_concepts_json", "pag_analogy_text", "sag_concept", "sag_analogy_text", "hint_text"]
        )

        # Build choices - use configured function or fallback to helper
        build_choices_func = get_config("build_choices")
        if build_choices_func:
            try:
                choices_text = build_choices_func(src_row)
            except Exception:
                choices_text = build_choices_from_row(src_row)
        else:
            choices_text = build_choices_from_row(src_row)
        
        # Build output row - only include SAG fields and preserve existing fields
        extra_fields = {
            "choices": choices_text,
            "sag_concept": sag_concept or existing.get("sag_concept", ""),
            "sag_analogy_text": sag_analogy_text or existing.get("sag_analogy_text", ""),
        }
        # Preserve existing fields if they have values
        for field in ["pag_concepts_json", "pag_analogy_text", "hint_text"]:
            val = existing.get(field, "")
            if val and str(val).strip():
                extra_fields[field] = val
        
        output_row = build_output_row(
            qid=qid,
            model_name=model_name,
            src_row_data=row_data,
            **extra_fields
        )
        rows_to_upsert.append(output_row)

    # Upsert (updates placeholder or exact rows; dedup by (qid, model))
    safe_upsert_rows(subject_name, rows_to_upsert)


# Async-safe entry points
async def run_sag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: ModelType):
    """Notebook-friendly API (await me)."""
    required = get_required_columns()
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_sag_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    model_name = get_model_name(generator_model)
    print(f"[done] SAG finished for {subject_name} with model='{model_name}'.")


def run_sag_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: ModelType):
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
    model_name = get_model_name(generator_model)
    print(f"[done] SAG finished for {subject_name} with model='{model_name}'.")

