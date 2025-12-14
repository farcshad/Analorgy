# =======================
# PATCH — Upsert rows (prefer updating placeholders)
# =======================
def safe_upsert_rows(subject_name: str, new_rows: List[Dict]):
    """
    Upsert logic:
      - If a row exists with the same (question_uid, generator_model), update it.
      - ELSE if a placeholder exists for the same question (generator_model == "" or NaN), update that row in-place
        and set its generator_model to the incoming one.
      - ELSE append as a new row.
    Then we still dedupe by (question_uid, generator_model), keeping the last.
    """
    out_path = SUBJECT_TO_FILENAME[subject_name]
    incoming = pd.DataFrame(new_rows)
    incoming = ensure_canonical_cols(incoming)

    if os.path.exists(out_path):
        current = pd.read_csv(out_path)
        current = ensure_canonical_cols(current)
    else:
        current = pd.DataFrame(columns=CANONICAL_COLS)

    # Normalize generator_model empties for robust matching
    if "generator_model" not in current.columns:
        current["generator_model"] = ""
    current["generator_model"] = current["generator_model"].fillna("").astype(str)

    for _, new_row in incoming.iterrows():
        qid   = new_row["question_uid"]
        model = str(new_row["generator_model"])

        # 1) Exact match row?
        mask_exact = (current["question_uid"] == qid) & (current["generator_model"] == model)
        if mask_exact.any():
            idx = current.index[mask_exact][0]
            for c in CANONICAL_COLS:
                if c in new_row.index:
                    current.at[idx, c] = new_row[c]
            continue

        # 2) Placeholder row for same question?
        mask_placeholder = (current["question_uid"] == qid) & (current["generator_model"].astype(str).str.strip() == "")
        if mask_placeholder.any():
            idx = current.index[mask_placeholder][0]
            for c in CANONICAL_COLS:
                if c in new_row.index:
                    current.at[idx, c] = new_row[c]
            # ensure we set the model on the placeholder to the incoming model
            current.at[idx, "generator_model"] = model
            continue

        # 3) No match: append
        current = pd.concat([current, pd.DataFrame([new_row])], ignore_index=True)

    # Final dedupe safety net
    current = current.sort_values("created_at").drop_duplicates(
        subset=["question_uid", "generator_model"], keep="last"
    ).reset_index(drop=True)

    current = ensure_canonical_cols(current)
    current.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[save] {subject_name}: total rows now {len(current)} -> {out_path}")



# =======================
# PART 2 — PAG (Progressive Analogy Generation) to CSV
# =======================
# Requirements (assumed from PART 1 and your earlier setup):
# - BASE_URL, OPENAI_API_KEY are already defined for your OpenRouter/OpenAI-compatible endpoint.
# - SUBJECT_TO_FILENAME, question_uid, build_choices, ensure_canonical_cols, safe_append_rows exist (from PART 1).
# - You have your subject DataFrames (fs, bs, cs) ready.

import os
import re
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# -----------------------
# Configs
# -----------------------
# Concurrency for LangGraph .abatch
PAG_CONCURRENCY = int(os.environ.get("PAG_CONCURRENCY", "4"))
# Optional: save raw LLM outputs for debugging
DEBUG_SAVE_RAW = bool(int(os.environ.get("PAG_DEBUG_SAVE_RAW", "0")))
DEBUG_DIR = "./gpqa_raw_logs"
if DEBUG_SAVE_RAW:
    os.makedirs(DEBUG_DIR, exist_ok=True)

# Quick guardrails to ensure PART 1 context is present
_required_globals = ["SUBJECT_TO_FILENAME", "question_uid", "build_choices", "safe_append_rows"]
_missing = [g for g in _required_globals if g not in globals()]
if _missing:
    raise RuntimeError(f"PAG requires PART 1 helpers. Missing in globals: {_missing}")
if "BASE_URL" not in globals() or "OPENAI_API_KEY" not in globals():
    raise RuntimeError("PAG requires BASE_URL and OPENAI_API_KEY from your model setup.")

# -----------------------
# SCHEMAS
# -----------------------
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

# -----------------------
# PROMPTS
# -----------------------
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

# -----------------------
# PARSERS
# -----------------------
concepts_parser = PydanticOutputParser(pydantic_object=ConceptList)
analogy_parser  = PydanticOutputParser(pydantic_object=AnalogyChain)

# -----------------------
# Robust JSON helpers (tolerant to non-JSON outputs)
# -----------------------
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\}|\[[\s\S]*?\])\s*```", re.IGNORECASE)
_JSON_OBJ   = re.compile(r"\{[\s\S]*\}")
_JSON_ARR   = re.compile(r"\[[\s\S]*\]")

def _maybe_save_raw(kind: str, model: str, qid: str, text: str):
    if not DEBUG_SAVE_RAW:
        return
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    path = os.path.join(DEBUG_DIR, f"{kind}__{safe_model}__{qid}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text or "")

def _extract_json_block(text: str) -> Optional[str]:
    """
    Return a JSON-looking substring if present; else None.
    Prefers ```json fenced blocks, then smallest valid-looking {...} or [...].
    """
    if not text or not isinstance(text, str):
        return None
    m = _JSON_FENCE.search(text)
    if m:
        return m.group(1)
    candidates = []
    candidates += [m.group(0) for m in _JSON_OBJ.finditer(text)]
    candidates += [m.group(0) for m in _JSON_ARR.finditer(text)]
    candidates = sorted(set(candidates), key=len)
    for c in candidates:
        try:
            json.loads(c)
            return c
        except Exception:
            continue
    return None

def _parse_with_fallback(
    text: str,
    parser: PydanticOutputParser,
    schema_key_hint: str = "",
    default_value: Optional[dict] = None,
):
    """
    Try strict parse -> fenced/braced JSON -> wrap list under schema_key_hint -> last-resort heuristics/defaults.
    Never raises; returns a pydantic object instance for the parser's model.
    """
    # 1) direct parse
    try:
        return parser.parse(text)
    except Exception:
        pass

    # 2) extract JSON-looking block
    jb = _extract_json_block(text or "")
    if jb is not None:
        try:
            return parser.parse(jb)
        except Exception:
            # maybe it's a raw list while schema expects dict
            try:
                data = json.loads(jb)
                if isinstance(data, list) and schema_key_hint:
                    data = {schema_key_hint: data}
                return parser.pydantic_object.model_validate(data)
            except Exception:
                pass

    # 3) tailored heuristics for our two schemas
    PO = parser.pydantic_object
    if PO.__name__ == "ConceptList":
        lines = [ln.strip("-•* \t") for ln in (text or "").splitlines()]
        concepts = [ln for ln in lines if 0 < len(ln) <= 120 and not ln.lower().startswith("concept") and ln]
        concepts = [re.sub(r"^[A-Za-z]\)\s*", "", c) for c in concepts]  # strip "A) " bullets
        concepts = [c for c in concepts if " " in c or len(c) > 2]
        if not concepts and default_value and isinstance(default_value, dict):
            concepts = default_value.get("concept_list", [])
        return PO.model_validate({"concept_list": concepts or []})

    if PO.__name__ == "AnalogyChain":
        steps = []
        concept_blocks = re.split(r"(?i)\bconcept\s*:\s*", text or "")
        for blk in concept_blocks[1:]:
            parts = re.split(r"(?i)\banalogy\s*:\s*", blk, maxsplit=1)
            concept = parts[0].strip().splitlines()[0][:120] if parts else ""
            analogy = parts[1].strip() if len(parts) > 1 else ""
            if concept or analogy:
                steps.append({"concept": concept or "(unspecified)", "analogy": analogy or (blk.strip()[:400])})
        if not steps:
            steps = [{"concept": "(unspecified)", "analogy": (text or "").strip()[:800]}]
        return PO.model_validate({"steps": steps})

    # 4) default object
    if default_value is not None:
        return PO.model_validate(default_value)
    try:
        return PO.model_validate({})
    except Exception:
        return PO.model_validate({"steps": [{"concept": "(unspecified)", "analogy": ""}]})

# -----------------------
# LLM factory (JSON mode when available)
# -----------------------
def _get_llm(model_name: str) -> ChatOpenAI:
    """
    Build a ChatOpenAI client bound to your BASE_URL/OPENAI_API_KEY.
    We attempt response_format='json_object' (provider may ignore if unsupported).
    """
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

# -----------------------
# Core LLM calls (capturing raw for debug)
# -----------------------
def _extract_concepts(question: str, llm: ChatOpenAI, model_name: str, qid: str) -> ConceptList:
    prompt = concept_extraction_prompt.format(
        question=question,
        format_instructions=concepts_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("PAG_concepts", model_name, qid, raw)
    return _parse_with_fallback(raw, concepts_parser, schema_key_hint="concept_list", default_value={"concept_list": []})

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

# -----------------------
# LangGraph graph (per-model)
# -----------------------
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

# -----------------------
# Async runner (appends to subject CSV)
# -----------------------
async def _run_pag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    - Builds a LangGraph with the given model
    - Processes all rows concurrently (bounded by PAG_CONCURRENCY)
    - Appends/updates rows in the subject CSV via safe_append_rows
    """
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

    # Append/update CSV (dedupe by (question_uid, generator_model))
    # safe_append_rows(subject_name, rows_to_append)
    safe_upsert_rows(subject_name, rows_to_append)

# -----------------------
# Async-safe entry points (Notebook vs Script)
# -----------------------
async def run_pag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    Notebook-friendly API: await this in Jupyter/Colab.
    """
    # Defensive: ensure required source columns exist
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
    """
    Script-friendly API: call this in plain .py files.
    In notebooks, prefer:  await run_pag_for_subject_async(...)
    """
    # If already in an event loop (Jupyter), instruct user to use async API.
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Please call the async API instead:\n"
            "    await run_pag_for_subject_async(subject_df, subject_name, generator_model)"
        )
    except RuntimeError:
        pass  # no running loop; safe to proceed

    asyncio.run(_run_pag_async(subject_df.reset_index(drop=True), subject_name, generator_model))
    print(f"[done] PAG finished for {subject_name} with model='{generator_model}'.")



# =======================
# PART 3 — SAG (Single-Concept Analogy Generation) to CSV
# =======================
# Assumes PART 1 scaffolding + PART 2 helpers exist in the notebook/runtime:
# - SUBJECT_TO_FILENAME, question_uid, build_choices, ensure_canonical_cols, safe_upsert_rows
# - BASE_URL, OPENAI_API_KEY
# - Robust JSON helpers from PAG are reused: _extract_json_block, _parse_with_fallback, _maybe_save_raw, DEBUG_SAVE_RAW

import os
import json
import re
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# -----------------------
# Configs
# -----------------------
SAG_CONCURRENCY = int(os.environ.get("SAG_CONCURRENCY", "4"))

_required_globals = ["SUBJECT_TO_FILENAME", "question_uid", "build_choices", "safe_upsert_rows"]
_missing = [g for g in _required_globals if g not in globals()]
if _missing:
    raise RuntimeError(f"SAG requires PART 1 helpers. Missing in globals: {_missing}")
if "BASE_URL" not in globals() or "OPENAI_API_KEY" not in globals():
    raise RuntimeError("SAG requires BASE_URL and OPENAI_API_KEY from your model setup.")

# -----------------------
# SCHEMAS
# -----------------------
class SAGConcept(BaseModel):
    concept: str = Field(..., description="The single most central scientific concept for answering the question.")

class SAGAnalogy(BaseModel):
    sag_analogy: str = Field(..., description="Analogy explaining the concept (concise, max ~150 words).")

# -----------------------
# PROMPTS
# -----------------------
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

# -----------------------
# PARSERS
# -----------------------
sag_concept_parser = PydanticOutputParser(pydantic_object=SAGConcept)
sag_analogy_parser = PydanticOutputParser(pydantic_object=SAGAnalogy)

# -----------------------
# LLM factory (reuse JSON mode attempt)
# -----------------------
def _get_llm_sag(model_name: str) -> ChatOpenAI:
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

# -----------------------
# Core LLM calls (capture raw for debug)
# -----------------------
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

# -----------------------
# Graph (per-model)
# -----------------------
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

# -----------------------
# Helper: preload existing CSV row to PRESERVE prior outputs (e.g., PAG)
# -----------------------
def _lookup_existing_fields(subject_name: str, qid: str, model_name: str) -> Dict[str, Any]:
    """
    Returns existing values for (qid, model) if present, else placeholder row values,
    else empty defaults. Prevents overwriting non-empty PAG outputs.
    """
    out_path = SUBJECT_TO_FILENAME[subject_name]
    keep = {
        "pag_concepts_json": "",
        "pag_analogy_text": "",
        "sag_concept": "",
        "sag_analogy_text": "",
        "hint_text": "",
    }
    if not os.path.exists(out_path):
        return keep

    df = pd.read_csv(out_path)
    if "generator_model" not in df.columns:
        df["generator_model"] = ""

    # Prefer exact (qid, model)
    m_exact = (df["question_uid"] == qid) & (df["generator_model"].astype(str) == str(model_name))
    # Else fallback to placeholder (qid, "")
    m_placeholder = (df["question_uid"] == qid) & (df["generator_model"].astype(str).str.strip() == "")

    if m_exact.any():
        row = df[m_exact].iloc[-1]
    elif m_placeholder.any():
        row = df[m_placeholder].iloc[-1]
    else:
        return keep

    for k in keep.keys():
        if k in row and isinstance(row[k], str):
            keep[k] = row[k]
    return keep

# -----------------------
# Async runner (upsert into subject CSV)
# -----------------------
async def _run_sag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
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
        existing = _lookup_existing_fields(subject_name, qid, generator_model)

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
            "pag_analogy_text":  existing.get("pag_analogy_text", ""),

            # write SAG outputs
            "sag_concept": sag_concept or existing.get("sag_concept", ""),
            "sag_analogy_text": sag_analogy_text or existing.get("sag_analogy_text", ""),

            # keep prior hint (if any)
            "hint_text": existing.get("hint_text", ""),
        })

    # Upsert (updates placeholder or exact rows; dedup by (qid, model))
    safe_upsert_rows(subject_name, rows_to_upsert)

# -----------------------
# Async-safe entry points
# -----------------------
async def run_sag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    Notebook-friendly API (await me).
    """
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
    """
    Script-friendly API.
    """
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


# =======================
# PART 4 — HINT (Short Non-Analogy Hint) to CSV
# =======================
# Assumes:
# - PART 1 scaffolding (SUBJECT_TO_FILENAME, question_uid, build_choices, ensure_canonical_cols, safe_upsert_rows)
# - PART 2 JSON helpers exist: _parse_with_fallback, _extract_json_block, _maybe_save_raw, DEBUG_SAVE_RAW
# - BASE_URL, OPENAI_API_KEY are defined
# - You have subject DataFrames (fs, bs, cs)

import os
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# -----------------------
# Configs
# -----------------------
HINT_CONCURRENCY = int(os.environ.get("HINT_CONCURRENCY", "4"))

_required_globals = ["SUBJECT_TO_FILENAME", "question_uid", "build_choices", "safe_upsert_rows"]
_missing = [g for g in _required_globals if g not in globals()]
if _missing:
    raise RuntimeError(f"HINT requires PART 1 helpers. Missing in globals: {_missing}")
if "BASE_URL" not in globals() or "OPENAI_API_KEY" not in globals():
    raise RuntimeError("HINT requires BASE_URL and OPENAI_API_KEY from your model setup.")
# JSON helpers from PAG must exist
for req in ["_parse_with_fallback", "_extract_json_block", "_maybe_save_raw"]:
    if req not in globals():
        raise RuntimeError(f"HINT requires JSON helpers from PAG ('{req}') to be defined.")

# -----------------------
# SCHEMA
# -----------------------
class HintOut(BaseModel):
    hint_text: str = Field(
        ...,
        description="Brief hint nudging the method/idea, not the answer."
    )

# -----------------------
# PROMPT
# -----------------------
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

# -----------------------
# PARSER
# -----------------------
hint_parser = PydanticOutputParser(pydantic_object=HintOut)

# -----------------------
# LLM factory (JSON mode if supported)
# -----------------------
def _get_llm_hint(model_name: str) -> ChatOpenAI:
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

# -----------------------
# CSV lookup (preserve prior outputs; fetch SAG concept)
# -----------------------
def _lookup_existing_fields(subject_name: str, qid: str, model_name: str) -> Dict[str, Any]:
    """
    Returns existing values for (qid, model) if present, else placeholder row values,
    else empty defaults. Also used to fetch sag_concept for hint generation.
    """
    out_path = SUBJECT_TO_FILENAME[subject_name]
    keep = {
        "pag_concepts_json": "",
        "pag_analogy_text": "",
        "sag_concept": "",
        "sag_analogy_text": "",
        "hint_text": "",
    }
    if not os.path.exists(out_path):
        return keep

    df = pd.read_csv(out_path)
    if "generator_model" not in df.columns:
        df["generator_model"] = ""

    m_exact = (df["question_uid"] == qid) & (df["generator_model"].astype(str) == str(model_name))
    m_placeholder = (df["question_uid"] == qid) & (df["generator_model"].astype(str).str.strip() == "")

    if m_exact.any():
        row = df[m_exact].iloc[-1]
    elif m_placeholder.any():
        row = df[m_placeholder].iloc[-1]
    else:
        return keep

    for k in keep.keys():
        if k in row and isinstance(row[k], str):
            keep[k] = row[k]
    return keep

# -----------------------
# Core LLM call
# -----------------------
def _build_hint(question: str, concept: str, llm: ChatOpenAI, model_name: str, qid: str) -> HintOut:
    c_clause = " and an associated concept" if concept.strip() else ""
    c_block  = f"Concept: {concept.strip()}\n" if concept.strip() else ""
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

# -----------------------
# Graph (one-node pipeline)
# -----------------------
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

# -----------------------
# Async runner (upsert into subject CSV)
# -----------------------
async def _run_hint_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    - Loads SAG concept (if present) from the subject CSV for each question/model
    - Generates hint
    - Upserts into the same CSV (preserving existing PAG/SAG fields)
    """
    llm = _get_llm_hint(generator_model)
    graph = _build_hint_graph(llm, generator_model)

    # Prepare inputs with existing concept (if any)
    inputs, qids, existing_fields = [], [], []
    for _, row in subject_df.iterrows():
        qid = question_uid(row["Question"])
        qids.append(qid)
        exist = _lookup_existing_fields(subject_name, qid, generator_model)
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
            "pag_analogy_text":  exist.get("pag_analogy_text", ""),
            "sag_concept":       exist.get("sag_concept", ""),
            "sag_analogy_text":  exist.get("sag_analogy_text", ""),

            # Write hint
            "hint_text": hint_text,
        })

    # Upsert (updates placeholder or exact rows; dedup by (qid, model))
    safe_upsert_rows(subject_name, rows_to_upsert)

# -----------------------
# Async-safe entry points
# -----------------------
async def run_hint_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    Notebook-friendly API (await me).
    """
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
    """
    Script-friendly API.
    """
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


#### generation functions

# =======================
# ONE-CALL WRAPPERS (per method, variable `generator_model`)
# =======================

import asyncio

# Helper: pick subject→df mapping from globals (fs/bs/cs)
def _default_subject_dfs():
    missing = [name for name in ["fs", "bs", "cs"] if name not in globals()]
    if missing:
        raise RuntimeError(f"Missing subject DataFrames {missing}. Make sure fs/bs/cs are defined.")
    return {
        "Physics":   fs,
        "Biology":   bs,
        "Chemistry": cs,
    }

# ---------- PAG ----------
async def generate_pag_async(generator_model: str, subject_dfs: dict | None = None):
    """
    Notebook-friendly: await generate_pag_async("provider/model")
    Runs PAG for all subjects concurrently (or the provided subset in `subject_dfs`).
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_pag_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] PAG complete for all subjects with model='{generator_model}'.")

def generate_pag(generator_model: str, subject_dfs: dict | None = None):
    """
    Script-friendly wrapper. In notebooks, call generate_pag_async instead.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_pag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_pag_async(generator_model, subject_dfs))



# ---------- SAG ----------
async def generate_sag_async(generator_model: str, subject_dfs: dict | None = None):
    """
    Notebook-friendly: await generate_sag_async("provider/model")
    Runs SAG for all subjects concurrently.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_sag_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] SAG complete for all subjects with model='{generator_model}'.")

def generate_sag(generator_model: str, subject_dfs: dict | None = None):
    """
    Script-friendly wrapper. In notebooks, call generate_sag_async instead.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_sag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_sag_async(generator_model, subject_dfs))


# ---------- HINT ----------
async def generate_hint_async(generator_model: str, subject_dfs: dict | None = None):
    """
    Notebook-friendly: await generate_hint_async("provider/model")
    Runs HINT for all subjects concurrently.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_hint_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] HINT complete for all subjects with model='{generator_model}'.")

def generate_hint(generator_model: str, subject_dfs: dict | None = None):
    """
    Script-friendly wrapper. In notebooks, call generate_hint_async instead.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_hint_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_hint_async(generator_model, subject_dfs))


# ========== OPTIONAL: one-call that runs all three methods for a model ==========
async def generate_all_async(generator_model: str, subject_dfs: dict | None = None):
    """
    Run PAG, then SAG, then HINT for all subjects (await in notebooks).
    Keeps CSVs in sync and reuses per-method upsert logic.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    await generate_pag_async(generator_model, subject_dfs)
    await generate_sag_async(generator_model, subject_dfs)
    await generate_hint_async(generator_model, subject_dfs)
    print(f"[done] PAG+SAG+HINT complete for all subjects with model='{generator_model}'.")

def generate_all(generator_model: str, subject_dfs: dict | None = None):
    """
    Script-friendly: run all three stages sequentially.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_all_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_all_async(generator_model, subject_dfs))



# # Single method:
# await generate_pag_async("google/gemma-3-12b-it")
# await generate_sag_async("google/gemma-3-12b-it")
# await generate_hint_async("google/gemma-3-12b-it")

# # Or one-call for the full pipeline:
# await generate_all_async("google/gemma-3-12b-it")

# # To run a subset of subjects:
# subset = {"Physics": fs, "Chemistry": cs}
# await generate_pag_async("google/gemma-3-12b-it", subject_dfs=subset)




#### Archivers

# =======================
# PART 5 — FULL-CORPUS ARCHIVER (with gpqa_runs/ folder inside zip)
# =======================

import os
import json
import hashlib
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED
from typing import Dict, List, Optional
import pandas as pd

def _sha256_of_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def build_full_corpus_manifest(include_logs: bool = False) -> Dict:
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    files: List[Dict] = []

    for subj, path in SUBJECT_TO_FILENAME.items():
        if path and os.path.exists(path):
            files.append({
                "role": "subject_csv",
                "subject": subj,
                "path": os.path.relpath(path),
                "size_bytes": os.path.getsize(path),
                "sha256": _sha256_of_file(path),
            })

    if include_logs:
        logs_dir = globals().get("DEBUG_DIR", "./gpqa_raw_logs")
        if os.path.isdir(logs_dir):
            for root, _, fnames in os.walk(logs_dir):
                for fn in fnames:
                    fp = os.path.join(root, fn)
                    files.append({
                        "role": "raw_log",
                        "subject": None,
                        "path": os.path.relpath(fp),
                        "size_bytes": os.path.getsize(fp),
                        "sha256": _sha256_of_file(fp),
                    })

    return {
        "created_at_utc": ts,
        "type": "gpqa_full_corpus_snapshot",
        "include_logs": include_logs,
        "files": files,
    }

def write_full_corpus_zip(include_logs: bool = False, tag: Optional[str] = None) -> str:
    """
    Creates a ZIP with ALL subject CSVs under gpqa_runs/ (plus MANIFEST.json).
    """
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    suffix = f"__{tag}" if tag else ""
    zip_name = f"gpqa_full_corpus__{ts}{suffix}.zip"
    zip_path = os.path.join(OUTPUT_DIR, zip_name)

    manifest = build_full_corpus_manifest(include_logs=include_logs)

    with ZipFile(zip_path, mode="w", compression=ZIP_DEFLATED) as zf:
        # Add subject CSVs under gpqa_runs/
        for item in manifest["files"]:
            if item["role"] == "subject_csv":
                base = os.path.basename(item["path"])
                arcname = os.path.join("gpqa_runs", base)
                zf.write(item["path"], arcname=arcname)
            elif item["role"] == "raw_log":
                # put logs under gpqa_runs/logs/
                rel = os.path.relpath(item["path"], start=OUTPUT_DIR)
                arcname = os.path.join("gpqa_runs", "logs", os.path.basename(rel))
                zf.write(item["path"], arcname=arcname)

        # Add MANIFEST.json under gpqa_runs/
        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
        zf.writestr("gpqa_runs/MANIFEST.json", manifest_bytes)

    print(f"[zip] Full corpus archive created: {zip_path}")
    return zip_path

def export_merged_corpus_csv(output_filename: str = "gpqa_all_subjects.csv") -> str:
    """
    Concatenate all subject CSVs into one long CSV.
    """
    frames = []
    for subj, path in SUBJECT_TO_FILENAME.items():
        if path and os.path.exists(path):
            df = pd.read_csv(path)
            if "High-level domain" not in df.columns:
                df["High-level domain"] = subj
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No subject CSVs found to merge.")
    merged = pd.concat(frames, ignore_index=True)
    out_path = os.path.join(OUTPUT_DIR, output_filename)
    merged.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[export] Merged corpus CSV written to: {out_path}")
    return out_path


# =======================
# PART 5 — FULL-CORPUS ARCHIVER (also saves to Google Drive)
# =======================

import os
import json
import hashlib
import shutil
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED
from typing import Dict, List, Optional
import pandas as pd

# ---- Set your Drive folder (Colab, already mounted)
DRIVE_DIR = "/content/drive/MyDrive/Analorgy data"

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _copy_to_drive(local_path: str, drive_dir: str = DRIVE_DIR) -> str:
    """
    Copy a local file to Google Drive. Returns the drive path.
    """
    _ensure_dir(drive_dir)
    dst_path = os.path.join(drive_dir, os.path.basename(local_path))
    shutil.copy2(local_path, dst_path)
    print(f"[drive] Copied -> {dst_path}")
    return dst_path

def _sha256_of_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def build_full_corpus_manifest(include_logs: bool = False) -> Dict:
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    files: List[Dict] = []

    for subj, path in SUBJECT_TO_FILENAME.items():
        if path and os.path.exists(path):
            files.append({
                "role": "subject_csv",
                "subject": subj,
                "path": os.path.relpath(path),
                "size_bytes": os.path.getsize(path),
                "sha256": _sha256_of_file(path),
            })

    if include_logs:
        logs_dir = globals().get("DEBUG_DIR", "./gpqa_raw_logs")
        if os.path.isdir(logs_dir):
            for root, _, fnames in os.walk(logs_dir):
                for fn in fnames:
                    fp = os.path.join(root, fn)
                    files.append({
                        "role": "raw_log",
                        "subject": None,
                        "path": os.path.relpath(fp),
                        "size_bytes": os.path.getsize(fp),
                        "sha256": _sha256_of_file(fp),
                    })

    return {
        "created_at_utc": ts,
        "type": "gpqa_full_corpus_snapshot",
        "include_logs": include_logs,
        "files": files,
    }

def write_full_corpus_zip(include_logs: bool = False, tag: Optional[str] = None, also_to_drive: bool = True) -> Dict[str, str]:
    """
    Creates a ZIP with ALL subject CSVs under gpqa_runs/ (plus MANIFEST.json).
    Returns dict with {"local_path": ..., "drive_path": ... (if copied)}.
    """
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    suffix = f"__{tag}" if tag else ""
    zip_name = f"gpqa_full_corpus__{ts}{suffix}.zip"
    zip_path = os.path.join(OUTPUT_DIR, zip_name)

    manifest = build_full_corpus_manifest(include_logs=include_logs)

    with ZipFile(zip_path, mode="w", compression=ZIP_DEFLATED) as zf:
        # Add subject CSVs under gpqa_runs/
        for item in manifest["files"]:
            if item["role"] == "subject_csv":
                base = os.path.basename(item["path"])
                arcname = os.path.join("gpqa_runs", base)
                zf.write(item["path"], arcname=arcname)
            elif item["role"] == "raw_log":
                # put logs under gpqa_runs/logs/
                rel = os.path.relpath(item["path"], start=OUTPUT_DIR)
                arcname = os.path.join("gpqa_runs", "logs", os.path.basename(rel))
                zf.write(item["path"], arcname=arcname)

        # Add MANIFEST.json under gpqa_runs/
        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
        zf.writestr("gpqa_runs/MANIFEST.json", manifest_bytes)

    print(f"[zip] Full corpus archive created: {zip_path}")

    result = {"local_path": zip_path}
    if also_to_drive:
        result["drive_path"] = _copy_to_drive(zip_path)
    return result

def export_merged_corpus_csv(output_filename: str = "gpqa_all_subjects.csv", also_to_drive: bool = True) -> Dict[str, str]:
    """
    Concatenate all subject CSVs into one long CSV.
    Returns dict with {"local_path": ..., "drive_path": ... (if copied)}.
    """
    frames = []
    for subj, path in SUBJECT_TO_FILENAME.items():
        if path and os.path.exists(path):
            df = pd.read_csv(path)
            if "High-level domain" not in df.columns:
                df["High-level domain"] = subj
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No subject CSVs found to merge.")

    merged = pd.concat(frames, ignore_index=True)
    out_path = os.path.join(OUTPUT_DIR, output_filename)
    merged.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[export] Merged corpus CSV written to: {out_path}")

    result = {"local_path": out_path}
    if also_to_drive:
        result["drive_path"] = _copy_to_drive(out_path)
    return result




# EXAMPLE USAGE:
# generator_model = "google/gemini-2.5-flash-lite"

# await generate_mcsag_async(generator_model)
# zip_info = write_full_corpus_zip(include_logs=False, tag="post-qa")
# print(zip_info)

# merged_info = export_merged_corpus_csv(output_filename="gpqa_all_subjects.csv")
# print(merged_info)


#### Other methods


# =======================
# PART 4 — Multi-Concept SAG (independent analogies) to CSV
# =======================
# Same idea as PAG, but each concept gets its own self-contained analogy.
# No references to previous analogies; no progressive story.

import json
import re
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# ---- Add new columns to the canonical schema (idempotent)
_new_cols = ["mcsag_concepts_json", "mcsag_analogies_text"]
for _c in _new_cols:
    if _c not in CANONICAL_COLS:
        CANONICAL_COLS.append(_c)

# ---- Guards
_required_globals = ["SUBJECT_TO_FILENAME", "question_uid", "build_choices", "safe_upsert_rows", "ensure_canonical_cols"]
_missing = [g for g in _required_globals if g not in globals()]
if _missing:
    raise RuntimeError(f"MCSAG requires helpers from PART 1/2/3. Missing: {_missing}")
if "BASE_URL" not in globals() or "OPENAI_API_KEY" not in globals():
    raise RuntimeError("MCSAG requires BASE_URL and OPENAI_API_KEY to be defined.")

# -----------------------
# Configs
# -----------------------
MCSAG_CONCURRENCY = int(os.environ.get("MCSAG_CONCURRENCY", "4"))
DEBUG_SAVE_RAW = bool(int(os.environ.get("PAG_DEBUG_SAVE_RAW", "0")))  # reuse same flag
DEBUG_DIR = "./gpqa_raw_logs"
if DEBUG_SAVE_RAW:
    os.makedirs(DEBUG_DIR, exist_ok=True)

# -----------------------
# Schemas
# -----------------------
class McSAGItem(BaseModel):
    concept: str = Field(..., description="The concept this analogy explains (as provided).")
    analogy: str = Field(
        ...,
        description="A concise, standalone analogy for this single concept. No equations, numbers, or the final answer."
    )

class McSAGList(BaseModel):
    items: List[McSAGItem] = Field(..., description="One item per concept, in the same order as the input list.")

# -----------------------
# Parsers
# -----------------------
mcsag_parser = PydanticOutputParser(pydantic_object=McSAGList)

# -----------------------
# Prompts
# -----------------------
# Reuse concept extraction from PAG (concept_extraction_prompt & concepts_parser)
# Here is the independent analogy prompt:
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

# -----------------------
# LLM factory (JSON mode if supported)
# -----------------------
def _get_llm_mcsag(model_name: str) -> ChatOpenAI:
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

# -----------------------
# Robust JSON helpers reuse from PAG:
# - _maybe_save_raw
# - _extract_json_block
# - _parse_with_fallback
# - concepts_parser (for concept extraction)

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
    items_by_concept = { (it.concept or "").strip(): it for it in obj.items }
    normalized = []
    for c in concepts:
        it = items_by_concept.get(c) or items_by_concept.get(c.strip()) or None
        if it is None:
            it = McSAGItem(concept=c, analogy="")
        normalized.append(it)
    return McSAGList(items=normalized)

# -----------------------
# Graph
# -----------------------
def _build_mcsag_graph(llm: ChatOpenAI, model_name: str):
    class MCSAGState(dict):
        question: str
        qid: str
        concepts: List[str]
        analogies_text: str

    def extract_concepts_node(state: MCSAGState):
        cl = _extract_concepts(state["question"], llm, model_name, state["qid"])  # from PAG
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

# -----------------------
# Preserve existing fields helper (do not clobber prior PAG/SAG/hints)
# -----------------------
def _lookup_existing_fields_all(subject_name: str, qid: str, model_name: str) -> Dict[str, Any]:
    keep = {c: "" for c in [
        "pag_concepts_json", "pag_analogy_text",
        "sag_concept", "sag_analogy_text",
        "hint_text",
        "mcsag_concepts_json", "mcsag_analogies_text",
    ]}
    out_path = SUBJECT_TO_FILENAME[subject_name]
    if not os.path.exists(out_path):
        return keep

    df = pd.read_csv(out_path)
    if "generator_model" not in df.columns:
        df["generator_model"] = ""

    m_exact = (df["question_uid"] == qid) & (df["generator_model"].astype(str) == str(model_name))
    m_placeholder = (df["question_uid"] == qid) & (df["generator_model"].astype(str).str.strip() == "")

    row = None
    if m_exact.any():
        row = df[m_exact].iloc[-1]
    elif m_placeholder.any():
        row = df[m_placeholder].iloc[-1]

    if row is not None:
        for k in keep.keys():
            if k in row and isinstance(row[k], str):
                keep[k] = row[k]
    return keep

# -----------------------
# Async runner
# -----------------------
async def _run_mcsag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    llm = _get_llm_mcsag(generator_model)
    graph = _build_mcsag_graph(llm, generator_model)

    inputs, qids = [], []
    for _, row in subject_df.iterrows():
        qid = question_uid(row["Question"])
        qids.append(qid)
        inputs.append({"question": row["Question"], "qid": qid, "concepts": [], "analogies_text": ""})

    outputs = await graph.abatch(inputs, max_concurrency=MCSAG_CONCURRENCY)

    rows_to_upsert: List[Dict[str, Any]] = []
    for (idx, (_, src_row)) in enumerate(subject_df.iterrows()):
        out = outputs[idx] if idx < len(outputs) else {}
        qid = qids[idx]
        concepts = out.get("concepts", []) if isinstance(out, dict) else []
        analogies_text = out.get("analogies_text", "") if isinstance(out, dict) else ""

        existing = _lookup_existing_fields_all(subject_name, qid, generator_model)

        try:
            concepts_json = json.dumps(concepts, ensure_ascii=False)
        except Exception:
            concepts_json = json.dumps([str(x) for x in concepts], ensure_ascii=False)

        rows_to_upsert.append({
            # identity / metadata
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

            # keep prior outputs
            "pag_concepts_json": existing.get("pag_concepts_json", ""),
            "pag_analogy_text":  existing.get("pag_analogy_text", ""),
            "sag_concept":       existing.get("sag_concept", ""),
            "sag_analogy_text":  existing.get("sag_analogy_text", ""),
            "hint_text":         existing.get("hint_text", ""),

            # MCSAG outputs (write fresh if present, else preserve prior)
            "mcsag_concepts_json": concepts_json or existing.get("mcsag_concepts_json", ""),
            "mcsag_analogies_text": (analogies_text or existing.get("mcsag_analogies_text", "")).strip(),
        })

    # Upsert (placeholder or exact row) and dedupe by (qid, model)
    safe_upsert_rows(subject_name, rows_to_upsert)

# -----------------------
# Async-safe entry points
# -----------------------
async def run_mcsag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    Notebook-friendly API: await this.
    """
    required = [
        "High-level domain", "Subdomain", "Question",
        "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
    ]
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_mcsag_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    print(f"[done] MCSAG finished for {subject_name} with model='{generator_model}'.")

def run_mcsag_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    Script-friendly API.
    """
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





#################

#################


# MCSAG UPDATES

# ---------- MCSAG (Multi-Concept SAG) ----------
async def generate_mcsag_async(generator_model: str, subject_dfs: dict | None = None):
    """
    Notebook-friendly: await generate_mcsag_async("provider/model")
    Runs Multi-Concept SAG for all subjects concurrently.
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    tasks = [
        run_mcsag_for_subject_async(df, subject, generator_model)  # from PART 4
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] MCSAG complete for all subjects with model='{generator_model}'.")

def generate_mcsag(generator_model: str, subject_dfs: dict | None = None):
    """
    Script-friendly wrapper. In notebooks, call generate_mcsag_async instead.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_mcsag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_mcsag_async(generator_model, subject_dfs))



# ========== OPTIONAL: one-call that runs all four methods for a model ==========
async def generate_all_async(generator_model: str, subject_dfs: dict | None = None):
    """
    Run PAG → SAG → MCSAG → HINT for all subjects (await in notebooks).
    """
    subject_dfs = subject_dfs or _default_subject_dfs()
    await generate_pag_async(generator_model, subject_dfs)
    await generate_sag_async(generator_model, subject_dfs)
    await generate_mcsag_async(generator_model, subject_dfs)  # NEW
    await generate_hint_async(generator_model, subject_dfs)
    print(f"[done] PAG+SAG+MCSAG+HINT complete for all subjects with model='{generator_model}'.")

def generate_all(generator_model: str, subject_dfs: dict | None = None):
    """
    Script-friendly: run all four stages sequentially.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_all_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_all_async(generator_model, subject_dfs))


# # EXAMPLE:

# generator_model = "google/gemini-2.5-flash-lite"

# await generate_mcsag_async(generator_model)
# zip_info = write_full_corpus_zip(include_logs=False, tag="post-qa")
# print(zip_info)

# merged_info = export_merged_corpus_csv(output_filename="gpqa_all_subjects.csv")
# print(merged_info)




# =======================
# PART — LSAG (Long Single-Concept Analogy Generation) to CSV
# =======================
# Adds: lsag_concept, lsag_analogy_text
# Same pipeline as SAG, but the analogy can be much longer (up to ~1000 tokens).
# Safe to run after your existing cells; names are unique.

import os
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# ---- Add LSAG columns to canonical schema (idempotent)
for _c in ["lsag_concept", "lsag_analogy_text"]:
    if _c not in CANONICAL_COLS:
        CANONICAL_COLS.append(_c)

# ---- Guards
_required_globals = ["SUBJECT_TO_FILENAME", "question_uid", "build_choices", "safe_upsert_rows", "ensure_canonical_cols"]
_missing = [g for g in _required_globals if g not in globals()]
if _missing:
    raise RuntimeError(f"LSAG requires helpers from prior parts. Missing: {_missing}")
if "BASE_URL" not in globals() or "OPENAI_API_KEY" not in globals():
    raise RuntimeError("LSAG requires BASE_URL and OPENAI_API_KEY to be defined.")

# -----------------------
# Configs
# -----------------------
LSAG_CONCURRENCY = int(os.environ.get("LSAG_CONCURRENCY", "4"))

# Reuse your DEBUG flags/dir if present; otherwise define minimal defaults
try:
    DEBUG_SAVE_RAW
except NameError:
    DEBUG_SAVE_RAW = False
try:
    DEBUG_DIR
except NameError:
    DEBUG_DIR = "./gpqa_raw_logs"
if DEBUG_SAVE_RAW:
    os.makedirs(DEBUG_DIR, exist_ok=True)

# -----------------------
# Schemas
# -----------------------
class LSAGConcept(BaseModel):
    concept: str = Field(..., description="The single most central scientific concept for answering the question.")

class LSAGAnalogy(BaseModel):
    lsag_analogy: str = Field(..., description="Long analogy (≤ ~1000 tokens) explaining the concept.")

# -----------------------
# Parsers
# -----------------------
lsag_concept_parser = PydanticOutputParser(pydantic_object=LSAGConcept)
lsag_analogy_parser = PydanticOutputParser(pydantic_object=LSAGAnalogy)

# -----------------------
# Prompts
# -----------------------
lsag_single_concept_extraction_prompt = """
Given a scientific question, identify the single **most central** scientific concept needed to answer it.

Question:
{question}

Return ONLY valid JSON that matches this schema:
{format_instructions}
""".strip()

lsag_analogy_prompt = """
Write a long, clear analogy that explains the concept to a student.

Rules:
- Up to ~1000 tokens (be thorough).
- No equations, explicit numbers, or the final answer.
- Do not name other scientific terms beyond the given concept.
- Focus on intuition, the reasoning path, and the method one would use.
- DO NOT REVEAL THE ANSWER.

Concept: {concept}

Return ONLY valid JSON for this schema:
{format_instructions}
""".strip()

# -----------------------
# JSON helpers (reuse your existing ones if present)
# -----------------------
if "_maybe_save_raw" not in globals():
    def _maybe_save_raw(kind: str, model: str, qid: str, text: str):
        if not DEBUG_SAVE_RAW:
            return
        import re
        safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
        path = os.path.join(DEBUG_DIR, f"{kind}__{safe_model}__{qid}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text or "")

if "_parse_with_fallback" not in globals():
    raise RuntimeError("LSAG requires _parse_with_fallback from earlier parts to be defined.")

# -----------------------
# LLM factory (JSON mode if supported)
# -----------------------
def _get_llm_lsag(model_name: str) -> ChatOpenAI:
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

# -----------------------
# Core LLM calls
# -----------------------
def _extract_lsag_concept(question: str, llm: ChatOpenAI, model_name: str, qid: str) -> LSAGConcept:
    prompt = lsag_single_concept_extraction_prompt.format(
        question=question,
        format_instructions=lsag_concept_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("LSAG_concept", model_name, qid, raw)
    return _parse_with_fallback(raw, lsag_concept_parser, default_value={"concept": ""})

def _build_lsag_analogy(concept: str, llm: ChatOpenAI, model_name: str, qid: str) -> LSAGAnalogy:
    prompt = lsag_analogy_prompt.format(
        concept=concept,
        format_instructions=lsag_analogy_parser.get_format_instructions(),
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    raw = getattr(resp, "content", "") or ""
    _maybe_save_raw("LSAG_analogy", model_name, qid, raw)
    return _parse_with_fallback(raw, lsag_analogy_parser, default_value={"lsag_analogy": ""})

# -----------------------
# Graph
# -----------------------
def _build_lsag_graph(llm: ChatOpenAI, model_name: str):
    class LSAGState(dict):
        question: str
        qid: str
        concept: str
        analogy_text: str

    def extract_concept_node(state: LSAGState):
        c = _extract_lsag_concept(state["question"], llm, model_name, state["qid"])
        state["concept"] = (c.concept or "").strip()
        return state

    def generate_lsag_analogy_node(state: LSAGState):
        a = _build_lsag_analogy(state["concept"], llm, model_name, state["qid"])
        state["analogy_text"] = (a.lsag_analogy or "").strip()
        return state

    builder = StateGraph(LSAGState)
    builder.add_node("extract_concept", extract_concept_node)
    builder.add_node("generate_lsag_analogy", generate_lsag_analogy_node)
    builder.set_entry_point("extract_concept")
    builder.add_edge("extract_concept", "generate_lsag_analogy")
    builder.add_edge("generate_lsag_analogy", END)
    return builder.compile()

# -----------------------
# Preserve existing fields (don’t clobber prior outputs)
# -----------------------
def _lookup_existing_fields_lsag(subject_name: str, qid: str, model_name: str) -> Dict[str, Any]:
    keep = {
        "pag_concepts_json": "",
        "pag_analogy_text": "",
        "sag_concept": "",
        "sag_analogy_text": "",
        "hint_text": "",
        "mcsag_concepts_json": "",
        "mcsag_analogies_text": "",
        "lsag_concept": "",
        "lsag_analogy_text": "",
    }
    out_path = SUBJECT_TO_FILENAME[subject_name]
    if not os.path.exists(out_path):
        return keep

    df = pd.read_csv(out_path)
    if "generator_model" not in df.columns:
        df["generator_model"] = ""

    m_exact = (df["question_uid"] == qid) & (df["generator_model"].astype(str) == str(model_name))
    m_placeholder = (df["question_uid"] == qid) & (df["generator_model"].astype(str).str.strip() == "")

    row = df[m_exact].iloc[-1] if m_exact.any() else (df[m_placeholder].iloc[-1] if m_placeholder.any() else None)
    if row is not None:
        for k in keep.keys():
            if k in row and isinstance(row[k], str):
                keep[k] = row[k]
    return keep

# -----------------------
# Async runner (upsert into subject CSV)
# -----------------------
async def _run_lsag_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    llm = _get_llm_lsag(generator_model)
    graph = _build_lsag_graph(llm, generator_model)

    inputs, qids = [], []
    for _, row in subject_df.iterrows():
        qid = question_uid(row["Question"])
        qids.append(qid)
        inputs.append({"question": row["Question"], "qid": qid, "concept": "", "analogy_text": ""})

    outputs = await graph.abatch(inputs, max_concurrency=LSAG_CONCURRENCY)

    rows_to_upsert: List[Dict[str, Any]] = []
    for (idx, (_, src_row)) in enumerate(subject_df.iterrows()):
        out = outputs[idx] if idx < len(outputs) else {}
        qid = qids[idx]
        lsag_concept = (out.get("concept", "") if isinstance(out, dict) else "").strip()
        lsag_analogy_text = (out.get("analogy_text", "") if isinstance(out, dict) else "").strip()

        existing = _lookup_existing_fields_lsag(subject_name, qid, generator_model)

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

            # preserve older outputs
            "pag_concepts_json": existing.get("pag_concepts_json", ""),
            "pag_analogy_text":  existing.get("pag_analogy_text", ""),
            "sag_concept":       existing.get("sag_concept", ""),
            "sag_analogy_text":  existing.get("sag_analogy_text", ""),
            "hint_text":         existing.get("hint_text", ""),
            "mcsag_concepts_json": existing.get("mcsag_concepts_json", ""),
            "mcsag_analogies_text": existing.get("mcsag_analogies_text", ""),

            # LSAG outputs
            "lsag_concept": lsag_concept or existing.get("lsag_concept", ""),
            "lsag_analogy_text": lsag_analogy_text or existing.get("lsag_analogy_text", ""),
        })

    safe_upsert_rows(subject_name, rows_to_upsert)

# -----------------------
# Async-safe entry points
# -----------------------
async def run_lsag_for_subject_async(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    Notebook-friendly API: await this.
    """
    required = [
        "High-level domain", "Subdomain", "Question",
        "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
    ]
    missing = [c for c in required if c not in subject_df.columns]
    if missing:
        raise ValueError(f"{subject_name}: missing required columns: {missing}")

    await _run_lsag_async(subject_df.reset_index(drop=True), subject_name, generator_model)
    print(f"[done] LSAG finished for {subject_name} with model='{generator_model}'.")

def run_lsag_for_subject(subject_df: pd.DataFrame, subject_name: str, generator_model: str):
    """
    Script-friendly API.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Please call the async API instead:\n"
            "    await run_lsag_for_subject_async(subject_df, subject_name, generator_model)"
        )
    except RuntimeError:
        pass
    asyncio.run(_run_lsag_async(subject_df.reset_index(drop=True), subject_name, generator_model))
    print(f"[done] LSAG finished for {subject_name} with model='{generator_model}'.")

# -----------------------
# ONE-CALL WRAPPERS (non-destructive additions)
# -----------------------
async def generate_lsag_async(generator_model: str, subject_dfs: dict | None = None):
    """
    Notebook-friendly: await generate_lsag_async("provider/model")
    Runs LSAG for all subjects concurrently.
    """
    subject_dfs = subject_dfs or ({"Physics": fs, "Biology": bs, "Chemistry": cs} if all(n in globals() for n in ["fs","bs","cs"]) else None)
    if subject_dfs is None:
        raise RuntimeError("Missing fs/bs/cs DataFrames; provide subject_dfs explicitly.")
    tasks = [
        run_lsag_for_subject_async(df, subject, generator_model)
        for subject, df in subject_dfs.items()
    ]
    await asyncio.gather(*tasks)
    print(f"[done] LSAG complete for all subjects with model='{generator_model}'.")

def generate_lsag(generator_model: str, subject_dfs: dict | None = None):
    """
    Script-friendly wrapper. In notebooks, call generate_lsag_async instead.
    """
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "You're in a running event loop (Jupyter). Use:\n"
            "    await generate_lsag_async(generator_model, subject_dfs)"
        )
    except RuntimeError:
        pass
    asyncio.run(generate_lsag_async(generator_model, subject_dfs))
