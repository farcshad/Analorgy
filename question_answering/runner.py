"""Main runner for question answering with all methods."""
import os
import asyncio
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel

from .core.prompts import answer_without_analogy, answer_with_analogy, answer_with_hint
from .core.answer_extraction import extract_final_letter
from .core.csv_utils import safe_upsert_answers
from .core.context_loader import load_context_map
from analogy_generation.core.model_utils import get_model_name, get_model_instance, ModelType
from analogy_generation.core.config import get_config
from analogy_generation.core.column_mapping import get_column_name, get_column_map, extract_row_data, build_choices_from_row

# Config
QA_CONCURRENCY = int(os.environ.get("QA_CONCURRENCY", "8"))


def _ask_all_methods_for_one(
    llm: BaseChatModel,
    question: str,
    choices: str,
    pag_analogy: str,
    sag_analogy: str,
    hint_text: str,
    mcsag_analogies: str,
    lsag_analogy: str,
    methods: Optional[List[str]] = None,
) -> Dict[str, Dict[str, str]]:
    """
    Ask the model to answer using specified methods.
    
    Args:
        methods: List of methods to run. If None, runs all methods.
                 Options: "baseline", "pag", "sag", "hint", "mcsag", "lsag"
    
    Returns:
        Dict with keys for each method requested
        Each value is {"raw": ..., "final": ...}
    """
    if methods is None:
        methods = ["baseline", "pag", "sag", "hint", "mcsag", "lsag"]
    
    result = {}
    
    if "baseline" in methods:
        raw_b = answer_without_analogy(llm, question, choices)
        fin_b = extract_final_letter(raw_b)
        result["baseline"] = {"raw": raw_b, "final": fin_b}

    if "pag" in methods:
        raw_p = answer_with_analogy(llm, question, choices, pag_analogy or "")
        fin_p = extract_final_letter(raw_p)
        result["pag"] = {"raw": raw_p, "final": fin_p}

    if "sag" in methods:
        raw_s = answer_with_analogy(llm, question, choices, sag_analogy or "")
        fin_s = extract_final_letter(raw_s)
        result["sag"] = {"raw": raw_s, "final": fin_s}

    if "hint" in methods:
        raw_h = answer_with_hint(llm, question, choices, hint_text or "")
        fin_h = extract_final_letter(raw_h)
        result["hint"] = {"raw": raw_h, "final": fin_h}

    if "mcsag" in methods:
        raw_m = answer_with_analogy(llm, question, choices, mcsag_analogies or "")
        fin_m = extract_final_letter(raw_m)
        result["mcsag"] = {"raw": raw_m, "final": fin_m}

    if "lsag" in methods:
        raw_l = answer_with_analogy(llm, question, choices, lsag_analogy or "")
        fin_l = extract_final_letter(raw_l)
        result["lsag"] = {"raw": raw_l, "final": fin_l}

    return result


async def run_qa_for_subject_async(
    subject_df: pd.DataFrame,
    subject_name: str,
    generator_model: str,
    student_model: ModelType,
    methods: Optional[List[str]] = None,
):
    """
    Run QA for a subject using all methods (baseline, PAG, SAG, HINT, MCSAG, LSAG).
    
    Args:
        subject_df: DataFrame with questions
        subject_name: Name of the subject (e.g., "Physics")
        generator_model: Model name that generated the analogies
        student_model: Model instance or name to use for answering
    """
    question_uid = get_config("question_uid")
    build_choices = get_config("build_choices")
    if question_uid is None or build_choices is None:
        raise RuntimeError("question_uid and build_choices must be set via set_config()")
    
    # Load contexts from subject CSV
    ctx_map = load_context_map(subject_name, generator_model)
    
    # Get model instance
    llm = get_model_instance(student_model)
    student_model_name = get_model_name(student_model)
    
    # Prepare question items
    col_map = get_column_map()
    question_col = col_map.get("question", "question")
    # Fallback to legacy if new format column doesn't exist
    if question_col not in subject_df.columns:
        question_col = col_map.get("legacy_question", "Question")
    
    items: List[Dict[str, Any]] = []
    for _, r in subject_df.iterrows():
        # Get question text - try multiple column names
        question_text = ""
        for col in [question_col, "question", "Question"]:
            if col in r.index:
                question_text = str(r[col]).strip()
                break
        
        if not question_text:
            continue  # Skip rows without question text
        
        qid = question_uid(question_text)
        # Match context by question text (not qid)
        ctx = ctx_map.get(question_text, {
            "pag_concepts_json": "",
            "pag_analogy_text": "",
            "sag_concept": "",
            "sag_analogy_text": "",
            "hint_text": "",
            "mcsag_concepts_json": "",
            "mcsag_analogies_text": "",
            "lsag_concept": "",
            "lsag_analogy_text": "",
        })
        # Build choices - use configured function or fallback to helper
        try:
            choices_text = build_choices(r)
        except Exception:
            choices_text = build_choices_from_row(r)
        
        items.append({
            "qid": qid,
            "row": r,
            "question": question_text,
            "choices": choices_text,
            "pag_analogy": ctx["pag_analogy_text"],
            "sag_analogy": ctx["sag_analogy_text"],
            "hint_text": ctx["hint_text"],
            "mcsag_analogies": ctx["mcsag_analogies_text"],
            "lsag_analogy": ctx["lsag_analogy_text"],
            "ctx": ctx,
        })

    # Concurrency control
    sem = asyncio.Semaphore(QA_CONCURRENCY)

    async def _one(item: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            # Call synchronous function directly (semaphore controls concurrency)
            res = _ask_all_methods_for_one(
                llm,
                item["question"],
                item["choices"],
                item["pag_analogy"],
                item["sag_analogy"],
                item["hint_text"],
                item["mcsag_analogies"],
                item["lsag_analogy"],
                methods=methods,
            )
            # Stream results to stdout as they are produced
            try:
                print("\n" + "-" * 60)
                print("QA result:")
                print(f"  Question: {item['question'][:120]}..." if len(str(item["question"])) > 120 else f"  Question: {item['question']}")
                for method_name, vals in res.items():
                    raw = vals.get("raw", "")
                    final = vals.get("final", "")
                    print(f"  Method: {method_name.upper()}")
                    print(f"    Raw: {raw}")
                    print(f"    Final: {final}")
            except Exception as _e:
                # Don't let logging errors break the pipeline
                print(f"[WARN] Failed to print QA result for qid={item['qid']}: {_e}")
            return {"qid": item["qid"], "res": res, "row": item["row"], "ctx": item["ctx"]}

    tasks = [asyncio.create_task(_one(it)) for it in items]
    results = []
    for t in asyncio.as_completed(tasks):
        results.append(await t)

    # Build rows for CSV
    now_iso = datetime.utcnow().isoformat()
    rows: List[Dict[str, Any]] = []
    for out in results:
        r = out["row"]
        ctx = out["ctx"]
        res = out["res"]
        
        # Extract row data using column mapping
        row_data = extract_row_data(r)
        
        # Build base row with core fields
        base_row = {
            "question_uid": out["qid"],
            "student_model": student_model_name,
            "generator_model": generator_model,
            "created_at": now_iso,
        }
        
        # Add choices
        try:
            base_row["choices"] = build_choices(r)
        except Exception:
            base_row["choices"] = build_choices_from_row(r)
        
        # Add context fields
        base_row["pag_concepts_json"] = ctx.get("pag_concepts_json", "")
        base_row["pag_analogy_text"] = ctx.get("pag_analogy_text", "")
        base_row["sag_concept"] = ctx.get("sag_concept", "")
        base_row["sag_analogy_text"] = ctx.get("sag_analogy_text", "")
        base_row["hint_text"] = ctx.get("hint_text", "")
        base_row["mcsag_concepts_json"] = ctx.get("mcsag_concepts_json", "")
        base_row["mcsag_analogies_text"] = ctx.get("mcsag_analogies_text", "")
        base_row["lsag_concept"] = ctx.get("lsag_concept", "")
        base_row["lsag_analogy_text"] = ctx.get("lsag_analogy_text", "")
        
        # Add answer outputs (only for methods that were run)
        if "baseline" in res:
            base_row["raw_answer_baseline"] = res["baseline"]["raw"]
            base_row["final_answer_baseline"] = res["baseline"]["final"]
        if "pag" in res:
            base_row["raw_answer_pag"] = res["pag"]["raw"]
            base_row["final_answer_pag"] = res["pag"]["final"]
        if "sag" in res:
            base_row["raw_answer_sag"] = res["sag"]["raw"]
            base_row["final_answer_sag"] = res["sag"]["final"]
        if "hint" in res:
            base_row["raw_answer_hint"] = res["hint"]["raw"]
            base_row["final_answer_hint"] = res["hint"]["final"]
        if "mcsag" in res:
            base_row["raw_answer_mcsag"] = res["mcsag"]["raw"]
            base_row["final_answer_mcsag"] = res["mcsag"]["final"]
        if "lsag" in res:
            base_row["raw_answer_lsag"] = res["lsag"]["raw"]
            base_row["final_answer_lsag"] = res["lsag"]["final"]
        
        # Preserve all original columns from the source row
        # This handles both new format (options JSON) and legacy format (separate columns)
        original = row_data.get("_original_row", {})
        for key, value in original.items():
            # Skip columns we've already added explicitly
            if key not in base_row:
                base_row[key] = value
        
        rows.append(base_row)

    safe_upsert_answers(subject_name, student_model_name, rows)
    print(f"[done] QA saved for subject={subject_name} | student='{student_model_name}' | generator='{generator_model}'")


def run_qa_for_subject(
    subject_df: pd.DataFrame,
    subject_name: str,
    generator_model: str,
    student_model: ModelType,
):
    """Script-friendly API."""
    try:
        asyncio.get_running_loop()
        raise RuntimeError(
            "In Jupyter, call the async version:\n"
            "  await run_qa_for_subject_async(df, subject, generator, student)"
        )
    except RuntimeError:
        pass
    asyncio.run(run_qa_for_subject_async(subject_df, subject_name, generator_model, student_model))

