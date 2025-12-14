"""JSON parsing utilities with robust fallbacks."""
import os
import re
import json
from typing import Optional
from langchain_core.output_parsers import PydanticOutputParser
from .config import DEBUG_SAVE_RAW, DEBUG_DIR

# JSON extraction patterns
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\}|\[[\s\S]*?\])\s*```", re.IGNORECASE)
_JSON_OBJ = re.compile(r"\{[\s\S]*\}")
_JSON_ARR = re.compile(r"\[[\s\S]*\]")


def _maybe_save_raw(kind: str, model: str, qid: str, text: str):
    """Save raw LLM output for debugging if enabled."""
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

