"""Answer extraction utilities - extract final answer letters from raw model outputs."""
import re
from typing import Optional, Union
import pandas as pd

# Regex patterns for answer extraction
_FINAL_ANSWER_TAG = re.compile(r"final\s*answer", re.IGNORECASE)
_OPTION_LINE = re.compile(r"^\s*[A-Z][\)\.\:\-]\s+", re.IGNORECASE | re.MULTILINE)


def _extract_from_final_answer_zone(text: str) -> Optional[str]:
    """
    Look for "final answer" tag and extract the answer letter that follows.
    """
    tags = list(_FINAL_ANSWER_TAG.finditer(text))
    if not tags:
        return None
    tail = text[tags[-1].end():][:600]  # window after the last tag
    patterns = [
        r"\(\s*[A-Z](?:\s*/\s*[A-Z]){1,3}\s*\)\s*[:\-–—]?\s*([A-Z])\b",  # (A/B/C/D): B
        r"[:\-–—\s]*\(?\s*([A-Z])\s*\)?\b",                                # : B  or (B)
    ]
    for p in patterns:
        m = re.search(p, tail, flags=re.IGNORECASE | re.DOTALL)
        if m:
            return m.group(1).lower()
    m = re.search(r"\b([A-Z])\b", tail, flags=re.IGNORECASE)
    return m.group(1).lower() if m else None


def _extract_from_leading_option_line(text: str) -> Optional[str]:
    """
    If the first non-empty line looks like 'A) ...', 'B: ...', etc.
    Also allow a bare single letter like 'A' on that first line.
    """
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        # Accept: "A)", "B:", "C -", "D.", etc., and also just "A" (or any letter A-Z)
        m = re.match(r"^([A-Z])(?:[\)\.\:\-–—]\s*|\s*$)", s, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
        break
    return None


def extract_final_letter(text: Union[str, float, int, None]) -> str:
    """
    Extract final answer letter from model output.
    
    Returns a lowercase letter ('a' through 'z') if confidently found, else 'n'.
    
    Args:
        text: Raw model output text
        
    Returns:
        Lowercase letter ('a' through 'z') or 'n' if not found
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return "n"
    s = str(text)
    
    # Try final answer zone first
    ans = _extract_from_final_answer_zone(s)
    if ans:
        return ans
    
    # Try leading option line
    ans = _extract_from_leading_option_line(s)
    if ans:
        return ans
    
    # Fallback: find any option letters
    if _OPTION_LINE.search(s):
        matches = re.findall(r"\b([A-Z])\b", s, flags=re.IGNORECASE)
        if matches:
            return matches[-1].lower()
    
    return "n"

