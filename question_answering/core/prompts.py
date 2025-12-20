"""Prompt templates for different QA methods."""
from langchain_core.language_models.chat_models import BaseChatModel


def answer_without_analogy(model: BaseChatModel, question: str, choices: str) -> str:
    """
    Answer question without any analogy/hint (baseline).
    
    Args:
        model: The LLM model instance
        question: The question text
        choices: Formatted answer choices
        
    Returns:
        Raw model response
    """
    prompt = f"""
You need to select an answer for a question. JUST PROVIDE THE FINAL ANSWER OPTION LETTER.

This is the question:
{question}

These are the choices:
{choices}

Answer (OPTION):
""".strip()
    resp = model.invoke(prompt)
    return (getattr(resp, "content", "") or "").strip()


def answer_with_analogy(model: BaseChatModel, question: str, choices: str, analogy: str) -> str:
    """
    Answer question using an analogy as context.
    
    Args:
        model: The LLM model instance
        question: The question text
        choices: Formatted answer choices
        analogy: The analogy text to use as context
        
    Returns:
        Raw model response
    """
    prompt = f"""
You need to select an answer for a question. JUST PROVIDE THE FINAL ANSWER OPTION LETTER.

This is the question:
{question}

These are the choices:
{choices}

This is the explanation with analogies:
{analogy}

Please combine the explanation to better answer this question.

Answer (OPTION):
""".strip()
    resp = model.invoke(prompt)
    return (getattr(resp, "content", "") or "").strip()


def answer_with_hint(model: BaseChatModel, question: str, choices: str, hint_text: str) -> str:
    """
    Answer question using a hint as context.
    
    Args:
        model: The LLM model instance
        question: The question text
        choices: Formatted answer choices
        hint_text: The hint text to use as context
        
    Returns:
        Raw model response
    """
    prompt = f"""
You need to select an answer for a question. JUST PROVIDE THE FINAL ANSWER OPTION LETTER.

This is the question:
{question}

These are the choices:
{choices}

Here is a short hint (not an analogy):
{hint_text}

Use the hint to choose the best option.

Answer (OPTION):
""".strip()
    resp = model.invoke(prompt)
    return (getattr(resp, "content", "") or "").strip()

