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
    # Convert prompt to messages format for ChatOpenAI
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    prompt_text = f"""You are answering a multiple-choice question. You must respond with ONLY a single letter: A, B, C, or D.

Question:
{question}

Choices:
{choices}

IMPORTANT: Respond with ONLY the letter (A, B, C, or D). Do not include any explanation, reasoning, or additional text. Just the letter.

Answer:""".strip()
    
    # Use messages format for ChatOpenAI, string for others
    if isinstance(model, ChatOpenAI):
        prompt = [HumanMessage(content=prompt_text)]
    else:
        prompt = prompt_text
    
    # Use the model instance as-is (max_tokens should be set when model is created)
    # Just invoke with the prompt - don't create temporary models
    resp = model.invoke(prompt)
    
    # Extract content from response
    content = ""
    if hasattr(resp, "content"):
        content = str(resp.content) if resp.content else ""
    elif hasattr(resp, "text"):
        content = str(resp.text) if resp.text else ""
    elif isinstance(resp, str):
        content = resp
    else:
        # Try to convert to string
        content = str(resp)
    
    content = content.strip()
    
    # Debug: print if empty
    if not content:
        print(f"⚠️  DEBUG: Empty response! Response type: {type(resp)}, attributes: {[a for a in dir(resp) if not a.startswith('_')]}")
        if hasattr(resp, "__dict__"):
            print(f"⚠️  DEBUG: Response dict: {resp.__dict__}")
    
    return content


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
    # Convert prompt to messages format for ChatOpenAI
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    prompt_text = f"""You are answering a multiple-choice question. You must respond with ONLY a single letter: A, B, C, or D.

Question:
{question}

Choices:
{choices}

Analogy/Explanation:
{analogy}

Use the analogy to help you choose the correct answer. Then respond with ONLY the letter (A, B, C, or D). Do not include any explanation, reasoning, or additional text. Just the letter.

Answer:""".strip()
    
    # Use messages format for ChatOpenAI, string for others
    if isinstance(model, ChatOpenAI):
        prompt = [HumanMessage(content=prompt_text)]
    else:
        prompt = prompt_text
    
    # Use the model instance as-is (max_tokens should be set when model is created)
    # Just invoke with the prompt - don't create temporary models
    resp = model.invoke(prompt)
    
    # Extract content from response
    content = ""
    if hasattr(resp, "content"):
        content = str(resp.content) if resp.content else ""
    elif hasattr(resp, "text"):
        content = str(resp.text) if resp.text else ""
    elif isinstance(resp, str):
        content = resp
    else:
        # Try to convert to string
        content = str(resp)
    
    content = content.strip()
    
    # Debug: print if empty
    if not content:
        print(f"⚠️  DEBUG: Empty response! Response type: {type(resp)}, attributes: {[a for a in dir(resp) if not a.startswith('_')]}")
        if hasattr(resp, "__dict__"):
            print(f"⚠️  DEBUG: Response dict: {resp.__dict__}")
    
    return content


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
    # Convert prompt to messages format for ChatOpenAI
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    prompt_text = f"""You are answering a multiple-choice question. You must respond with ONLY a single letter: A, B, C, or D.

Question:
{question}

Choices:
{choices}

Hint:
{hint_text}

Use the hint to help you choose the correct answer. Then respond with ONLY the letter (A, B, C, or D). Do not include any explanation, reasoning, or additional text. Just the letter.

Answer:""".strip()
    
    # Use messages format for ChatOpenAI, string for others
    if isinstance(model, ChatOpenAI):
        prompt = [HumanMessage(content=prompt_text)]
    else:
        prompt = prompt_text
    
    # Use the model instance as-is (max_tokens should be set when model is created)
    # Just invoke with the prompt - don't create temporary models
    resp = model.invoke(prompt)
    
    # Extract content from response
    content = ""
    if hasattr(resp, "content"):
        content = str(resp.content) if resp.content else ""
    elif hasattr(resp, "text"):
        content = str(resp.text) if resp.text else ""
    elif isinstance(resp, str):
        content = resp
    else:
        # Try to convert to string
        content = str(resp)
    
    content = content.strip()
    
    # Debug: print if empty
    if not content:
        print(f"⚠️  DEBUG: Empty response! Response type: {type(resp)}, attributes: {[a for a in dir(resp) if not a.startswith('_')]}")
        if hasattr(resp, "__dict__"):
            print(f"⚠️  DEBUG: Response dict: {resp.__dict__}")
    
    return content

