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

    prompt_text = f"""You are answering a multiple-choice question. You must respond with the letter of your answer choice followed by the text of that choice.

Question:
{question}

Choices:
{choices}

IMPORTANT: Respond in this format: "A: [text of option A]" or "B: [text of option B]" etc.
For example, if you choose option A which says "The speed of light", respond with: "A: The speed of light"
Do not include any explanation or reasoning, just the letter and the text of your chosen option.

Answer:""".strip()
    
    # Use messages format for ChatOpenAI, string for others
    if isinstance(model, ChatOpenAI):
        prompt = [HumanMessage(content=prompt_text)]
    else:
        prompt = prompt_text
    
    # Retry logic: keep retrying until we get a non-empty response
    max_retries = 10
    for attempt in range(max_retries):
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
        
        # If we got a non-empty response, return it
        if content:
            if attempt > 0:
                print(f"✓ Got non-empty response after {attempt + 1} attempts")
            return content
        
        # If empty, print warning and retry
        if attempt < max_retries - 1:
            print(f"⚠️  Empty response (attempt {attempt + 1}/{max_retries}), retrying...")
        else:
            print(f"⚠️  WARNING: Still empty after {max_retries} attempts! Response type: {type(resp)}, attributes: {[a for a in dir(resp) if not a.startswith('_')]}")
            if hasattr(resp, "__dict__"):
                print(f"⚠️  DEBUG: Response dict: {resp.__dict__}")
    
    # Return empty string if all retries failed (shouldn't happen, but safety)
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

    prompt_text = f"""You are answering a multiple-choice question. You must respond with the letter of your answer choice followed by the text of that choice.

Question:
{question}

Choices:
{choices}

Analogy/Explanation:
{analogy}

Use the analogy to help you choose the correct answer. Then respond in this format: "A: [text of option A]" or "B: [text of option B]" etc.
For example, if you choose option A which says "The speed of light", respond with: "A: The speed of light"
Do not include any explanation or reasoning, just the letter and the text of your chosen option.

Answer:""".strip()
    
    # Use messages format for ChatOpenAI, string for others
    if isinstance(model, ChatOpenAI):
        prompt = [HumanMessage(content=prompt_text)]
    else:
        prompt = prompt_text
    
    # Retry logic: keep retrying until we get a non-empty response
    max_retries = 10
    for attempt in range(max_retries):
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
        
        # If we got a non-empty response, return it
        if content:
            if attempt > 0:
                print(f"✓ Got non-empty response after {attempt + 1} attempts")
            return content
        
        # If empty, print warning and retry
        if attempt < max_retries - 1:
            print(f"⚠️  Empty response (attempt {attempt + 1}/{max_retries}), retrying...")
        else:
            print(f"⚠️  WARNING: Still empty after {max_retries} attempts! Response type: {type(resp)}, attributes: {[a for a in dir(resp) if not a.startswith('_')]}")
            if hasattr(resp, "__dict__"):
                print(f"⚠️  DEBUG: Response dict: {resp.__dict__}")
    
    # Return empty string if all retries failed (shouldn't happen, but safety)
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

    prompt_text = f"""You are answering a multiple-choice question. You must respond with the letter of your answer choice followed by the text of that choice.

Question:
{question}

Choices:
{choices}

Hint:
{hint_text}

Use the hint to help you choose the correct answer. Then respond in this format: "A: [text of option A]" or "B: [text of option B]" etc.
For example, if you choose option A which says "The speed of light", respond with: "A: The speed of light"
Do not include any explanation or reasoning, just the letter and the text of your chosen option.

Answer:""".strip()
    
    # Use messages format for ChatOpenAI, string for others
    if isinstance(model, ChatOpenAI):
        prompt = [HumanMessage(content=prompt_text)]
    else:
        prompt = prompt_text
    
    # Retry logic: keep retrying until we get a non-empty response
    max_retries = 10
    for attempt in range(max_retries):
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
        
        # If we got a non-empty response, return it
        if content:
            if attempt > 0:
                print(f"✓ Got non-empty response after {attempt + 1} attempts")
            return content
        
        # If empty, print warning and retry
        if attempt < max_retries - 1:
            print(f"⚠️  Empty response (attempt {attempt + 1}/{max_retries}), retrying...")
        else:
            print(f"⚠️  WARNING: Still empty after {max_retries} attempts! Response type: {type(resp)}, attributes: {[a for a in dir(resp) if not a.startswith('_')]}")
            if hasattr(resp, "__dict__"):
                print(f"⚠️  DEBUG: Response dict: {resp.__dict__}")
    
    # Return empty string if all retries failed (shouldn't happen, but safety)
    return content

