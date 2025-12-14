import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict, Optional, Dict, Any


avalai_api_key = os.getenv("AVALAI_API_KEY")
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
huggingface_api_key = os.getenv("HUGGINGFACE_API_KEY")

avalai_api_url = "https://api.avalai.ir/v1"
openrouter_api_url = "https://openrouter.ai/api/v1"


DEFAULT_PIPELINE_KWARGS: Dict[str, Any] = {
    "temperature": 1,
    "max_new_tokens": 512,
}


def load_model_huggingface(
    model_name: str,
    api_key: str = None,
    device: str = "cpu",
    load_in_8bit: bool = False,
    trust_remote_code: bool = False,
    pipeline_kwargs: Optional[Dict[str, Any]] = None,
) -> ChatHuggingFace:
    """
    Load a causal LLM from Hugging Face and wrap it for use with LangGraph.

    Parameters:
    - model_name: model identifier on Hugging Face Hub
    - device: 'cpu' or other device string; controls `device_map` and dtype
    - load_in_8bit: whether to load model in 8-bit mode
    - trust_remote_code: whether to allow remote code execution for models
    - pipeline_kwargs: optional dict of keyword arguments passed to
      `transformers.pipeline(...)` so callers can customize generation params.
    """


    from huggingface_hub import login

    if api_key is not None:
        pass
    else:
        if huggingface_api_key is not None:
            api_key = huggingface_api_key
        if huggingface_api_key is None:
            from google.colab import userdata
            api_key = userdata.get('HUGGINGFACE_API_KEY')
        else:
            raise ValueError("HF API key is not set")

    login(token=api_key)


    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=True, trust_remote_code=trust_remote_code
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto" if device != "cpu" else None,
        load_in_8bit=load_in_8bit,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        trust_remote_code=trust_remote_code,
    )

    # Allow callers to supply any pipeline keyword arguments (e.g., temperature,
    # max_new_tokens, top_p, repetition_penalty) and merge them with the defaults.
    merged_pipeline_kwargs = dict(DEFAULT_PIPELINE_KWARGS)
    if pipeline_kwargs:
        merged_pipeline_kwargs.update(pipeline_kwargs)
    hf_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        **merged_pipeline_kwargs,
    )

    chat_model = ChatHuggingFace(
        pipeline=HuggingFacePipeline(pipeline=hf_pipeline)
    )

    return chat_model


def load_model_avalai(
    model_name: str,
    api_key: str = None,
    temperature: float = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> ChatOpenAI:
    """
    Build an Avalai-backed `ChatOpenAI` instance.
    """
    if api_key is not None:
        pass
    else:
        if avalai_api_key is not None:
            api_key = avalai_api_key
        if api_key is None:
            from google.colab import userdata
            api_key = userdata.get('AVALAI_API_KEY')
        else:
            raise ValueError("API key is not set")

    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=avalai_api_url,
        **(extra or {}),
    )


def load_model_openrouter(
    model_name: str,
    api_key: str = None,
    temperature: float = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> ChatOpenAI:
    """
    Build an OpenRouter-backed `ChatOpenAI` instance.
    """


    if api_key is not None:
        pass
    else:
        if openrouter_api_key is not None:
            api_key = openrouter_api_key
            print("HAHHAAH")

        if api_key is None:
            from google.colab import userdata
            api_key = userdata.get('OPENROUTER_API_KEY')
        if api_key is None:
            raise ValueError("API key is not set")

    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=openrouter_api_url,
        **(extra or {}),
    )
