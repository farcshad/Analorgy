"""Utilities for handling model instances or model names."""
from typing import Union, Any
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace
from langchain_core.language_models.chat_models import BaseChatModel
from .config import get_config


ModelType = Union[str, BaseChatModel, ChatOpenAI, ChatHuggingFace]


def get_model_instance(model: ModelType) -> BaseChatModel:
    """
    Convert a model name (string) or model instance to a model instance.
    
    Args:
        model: Either a model name string or a loaded model instance
        
    Returns:
        A model instance (BaseChatModel)
    """
    if isinstance(model, str):
        # Create ChatOpenAI instance from config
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
            model=model,
            temperature=0,
            api_key=OPENAI_API_KEY,
            base_url=BASE_URL,
            **extra,
        )
    else:
        # Already a model instance
        return model


def get_model_name(model: ModelType) -> str:
    """
    Extract a model name string from either a model name or model instance.
    Used for logging and CSV metadata.
    
    Args:
        model: Either a model name string or a loaded model instance
        
    Returns:
        A string representation of the model name
    """
    if isinstance(model, str):
        return model
    elif isinstance(model, ChatOpenAI):
        # Try to get model name from ChatOpenAI instance
        # ChatOpenAI stores model name in the 'model_name' or 'model' attribute
        model_name = getattr(model, "model_name", None)
        if model_name:
            return str(model_name)
        model_name = getattr(model, "model", None)
        if model_name:
            return str(model_name)
        # Try to get from model_kwargs if available
        model_kwargs = getattr(model, "model_kwargs", {})
        if isinstance(model_kwargs, dict) and "model" in model_kwargs:
            return str(model_kwargs["model"])
        return "unknown_model"
    elif isinstance(model, ChatHuggingFace):
        # For HuggingFace models, try to get the model name
        try:
            pipeline = getattr(model, "pipeline", None)
            if pipeline:
                model_obj = getattr(pipeline, "model", None)
                if model_obj:
                    return getattr(model_obj, "name_or_path", None) or "huggingface_model"
        except Exception:
            pass
        return "huggingface_model"
    else:
        # Fallback for other model types
        return getattr(model, "model", None) or getattr(model, "model_name", None) or getattr(model, "__class__", type(None)).__name__ or "unknown_model"

