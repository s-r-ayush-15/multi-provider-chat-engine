from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelSpec:
    name: str
    provider: str           # "ollama" | "openrouter"
    context_limit: int
    tokenizer_type: str     # "hf" | "tiktoken" | "approx"
    tokenizer_path: Optional[str] = None


MODEL_REGISTRY = {
    
     "llama3.2:1b-vllm": ModelSpec(
        name="meta-llama/Llama-3.2-1B-Instruct",
        provider="vllm",               
        tokenizer_type="meta-llama/Llama-3.2-1B-Instruct",
        context_limit=2048,
    ),

    "llama3:8b": ModelSpec(
        name="llama3:8b",
        provider="ollama",
        context_limit=2000,
        tokenizer_type="hf",
        tokenizer_path="./engine/tokenizer/llama",
    ),

    "llama3.2:1b": ModelSpec(
        name="llama3.2:1b",
        provider="ollama",
        context_limit=2000,
        tokenizer_type="hf",
        tokenizer_path="./engine/tokenizer/llama",
    ),

    "qwen2.5:7b": ModelSpec(
        name="qwen2.5:7b",
        provider="ollama",
        context_limit=2000,
        tokenizer_type="hf",
        tokenizer_path="./engine/tokenizer/qwen",
    ),

    "qwen2:0.5b": ModelSpec(
        name="qwen2:0.5b",
        provider="ollama",
        context_limit=2000,
        tokenizer_type="hf",
        tokenizer_path="./engine/tokenizer/qwen",
    ),

    "openai/gpt-4o": ModelSpec(
        name="openai/gpt-4o",
        provider="openrouter",
        context_limit=2000,
        tokenizer_type="tiktoken",
    ),

    "anthropic/claude-3.5-sonnet": ModelSpec(
        name="anthropic/claude-3.5-sonnet",
        provider="openrouter",
        context_limit=2000,
        tokenizer_type="approx",
    ),

    "google/gemini-2.0-flash-001": ModelSpec(
        name="google/gemini-2.0-flash-001",
        provider="openrouter",
        context_limit=2000,
        tokenizer_type="google",
    ),
}
