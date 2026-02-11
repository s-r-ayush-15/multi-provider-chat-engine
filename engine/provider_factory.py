# FILE: engine/provider_factory.py
from engine.providers.vllm_provider import VLLMProvider
from engine.providers.ollama_provider import OllamaProvider
from engine.providers.openrouter_provider import OpenRouterProvider
# from engine.providers.google_provider import GoogleProvider 

def build_provider(model_spec):
    if model_spec.provider == "vllm":
        return VLLMProvider()
    
    if model_spec.provider == "ollama":
        return OllamaProvider()

    if model_spec.provider == "openrouter":
        return OpenRouterProvider()
        
    # # <--- Add this check
    # if model_spec.provider == "google":
    #     return GoogleProvider()

    raise ValueError(f"Unknown provider: {model_spec.provider}")