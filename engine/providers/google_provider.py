# FILE: engine/providers/google_provider.py
import os
from autogen_ext.models.openai import OpenAIChatCompletionClient

class GoogleProvider:
    def create_client(self, model_name, context_limit):
        # Google's official OpenAI-compatible endpoint
        # This lets us use the standard OpenAI client with Gemini
        return OpenAIChatCompletionClient(
            model=model_name,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=os.environ["GOOGLE_API_KEY"],
            model_info={
                "model": model_name,
                "family": "gemini", # Identifying family
                "context_length": context_limit,
                "vision": True,
                "function_calling": True,
                "json_output": True,
                "supports_tools": True,
                "structured_output": True,
            },
        )   