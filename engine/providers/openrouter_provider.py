import os
from autogen_ext.models.openai import OpenAIChatCompletionClient

class OpenRouterProvider:

    def create_client(self, model_name, context_limit):
        return OpenAIChatCompletionClient(
            model=model_name,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            max_tokens=1024, 
            model_info={
                "model": model_name,
                
                "family": "cloud",
                "context_length": context_limit,
                "vision": False,
                "function_calling": False,
                "json_output": False,
                "supports_tools": False,
                "structured_output": False,
            },
        )
