from autogen_ext.models.openai import OpenAIChatCompletionClient

class VLLMProvider:
    def create_client(self, model_name, context_limit):
        return OpenAIChatCompletionClient(
            model=model_name,
            base_url="http://localhost:8000/v1", 
            api_key="EMPTY",                     
            model_info={
                "model": model_name,
                "family": "llama",
                "context_length": context_limit,
                "vision": False,
                "function_calling": False,
                "json_output": False,
                "supports_tools": False,
                "structured_output": False,
            },
        )
