from autogen_ext.models.openai import OpenAIChatCompletionClient

class OllamaProvider:

    def create_client(self, model_name, context_limit):
        return OpenAIChatCompletionClient(
            model=model_name,
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model_info={
                "model": model_name,
                "family": "local",
                "context_length": context_limit,
                "vision": False,
                "function_calling": False,
                "json_output": False,
                "supports_tools": False,
                "structured_output": False,
            },
        )
