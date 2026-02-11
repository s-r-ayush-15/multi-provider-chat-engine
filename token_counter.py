# FILE: token_counter.py
import os
from typing import List
from transformers import AutoTokenizer
import google.generativeai as genai

class TokenCounter:
    def __init__(self, tokenizer_paths: dict):
        self.tokenizer_paths = tokenizer_paths
        self._cache = {}
        
        if "GOOGLE_API_KEY" in os.environ:
            genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

    def _load_tokenizer(self, model_name: str):
        if model_name in self._cache:
            return self._cache[model_name]

        # tokenizer_type = self.tokenizer_paths[model_name]
        tokenizer_type = self.tokenizer_paths.get(model_name)
        
        if tokenizer_type == "google":
            return None

        # -------- tiktoken (OpenAI models) --------
        if tokenizer_type == "tiktoken":
            import tiktoken
            # "o200k_base" is for GPT-4o, "cl100k_base" for GPT-4/3.5
            enc_name = "o200k_base" if "gpt-4o" in model_name else "cl100k_base"
            try:
                tokenizer = tiktoken.get_encoding(enc_name)
            except:
                tokenizer = tiktoken.get_encoding("cl100k_base")
            self._cache[model_name] = tokenizer
            return tokenizer

        # -------- HuggingFace tokenizer --------
        if tokenizer_type != "approx" and tokenizer_type != "tiktoken":
             # If path is a directory, load from there; otherwise assume HF Hub ID
            path = tokenizer_type if os.path.exists(tokenizer_type) else tokenizer_type
            
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    path,
                    use_fast=True,
                    trust_remote_code=True,
                    local_files_only=os.path.exists(path), # Only force local if it's a path
                )
                self._cache[model_name] = tokenizer
                return tokenizer
            except Exception as e:
                print(f"Warning: Could not load tokenizer for {model_name}: {e}")
                return None
        
        return None

    def count_prompt_tokens(self, model_name: str, messages: List[dict]) -> int:
        
        tokenizer_type = self.tokenizer_paths.get(model_name)

        if tokenizer_type == "google":
            try:
                # Remove prefix if present (e.g. "google/gemini-1.5-pro" -> "gemini-1.5-pro")
                clean_name = model_name.split("/")[-1] if "/" in model_name else model_name
                
                # Instantiate model object just for counting
                model = genai.GenerativeModel(clean_name)
                
                # Convert Chat Format:
                # Your App: [{'role': 'assistant', 'content': 'Hello'}]
                # Gemini App: [{'role': 'model', 'parts': ['Hello']}]
                gemini_history = []
                for msg in messages:
                    # MAP ROLES: 'assistant' -> 'model', 'user' -> 'user'
                    role = "model" if msg["role"] == "assistant" else "user"
                    gemini_history.append({
                        "role": role,
                        "parts": [msg["content"]]
                    })
                
                # Call the official endpoint
                response = model.count_tokens(gemini_history)
                return response.total_tokens

            except Exception as e:
                print(f"[TokenCounter] Google API Error: {e}. Falling back to approx.")
                
        tokenizer = self._load_tokenizer(model_name)

        # 1. Fallback (Approximate)
        if tokenizer is None:
            # Rough estimate: 4 chars per token usually
            total_chars = sum(len(m["content"]) for m in messages)
            return int(total_chars / 3.5) 

        # 2. OpenAI / Tiktoken Logic
        # logic source: https://github.com/openai/openai-cookbook/blob/main/examples/How_to_count_tokens_with_tiktoken.ipynb
        if self.tokenizer_paths[model_name] == "tiktoken":
            tokens_per_message = 3
            tokens_per_name = 1
            num_tokens = 0
            
            for msg in messages:
                num_tokens += tokens_per_message
                for key, value in msg.items():
                    num_tokens += len(tokenizer.encode(str(value)))
                    if key == "name":
                        num_tokens += tokens_per_name
            
            num_tokens += 3  # Every reply is primed with <|start|>assistant<|message|>
            return num_tokens

        # 3. HuggingFace / Local Logic
        # This uses the specific Chat Template of the model to get EXACT counts
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                # tokenize=True returns the integers directly including all special tokens
                encoded = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=True, 
                    add_generation_prompt=True
                )
                return len(encoded)
            except Exception:
                # Fallback if template fails
                pass
        
        # Fallback for HF if template fails (manual count)
        tokens = 0
        for msg in messages:
             tokens += len(tokenizer.encode(msg["content"]))
        return tokens