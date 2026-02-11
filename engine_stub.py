import asyncio
from typing import List

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_core import CancellationToken
from engine.model_registry import MODEL_REGISTRY, ModelSpec
from engine.tokenizer_factory import build_token_counter
from engine.provider_factory import build_provider

from chat_store import InMemoryChatStore

class SimpleChatEngine:

    SAFETY_MARGIN = 100
    DRIFT_BUDGET = 50
    SOFT_TRIGGER_RATIO = 0.95
    EMA_ALPHA = 0.2
    MIN_RECENT_MESSAGES = 4

    def __init__(
        self,
        system_prompt: str,
        model_name: str,
        chat_store: InMemoryChatStore,
    ):
        self.system_prompt = system_prompt
        self.model_name = model_name
        self.chat_store = chat_store
        self.avg_drift = 0.0
        
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}")

        self.model_spec: ModelSpec = MODEL_REGISTRY[model_name]

        provider = build_provider(self.model_spec)
        self.client = provider.create_client(
            model_name=self.model_name,
            context_limit=self.model_spec.context_limit,
        )

        self.token_counter = build_token_counter(self.model_spec)


    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        summaries: List[str],
        messages: List[dict],
        user_query: str,
    ) -> List[dict]:
        prompt = []
        
        prompt.append({
            "role": "system",
            "content": self.system_prompt    #added part can be removed 
        })

        for idx, summary in enumerate(summaries, start=1):
            prompt.append({
                "role": "system",
                "content": f"Summary {idx}:\n{summary}"
            })

        for msg in messages:
            prompt.append(msg)

        prompt.append({
            "role": "user",
            "content": user_query
        })

        return prompt

    # ------------------------------------------------------------------
    # Summarization
    # ------------------------------------------------------------------

    def _summarize_messages(self, messages: List[dict]) -> str:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        agent = AssistantAgent(
            name="summarizer",
            system_message="Summarize the conversation concisely while preserving all important facts.",
            model_client=self.client,
        )

        response = asyncio.run(
            agent.on_messages(
                [TextMessage(content=text, source="user")],
                CancellationToken(),
            )
        )

        return response.chat_message.content

    # ------------------------------------------------------------------
    # Main execution
    # ------------------------------------------------------------------

    def run(self, user_query: str, session_id: str) -> str:
        context_limit = self.model_spec.context_limit


        usable_context = (
            context_limit
            - self.SAFETY_MARGIN
            - self.DRIFT_BUDGET
            - int(self.avg_drift)
        )

        while True:
            summaries = self.chat_store.get_summaries(session_id)
            messages = self.chat_store.get_messages(session_id)

            temp_prompt = self._build_prompt(
                summaries=summaries,
                messages=messages,
                user_query=user_query,
            )

            prompt_tokens = self.token_counter.count_prompt_tokens(
                model_name=self.model_name,
                messages=temp_prompt,
            )

            print("\n[TOKEN CHECK]")
            print(
                f"Estimated tokens: {prompt_tokens} | "
                f"Soft trigger ≥ {int(usable_context * self.SOFT_TRIGGER_RATIO)} | "
                f"Usable context: {usable_context}"
            )

            
            if prompt_tokens < usable_context * self.SOFT_TRIGGER_RATIO:
                break

            if len(messages) <= self.MIN_RECENT_MESSAGES:
                break

            older_messages = messages[:-self.MIN_RECENT_MESSAGES]

            combined = []
            if summaries:
                combined.append({
                    "role": "system",
                    "content": summaries[0]
                })

            combined.extend(older_messages)

            summary = self._summarize_messages(combined)

            self.chat_store.replace_summaries(session_id, summary)
            self.chat_store.drop_old_messages(session_id, len(older_messages))

        final_prompt = self._build_prompt(
            summaries=self.chat_store.get_summaries(session_id),
            messages=self.chat_store.get_messages(session_id),
            user_query=user_query,
        )
        
        print("\n================ PROMPT SENT TO LLM =================")
        for i, msg in enumerate(final_prompt, 1):
            print(f"{i}. ({msg['role']}) {msg['content']}")
        print("=====================================================\n")

        counting_prompt = final_prompt

        final_tokens = self.token_counter.count_prompt_tokens(
            model_name=self.model_name,   #self.model_spec.name
            messages=counting_prompt,
        )

        
        print("[FINAL TOKEN ESTIMATE]")
        print("Final estimated tokens (before LLM):", final_tokens)


        agent = AssistantAgent(
            name="assistant",
            system_message=self.system_prompt,
            model_client=self.client,
        )

        response = asyncio.run(
            agent.on_messages(
                [TextMessage(content=m["content"], source=m["role"]) for m in final_prompt],
                CancellationToken(),
            )
        )

        answer = response.chat_message.content
        usage = response.chat_message.models_usage

        drift = usage.prompt_tokens - final_tokens
        self.avg_drift = (
            self.EMA_ALPHA * drift
            + (1 - self.EMA_ALPHA) * self.avg_drift
        )
        
        print("\n================ TOKEN COUNT (QWEN) =================")
        print("Estimated tokens:", final_tokens)
        print("Model tokens:", usage.prompt_tokens)
        print("Drift (model - estimate):", drift)
        print("Avg drift (EMA):", round(self.avg_drift, 2))
        print("=====================================================\n")


        self.chat_store.add_message(session_id, "user", user_query)
        self.chat_store.add_message(session_id, "assistant", answer)

        return answer
