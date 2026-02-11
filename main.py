from chat_store import InMemoryChatStore
from engine_stub import SimpleChatEngine
from engine.model_registry import MODEL_REGISTRY


def choose_model() -> str:
    print("\nAvailable models:\n")

    models = list(MODEL_REGISTRY.keys())
    for idx, model_name in enumerate(models, start=1):
        spec = MODEL_REGISTRY[model_name]
        print(
            f"{idx}. {model_name} "
            f"(provider={spec.provider}, tokenizer={spec.tokenizer_type}, "
            f"context={spec.context_limit})"
        )

    while True:
        try:
            choice = int(input("\nSelect a model number: ").strip())
            if 1 <= choice <= len(models):
                return models[choice - 1]
            else:
                print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")


def main():
    chat_store = InMemoryChatStore()

    model_name = choose_model()

    print(f"\nSelected model: {model_name}\n")

    engine = SimpleChatEngine(
        system_prompt="You are a helpful assistant.",
        model_name=model_name,
        chat_store=chat_store,
    )

    session_id = "demo-session"

    print("Chat started (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break

        reply = engine.run(user_input, session_id)
        print("Agent:", reply)


if __name__ == "__main__":
    main()
