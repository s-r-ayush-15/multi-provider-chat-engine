import os
# We use the new SDK you are using
from google import genai 
from google.genai import types

def main():
    # 1. Setup Client
    # Ensure GOOGLE_API_KEY is in your environment or paste it below
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        api_key = input("Enter your GOOGLE_API_KEY: ").strip()
    
    client = genai.Client(api_key=api_key)

    print("\n🔍 Fetching available models for you...")
    
    # 2. List Models to avoid 404 Errors
    # We find models that support 'countTokens'
    valid_models = []
    try:
        # Paginates through models
        for model in client.models.list():
            # Check if it supports generation/tokens
            # (Some embeddings models don't support count_tokens)
            if "generateContent" in (model.supported_generation_methods or []):
                # Strip the "models/" prefix for cleaner display if present
                name = model.name.replace("models/", "")
                valid_models.append(name)
    except Exception as e:
        print(f"Warning: Could not list models ({e}). Using default fallback.")
        valid_models = ["gemini-1.5-flash-001", "gemini-2.0-flash-exp"]

    print(f"✅ Found {len(valid_models)} models. Examples: {', '.join(valid_models[:4])}...")
    
    # 3. Select Model
    default_model = "gemini-1.5-flash-001" 
    if default_model not in valid_models and valid_models:
        default_model = valid_models[0]

    print(f"\nUsing model: {default_model} (Press Enter to keep or type a new name)")
    user_choice = input(f"Model Name [{default_model}]: ").strip()
    selected_model = user_choice if user_choice else default_model

    print(f"\n--- ⚡ Interactive Token Counter ({selected_model}) ---")
    print("Type text to see its cost. Type 'exit' to quit.\n")

    # 4. Interactive Loop
    while True:
        text = input("Input: ").strip()
        if text.lower() in ["exit", "quit"]:
            break
        if not text: 
            continue

        try:
            # --- THE OFFICIAL COUNTING FUNCTION ---
            #
            response = client.models.count_tokens(
                model=selected_model,
                contents=text
            )
            
            count = response.total_tokens
            char_len = len(text)
            words = len(text.split())

            # Calculate Stats
            # English avg: 1 token ≈ 4 chars
            ratio = char_len / count if count > 0 else 0

            print(f"   🎟️  Tokens: {count}")
            print(f"   📝  Words:  {words}")
            print(f"   📏  Chars:  {char_len}")
            print(f"   📊  Ratio:  1 token ≈ {ratio:.1f} chars")
            print("-" * 40)

        except Exception as e:
            print(f"❌ Error: {e}")
            print("Tip: Try a different model name from the list above.")

if __name__ == "__main__":
    main()