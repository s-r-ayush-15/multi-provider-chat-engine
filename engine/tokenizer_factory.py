from token_counter import TokenCounter


def build_token_counter(model_spec):

    if model_spec.tokenizer_type == "hf":
        return TokenCounter({
            model_spec.name: model_spec.tokenizer_path
        })

    return TokenCounter({
        model_spec.name: model_spec.tokenizer_type
    })
