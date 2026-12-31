"""Build the text given to the model before constrained decoding."""

from src.validator import NO_CALL, FunctionDefinition

_RULES = (
    "You translate a user request into a function call.\n"
    "Choose the one function whose description matches what the request "
    f"asks for. If none does, choose {NO_CALL}.\n"
    "Do not calculate the result. Keep the arguments in the order the "
    "request means. Copy values exactly from the request, without the "
    "quotes around them, and escape JSON quotes and backslashes.\n"
    "A regex argument is a pattern that matches what must be found. "
    "A symbol named in words is written as the symbol.\n"
    "Examples of arguments:\n"
    "Swap the vowels in 'Big Sun' for hash signs -> "
    '{"text": "Big Sun", "regex": "[aeiouAEIOU]", "replacement": "#"}\n'
    "Swap the digits in 'a1b22' for stars -> "
    '{"text": "a1b22", "regex": "[0-9]+", "replacement": "*"}\n'
    "Swap the word 'red' for 'blue' in 'red car' -> "
    '{"text": "red car", "regex": "red", "replacement": "blue"}\n'
)


def describe_function(definition: FunctionDefinition) -> str:
    """Return a one-line description of a function."""
    params = ", ".join(
        f"{name}: {param.type}"
        for name, param in definition.parameters.items()
    )
    return f"- {definition.name}({params}): {definition.description}"


def build_prompt(
    request: str,
    definitions: list[FunctionDefinition],
) -> str:
    """Build the context that precedes the generated JSON.

    The text follows the chat format of Qwen3, with an empty thinking
    block so that the model answers directly.

    Args:
        request: The user's natural-language request.
        definitions: Available functions.

    Returns:
        The prompt text, ending right before the JSON answer.
    """
    functions = "\n".join(describe_function(item) for item in definitions)
    functions += (
        f"\n- {NO_CALL}(): Small talk, or a task that no function "
        "above can do."
    )
    return (
        f"<|im_start|>system\n{_RULES}Functions:\n{functions}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
