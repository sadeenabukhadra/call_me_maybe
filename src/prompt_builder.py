"""Build the text given to the model before constrained decoding."""

from src.validator import FunctionDefinition

_RULES = (
    "You translate a user request into a function call.\n"
    "Choose exactly one function only if its description matches the "
    "request and every required argument is explicitly supplied or "
    "unambiguously implied by the request.\n"
    'Otherwise output {"name": "", "parameters": {}}.\n'
    "Reject unsupported operations, unrelated requests, incomplete, "
    "ambiguous or extra arguments, and wrong types. Never guess. "
    "For numeric parameters require explicit numeric literals.\n"
    "Preserve argument order according to the meaning of the request. "
    "Do not calculate the result. Escape JSON quotes and backslashes.\n"
    "Copy argument values exactly from the request, without the quotes "
    "that surround them.\n"
    "A regex argument is only the pattern: [0-9]+ for numbers, "
    "[aeiouAEIOU] for vowels, or the word itself for a given word.\n"
    "A replacement argument is the literal text to insert; a symbol "
    "named in words becomes the symbol, for example dash becomes -.\n"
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
    return (
        f"<|im_start|>system\n{_RULES}Functions:\n{functions}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
