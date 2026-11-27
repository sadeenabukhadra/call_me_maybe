"""Module responsible for validating input data and results."""

from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

ParamType = Literal["number", "integer", "string", "boolean"]


class PromptRequest(BaseModel):
    """A natural-language request to translate into a function call."""

    prompt: str


class ParameterDefinition(BaseModel):
    """Type of one function parameter."""

    type: ParamType


class ReturnDefinition(BaseModel):
    """Type of a function return value."""

    type: str


class FunctionDefinition(BaseModel):
    """A callable function the model may select."""

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, ParameterDefinition]
    returns: ReturnDefinition


class FunctionCallResult(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: dict[str, Any]


def validate_prompts(data: Any) -> list[PromptRequest]:
    """Validate the list of prompts.

    Args:
        data: Raw JSON data (must be a list of objects with "prompt").

    Returns:
        Validated prompts.

    Raises:
        ValidationError: If the structure is wrong.
    """
    return TypeAdapter(list[PromptRequest]).validate_python(data)


def validate_function_definitions(
    data: Any,
) -> list[FunctionDefinition]:
    """Validate the function definitions.

    Raises:
        ValidationError: If the structure is wrong.
        ValueError: If the list is empty or names are duplicated.
    """
    definitions = TypeAdapter(
        list[FunctionDefinition]
    ).validate_python(data)

    if not definitions:
        raise ValueError("No function definition provided.")

    names = [item.name for item in definitions]
    if len(names) != len(set(names)):
        raise ValueError("Function names must be unique.")

    return definitions
