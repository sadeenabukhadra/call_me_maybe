"""Module responsible for validating input data and results."""

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

# Name the model picks when nothing fits; written as "" in the output.
NO_CALL = "no_function"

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
    prompts: list[PromptRequest] = TypeAdapter(
        list[PromptRequest]
    ).validate_python(data)
    return prompts


def validate_function_definitions(
    data: Any,
) -> list[FunctionDefinition]:
    """Validate the function definitions.

    Raises:
        ValidationError: If the structure is wrong.
        ValueError: If the list is empty or names are duplicated.
    """
    definitions: list[FunctionDefinition] = TypeAdapter(
        list[FunctionDefinition]
    ).validate_python(data)

    if not definitions:
        raise ValueError("No function definition provided.")

    names = [item.name for item in definitions]
    if len(names) != len(set(names)):
        raise ValueError("Function names must be unique.")
    if NO_CALL in names:
        raise ValueError(f"The function name '{NO_CALL}' is reserved.")

    return definitions


def validate_arguments(
    definition: FunctionDefinition, values: dict[str, Any]
) -> None:
    """Reject missing, extra, incorrectly typed or non-finite values."""
    if values.keys() != definition.parameters.keys():
        raise ValueError("Arguments do not match the function schema")
    for key, parameter in definition.parameters.items():
        value = values[key]
        kind = parameter.type
        valid = (
            (kind == "string" and type(value) is str)
            or (kind == "boolean" and type(value) is bool)
            or (kind == "integer" and type(value) is int)
            or (kind == "number" and (type(value) is int or
                (type(value) is float and math.isfinite(value))))
        )
        if not valid:
            raise ValueError(f"Invalid argument type for {key}: {kind}")
