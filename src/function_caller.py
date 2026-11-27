"""Turn a prompt into a function call with constrained decoding."""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.constrained_decoder import (
    ChoiceConstraint,
    Constraint,
    DecodingError,
    NumberConstraint,
    StringConstraint,
    decode_field,
)
from src.llm_handler import LLMHandler
from src.prompt_builder import build_prompt
from src.validator import (
    FunctionCallResult,
    FunctionDefinition,
    ParameterDefinition,
)
from src.vocabulary import Vocabulary


class FunctionCaller(BaseModel):
    """Choose a function and fill its arguments with the model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: LLMHandler
    vocab: Vocabulary
    definitions: list[FunctionDefinition]

    def _constraint_for(
        self,
        parameter: ParameterDefinition,
        request: str,
    ) -> Constraint:
        """Pick the constraint that matches a parameter type."""
        if parameter.type == "string":
            # A value copied from the request cannot be much longer.
            return StringConstraint(
                vocab=self.vocab,
                max_length=2 * len(request) + 64,
            )
        if parameter.type == "boolean":
            return ChoiceConstraint(
                vocab=self.vocab,
                options=["true", "false"],
                quoted=False,
            )
        return NumberConstraint(
            vocab=self.vocab,
            integer_only=parameter.type == "integer",
        )

    @staticmethod
    def _convert(text: str, parameter: ParameterDefinition) -> Any:
        """Convert generated text to the Python type of a parameter."""
        if parameter.type == "string":
            return json.loads(f'"{text}"')
        if parameter.type == "boolean":
            return text == "true"
        if parameter.type == "integer":
            return int(text)
        return float(text)

    def _extend(self, ids: list[int], text: str) -> None:
        """Append fixed template text to the context."""
        if text:
            ids.extend(self.llm.encode(text))

    def call(self, request: str) -> FunctionCallResult:
        """Generate the function call for one request.

        Args:
            request: Natural-language request.

        Returns:
            The function name and its typed parameters.

        Raises:
            DecodingError: If constrained decoding cannot continue.
            ValueError: If a generated value cannot be converted.
        """
        ids = self.llm.encode(build_prompt(request, self.definitions))
        self._extend(ids, '{"name": "')

        name_constraint = ChoiceConstraint(
            vocab=self.vocab,
            options=[item.name for item in self.definitions],
        )
        chosen = decode_field(self.llm, ids, name_constraint, self.vocab)
        ids.extend(chosen.token_ids)
        name = chosen.text

        definition = next(
            item for item in self.definitions if item.name == name
        )
        self._extend(ids, '", "parameters": {')

        values: dict[str, Any] = {}
        items = list(definition.parameters.items())
        for index, (key, parameter) in enumerate(items):
            is_last = index == len(items) - 1
            opening = '"' if parameter.type == "string" else ""
            self._extend(ids, f'"{key}": {opening}')
            constraint = self._constraint_for(parameter, request)
            field = decode_field(self.llm, ids, constraint, self.vocab)
            ids.extend(field.token_ids)
            try:
                values[key] = self._convert(field.text, parameter)
            except (ValueError, json.JSONDecodeError) as error:
                raise DecodingError(
                    f"Invalid value for '{key}': {error}"
                ) from error
            if parameter.type == "string":
                self._extend(ids, '"')
            if not is_last:
                self._extend(ids, ", ")

        return FunctionCallResult(
            prompt=request, name=name, parameters=values
        )
