"""Turn a prompt into a function call with constrained decoding."""

import json
import math
import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.constrained_decoder import (
    ChoiceConstraint,
    Constraint,
    DecodingError,
    LiteralStringConstraint,
    NoCallError,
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
    validate_arguments,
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
        candidates: list[str] | None = None,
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
        if candidates is not None and parameter.type == "integer":
            candidates = [value for value in candidates if "." not in value]
        return NumberConstraint(
            vocab=self.vocab,
            integer_only=parameter.type == "integer",
            candidates=candidates,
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
        value = json.loads(text)
        if isinstance(value, int) and abs(value) > 2**53:
            return value
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Non-finite number")
        return number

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
        if not request.strip():
            raise NoCallError("Empty request: no call")
        ids = self.llm.encode(build_prompt(request, self.definitions))
        self._extend(ids, '{"name": "')

        name_constraint = ChoiceConstraint(
            vocab=self.vocab,
            options=["", *(item.name for item in self.definitions)],
        )
        chosen = decode_field(self.llm, ids, name_constraint, self.vocab)
        ids.extend(chosen.token_ids)
        name = chosen.text
        if not name:
            raise NoCallError("Model rejected request: no call")

        definition = next(
            item for item in self.definitions if item.name == name
        )
        self._extend(ids, '", "parameters": {')

        # For numeric-only schemas, values must come from explicit literals.
        # This restricts argument decoding, never function selection.
        candidates: list[str] | None = None
        if definition.parameters and all(
            p.type in {"number", "integer"}
            for p in definition.parameters.values()
        ):
            candidates = numeric_literals(request)
            if len(candidates) != len(definition.parameters):
                raise NoCallError("Missing or extra numeric arguments")
            required_integers = sum(
                p.type == "integer"
                for p in definition.parameters.values()
            )
            available_integers = sum("." not in v for v in candidates)
            if available_integers < required_integers:
                raise NoCallError("Missing valid integer arguments")

        values: dict[str, Any] = {}
        items = list(definition.parameters.items())
        for index, (key, parameter) in enumerate(items):
            is_last = index == len(items) - 1
            opening = '"' if parameter.type == "string" else ""
            self._extend(ids, f'{json.dumps(key)}: {opening}')
            constraint = self._constraint_for(
                parameter, request, candidates
            )
            if len(items) == 1 and parameter.type == "string":
                literals = quoted_literals(request)
                if literals:
                    constraint = LiteralStringConstraint(
                        vocab=self.vocab, options=literals
                    )
            field = decode_field(self.llm, ids, constraint, self.vocab)
            ids.extend(field.token_ids)
            if candidates is not None:
                candidates.remove(field.text)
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

        validate_arguments(definition, values)
        return FunctionCallResult(
            prompt=request, name=name, parameters=values
        )


def numeric_literals(request: str) -> list[str]:
    """Find explicit JSON decimal literals, excluding malformed fragments.

    This is a lexical argument constraint, not an intent classifier.
    """
    pattern = r"(?<![\w.+-])(?<![0-9],)-?(?:0|[1-9][0-9]*)"
    pattern += r"(?:\.[0-9]+)?"
    pattern += r"(?![\w+-]|[.,][0-9])"
    return re.findall(pattern, request)


def quoted_literals(request: str) -> list[str]:
    """Expose exact quoted text as JSON-compatible candidate values."""
    values: set[str] = set()
    for start in re.finditer(r"(?<!\w)[\"']", request):
        quote = start.group()
        for end in re.finditer(re.escape(quote) + r"(?!\w)",
                               request[start.end():]):
            values.add(request[start.end():start.end() + end.start()])
    return sorted({
        json.dumps(value, ensure_ascii=ascii_only)[1:-1]
        for value in values for ascii_only in (True, False)
    })
