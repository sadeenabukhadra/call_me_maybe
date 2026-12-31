"""Constrained decoding: only tokens that keep the output valid survive."""

import re
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, PrivateAttr

from src.llm_handler import LLMHandler
from src.vocabulary import Vocabulary, is_partial, join_text

_ESCAPABLE = '"\\/bfnrt'
_INT = r"(?:0|[1-9][0-9]*)"
# Characters that can follow a finished number in JSON.
_NUMBER_ENDS = ",} \n\t\r]"


class DecodingError(Exception):
    """Raised when no token can continue the output validly."""


class NoCallError(DecodingError):
    """Raised when a request has no valid function call."""


class Constraint(BaseModel):
    """Rules describing which tokens are valid at each step."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vocab: Vocabulary

    def allowed_ids(self, text: str) -> np.ndarray:
        """Return the IDs of tokens allowed after ``text``."""
        raise NotImplementedError

    def can_start(self, text: str) -> bool:
        """Tell whether a field may begin with ``text``."""
        raise NotImplementedError

    def opening_ids(self, opening: str) -> np.ndarray:
        """Tokens that write ``opening`` and maybe the first characters.

        The tokenizer joins ``"`` and ``[`` into one token. Writing the
        quote alone would make the model believe no ``[`` follows, so the
        model picks the token that holds the quote itself.
        """
        return np.array([
            token_id
            for token_id in self.vocab.by_first_char.get(opening[0], [])
            if self.vocab.text_of(token_id).startswith(opening)
            and self.can_start(self.vocab.text_of(token_id)[len(opening):])
        ], dtype=np.int64)

    def closing_text(self, text: str, token: str) -> str | None:
        """Check whether ``token`` closes the field.

        Returns None if it does not. Otherwise returns the start of the
        token that still belongs to the field (maybe "").
        """
        raise NotImplementedError

    def forced_rest(self, text: str) -> str:
        """Return text that is certain to follow ``text`` (maybe "")."""
        raise NotImplementedError

    def is_done(self, text: str) -> bool:
        """Tell whether ``text`` cannot be extended any further."""
        raise NotImplementedError


def mask_logits(
    logits: np.ndarray, allowed: np.ndarray
) -> np.ndarray:
    """Set the logit of every token outside ``allowed`` to -inf."""
    masked = np.full(logits.shape, -np.inf, dtype=np.float64)
    masked[allowed] = logits[allowed]
    return masked


def _ids_for_texts(vocab: Vocabulary, wanted: set[str]) -> np.ndarray:
    """Return the IDs of tokens whose text is exactly in ``wanted``."""
    found = [
        token_id
        for char in {text[0] for text in wanted if text}
        for token_id in vocab.by_first_char.get(char, [])
        if vocab.text_of(token_id) in wanted
    ]
    return np.array(found, dtype=np.int64)


class ChoiceConstraint(Constraint):
    """Output must be one of a fixed set of strings."""

    options: list[str]
    quoted: bool = True

    def can_start(self, text: str) -> bool:
        """Accept the start of an option, or a whole quoted option."""
        return self.closing_text("", text) is not None or any(
            option.startswith(text) for option in self.options
        )

    def allowed_ids(self, text: str) -> np.ndarray:
        """Tokens that extend ``text`` toward an option or close it."""
        nexts = {
            option[len(text)]
            for option in self.options
            if option.startswith(text) and len(option) > len(text)
        }
        if self.quoted:
            nexts.add('"')
        found: list[int] = []
        for char in nexts:
            for token_id in self.vocab.by_first_char.get(char, []):
                token = self.vocab.text_of(token_id)
                candidate = text + token
                if self.closing_text(text, token) is not None or any(
                    o.startswith(candidate) for o in self.options
                ):
                    found.append(token_id)
        return np.array(sorted(found), dtype=np.int64)

    def forced_rest(self, text: str) -> str:
        """Return the end of the name once only one option remains.

        Nothing is forced while several options are possible, so the
        model picks between them with its own natural tokens.
        """
        matches = [o for o in self.options if o.startswith(text)]
        if len(matches) != 1:
            return ""
        return matches[0][len(text):]

    def is_done(self, text: str) -> bool:
        """Done when ``text`` is an option that nothing extends."""
        if text not in self.options:
            return False
        return not any(
            o.startswith(text) and len(o) > len(text)
            for o in self.options
        )

    def closing_text(self, text: str, token: str) -> str | None:
        """A quote closes the field if the text before it is an option."""
        if not self.quoted or '"' not in token:
            return None
        head = token.split('"', 1)[0]
        return head if text + head in self.options else None


class LiteralStringConstraint(ChoiceConstraint):
    """Constrain explicit quoted strings to their JSON-escaped bodies."""

    def forced_rest(self, text: str) -> str:
        """Let the model choose between valid literal token sequences."""
        return ""

    def closing_text(self, text: str, token: str) -> str | None:
        """Close only after a full candidate, including escaped quotes."""
        for option in self.options:
            if option.startswith(text):
                rest = option[len(text):]
                if token.startswith(rest + '"'):
                    return rest
        return None


class StringConstraint(Constraint):
    """Output must be the body of a valid JSON string."""

    max_length: int = 256
    _base: Any = PrivateAttr(default=None)

    def _base_mask(self) -> np.ndarray:
        """Mask valid outside an escape; computed once and cached."""
        if self._base is None:
            mask = self.vocab.plain_mask.copy()
            for token_id in self.vocab.special_ids:
                token = self.vocab.text_of(token_id)
                mask[token_id] = self._scan(token, False)[0]
            for token_id in self.vocab.partial_ids:
                token = self.vocab.text_of(token_id)
                mask[token_id] = join_text("", token) is not None
            self._base = mask
        return np.asarray(self._base)

    @staticmethod
    def _in_escape(text: str) -> bool:
        """Tell whether ``text`` ends in an unfinished backslash."""
        count = len(text) - len(text.rstrip("\\"))
        return count % 2 == 1

    @staticmethod
    def _scan(token: str, pending: bool) -> tuple[bool, int | None]:
        """Read a token as part of a JSON string.

        Args:
            token: Token text.
            pending: True if a backslash is waiting for its character.

        Returns:
            Whether the token is usable, and the position of the closing
            quote if the token contains one. Anything after that quote
            is ignored because the caller writes the JSON structure.
        """
        for index, char in enumerate(token):
            if ord(char) < 32 or ord(char) == 127:
                return False, None
            if pending:
                if char not in _ESCAPABLE:
                    return False, None
                pending = False
            elif char == "\\":
                pending = True
            elif char == '"':
                return True, index
        return True, None

    def can_start(self, text: str) -> bool:
        """Accept any valid beginning of a JSON string body."""
        return self._scan(text, False)[0] and (
            join_text("", text) is not None
        )

    def allowed_ids(self, text: str) -> np.ndarray:
        """Tokens that keep ``text`` a valid JSON string body."""
        if is_partial(text):
            # Finish the split character before anything else.
            return np.array([
                token_id for token_id in self.vocab.partial_ids
                if join_text(text, self.vocab.text_of(token_id)) is not None
            ], dtype=np.int64)
        pending = self._in_escape(text)
        if len(text) >= self.max_length and not pending:
            return _ids_for_texts(self.vocab, {'"'})

        if not pending:
            return np.flatnonzero(self._base_mask())

        found = [
            token_id
            for char in _ESCAPABLE
            for token_id in self.vocab.by_first_char.get(char, [])
            if self._scan(self.vocab.text_of(token_id), True)[0]
            and not is_partial(self.vocab.text_of(token_id))
        ]
        return np.array(sorted(found), dtype=np.int64)

    def forced_rest(self, text: str) -> str:
        """A free string has no forced text."""
        return ""

    def is_done(self, text: str) -> bool:
        """A string only ends with a closing quote."""
        return False

    def closing_text(self, text: str, token: str) -> str | None:
        """An unescaped quote anywhere in the token closes the string."""
        valid, quote = self._scan(token, self._in_escape(text))
        if not valid or quote is None:
            return None
        return token[:quote]


class NumberConstraint(Constraint):
    """Output must be a JSON number, closed by a delimiter token."""

    integer_only: bool = False
    max_length: int = 128
    candidates: list[str] | None = None

    def _prefix_ok(self, text: str) -> bool:
        """Tell whether ``text`` can still become a valid number."""
        if self.integer_only:
            pattern = rf"^(?:-|-?{_INT})?$"
        else:
            pattern = rf"^(?:-|-?{_INT}(?:\.[0-9]*)?)?$"
        return re.fullmatch(pattern, text) is not None and (
            self.candidates is None
            or any(value.startswith(text) for value in self.candidates)
        )

    def can_start(self, text: str) -> bool:
        """Accept a minus sign or the first digits."""
        return self._prefix_ok(text)

    def _complete(self, text: str) -> bool:
        """Tell whether ``text`` is already a full number."""
        if self.integer_only:
            pattern = rf"^-?{_INT}$"
        else:
            pattern = rf"^-?{_INT}(?:\.[0-9]+)?$"
        return re.fullmatch(pattern, text) is not None and (
            self.candidates is None or text in self.candidates
        )

    def allowed_ids(self, text: str) -> np.ndarray:
        """Digit tokens that extend the number, or the delimiter."""
        complete = self._complete(text)
        found: list[int] = []
        if not (complete and len(text) >= self.max_length):
            found = [
                token_id
                for token_id in self.vocab.number_ids
                if self._prefix_ok(text + self.vocab.text_of(token_id))
            ]
        if complete:
            for char in _NUMBER_ENDS:
                found.extend(self.vocab.by_first_char.get(char, []))
        return np.array(sorted(found), dtype=np.int64)

    def forced_rest(self, text: str) -> str:
        """A number has no forced text."""
        return ""

    def is_done(self, text: str) -> bool:
        """A number only ends with its delimiter."""
        return False

    def closing_text(self, text: str, token: str) -> str | None:
        """A delimiter closes a number that is already complete."""
        if token and token[0] in _NUMBER_ENDS and self._complete(text):
            return ""
        return None


class DecodeResult(BaseModel):
    """Outcome of decoding one field."""

    text: str
    token_ids: list[int]


def decode_field(
    llm: LLMHandler,
    context_ids: list[int],
    constraint: Constraint,
    vocab: Vocabulary,
    opening: str = "",
) -> DecodeResult:
    """Generate one field token by token under a constraint.

    The closing delimiter (quote, comma or brace) is never part of
    the result: the caller writes it as part of the JSON template.

    Args:
        llm: Language model wrapper.
        context_ids: Token IDs already in the context.
        constraint: Rules for the tokens of this field.
        vocab: Token vocabulary.
        opening: Text to write before the value (a space, maybe a quote).

    Returns:
        The generated text and the token IDs that were generated.

    Raises:
        DecodingError: If no token is allowed at some step.
    """
    ids = list(context_ids)
    added: list[int] = []
    text = ""

    for _ in range(2048):
        rest = "" if opening else constraint.forced_rest(text)
        if rest:
            # Only one continuation exists: no model call needed.
            forced = llm.encode(rest)
            added.extend(forced)
            ids.extend(forced)
            text += rest
            continue
        if not opening and constraint.is_done(text):
            return DecodeResult(text=text, token_ids=added)

        allowed = (
            constraint.opening_ids(opening) if opening
            else constraint.allowed_ids(text)
        )
        if allowed.size == 0:
            raise DecodingError("No valid token can continue the output.")

        logits = llm.get_logits(ids)
        if logits.ndim != 1 or not logits.size:
            raise DecodingError("Invalid logits shape.")
        eligible = allowed[(allowed >= 0) & (allowed < logits.size)]
        eligible = eligible[np.isfinite(logits[eligible])]
        if not eligible.size:
            raise DecodingError("No finite score for an allowed token.")
        masked = mask_logits(logits, eligible)
        best = int(np.argmax(masked))

        token = vocab.text_of(best)[len(opening):]
        tail = constraint.closing_text(text, token)
        if tail is not None:
            if opening + tail:
                added.extend(llm.encode(opening + tail))
                text += tail
            return DecodeResult(text=text, token_ids=added)
        ids.append(best)
        added.append(best)
        text = join_text(text, token) or text + token
        opening = ""

    raise DecodingError("Field generation did not terminate.")
