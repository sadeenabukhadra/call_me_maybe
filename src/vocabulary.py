"""Load the tokenizer vocabulary and expose each token as plain text."""

import json
import re
from codecs import getincrementaldecoder
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator


def _build_byte_decoder() -> dict[str, int]:
    """Return the inverse of the GPT-2 byte-to-unicode table."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    codepoints = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    return {chr(cp): byte for byte, cp in zip(printable, codepoints)}


_BYTE_DECODER = _build_byte_decoder()


def token_to_text(token: str) -> str | None:
    """Convert a byte-level BPE token to the text it stands for.

    A token can hold only some bytes of a character (half an emoji). Each
    such byte is kept as a surrogate placeholder until ``join_text`` puts
    the whole character back together.

    Args:
        token: Token as stored in the vocabulary file.

    Returns:
        The decoded text, or None if the token is not byte-level text.
    """
    try:
        raw = bytes(_BYTE_DECODER[char] for char in token)
        return raw.decode("utf-8", "surrogateescape")
    except KeyError:
        return None


def is_partial(text: str) -> bool:
    """Tell whether ``text`` holds bytes of an unfinished character."""
    return any("\udc80" <= char <= "\udcff" for char in text)


def join_text(text: str, token: str) -> str | None:
    """Append a token, completing any character split between tokens.

    Returns:
        The new text, or None if the bytes can never be valid UTF-8.
    """
    raw = (text + token).encode("utf-8", "surrogateescape")
    try:
        # The incremental decoder accepts an unfinished last character.
        getincrementaldecoder("utf-8")().decode(raw)
    except UnicodeDecodeError:
        return None
    return raw.decode("utf-8", "surrogateescape")


class Vocabulary(BaseModel):
    """Map token IDs to the text they produce, with fast lookups."""

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)

    token_to_id: dict[str, int]
    texts: list[str | None] = []
    by_first_char: dict[str, list[int]] = {}
    plain_mask: Any = None
    special_ids: list[int] = []
    partial_ids: list[int] = []
    number_ids: list[int] = []

    @model_validator(mode="after")
    def build_tables(self) -> "Vocabulary":
        """Check ID uniqueness and precompute the lookup tables."""
        ids = list(self.token_to_id.values())
        if len(ids) != len(set(ids)):
            raise ValueError("Vocabulary contains duplicate token IDs.")
        if ids and min(ids) < 0:
            raise ValueError("Vocabulary contains a negative token ID.")

        size = (max(ids) + 1) if ids else 0
        texts: list[str | None] = [None] * size
        for token, token_id in self.token_to_id.items():
            texts[token_id] = token_to_text(token)

        first: dict[str, list[int]] = {}
        plain = np.zeros(size, dtype=bool)
        special: list[int] = []
        numeric: list[int] = []
        partial: list[int] = []
        for token_id, text in enumerate(texts):
            if not text:
                continue
            first.setdefault(text[0], []).append(token_id)
            if is_partial(text):
                if not re.search(r'["\\\x00-\x1f\x7f]', text):
                    partial.append(token_id)
                continue
            if '"' in text or "\\" in text:
                # Checked one by one by the string constraint.
                special.append(token_id)
                continue
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
                continue
            plain[token_id] = True
            if set(text) <= set("0123456789.-"):
                numeric.append(token_id)

        self.texts = texts
        self.by_first_char = first
        self.plain_mask = plain
        self.special_ids = special
        self.partial_ids = partial
        self.number_ids = numeric
        return self

    @property
    def size(self) -> int:
        """Return the number of token slots (highest ID + 1)."""
        return len(self.texts)

    def text_of(self, token_id: int) -> str:
        """Return the text of a token, or an empty string if unusable."""
        if 0 <= token_id < len(self.texts):
            return self.texts[token_id] or ""
        return ""


def load_vocabulary(file_path: str | Path) -> Vocabulary:
    """Load and validate a vocabulary JSON file."""
    path = Path(file_path)

    try:
        with path.open("r", encoding="utf-8") as file:
            data: Any = json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Vocabulary file not found: {path}"
        ) from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid vocabulary JSON in {path}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError("Vocabulary JSON must contain an object.")

    return Vocabulary(token_to_id=data)
