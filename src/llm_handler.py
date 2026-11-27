"""Module responsible for interacting with the language model."""

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, PrivateAttr


class LLMHandler(BaseModel):
    """Provide a small, typed interface to the language model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "Qwen/Qwen3-0.6B"
    _model: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        """Load the model once the fields are validated."""
        from llm_sdk import Small_LLM_Model

        self._model = Small_LLM_Model(self.model_name)

    def vocab_path(self) -> str:
        """Return the path of the vocabulary JSON file."""
        return str(self._model.get_path_to_vocab_file())

    def encode(self, text: str) -> list[int]:
        """Convert text into a list of token IDs.

        Args:
            text: Input text.

        Returns:
            A list of token IDs.

        Raises:
            ValueError: If the input text is empty.
        """
        if not text:
            raise ValueError("Input text cannot be empty.")

        encoded = self._model.encode(text)

        return [int(token_id) for token_id in encoded[0].tolist()]

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back into text."""
        return str(self._model.decode(token_ids))

    def get_logits(self, token_ids: list[int]) -> np.ndarray:
        """Get the next-token logits from the language model.

        Args:
            token_ids: The input token IDs.

        Returns:
            One score per vocabulary token.

        Raises:
            ValueError: If the token list is empty.
        """
        if not token_ids:
            raise ValueError("Token IDs cannot be empty.")

        logits = self._model.get_logits_from_input_ids(token_ids)
        return np.asarray(logits, dtype=np.float64)
