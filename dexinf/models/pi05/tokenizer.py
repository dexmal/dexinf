"""PI0.5 PaliGemma prompt tokens from a bundled SentencePiece model.

This module has no OpenPI dependency. The caller supplies the model file from
the verified inference-weight bundle; token IDs and masks are the boundary to
the native text-embedding kernel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Pi05Tokenizer:
    def __init__(self, model: Path, *, max_len: int = 200):
        if max_len <= 0:
            raise ValueError("max_len must be positive")
        try:
            import sentencepiece
        except ImportError as error:
            raise RuntimeError("PI0.5 prompt tokenization requires sentencepiece") from error
        self.processor = sentencepiece.SentencePieceProcessor(model_file=str(model))
        self.max_len = max_len

    def tokenize(
        self, prompt: str, state: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(prompt, str):
            raise TypeError("PI0.5 prompt must be text")
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is None:
            ids = self.processor.encode(cleaned, add_bos=True) + self.processor.encode("\n")
        else:
            values = np.asarray(state)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError("Discrete PI0.5 state must be a finite vector")
            bins = np.linspace(-1, 1, 257)[:-1]
            digits = np.digitize(values, bins=bins) - 1
            text = f"Task: {cleaned}, State: {' '.join(map(str, digits))};\nAction: "
            ids = self.processor.encode(text, add_bos=True)
        length = min(len(ids), self.max_len)
        tokens = np.zeros(self.max_len, dtype=np.int32)
        mask = np.zeros(self.max_len, dtype=np.bool_)
        tokens[:length] = ids[:length]
        mask[:length] = True
        return tokens, mask
