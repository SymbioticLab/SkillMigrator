# -*- coding: utf-8 -*-
"""The frozen sentence encoder ``e(.)`` shared by retrieval and grounding."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder:
    """The frozen sentence encoder ``e(.)``; outputs are L2-normalised, so a
    dot product is a cosine similarity."""

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(DEFAULT_ENCODER)
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed non-empty ``texts`` into a ``(len(texts), d)`` array."""
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vectors = self.model.encode(
                missing, normalize_embeddings=True, convert_to_numpy=True,
                show_progress_bar=False)
            self._cache.update(zip(missing, vectors.astype(np.float32)))
        return np.stack([self._cache[t] for t in texts])


@lru_cache(maxsize=1)
def get_encoder() -> Encoder:
    """Process-wide shared encoder."""
    return Encoder()
