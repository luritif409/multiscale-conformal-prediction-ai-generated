"""Clearly synthetic data for verifying the pipeline, never for paper claims."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate(path: str, n_human: int = 8000, n_ai: int = 3000,
             max_tokens: int = 512, seed: int = 17) -> None:
    rng = np.random.default_rng(seed)
    labels = np.r_[np.zeros(n_human, dtype=int), np.ones(n_ai, dtype=int)]
    length = np.clip(rng.gamma(2.1, 65, len(labels)).astype(int)+2, 2, max_tokens)
    df = pd.DataFrame({"id": [f"demo_{i:06d}" for i in range(len(labels))],
                       "text": [f"Contoh sintetis unik {i} berlabel {label}; bukan teks nyata."
                                for i, label in enumerate(labels)],
                       "label": labels})
    for detector, boost in (("binoculars", .65), ("logrank", .55), ("likelihood", .48)):
        # Different mean score by length creates the phenomenon to be studied.
        df[f"length_{detector}"] = length
        df[f"score_{detector}"] = (rng.normal(0, .45, len(labels))
                                   + .45*np.log1p(length)/np.log1p(max_tokens)
                                   + labels*boost)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
