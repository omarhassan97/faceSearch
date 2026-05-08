import logging
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

EMBEDDINGS_DIR = Path("database/embeddings")
MATCH_THRESHOLD = 0.4
EMBEDDING_DIM = 512


class EmbeddingStore:
    def __init__(self):
        self._store: dict[str, np.ndarray] = {}

    def load_all(self) -> None:
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        for path in EMBEDDINGS_DIR.glob("*.npy"):
            emb = np.load(path)
            if emb.shape != (EMBEDDING_DIM,):
                logger.warning(f"Skipping {path.name}: unexpected shape {emb.shape}")
                continue
            self._store[path.stem] = emb
        logger.info(f"Loaded {len(self._store)} embeddings from store.")

    def save(self, name: str, embedding: np.ndarray) -> None:
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.save(EMBEDDINGS_DIR / f"{name}.npy", embedding)
        self._store[name] = embedding

    def match(self, query: np.ndarray, threshold: float = MATCH_THRESHOLD) -> str | None:
        best_name = None
        best_score = -1.0
        for name, emb in self._store.items():
            score = float(np.dot(query, emb))
            if score > best_score:
                best_score = score
                best_name = name
        if best_score >= threshold:
            return best_name
        return None

    def remove(self, name: str) -> None:
        self._store.pop(name, None)

    def known_names(self) -> list[str]:
        return list(self._store.keys())

    def has_embedding(self, name: str) -> bool:
        return name in self._store
