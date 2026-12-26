"""Local embedding and reranking models (fastembed / ONNX, CPU).

Models are loaded lazily and shared per process: the first call downloads them
into the fastembed cache, later calls are offline.
"""

import asyncio
import logging
import threading
from functools import lru_cache

log = logging.getLogger(__name__)

# Held around the cache, not inside it: whoever comes while a model is being loaded waits for that one instead
# of loading a second. One lock each, so that a long download of the reranker does not stop embeddings.
_embedder_lock, _reranker_lock = threading.Lock(), threading.Lock()


def _embedder(name: str):
    with _embedder_lock:
        return _load_embedder(name)


@lru_cache(maxsize=4)
def _load_embedder(name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(name)


def _reranker(name: str):
    with _reranker_lock:
        return _load_reranker(name)


@lru_cache(maxsize=4)
def _load_reranker(name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(name)


def preload(embedding_model: str, reranker_model: str | None) -> None:
    """Load the models in the background, so that the first policy question does not have to wait for a
    download of 2 GB. A daemon thread: stopping the server does not wait for it."""

    def load() -> None:
        try:
            _embedder(embedding_model)
            if reranker_model:
                _reranker(reranker_model)
            log.info("retrieval models are loaded")
        except Exception:  # noqa: BLE001 - the first question tries again
            log.warning("retrieval models could not be loaded yet", exc_info=True)

    threading.Thread(target=load, name="preload-models", daemon=True).start()


def embed_passages(model: str, texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _embedder(model).passage_embed(texts)]


def embed_query(model: str, text: str) -> list[float]:
    return next(iter(_embedder(model).query_embed(text))).tolist()


def rerank_scores(model: str, query: str, texts: list[str]) -> list[float]:
    return [float(s) for s in _reranker(model).rerank(query, texts)]


async def aembed_query(model: str, text: str) -> list[float]:
    return await asyncio.to_thread(embed_query, model, text)


async def arerank_scores(model: str, query: str, texts: list[str]) -> list[float]:
    return await asyncio.to_thread(rerank_scores, model, query, texts)
