"""Lazy sentence-transformer embeddings, cached for the process lifetime."""

from functools import lru_cache

from config.settings import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _load_model(model_name: str):
	try:
		from sentence_transformers import SentenceTransformer

		return SentenceTransformer(model_name, device="cpu")
	except Exception as exc:
		raise RuntimeError(
			f"Could not load embedding model '{model_name}'. Check that it is "
			"available in the local Hugging Face cache or allow one download."
		) from exc


def embed_texts(texts: list[str]) -> list[list[float]]:
	"""Create CPU embeddings; SentenceTransformer caches model files on disk."""
	if not texts:
		return []
	try:
		vectors = _load_model(EMBEDDING_MODEL).encode(
			texts, normalize_embeddings=True, show_progress_bar=False
		)
		return vectors.tolist()
	except RuntimeError:
		raise
	except Exception as exc:
		raise RuntimeError(f"Embedding generation failed: {exc}") from exc
