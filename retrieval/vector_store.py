"""Project-isolated persistent ChromaDB indexing and retrieval."""

import hashlib
import re
from pathlib import Path
from typing import Any

import chromadb

from config.settings import ARTIFACTS_DIR
from retrieval.chunking import chunk_text
from retrieval.embeddings import embed_texts
from modules.storage import project_slug

MAX_COSINE_DISTANCE = 1.5
RETRIEVAL_STOP_WORDS = {
	"about", "after", "also", "and", "are", "before", "company", "could", "does",
	"during", "for", "from", "have", "into", "information", "policy", "please",
	"provide", "should", "source", "tell", "that", "the", "their", "them",
	"there", "this", "what", "when", "where", "which", "with", "would",
}


def _query_terms(question: str) -> set[str]:
	return {
		term for term in re.findall(r"[a-z0-9]+", question.casefold())
		if len(term) > 2 and term not in RETRIEVAL_STOP_WORDS
	}


def _lexical_coverage(question_terms: set[str], document: str) -> float:
	if not question_terms:
		return 0.0
	document_terms = set(re.findall(r"[a-z0-9]+", document.casefold()))
	return len(question_terms & document_terms) / len(question_terms)


def _collection(project_id: str):
	slug = project_slug(project_id)
	database_path = ARTIFACTS_DIR / "vector_store" / slug
	database_path.mkdir(parents=True, exist_ok=True)
	client = chromadb.PersistentClient(path=str(database_path))
	return client, client.get_or_create_collection(name=f"forgeai_{slug}")


def index_records(
	project_id: str,
	records: list[dict[str, Any]],
	*,
	chunk_size: int = 1000,
	overlap: int = 150,
) -> int:
	"""Chunk and persist extracted records, retaining source/page metadata."""
	documents: list[str] = []
	metadatas: list[dict[str, Any]] = []
	ids: list[str] = []
	for record in records:
		source = str(record.get("source", "unknown"))
		for chunk_number, text in enumerate(
			chunk_text(str(record.get("text", "")), chunk_size, overlap)
		):
			page = record.get("page")
			row = record.get("row")
			metadata = {
				"project_id": project_slug(project_id),
				"source": source,
				"page": int(page) if page is not None else -1,
				"row": int(row) if row is not None else -1,
				"chunk": chunk_number,
			}
			key = f"{project_id}|{source}|{page}|{row}|{chunk_number}|{text}"
			ids.append(hashlib.sha256(key.encode("utf-8")).hexdigest())
			documents.append(text)
			metadatas.append(metadata)

	if not documents:
		return 0
	vectors = embed_texts(documents)
	client, collection = _collection(project_id)
	try:
		collection.upsert(ids=ids, documents=documents, embeddings=vectors, metadatas=metadatas)
	finally:
		client.close()
	return len(documents)


def query_records(project_id: str, question: str, top_k: int = 4) -> list[dict[str, Any]]:
	"""Return relevant chunks only from the requested project's collection."""
	if not question.strip() or top_k <= 0:
		return []
	client, collection = _collection(project_id)
	try:
		count = collection.count()
		if count == 0:
			return []
		candidate_count = min(max(top_k * 4, 20), count)
		results = collection.query(
			query_embeddings=embed_texts([question]),
			n_results=candidate_count,
			include=["documents", "metadatas", "distances"],
		)
	finally:
		client.close()
	matches = []
	question_terms = _query_terms(question)
	for text, metadata, distance in zip(
		results["documents"][0], results["metadatas"][0], results["distances"][0]
	):
		lexical_coverage = _lexical_coverage(question_terms, text)
		if distance > MAX_COSINE_DISTANCE and lexical_coverage == 0:
			continue
		matches.append(
			{
				"text": text,
				"source": metadata["source"],
				"page": metadata["page"] if metadata["page"] >= 0 else None,
				"row": metadata["row"] if metadata["row"] >= 0 else None,
				"distance": distance,
				"lexical_coverage": round(lexical_coverage, 3),
			}
		)
	matches.sort(key=lambda match: (-match["lexical_coverage"], match["distance"]))
	return matches[:top_k]


def delete_project_index(project_id: str) -> None:
	"""Delete only one project's collection from its own database."""
	database_path = ARTIFACTS_DIR / "vector_store" / project_slug(project_id)
	if not database_path.exists():
		return
	client = chromadb.PersistentClient(path=str(database_path))
	name = f"forgeai_{project_slug(project_id)}"
	try:
		client.delete_collection(name=name)
	except Exception:
		pass
	finally:
		client.close()
