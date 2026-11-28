"""Read PDF, TXT, and CSV documents into source-aware text records."""

import csv
import io
from pathlib import Path
from typing import Any

import pymupdf


def load_document_bytes(filename: str, content: bytes) -> list[dict[str, Any]]:
	"""Extract text records from uploaded document bytes."""
	suffix = Path(filename).suffix.lower()
	if suffix == ".pdf":
		try:
			with pymupdf.open(stream=content, filetype="pdf") as pdf:
				return [
					{
						"text": page.get_text("text").strip(),
						"source": Path(filename).name,
						"page": page_number,
					}
					for page_number, page in enumerate(pdf, start=1)
					if page.get_text("text").strip()
				]
		except Exception as exc:
			raise ValueError(f"Could not read PDF '{filename}': {exc}") from exc

	if suffix == ".txt":
		text = content.decode("utf-8-sig", errors="replace").strip()
		return [{"text": text, "source": Path(filename).name, "page": None}] if text else []

	if suffix == ".csv":
		decoded = content.decode("utf-8-sig", errors="replace")
		reader = csv.DictReader(io.StringIO(decoded))
		if not reader.fieldnames:
			raise ValueError(f"CSV '{filename}' must include a header row")
		records = []
		for row_number, row in enumerate(reader, start=2):
			values = [f"{key}: {value}" for key, value in row.items() if value]
			if values:
				records.append(
					{
						"text": " | ".join(values),
						"source": Path(filename).name,
						"page": None,
						"row": row_number,
					}
				)
		return records

	raise ValueError("Supported document types are PDF, TXT, and CSV")


def load_document(path: str | Path) -> list[dict[str, Any]]:
	"""Read a supported document from disk."""
	source = Path(path)
	if not source.is_file():
		raise FileNotFoundError(f"Document not found: {source}")
	return load_document_bytes(source.name, source.read_bytes())
