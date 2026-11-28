"""Split source text into overlapping chunks for retrieval."""


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
	"""Split text into readable chunks, retaining a small overlap between them.

	Args:
		text: Source text to split.
		chunk_size: Maximum number of characters in each chunk.
		overlap: Number of characters carried into the next chunk.

	Returns:
		Non-empty chunks in their original order.

	Raises:
		ValueError: If chunk sizing options cannot make forward progress.
	"""
	if chunk_size <= 0:
		raise ValueError("chunk_size must be greater than zero")
	if overlap < 0 or overlap >= chunk_size:
		raise ValueError("overlap must be non-negative and smaller than chunk_size")

	cleaned_text = " ".join(text.split())
	if not cleaned_text:
		return []

	chunks: list[str] = []
	start = 0
	while start < len(cleaned_text):
		end = min(start + chunk_size, len(cleaned_text))
		if end < len(cleaned_text):
			boundary = cleaned_text.rfind(" ", start, end)
			if boundary > start:
				end = boundary

		chunk = cleaned_text[start:end].strip()
		if chunk:
			chunks.append(chunk)

		if end == len(cleaned_text):
			break

		next_start = max(start + 1, end - overlap)
		boundary = cleaned_text.find(" ", next_start)
		start = boundary + 1 if boundary >= 0 else next_start

	return chunks
