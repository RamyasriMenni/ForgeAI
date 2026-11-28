import pytest
import pymupdf
from chromadb.api.shared_system_client import SharedSystemClient

from retrieval.chunking import chunk_text
from retrieval.document_loader import load_document, load_document_bytes
from retrieval import vector_store


def test_chunk_text_respects_size_and_overlap() -> None:
    text = "alpha bravo charlie delta echo foxtrot golf hotel"

    chunks = chunk_text(text, chunk_size=20, overlap=5)

    assert len(chunks) > 1
    assert all(len(chunk) <= 20 for chunk in chunks)
    assert "charlie" in " ".join(chunks)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_chunk_text_rejects_invalid_sizes(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=chunk_size, overlap=overlap)


def test_chunk_text_returns_empty_for_whitespace() -> None:
    assert chunk_text("  \n\t ") == []


def test_retrieval_terms_exclude_generic_unsupported_question_words():
    terms = vector_store._query_terms(
        "What is the company's policy for underwater basket weaving?"
    )

    assert terms == {"underwater", "basket", "weaving"}
    assert vector_store._lexical_coverage(terms, "Annual leave and attendance policy") == 0.0
    assert vector_store._lexical_coverage(terms, "Underwater basket weaving rules") > 0.0


def test_document_loader_reads_txt_and_csv():
    txt = load_document_bytes("policy.txt", b"Synthetic policy text")
    csv = load_document_bytes("vendors.csv", b"id,name\n1,Sample Vendor\n")

    assert txt[0]["source"] == "policy.txt"
    assert "Synthetic policy" in txt[0]["text"]
    assert csv[0]["row"] == 2
    assert "Sample Vendor" in csv[0]["text"]


def test_document_loader_reads_pdf_page_reference():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Synthetic PDF policy text")

    records = load_document_bytes("policy.pdf", pdf.tobytes())

    assert records[0]["page"] == 1
    assert "Synthetic PDF" in records[0]["text"]
    pdf.close()


def test_document_loader_rejects_missing_or_unsupported_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.txt")
    with pytest.raises(ValueError):
        load_document_bytes("notes.docx", b"text")


def test_vector_store_keeps_projects_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_store, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(vector_store, "embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])
    record = [{"source": "policy.txt", "page": 1, "text": "Leave requests require manager review."}]

    try:
        vector_store.index_records("project_a", record, chunk_size=80, overlap=5)
        assert vector_store.query_records("project_a", "manager review")
        assert vector_store.query_records("project_b", "manager review") == []
    finally:
        SharedSystemClient.clear_system_cache()