# ForgeAI Architecture

## System Overview

ForgeAI is a local Streamlit application. The UI coordinates small Python modules; those modules own requirement handling, retrieval, generation, evaluation, and reporting. Ollama provides local language-model responses. ChromaDB stores embedded text chunks on disk.

```mermaid
flowchart TD
	U[User] --> UI[Streamlit pages]
	UI --> IN[Requirement intake]
	UI --> DL[Document loader]
	DL --> CH[Chunking]
	CH --> EM[Sentence-transformer embeddings]
	EM --> VS[ChromaDB project index]
	IN --> GB[Groundability report]
	GB --> AG[Approved agent config]
	AG --> EG[Evaluation cases]
	AG --> RUN[Generic agent runner]
	RUN --> VS
	RUN --> TOOLS[Approved tool registry]
	RUN --> OLLAMA[Ollama / Qwen]
	EG --> J[Transparent judge]
	RUN --> J
	J --> OPT[Bounded optimizer]
	OPT --> J
	UI --> REP[JSON / Markdown reports]
```

## Project Isolation

Project IDs are normalized before they are used as directory or collection names. Uploaded inputs live under `data/<project_id>/`; JSON artifacts live under `artifacts/<project_id>/`; each project's Chroma database is stored under `artifacts/vector_store/<project_id>/`. Each chunk also carries project, source filename, page, row, and chunk metadata. The runner queries only the active project's collection.

## Request Workflow

1. The user writes a natural-language request. Intake optionally asks Ollama to extract the fields but preserves missing values as unknowns and asks clarification questions. The resulting JSON stays a draft until a user approves it.
2. The user uploads PDF, TXT, or CSV files. The loader extracts page-aware PDF text, TXT content, or row-oriented CSV text. Chunking creates overlapping bounded chunks.
3. Sentence-transformers creates CPU embeddings on first index/query use. ChromaDB persists vectors in the selected project's database.
3. Sentence-transformers creates CPU embeddings on first index/query use. ChromaDB persists vectors in the selected project's database. Retrieval combines vector distance with query-term coverage and drops unrelated low-relevance chunks.
4. Groundability compares requirement terms to source text and records supporting excerpts, missing information, and unsupported items. It is intentionally a review signal rather than a semantic proof.
5. Agent generation creates an editable JSON configuration with strict source-grounding instructions and only user-selected tools. The user reviews and approves it.
6. Evaluation cases retain expected text and source quotes. The runner answers using project-scoped retrieved context. The judge stores each answer, retrieved source, correctness/relevance/grounding values, score, and pass/fail reason.
7. Optimization reviews failures, tries an LLM instruction revision when available, otherwise adds a conservative grounding reminder, then reruns evaluation up to the configured bound. Before/after results and all iterations are saved.
8. Reports combine the saved agent, evaluation, and optimization artifacts and can be downloaded in JSON or Markdown.

## Agent Runtime and Tools

The runner constructs a system message from the approved agent configuration and retrieved excerpts, passes conversation history to the configured Ollama model, and returns source references with the answer. Tool definitions come only from the configuration allowlist. Tool execution is independently checked against that allowlist. The calculator parses a restricted arithmetic AST and never calls `eval`; CSV lookup resolves paths inside the active project's data directory. Weather is optional and reports missing credentials without exposing them.
The runner constructs a system message from the approved agent configuration and retrieved excerpts, passes conversation history to the configured Ollama model, and returns source references with the answer. Only approved tools relevant to the current request are exposed to Ollama. Tool execution is independently checked against that request-level allowlist. If Ollama returns empty text twice, the runner extracts matching sentences from retrieved source chunks and records a warning; it never substitutes an unsupported claim. With no relevant evidence, it returns an explicit unavailable response without calling the model. The calculator parses a restricted arithmetic AST and never calls `eval`; CSV lookup resolves paths inside the active project's data directory. Weather is optional and reports missing credentials without exposing them.
Missing model, embedding, document, and weather services produce typed, logged errors rather than silently claiming success. The `.env` file can override model, endpoint, and request timeout defaults; it is excluded from Git. Evaluation CSVs preserve nested source records as JSON, while tables show flattened source filenames and page/row references.

## Persistence and Error Handling

JSON files are written to project artifact directories. Chroma clients are closed after each operation to release persistent database handles on Windows. Missing model, embedding, document, and weather services produce actionable errors rather than silently claiming success. The `.env` file can override model and endpoint defaults; it is excluded from Git.
