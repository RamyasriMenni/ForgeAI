# Development Notes for Beginners

## How to Read the Project

Start at `app.py` to see which page is displayed and which service function each button calls. The Streamlit file handles presentation and user interaction; most business logic lives in `modules/`, `retrieval/`, `tools/`, and `runner/` so it can be tested without opening a browser.

## Core Modules

- `config/settings.py` defines the project paths and local Ollama/model defaults. A private `.env` can override selected values.
- `modules/intake.py` turns a first request into a JSON draft, tracks unknown fields, creates clarification questions, and records human approval.
- `modules/groundability.py` compares requirement words with available source text. It provides excerpts and flags gaps; the simple overlap calculation is not a guarantee that a requirement is truly supported.
- `modules/agent_generator.py` builds an editable agent JSON only from approved requirements. It carries the selected tool allowlist and source-grounding restrictions.
- `modules/eval_generator.py` turns source sentences into evaluation cases and includes explicit unsupported questions. Expected grounded answers are copied from source text rather than invented scores.
- `modules/judge.py` stores every answer and source, then calculates transparent token-overlap correctness, relevance, grounding, and pass/fail results.
- `modules/optimizer.py` makes a bounded attempt to revise instructions based on failures, reruns the same cases, and saves the iteration history.
- `modules/report.py` combines saved results into JSON and Markdown files.
- `modules/llm.py` provides a small Ollama client and reads prompt templates. It is designed so offline unit tests can pass fake clients.
- `modules/storage.py` normalizes project IDs and provides simple JSON persistence helpers.

## Retrieval Modules

- `retrieval/document_loader.py` reads PDF pages, TXT files, and CSV rows. Source names and page/row locations are kept with the text.
- `retrieval/chunking.py` breaks long text into readable pieces with overlap so context near a boundary is not immediately lost.
- `retrieval/embeddings.py` lazily loads the CPU sentence-transformer model and caches the model object for the current process. The model files are also cached by the Hugging Face library.
- `retrieval/vector_store.py` writes and searches ChromaDB. Each project uses its own database path, and each operation closes its persistent client.
- `retrieval/vector_store.py` writes and searches ChromaDB. Each project uses its own database path, each operation closes its persistent client, and retrieval filters unrelated chunks using vector distance and query terms.

## Tools and Runner

- `tools/registry.py` is the central list of tools and checks names against the approved configuration.
- `tools/calculator.py` accepts a small set of arithmetic operators using Python's AST parser. It does not execute Python code.
- `tools/csv_lookup.py` searches a CSV under the active project's data directory and rejects paths that leave that directory.
- `tools/current_date.py` returns the local computer's date.
- `tools/weather.py` optionally calls WeatherAPI.com when a key is configured; otherwise it returns a clear error message.
- `runner/agent_runner.py` is shared by every agent. It builds context from retrieval, preserves conversational history, communicates with Ollama, enforces tool permissions, and returns source references.
- `runner/agent_runner.py` is shared by every agent. It builds context from retrieval, preserves conversational history, communicates with Ollama using a timeout, exposes only request-relevant approved tools, and returns source references. If the model remains empty, it can return a source-extracted answer with a visible warning instead of a sources-only message.
`app.py` contains Dashboard, Create Agent, Agent Generator, Evaluation Centre, Optimizer, Agent Playground, Reports, and Settings sections. Evaluation CSV export JSON-serializes source metadata and keeps answers, scores, failure details, and execution errors. `data/demo_1_hr/` and `data/demo_2_procurement/` contain synthetic material for local practice. The word SYNTHETIC appears in those source documents so they cannot be mistaken for real employer policies.

## UI and Data

`app.py` contains Dashboard, Create Agent, Agent Generator, Evaluation Centre, Optimizer, Agent Playground, Reports, and Settings sections. `data/demo_1_hr/` and `data/demo_2_procurement/` contain synthetic material for local practice. The word SYNTHETIC appears in those source documents so they cannot be mistaken for real employer policies.

## Tests

`tests/` uses pytest and mocks Ollama/embeddings for basic tests. `test_retrieval.py` covers TXT/CSV/PDF extraction and project separation. `test_tools.py` checks calculator rejection, CSV path containment, and the registry. Run with `python -m pytest -q` after the local pytest installation is healthy. The current inspected environment crashes inside pytest before test collection, so the source test functions were also run through a direct harness during implementation.
