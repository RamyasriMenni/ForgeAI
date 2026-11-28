# ForgeAI - The Agent That Builds Agents

ForgeAI is a local-first agent factory for the OceanAI campus recruitment assessment. It helps a user turn a natural-language request and project documents into an approved agent configuration, then evaluate, refine, chat with, and report on that agent.

## Problem Statement

Building a useful AI agent involves more than writing a system prompt. Requirements need clarification, factual answers need source material, tools need explicit permissions, and quality needs observable evaluation. ForgeAI brings those steps into one modular workflow.

## Objectives

- Capture requirements and keep unknown details visible for human clarification.
- Check requested capabilities against uploaded sources before agent approval.
- Generate editable, source-grounded agent configurations.
- Process PDF, TXT, and CSV inputs and retrieve project-scoped evidence.
- Evaluate with retained answers, sources, transparent criteria, and pass/fail results.
- Refine agent instructions within a configured iteration limit.
- Keep both synthetic demonstrations clearly separate from real company policies.

## Assumptions

The attached OceanAI assignment brief is the only specification available in this workspace; no separate rubric or original assignment document was found. The HR and procurement materials in `data/` are synthetic demonstration content, not verified company policies. Groundability and scoring are transparent screening heuristics, not a compliance determination or a substitute for human review.

## Technology Stack

- Python 3.10+
- Streamlit for the dashboard
- Ollama and the locally available `qwen2.5:3b` model for text generation and chat
- PyMuPDF for PDF extraction
- sentence-transformers with `all-MiniLM-L6-v2` for local CPU embeddings
- ChromaDB for persistent project-scoped vector search
- pytest for automated tests

The embedding model loads lazily and is cached by sentence-transformers. Its first use may download the model if it is not already in the local Hugging Face cache; later uses should use that cache. ForgeAI does not download Ollama or Qwen.

## Architecture

```mermaid
flowchart LR
	UI[Streamlit UI] --> IN[Intake]
	IN --> GR[Groundability]
	GR --> AG[Agent Generator]
	AG --> EV[Evaluation Generator]
	EV --> JU[Judge]
	JU --> OP[Optimizer]
	OP --> JU
	UI --> RL[Generic Agent Runner]
	RL --> VS[Project Chroma Index]
	VS --> DL[PDF TXT CSV Loader]
	RL --> OL[Ollama Qwen]
	RL --> TR[Approved Tool Registry]
	UI --> RP[JSON and Markdown Reports]
```

Each project gets its own data directory, artifacts directory, and Chroma persistence path. This prevents retrieval from combining the HR demonstration with procurement sources. See [docs/architecture.md](docs/architecture.md) for workflow detail.

## Folder Structure

```text
ForgeAI/
├── app.py
├── test_ollama.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── config/                 # Local settings and path defaults
├── modules/                # Intake, grounding, generation, evaluation, reports
├── retrieval/              # Loading, chunking, embeddings, ChromaDB
├── tools/                  # Allowlisted tools and safe implementations
├── runner/                 # Generic Ollama-backed agent runtime
├── prompts/                # Text templates for LLM-backed tasks
├── data/                   # Project-specific source files and demos
├── artifacts/              # Saved configurations, results, and vector indexes
├── tests/                  # Offline unit tests
└── docs/                   # Architecture and beginner notes
```

## Setup

Use the existing `.venv` and do not reinstall Python, Ollama, or Qwen. In PowerShell, the project interpreter can be invoked directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Packages are already present in the inspected workspace environment. The command above is for a fresh environment only; it was not run during this implementation.

Copy `.env.example` to `.env` if you want to override settings. The local defaults are `http://localhost:11434` and `qwen2.5:3b`. `WEATHER_API_KEY` is optional and only needed for the weather tool. Keep `.env` private; it is ignored by Git.
Copy `.env.example` to `.env` if you want to override settings. The local defaults are `http://localhost:11434`, `qwen2.5:3b`, and a 120-second Ollama request timeout. `WEATHER_API_KEY` is optional and only needed for the weather tool. Keep `.env` private; it is ignored by Git.

## Run ForgeAI

Start Ollama and confirm the `qwen2.5:3b` model is available, then run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). In **Create Agent**, select a demo project or create source files, add documents, draft and review requirements, and run the groundability check. Approve requirements before generating an agent. The **Agent Generator** page provides an editable JSON approval step before the agent can be used in the playground or evaluations.

## Demonstrations

- **HR Assistant**: choose `demo_1_hr`, index `synthetic_hr_handbook.txt`, then create and approve an HR-focused agent. The document is synthetic and intentionally says that some policies are unspecified.
- **Procurement Assistant**: choose `demo_2_procurement`, index `synthetic_procurement_policy.txt` and `synthetic_vendors.csv`, then create and approve a procurement-focused agent. Vendor records are fictional.

Documents are not automatically embedded when the app starts. Use the upload/index control in **Create Agent**; this avoids an unexpected first-run embedding-model download. The sample data is available as ordinary TXT/CSV files.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests mock Ollama and embeddings where possible and do not require internet access. In the inspected environment, pytest currently raises an internal `NodeId._str_cache` error before test collection; this is an environment issue, not a reported test failure. The implementation's 28 test cases were separately exercised with a direct fixture-compatible harness. See the completion note from this setup for the exact validation status.
Tests mock Ollama and embeddings where possible and do not require internet access. In the inspected environment, pytest currently raises an internal `NodeId._str_cache` error before test collection; this is an environment issue, not a reported test failure. Offline unit tests cover requirement workflows, retrieval, model responses, tools, scoring, CSV export, and the runner.

The existing live Ollama connectivity script can be run separately:

```powershell
.\.venv\Scripts\python.exe test_ollama.py
```

That script sends a real prompt to the local model and is not part of the offline unit suite.

## Screenshots

<!-- Add screenshots of Dashboard, Agent Generator, Evaluation Centre, and Playground here. -->

## Limitations

- Sentence-transformer embeddings may need one initial model download if absent from the local cache.
- The groundability checker uses term overlap to prioritize review; it does not prove semantic support.
- Evaluation generation uses source sentences and simple question templates. Its transparent token-overlap score is a useful baseline, not a comprehensive quality metric.
- Optimizer results must be re-evaluated and reviewed by a person; better instructions do not guarantee a better score.
- Weather requires a user-provided WeatherAPI.com key. Without it, the tool returns a clear unavailable response.
- Ollama must be running locally for LLM-backed intake, chat, and LLM instruction refinement.
- The application has not been tested with production HR or procurement policies.

## Future Enhancements

- Add semantic entailment and citation-verification evaluation.
- Support authenticated multi-user storage and audit logs.
- Add richer document metadata and configurable access controls.
- Improve iterative clarification and human approval history.
- Add deployment-specific secret management and operational monitoring.
