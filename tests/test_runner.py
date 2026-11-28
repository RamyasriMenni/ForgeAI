import httpx

from runner.agent_runner import run_agent


class FakeOllamaClient:
	def __init__(self, response):
		self.response = response

	def chat(self, **_kwargs):
		return self.response


def test_runner_returns_references_and_history(monkeypatch):
	monkeypatch.setattr(
		"runner.agent_runner.query_records",
		lambda *_args, **_kwargs: [{"source": "handbook.txt", "page": 2, "text": "Five leave days."}],
	)
	result = run_agent(
		{"project_id": "hr", "permitted_tools": [], "instructions": "Use evidence"},
		"How many days?",
		client=FakeOllamaClient({"message": {"content": "Five days."}}),
	)

	assert "handbook.txt (page 2)" in result["answer"]
	assert len(result["history"]) == 2


def test_runner_blocks_tool_calls_not_in_agent_allowlist(monkeypatch):
	monkeypatch.setattr(
		"runner.agent_runner.query_records",
		lambda *_args, **_kwargs: [{"source": "policy.txt", "page": 1, "text": "Relevant source evidence."}],
	)
	client = FakeOllamaClient(
		{"message": {"content": "", "tool_calls": [{"function": {"name": "weather", "arguments": {"city": "Paris"}}}]}}
	)
	result = run_agent({"project_id": "hr", "permitted_tools": []}, "Weather?", client=client)

	assert "not permitted" in result["error"]


def test_runner_returns_safe_fallback_without_relevant_evidence(monkeypatch):
	monkeypatch.setattr("runner.agent_runner.query_records", lambda *_args, **_kwargs: [])
	client = FakeOllamaClient({"message": {"content": "This must not be used."}})
	result = run_agent({"project_id": "hr", "permitted_tools": []}, "Unsupported policy?", client=client)

	assert result["status"] == "no_relevant_evidence"
	assert "not available" in result["answer"].lower()
	assert result["sources"] == []


def test_runner_retries_empty_response_and_never_returns_sources_only(monkeypatch):
	monkeypatch.setattr(
		"runner.agent_runner.query_records",
		lambda *_args, **_kwargs: [{"source": "handbook.txt", "page": None, "text": "Leave allowance is 15 days."}],
	)

	class EmptyThenEmptyClient:
		def __init__(self):
			self.calls = 0

		def chat(self, **_kwargs):
			self.calls += 1
			return {"message": {"content": ""}}

	client = EmptyThenEmptyClient()
	result = run_agent({"project_id": "hr", "permitted_tools": []}, "Leave allowance?", client=client)

	assert client.calls == 2
	assert result["status"] == "extractive_fallback"
	assert result["answer"].strip()
	assert not result["answer"].strip().startswith("Sources:")
	assert "15 days" in result["answer"]
	assert result["warning_type"] == "empty_model_response"
	assert result["sources"][0]["source"] == "handbook.txt"


def test_runner_classifies_ollama_connection_errors(monkeypatch):
	monkeypatch.setattr(
		"runner.agent_runner.query_records",
		lambda *_args, **_kwargs: [{"source": "handbook.txt", "page": None, "text": "Leave allowance is 15 days."}],
	)

	class BrokenClient:
		def chat(self, **_kwargs):
			raise httpx.ConnectError("connection refused")

	result = run_agent({"project_id": "hr", "permitted_tools": []}, "Leave allowance?", client=BrokenClient())

	assert result["error_type"] == "ollama_connection_error"
	assert "Could not connect to Ollama" in result["answer"]


def test_runner_does_not_offer_unrelated_approved_tools(monkeypatch):
	monkeypatch.setattr(
		"runner.agent_runner.query_records",
		lambda *_args, **_kwargs: [{"source": "handbook.txt", "page": None, "text": "Annual leave is 15 days."}],
	)

	class CapturingClient:
		def __init__(self):
			self.options = None

		def chat(self, **kwargs):
			self.options = kwargs
			return {"message": {"content": "Annual leave is 15 days."}}

	client = CapturingClient()
	result = run_agent(
		{"project_id": "hr", "permitted_tools": ["calculator"]},
		"How many annual leave days?",
		client=client,
	)

	assert "tools" not in client.options
	assert "15 days" in result["answer"]


def test_runner_reports_unknown_saved_tool_id(monkeypatch):
	monkeypatch.setattr("runner.agent_runner.query_records", lambda *_args, **_kwargs: [])
	result = run_agent(
		{"project_id": "hr", "permitted_tools": ["old_unknown_tool"]},
		"Hello",
		client=FakeOllamaClient({"message": {"content": "unused"}}),
	)

	assert "invalid permitted tools" in result["answer"]
	assert "old_unknown_tool" in result["error"]
