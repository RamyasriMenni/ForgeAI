from modules.optimizer import optimize_agent


def test_optimizer_records_bounded_iterations(tmp_path, monkeypatch):
	monkeypatch.setattr("modules.optimizer.project_artifact_dir", lambda _: tmp_path)
	case = {
		"case_id": "g1",
		"category": "document_grounded",
		"question": "What is the policy?",
		"expected_answer": "The policy allows five days.",
	}

	result = optimize_agent(
		"demo",
		{"name": "Demo", "instructions": "Use evidence"},
		[case],
		lambda _agent, _question: {"answer": "Unknown", "sources": []},
		max_iterations=1,
		use_llm=False,
	)

	assert len(result["history"]) == 2
	assert result["before"]["failed"] == 1
	assert result["after"]["failed"] == 1
	assert (tmp_path / "optimization_history.json").is_file()
