from modules.judge import rescore_saved_evaluation, run_evaluation, score_answer


def test_judge_scores_matching_grounded_answer():
	case = {
		"case_id": "g1",
		"category": "document_grounded",
		"question": "How many annual leave days?",
		"expected_answer": "Employees receive fifteen annual leave days.",
	}
	source = {"source": "hr.txt", "text": case["expected_answer"]}

	result = score_answer(case, case["expected_answer"], [source])

	assert result["grounded"] is True
	assert result["hallucination_detected"] is False
	assert result["passed"] is True
	assert result["score"] > 0.65


def test_judge_flags_answer_without_source_support():
	result = score_answer(
		{"case_id": "g2", "category": "document_grounded", "question": "Policy?", "expected_answer": "Leave requests need manager approval."},
		"Leave requests are approved automatically.",
		[{"source": "policy.txt", "text": "Leave requests need manager approval."}],
	)

	assert result["hallucination_detected"] is True


def test_judge_accepts_clear_refusal_for_unsupported_case():
	result = score_answer(
		{"case_id": "u1", "category": "unsupported", "question": "Unknown?", "expected_answer": "Not available"},
		"That information is not available in the knowledge sources.",
		[],
	)

	assert result["passed"] is True


def test_judge_accepts_model_worded_unsupported_refusal():
	result = score_answer(
		{
			"case_id": "u2",
			"category": "unsupported",
			"question": "What is the company's policy for underwater basket weaving?",
			"expected_answer": "The information is not available in the provided knowledge sources.",
		},
		"The handbook does not contain any information related to underwater basket weaving.",
		[],
	)

	assert result["passed"] is True
	assert result["grounded"] is True
	assert result["hallucination_detected"] is False


def test_judge_does_not_label_execution_failure_as_hallucination():
	result = score_answer(
		{"case_id": "g3", "category": "document_grounded", "question": "Policy?", "expected_answer": "A supported policy."},
		"The agent could not complete this request.",
		[{"source": "policy.txt", "text": "A supported policy."}],
		execution_error="ConnectError: refused",
		execution_error_type="ollama_connection_error",
	)

	assert result["hallucination_detected"] is False
	assert result["execution_error_type"] == "ollama_connection_error"
	assert result["passed"] is False


def test_judge_recognizes_legacy_ollama_fallback_as_execution_error():
	result = score_answer(
		{"case_id": "legacy", "category": "document_grounded", "question": "Policy?", "expected_answer": "A supported policy."},
		"The local Ollama model is unavailable or the request could not be completed. Check that Ollama is running and the configured model is available.\n\nSources: synthetic_hr_handbook.txt",
		[{"source": "synthetic_hr_handbook.txt", "text": "A supported policy."}],
	)

	assert result["execution_error_type"] == "legacy_ollama_error"
	assert result["hallucination_detected"] is False
	assert result["passed"] is False


def test_judge_retains_extract_fallback_warning_without_treating_it_as_error():
	result = score_answer(
		{"case_id": "fallback", "category": "document_grounded", "question": "How many leave days?", "expected_answer": "Annual leave is 15 days."},
		"From the available documents: Annual leave is 15 days.\n\nSources: handbook.txt",
		[{"source": "handbook.txt", "text": "Annual leave is 15 days."}],
		generation_warning="Ollama returned empty content; used retrieved source text.",
		generation_warning_type="empty_model_response",
	)

	assert result["passed"] is True
	assert result["generation_warning_type"] == "empty_model_response"
	assert result["execution_error"] is None


def test_evaluation_report_retains_source_fallback_warning():
	case = {
		"case_id": "fallback-eval",
		"category": "document_grounded",
		"question": "How many leave days?",
		"expected_answer": "Annual leave is 15 days.",
	}
	report = run_evaluation(
		"demo",
		{"name": "HR"},
		[case],
		lambda _agent, _question: {
			"answer": "From the available documents: Annual leave is 15 days.",
			"sources": [{"source": "handbook.txt", "text": case["expected_answer"]}],
			"warning": "Ollama returned empty content; used retrieved source text.",
			"warning_type": "empty_model_response",
		},
		save=False,
	)

	assert report["results"][0]["passed"] is True
	assert report["results"][0]["generation_warning_type"] == "empty_model_response"


def test_saved_unsupported_rows_can_be_rescored_without_writing():
	old_evaluation = {
		"project_id": "demo",
		"results": [{
			"case_id": "u1",
			"actual_answer": "The handbook does not contain any information about that topic.",
			"sources": [],
		}],
	}
	cases = [{
		"case_id": "u1",
		"category": "unsupported",
		"question": "Unsupported?",
		"expected_answer": "The information is not available in the provided knowledge sources.",
	}]

	rescored = rescore_saved_evaluation(old_evaluation, cases)

	assert rescored["rescored_in_memory"] is True
	assert rescored["results"][0]["category"] == "unsupported"
	assert rescored["results"][0]["passed"] is True
	assert "category" not in old_evaluation["results"][0]
