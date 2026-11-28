"""Transparent answer evaluation that retains evidence and per-case outcomes."""

import re
from typing import Any, Callable

from modules.storage import project_artifact_dir, save_json


def _tokens(text: str) -> set[str]:
	numbers = {
		"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
		"five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
		"ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
		"fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
		"eighteen": "18", "nineteen": "19", "twenty": "20",
	}
	words = re.findall(r"[a-z]+|\d+", text.casefold())
	return {numbers.get(word, word) for word in words if len(word) > 1 or word.isdigit()}


def _is_refusal(answer: str) -> bool:
	normalized = " ".join(answer.casefold().split())
	refusal_phrases = (
		"not available", "not found in", "not found in the", "does not contain",
		"doesn't contain", "do not contain", "don't contain", "no information",
		"not specified", "not mentioned", "does not mention", "doesn't mention",
		"cannot find", "can't find", "could not find", "couldn't find", "no evidence",
		"insufficient information", "not included in", "not provided in",
	)
	return any(phrase in normalized for phrase in refusal_phrases)


def _is_legacy_execution_failure(answer: str) -> bool:
	normalized = " ".join(answer.casefold().split())
	return any(
		phrase in normalized
		for phrase in (
			"the local ollama model is unavailable or the request could not be completed",
			"the local ollama model is unavailable",
			"could not connect to ollama",
		)
	)


def score_answer(
	case: dict[str, Any],
	answer: str,
	sources: list[dict[str, Any]],
	*,
	execution_error: str | None = None,
	execution_error_type: str | None = None,
	generation_warning: str | None = None,
	generation_warning_type: str | None = None,
) -> dict[str, Any]:
	expected = str(case.get("expected_answer", ""))
	expected_tokens = _tokens(expected)
	answer_claim = answer.split("\n\nSources:", 1)[0].strip()
	legacy_execution_failure = not execution_error and _is_legacy_execution_failure(answer_claim)
	if legacy_execution_failure:
		execution_error = "Legacy saved result contains the previous generic Ollama failure response."
		execution_error_type = execution_error_type or "legacy_ollama_error"
	answer_tokens = _tokens(answer_claim)
	overlap = expected_tokens & answer_tokens
	correctness = len(overlap) / max(1, len(expected_tokens))
	question_tokens = _tokens(str(case.get("question", "")))
	relevance = len(question_tokens & answer_tokens) / max(1, len(question_tokens))

	is_unsupported = case.get("category") == "unsupported"
	refusal = _is_refusal(answer_claim)
	if is_unsupported:
		correctness = float(refusal)
	evidence_text = " ".join(str(source.get("text", "")) for source in sources).lower()
	answer_claim_tokens = _tokens(answer_claim)
	evidence_tokens = _tokens(evidence_text)
	source_overlap = len(answer_claim_tokens & evidence_tokens) / max(1, len(answer_claim_tokens))
	expected_source_coverage = len(expected_tokens & evidence_tokens) / max(1, len(expected_tokens))
	grounded = refusal if is_unsupported else bool(
		expected_tokens
		and expected_source_coverage >= 0.8
		and source_overlap >= 0.5
	)
	if not sources and not is_unsupported:
		grounded = False
	hallucination_detected = bool(answer_claim) and not grounded and not refusal and not execution_error
	score = 0.5 * correctness + 0.2 * relevance + 0.3 * float(grounded)
	passed = not execution_error and score >= 0.65 and (grounded or is_unsupported and refusal)
	return {
		"case_id": case.get("case_id", "unknown"),
		"category": case.get("category", "unknown"),
		"question": case.get("question", ""),
		"expected_answer": expected,
		"actual_answer": answer,
		"execution_error": execution_error,
		"execution_error_type": execution_error_type,
		"generation_warning": generation_warning,
		"generation_warning_type": generation_warning_type,
		"correctness": round(correctness, 3),
		"relevance": round(relevance, 3),
		"grounded": grounded,
		"hallucination_detected": hallucination_detected,
		"score": round(score, 3),
		"passed": passed,
		"sources": sources,
		"failure_reason": (
			f"Agent execution failed: {execution_error}"
			if execution_error
			else None if passed
			else "Answer did not meet transparent correctness/grounding criteria."
		),
	}


def run_evaluation(
	project_id: str,
	agent: dict[str, Any],
	cases: list[dict[str, Any]],
	answer_fn: Callable[[dict[str, Any], str], dict[str, Any]],
	*,
	save: bool = True,
) -> dict[str, Any]:
	results = []
	for case in cases:
		try:
			response = answer_fn(agent, str(case.get("question", "")))
			results.append(
				score_answer(
					case,
					str(response.get("answer", "")),
					list(response.get("sources", [])),
					execution_error=response.get("error"),
					execution_error_type=response.get("error_type"),
					generation_warning=response.get("warning"),
					generation_warning_type=response.get("warning_type"),
				)
			)
		except Exception as exc:
			results.append(
				{
					"case_id": case.get("case_id", "unknown"),
					"category": case.get("category", "unknown"),
					"question": case.get("question", ""),
					"expected_answer": case.get("expected_answer", ""),
					"actual_answer": "",
					"execution_error": f"{type(exc).__name__}: {exc}",
					"execution_error_type": "evaluation_exception",
					"generation_warning": None,
					"generation_warning_type": None,
					"correctness": 0.0,
					"relevance": 0.0,
					"grounded": False,
					"hallucination_detected": False,
					"score": 0.0,
					"passed": False,
					"sources": [],
					"failure_reason": f"Agent execution failed: {type(exc).__name__}: {exc}",
				}
			)

	total = len(results)
	report = {
		"project_id": project_id,
		"agent_name": agent.get("name", "Unnamed agent"),
		"total_cases": total,
		"passed": sum(bool(item["passed"]) for item in results),
		"failed": sum(not item["passed"] for item in results),
		"average_score": round(sum(item["score"] for item in results) / total, 3) if total else 0.0,
		"criteria": {
			"correctness": "fraction of normalized expected-answer tokens present in the answer (50% weight)",
			"relevance": "fraction of question tokens present in the answer (20% weight)",
			"grounding": "at least 80% of normalized expected tokens occur in retrieved sources and at least 50% of answer tokens overlap evidence; unsupported cases must be refused (30% weight)",
			"pass_threshold": 0.65,
			"execution_errors": "retained separately and never labelled as hallucinations",
				"generation_warnings": "source-extractive fallback answers are labelled when Ollama returns empty content",
		},
		"results": results,
	}
	if save:
		save_json(project_artifact_dir(project_id) / "evaluation_results.json", report)
	return report


def rescore_saved_evaluation(
	evaluation: dict[str, Any], cases: list[dict[str, Any]]
) -> dict[str, Any]:
	"""Re-score saved answers with current rules without writing over artifacts."""
	cases_by_id = {str(case.get("case_id")): case for case in cases}
	results = []
	for saved_result in evaluation.get("results", []):
		case = cases_by_id.get(str(saved_result.get("case_id")), {})
		combined = {**case, **saved_result}
		if saved_result.get("category") in (None, "", "unknown"):
			combined["category"] = case.get("category", "unknown")
		results.append(
			score_answer(
				combined,
				str(saved_result.get("actual_answer", "")),
				list(saved_result.get("sources") or []),
				execution_error=saved_result.get("execution_error"),
				execution_error_type=saved_result.get("execution_error_type"),
				generation_warning=saved_result.get("generation_warning"),
				generation_warning_type=saved_result.get("generation_warning_type"),
			)
		)

	total = len(results)
	rescored = dict(evaluation)
	rescored.update({
		"total_cases": total,
		"passed": sum(bool(item["passed"]) for item in results),
		"failed": sum(not item["passed"] for item in results),
		"average_score": round(sum(item["score"] for item in results) / total, 3) if total else 0.0,
		"results": results,
		"rescored_in_memory": True,
	})
	return rescored
