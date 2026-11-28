import pytest

from modules.eval_generator import generate_evaluation_cases


def test_eval_generator_includes_grounded_and_unsupported_cases():
	documents = [
		{"source": "policy.txt", "page": 1, "text": "\n".join(
			f"Employees follow sample policy rule number {number} every working day."
			for number in range(1, 25)
		)}
	]

	cases = generate_evaluation_cases("demo", documents, target_count=20, save=False)

	assert len(cases) == 20
	assert any(case["category"] == "unsupported" for case in cases)
	grounded = next(case for case in cases if case["source_evidence"])
	assert grounded["expected_answer"] in grounded["source_evidence"][0]["quote"]


def test_eval_generator_rejects_nonpositive_target():
	with pytest.raises(ValueError):
		generate_evaluation_cases("demo", [], target_count=0, save=False)
