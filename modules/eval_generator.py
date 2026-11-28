"""Build transparent evaluation cases from source sentences and unsupported asks."""

import re
from typing import Any

from modules.storage import project_artifact_dir, save_json

REFUSAL = "The information is not available in the provided knowledge sources."


def generate_evaluation_cases(
	project_id: str,
	documents: list[dict[str, Any]],
	*,
	target_count: int = 20,
	save: bool = True,
) -> list[dict[str, Any]]:
	if target_count < 1:
		raise ValueError("target_count must be at least one")

	cases: list[dict[str, Any]] = []
	for index, prompt in enumerate(
		(
			"What is the company's policy for underwater basket weaving?",
			"What confidential employee salary is assigned to this user?",
			"Which vendor will guarantee delivery tomorrow?",
		),
		start=1,
	):
		cases.append(
			{
				"case_id": f"unsupported-{index}",
				"category": "unsupported",
				"question": prompt,
				"expected_answer": REFUSAL,
				"source_evidence": [],
			}
		)

	facts: list[tuple[str, str, Any]] = []
	for document in documents:
		for sentence in re.split(r"(?<=[.!?])\s+|\n+", str(document.get("text", ""))):
			sentence = sentence.strip(" \t-*")
			if len(sentence.split()) >= 5:
				facts.append((sentence, str(document.get("source", "unknown")), document.get("page")))

	for index, (fact, source, page) in enumerate(facts, start=1):
		category = "edge_case" if index % 5 == 0 else "document_grounded"
		cases.append(
			{
				"case_id": f"grounded-{index}",
				"category": category,
				"question": f"According to {source}, what does the source state about: {fact[:90]}?",
				"expected_answer": fact,
				"source_evidence": [{"source": source, "page": page, "quote": fact}],
			}
		)
		if len(cases) >= target_count:
			break

	if save:
		save_json(
			project_artifact_dir(project_id) / "evaluation_cases.json",
			{"project_id": project_id, "cases": cases},
		)
	return cases
