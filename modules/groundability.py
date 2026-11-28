"""Conservative lexical evidence checks for requirements and source documents."""

import re
from typing import Any

from modules.storage import project_artifact_dir, save_json

STOP_WORDS = {
	"about", "agent", "and", "are", "can", "for", "from", "give", "have",
	"into", "must", "that", "the", "their", "them", "then", "there", "this",
	"use", "with", "will", "would", "your", "what", "when", "where", "which",
}


def _terms(text: str) -> set[str]:
	return {
		word for word in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
		if word not in STOP_WORDS
	}


def analyze_groundability(
	spec: dict[str, Any], documents: list[dict[str, Any]], *, save: bool = True
) -> dict[str, Any]:
	"""Compare stated requirements to source text without treating guesses as facts."""
	if not isinstance(spec, dict):
		raise ValueError("spec must be a requirement specification object")
	source_text = "\n".join(str(item.get("text", "")) for item in documents)
	source_terms = _terms(source_text)
	items = spec.get("capabilities") or [str(spec.get("purpose", ""))]
	checks = []
	for item in items:
		statement = str(item).strip()
		terms = _terms(statement)
		overlap = terms & source_terms
		ratio = len(overlap) / max(1, len(terms))
		if not documents or not terms or not overlap:
			status = "unsupported"
		elif ratio >= 0.35 and len(overlap) >= 2:
			status = "supported"
		else:
			status = "needs_review"
		evidence = []
		if overlap:
			for document in documents:
				text = str(document.get("text", ""))
				if overlap & _terms(text):
					evidence.append(
						{
							"source": document.get("source", "unknown"),
							"page": document.get("page"),
							"excerpt": text[:500],
						}
					)
					if len(evidence) == 3:
						break
		checks.append(
			{
				"requirement": statement,
				"status": status,
				"matched_terms": sorted(overlap),
				"overlap_ratio": round(ratio, 3),
				"evidence": evidence,
			}
		)

	missing_fields = [
		field for field in ("target_users", "inputs", "outputs", "constraints", "tools")
		if not spec.get(field)
	]
	report = {
		"project_id": spec.get("project_id", "new_agent"),
		"checks": checks,
		"unsupported_requirements": [
			check["requirement"] for check in checks if check["status"] == "unsupported"
		],
		"requirements_needing_review": [
			check["requirement"] for check in checks if check["status"] == "needs_review"
		],
		"missing_information": missing_fields,
		"assumptions": list(spec.get("assumptions", [])),
		"source_count": len(documents),
		"disclaimer": (
			"Term overlap is a screening aid, not proof of policy support. Review cited "
			"excerpts before approving requirements."
		),
	}
	if save:
		save_json(
			project_artifact_dir(str(report["project_id"])) / "groundability.json", report
		)
	return report
