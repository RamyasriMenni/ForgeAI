"""Turn an initial natural-language request into an editable specification."""

from typing import Any

from modules.llm import chat_json, load_prompt
from modules.storage import project_artifact_dir, save_json

SPEC_FIELDS = ("purpose", "target_users", "inputs", "outputs", "constraints", "tools")


def _clarification_questions(spec: dict[str, Any]) -> list[str]:
	questions = {
		"target_users": "Who will use this agent, and what are their roles?",
		"inputs": "What information will users provide to the agent?",
		"outputs": "What should the agent return or create?",
		"constraints": "What must the agent avoid, and when should it ask a person for help?",
		"tools": "Which tools or systems is the agent allowed to use?",
	}
	return [questions[field] for field in questions if not spec.get(field)]


def generate_requirement_spec(
	requirement: str,
	*,
	project_id: str = "new_agent",
	clarifications: dict[str, Any] | None = None,
	client: Any = None,
	use_llm: bool = True,
	model: str | None = None,
) -> dict[str, Any]:
	"""Draft a structured spec and save it; missing details stay explicit."""
	if not requirement or not requirement.strip():
		raise ValueError("Please enter a requirement before generating a specification")

	spec: dict[str, Any] = {
		"project_id": project_id,
		"original_requirement": requirement.strip(),
		"purpose": requirement.strip(),
		"target_users": "",
		"inputs": [],
		"outputs": [],
		"constraints": [],
		"tools": [],
		"assumptions": [],
		"approved": False,
	}
	if use_llm:
		try:
			generated = chat_json(
				[
					{
						"role": "system",
						"content": load_prompt(
							"intake_prompt.txt",
							"Extract requirements without inventing missing details. Return JSON.",
						),
					},
					{
						"role": "user",
						"content": f"Requirement: {requirement}\nClarifications: {clarifications or {}}",
					},
				],
				model=model,
				client=client,
			)
			for field in SPEC_FIELDS:
				if generated.get(field):
					spec[field] = generated[field]
			spec["assumptions"] = generated.get("assumptions", [])
		except Exception as exc:
			spec["generation_note"] = (
				"Ollama was unavailable or returned invalid JSON; the original request "
				f"was kept as a draft. ({exc})"
			)

	for field, value in (clarifications or {}).items():
		if field in SPEC_FIELDS and value not in (None, "", []):
			spec[field] = value

	spec["clarifying_questions"] = _clarification_questions(spec)
	save_json(project_artifact_dir(project_id) / "requirements.json", spec)
	return spec


def approve_requirement_spec(spec: dict[str, Any]) -> dict[str, Any]:
	"""Mark a reviewed spec as approved after requiring a stated purpose."""
	if not isinstance(spec, dict) or not str(spec.get("purpose", "")).strip():
		raise ValueError("A requirement specification needs a purpose before approval")
	approved = dict(spec)
	approved["approved"] = True
	approved["clarifying_questions"] = _clarification_questions(approved)
	save_json(
		project_artifact_dir(str(approved.get("project_id", "new_agent")))
		/ "requirements.json",
		approved,
	)
	return approved
