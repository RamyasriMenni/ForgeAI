"""Create a conservative, editable configuration from approved requirements."""

from typing import Any

from modules.storage import project_artifact_dir, save_json
from tools.registry import (
	BUILTIN_CAPABILITY_DESCRIPTIONS,
	resolve_tool_requests,
	validate_tool_ids,
)


def generate_agent_config(
	spec: dict[str, Any],
	*,
	allowed_tools: list[str] | None = None,
	tool_overrides: dict[str, str] | None = None,
	save: bool = True,
) -> dict[str, Any]:
	if not isinstance(spec, dict) or not spec.get("approved"):
		raise ValueError("Approve the requirement specification before generating an agent")
	project_id = str(spec.get("project_id", "new_agent"))
	tool_mapping = resolve_tool_requests(spec.get("tools"), overrides=tool_overrides)
	if tool_mapping["unresolved"]:
		unknown = ", ".join(tool_mapping["unresolved"])
		raise ValueError(
			f"Unrecognized requested tool(s): {unknown}. Map each to an available tool or explicitly decline it."
		)
	tools = validate_tool_ids(
		allowed_tools if allowed_tools is not None else tool_mapping["tool_ids"]
	)
	capabilities = list(dict.fromkeys(tool_mapping["capabilities"]))
	requested_capabilities = spec.get("capabilities", []) or []
	if isinstance(requested_capabilities, str):
		requested_capabilities = [requested_capabilities]
	if not isinstance(requested_capabilities, list):
		raise ValueError("Agent capabilities must be a list of built-in capability IDs")
	unknown_capabilities = [
		capability for capability in requested_capabilities
		if capability not in BUILTIN_CAPABILITY_DESCRIPTIONS
	]
	if unknown_capabilities:
		raise ValueError(
			"Unknown built-in capability ID(s): " + ", ".join(unknown_capabilities)
		)
	capabilities = list(dict.fromkeys(capabilities + requested_capabilities))
	instruction_lines = [
		"Answer using retrieved project documents and the user's request.",
		"Never invent policies, facts, or citations. If the sources do not contain "
		"the answer, say that the information is not available in the knowledge sources.",
		"Ask a clarifying question when the request is ambiguous.",
		"Verify factual answers against retrieved source excerpts before responding.",
	]
	if "knowledge_retrieval" in capabilities:
		instruction_lines.append("Retrieve relevant information from the active project's uploaded documents.")
	if "clarification_question_generation" in capabilities:
		instruction_lines.append("Generate a clarification question when a user's request is unclear or missing needed details.")
	if "information_verification" in capabilities:
		instruction_lines.append("Confirm factual responses against source text and include its source reference when available.")
	constraints = spec.get("constraints", []) or []
	if isinstance(constraints, str):
		constraints = [constraints]
	if not isinstance(constraints, list):
		raise ValueError("Requirement constraints must be a list of text values")
	config = {
		"project_id": project_id,
		"name": project_id.replace("_", " ").title(),
		"role": str(spec.get("purpose", "Answer user questions from approved sources")),
		"instructions": " ".join(instruction_lines),
		"target_users": spec.get("target_users", ""),
		"capabilities": capabilities,
		"requested_tools": tool_mapping["requested"],
		"tool_mappings": tool_mapping["resolutions"],
		"permitted_tools": tools,
		"restrictions": constraints + [
			"Do not execute generated code or call unapproved tools.",
			"Do not treat assumptions as verified document facts.",
		],
		"response_format": "Answer first, then list source filenames and page numbers when available.",
		"approved": False,
	}
	if save:
		save_json(project_artifact_dir(project_id) / "agent.json", config)
	return config
