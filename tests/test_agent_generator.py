import pytest

from modules.agent_generator import generate_agent_config
from tools.registry import resolve_tool_requests, validate_tool_ids


def test_agent_generator_requires_approval():
	with pytest.raises(ValueError):
		generate_agent_config({"project_id": "demo", "approved": False})


def test_agent_generator_limits_tools_to_selected_allowlist():
	spec = {"project_id": "demo", "purpose": "Answer questions", "approved": True}

	agent = generate_agent_config(spec, allowed_tools=["calculator"], save=False)

	assert agent["permitted_tools"] == ["calculator"]
	assert "Never invent policies" in agent["instructions"]


def test_agent_generator_preserves_hr_capabilities_and_tool_mappings():
	spec = {
		"project_id": "demo_1_hr",
		"purpose": "Create an HR Assistant",
		"tools": [
			"Knowledge retrieval from uploaded HR documents",
			"Clarification question generation",
			"Information verification and confirmation",
		],
		"approved": True,
	}

	agent = generate_agent_config(spec, save=False)

	assert agent["permitted_tools"] == []
	assert agent["requested_tools"] == spec["tools"]
	assert agent["capabilities"] == [
		"knowledge_retrieval",
		"clarification_question_generation",
		"information_verification",
	]
	assert "uploaded documents" in agent["instructions"]
	assert "clarification question" in agent["instructions"]
	assert "source text" in agent["instructions"]


def test_agent_generator_requires_unknown_tool_resolution():
	spec = {
		"project_id": "demo",
		"purpose": "Answer questions",
		"tools": ["Query internal payroll system"],
		"approved": True,
	}
	with pytest.raises(ValueError, match="Unrecognized requested tool"):
		generate_agent_config(spec, save=False)

	agent = generate_agent_config(
		spec,
		tool_overrides={"Query internal payroll system": "Do not grant"},
		save=False,
	)
	assert agent["permitted_tools"] == []


def test_hr_requirement_descriptions_resolve_to_builtin_capabilities():
	requests = [
		"Knowledge retrieval from uploaded HR documents",
		"Clarification question generation",
		"Information verification and confirmation",
	]

	result = resolve_tool_requests(requests)

	assert result["tool_ids"] == []
	assert result["unresolved"] == []
	assert result["capabilities"] == [
		"knowledge_retrieval",
		"clarification_question_generation",
		"information_verification",
	]


def test_requirement_tool_alias_maps_to_executable_identifier():
	result = resolve_tool_requests(["Search CSV vendor register"])
	assert result["tool_ids"] == ["csv_lookup"]


def test_unknown_tool_requires_mapping_or_explicit_decline():
	request = "Query internal payroll system"
	assert resolve_tool_requests([request])["unresolved"] == [request]
	assert resolve_tool_requests([request], {request: "current_date"})["tool_ids"] == ["current_date"]
	assert resolve_tool_requests([request], {request: "Do not grant"})["declined"] == [request]


def test_tool_ids_reject_unknown_registry_values():
	with pytest.raises(ValueError, match="Unknown executable tool ID"):
		validate_tool_ids(["payroll_database"])
