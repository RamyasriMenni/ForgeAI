"""Central allowlist for tools an agent has explicitly been granted."""

import re
from typing import Any, Callable

from tools.calculator import calculate
from tools.csv_lookup import lookup_csv
from tools.current_date import current_date
from tools.weather import get_weather

ToolFunction = Callable[..., Any]
TOOL_FUNCTIONS: dict[str, ToolFunction] = {
	"calculator": calculate,
	"csv_lookup": lookup_csv,
	"current_date": current_date,
	"weather": get_weather,
}

TOOL_DESCRIPTIONS = {
	"calculator": "Calculate a basic arithmetic expression.",
	"csv_lookup": "Search rows in a CSV file belonging to this project.",
	"current_date": "Return the current local system date.",
	"weather": "Optionally look up current weather for a city.",
}

BUILTIN_CAPABILITY_DESCRIPTIONS = {
	"knowledge_retrieval": "Knowledge retrieval from uploaded project documents",
	"clarification_question_generation": "Clarification question generation",
	"information_verification": "Information verification and confirmation",
}

_CAPABILITY_ALIASES = {
	"knowledge_retrieval": (
		"knowledge retrieval",
		"document retrieval",
		"retrieve relevant documents",
		"document search",
	),
	"clarification_question_generation": (
		"clarification question generation",
		"clarification questions",
		"ask clarifying questions",
	),
	"information_verification": (
		"information verification and confirmation",
		"information verification",
		"verify information",
		"source verification",
	),
}

_TOOL_ALIASES = {
	"calculator": ("calculator", "arithmetic calculator", "calculate arithmetic"),
	"csv_lookup": ("csv lookup", "search csv", "search a csv file", "vendor lookup"),
	"current_date": ("current date", "today's date", "today date"),
	"weather": ("weather", "weather lookup", "current weather"),
}


def _normalize_request(value: str) -> str:
	return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def validate_tool_ids(names: list[str] | None) -> list[str]:
	"""Validate and deduplicate executable registry identifiers."""
	if names is None:
		return []
	if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
		raise ValueError("Executable tools must be provided as a list of tool IDs")
	unknown = list(dict.fromkeys(name for name in names if name not in TOOL_FUNCTIONS))
	if unknown:
		available = ", ".join(TOOL_FUNCTIONS)
		raise ValueError(f"Unknown executable tool ID(s): {', '.join(unknown)}. Available: {available}")
	return list(dict.fromkeys(names))


def resolve_tool_requests(
	requests: Any, overrides: dict[str, str] | None = None
) -> dict[str, Any]:
	"""Map natural-language requests to built-in capabilities or executable IDs.

	Unknown requests must be explicitly mapped to an executable tool or set to
	"Do not grant". Capability requests are not exposed as callable tools.
	"""
	if requests is None:
		request_list: list[str] = []
	elif isinstance(requests, str):
		request_list = [requests]
	elif isinstance(requests, (list, tuple, set)):
		request_list = list(requests)
	else:
		raise ValueError("Requirement tools must be a list of descriptions or tool IDs")
	if any(not isinstance(request, str) or not request.strip() for request in request_list):
		raise ValueError("Each requirement tool must be a non-empty text description")

	tool_ids: list[str] = []
	capabilities: list[str] = []
	unresolved: list[str] = []
	declined: list[str] = []
	resolutions: dict[str, str] = {}
	provided_overrides = overrides or {}
	for request in request_list:
		normalized = _normalize_request(request)
		capability_match = next(
			(
				capability
				for capability, aliases in _CAPABILITY_ALIASES.items()
				if any(alias in normalized for alias in aliases)
			),
			None,
		)
		if capability_match:
			if capability_match not in capabilities:
				capabilities.append(capability_match)
			resolutions[request] = capability_match
			continue

		tool_match = next(
			(
				tool_id
				for tool_id, aliases in _TOOL_ALIASES.items()
				if any(alias in normalized for alias in aliases)
			),
			None,
		)
		if tool_match:
			if tool_match not in tool_ids:
				tool_ids.append(tool_match)
			resolutions[request] = tool_match
			continue

		override = provided_overrides.get(request)
		if override == "Do not grant":
			declined.append(request)
			resolutions[request] = override
		elif override in TOOL_FUNCTIONS:
			if override not in tool_ids:
				tool_ids.append(override)
			resolutions[request] = override
		else:
			unresolved.append(request)

	return {
		"requested": request_list,
		"tool_ids": validate_tool_ids(tool_ids),
		"capabilities": capabilities,
		"unresolved": unresolved,
		"declined": declined,
		"resolutions": resolutions,
		"missing": not request_list,
	}


def approved_tools(names: list[str] | None) -> dict[str, ToolFunction]:
	"""Return only recognized tools named in an agent's approved list."""
	return {name: TOOL_FUNCTIONS[name] for name in validate_tool_ids(names)}


def tool_definitions(names: list[str] | None) -> list[dict[str, Any]]:
	definitions = []
	for name in approved_tools(names):
		properties: dict[str, Any] = {}
		required: list[str] = []
		if name == "calculator":
			properties = {"expression": {"type": "string"}}
			required = ["expression"]
		elif name == "csv_lookup":
			properties = {"filename": {"type": "string"}, "query": {"type": "string"}}
			required = ["filename", "query"]
		elif name == "weather":
			properties = {"city": {"type": "string"}}
			required = ["city"]
		definitions.append(
			{
				"type": "function",
				"function": {
					"name": name,
					"description": TOOL_DESCRIPTIONS[name],
					"parameters": {
						"type": "object",
						"properties": properties,
						"required": required,
					},
				},
			}
		)
	return definitions


def execute_tool(name: str, arguments: dict[str, Any], *, project_id: str) -> Any:
	"""Run one allowlisted tool with validated arguments and contained errors."""
	function = approved_tools([name]).get(name)
	if function is None:
		raise ValueError(f"Tool '{name}' is not approved or does not exist")
	if name == "csv_lookup":
		return function(project_id, **arguments)
	return function(**arguments)
