"""Generic, project-scoped chat runner for saved agent configurations."""

import json
import logging
import re
from typing import Any

import ollama

from config.settings import MODEL_NAME
from modules.llm import (
	EmptyOllamaResponseError,
	create_ollama_client,
	describe_ollama_error,
	message_content,
)
from retrieval.vector_store import query_records
from tools.registry import execute_tool, tool_definitions, validate_tool_ids

MAX_TOOL_ROUNDS = 3
EMPTY_RESPONSE_RETRIES = 1
UNAVAILABLE_ANSWER = "The information is not available in the knowledge sources."
logger = logging.getLogger(__name__)


def _field(value: Any, key: str, default: Any = None) -> Any:
	if isinstance(value, dict):
		return value.get(key, default)
	return getattr(value, key, default)


def _tools_for_message(message: str, permitted: list[str]) -> list[str]:
	text = message.casefold()
	requested = []
	if "calculator" in permitted and (
		re.search(r"\d\s*[+*/%-]\s*\d", text)
		or any(term in text for term in ("calculate", "compute", "arithmetic"))
	):
		requested.append("calculator")
	if "csv_lookup" in permitted and any(term in text for term in ("csv", "vendor", "lookup")):
		requested.append("csv_lookup")
	if "current_date" in permitted and any(term in text for term in ("today", "current date", "what date")):
		requested.append("current_date")
	if "weather" in permitted and "weather" in text:
		requested.append("weather")
	return requested


def _extractive_answer(message: str, sources: list[dict[str, Any]]) -> str | None:
	stop_words = {
		"about", "are", "and", "according", "before", "does", "from", "how",
		"into", "many", "must", "not", "should", "the", "this", "what", "when",
		"where", "which", "with", "would",
	}
	query_terms = {
		term for term in re.findall(r"[a-z0-9]+", message.casefold())
		if len(term) > 2 and term not in stop_words
	}
	if not query_terms:
		return None
	candidates = []
	for source in sources:
		for sentence in re.split(r"(?<=[.!?])\s+|\n+", str(source.get("text", ""))):
			sentence = sentence.strip()
			terms = set(re.findall(r"[a-z0-9]+", sentence.casefold()))
			overlap = query_terms & terms
			coverage = len(overlap) / len(query_terms)
			if len(overlap) >= 2 and coverage >= 0.25:
				candidates.append((coverage, len(overlap), sentence))
	if not candidates:
		return None
	candidates.sort(key=lambda candidate: (-candidate[0], -candidate[1], len(candidate[2])))
	selected = []
	for _, _, sentence in candidates:
		if sentence not in selected:
			selected.append(sentence)
		if len(selected) == 2:
			break
	return "From the available documents: " + " ".join(selected)


def _response(
	answer: str,
	sources: list[dict[str, Any]],
	history: list[dict[str, str]] | None,
	message: str,
	*,
	error: str | None = None,
	error_type: str | None = None,
	warning: str | None = None,
	warning_type: str | None = None,
	status: str = "complete",
) -> dict[str, Any]:
	if answer.strip() and sources:
		references = sorted({
			str(item.get("source", "unknown"))
			+ (f" (page {item['page']})" if item.get("page") else "")
			+ (f" (row {item['row']})" if item.get("row") else "")
			for item in sources
		})
		answer = answer.strip() + "\n\nSources: " + "; ".join(references)
	new_history = (history or []) + [
		{"role": "user", "content": message.strip()},
		{"role": "assistant", "content": answer},
	]
	return {
		"answer": answer,
		"sources": sources,
		"history": new_history,
		"error": error,
		"error_type": error_type,
		"warning": warning,
		"warning_type": warning_type,
		"status": status,
	}


def run_agent(
	agent_config: dict[str, Any],
	message: str,
	*,
	project_id: str | None = None,
	history: list[dict[str, str]] | None = None,
	client: Any = None,
	top_k: int = 4,
	model: str | None = None,
) -> dict[str, Any]:
	"""Retrieve project context, call Ollama, and return answer plus sources/history."""
	if not isinstance(agent_config, dict):
		raise ValueError("agent_config must be an object")
	if not message or not message.strip():
		raise ValueError("message cannot be empty")
	active_project = project_id or str(agent_config.get("project_id", "default"))
	try:
		permitted = validate_tool_ids(agent_config.get("permitted_tools", []))
		requested_tools = _tools_for_message(message, permitted)
		definitions = tool_definitions(requested_tools)
	except (TypeError, ValueError) as exc:
		return _response(
			f"This agent configuration has invalid permitted tools: {exc}",
			[], history, message, error=str(exc), error_type="invalid_tool_configuration",
			status="configuration_error",
		)
	sources: list[dict[str, Any]] = []
	try:
		sources = query_records(active_project, message, top_k=top_k)
	except Exception as exc:
		logger.exception("Document retrieval failed for project %s", active_project)
		return _response(
			"I could not search the project knowledge sources, so I did not generate a policy answer.",
			[], history, message, error=f"{type(exc).__name__}: {exc}",
			error_type="retrieval_error", status="retrieval_error",
		)
	if not sources and not requested_tools:
		return _response(
			UNAVAILABLE_ANSWER, [], history, message, status="no_relevant_evidence"
		)

	evidence = "\n\n".join(
		f"[Source: {item.get('source', 'unknown')}"
		+ (f", page {item['page']}" if item.get("page") else "")
		+ (f", row {item['row']}" if item.get("row") else "")
		+ f"]\n{item['text']}"
		for item in sources
	)
	if not evidence:
		evidence = "No relevant source text was retrieved. Treat company-specific facts as unavailable."
	system_message = (
		f"Role: {agent_config.get('role', 'Helpful assistant')}\n"
		f"Instructions: {agent_config.get('instructions', '')}\n"
		f"Restrictions: {agent_config.get('restrictions', [])}\n\n"
		"Answer factual and policy questions only from the source excerpts below. "
		"If they do not contain the answer, explicitly say the information is not available "
		"in the knowledge sources. Do not invent references.\n\n"
		f"Source excerpts:\n{evidence}"
	)
	messages: list[dict[str, Any]] = [{"role": "system", "content": system_message}]
	for prior in (history or [])[-20:]:
		if prior.get("role") in {"user", "assistant"}:
			messages.append({"role": prior["role"], "content": prior.get("content", "")})
	messages.append({"role": "user", "content": message.strip()})

	active_model = model or MODEL_NAME
	active_client = client
	owns_client = client is None
	try:
		if active_client is None:
			active_client = create_ollama_client()
		empty_retries = 0
		for _ in range(MAX_TOOL_ROUNDS):
			options: dict[str, Any] = {"model": active_model, "messages": messages}
			if definitions:
				options["tools"] = definitions
			response = active_client.chat(**options)
			assistant_message = _field(response, "message", {})
			tool_calls = _field(assistant_message, "tool_calls", []) or []
			content = message_content(response)
			if not tool_calls:
				if content:
					answer = content
					break
				if empty_retries < EMPTY_RESPONSE_RETRIES:
					empty_retries += 1
					logger.warning(
						"Ollama returned empty content for project %s; retrying once",
						active_project,
					)
					messages.append({
						"role": "user",
						"content": "Your previous response was empty. Answer the user's question concisely from the provided sources, or state that the information is unavailable.",
					})
					continue
				extractive_answer = _extractive_answer(message, sources)
				if extractive_answer:
					logger.warning(
						"Ollama returned empty content for project %s; using a source-extractive fallback",
						active_project,
					)
					return _response(
						extractive_answer,
						sources,
						history,
						message,
						warning="Ollama returned empty content after one retry; the answer was extracted from retrieved source text.",
						warning_type="empty_model_response",
						status="extractive_fallback",
					)
				raise EmptyOllamaResponseError("Ollama returned empty message content after one retry")

			messages.append(assistant_message if isinstance(assistant_message, dict) else {
				"role": "assistant", "content": content, "tool_calls": tool_calls
			})
			for tool_call in tool_calls:
				function = _field(tool_call, "function", {})
				name = str(_field(function, "name", ""))
				arguments = _field(function, "arguments", {}) or {}
				if name not in requested_tools:
					raise ValueError(f"Tool '{name}' is not permitted for this agent")
				if isinstance(arguments, str):
					arguments = json.loads(arguments)
				try:
					result = execute_tool(name, arguments, project_id=active_project)
				except Exception as exc:
					logger.exception("Approved tool %s failed", name)
					result = {"error": f"Tool {name} failed: {type(exc).__name__}: {exc}"}
				messages.append(
					{"role": "tool", "tool_name": name, "content": json.dumps(result, default=str)}
				)
		else:
			answer = "Tool-use limit reached. Please narrow or restate the request."
	except Exception as exc:
		logger.exception("Agent run failed for project %s using model %s", active_project, active_model)
		if isinstance(exc, EmptyOllamaResponseError):
			return _response(
				"I couldn't generate a reliable answer from the retrieved source excerpts. Please try again.",
				sources, history, message, error=str(exc), error_type="empty_model_response",
				status="empty_model_response",
			)
		if isinstance(exc, ollama.ResponseError) or type(exc).__module__.startswith("httpx"):
			error_type, detail = describe_ollama_error(exc, active_model)
		else:
			error_type, detail = "agent_execution_error", f"{type(exc).__name__}: {exc}"
		return _response(
			f"The agent could not complete this request: {detail}",
			sources, history, message, error=detail, error_type=error_type, status="error",
		)
	finally:
		if owns_client and active_client is not None:
			active_client.close()

	return _response(answer, sources, history, message)
