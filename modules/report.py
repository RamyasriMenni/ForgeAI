"""Build downloadable JSON and Markdown summaries from saved project data."""

import csv
import io
import json
from typing import Any

from modules.storage import project_artifact_dir, save_json

EVALUATION_CSV_FIELDS = (
	"case_id",
	"category",
	"question",
	"expected_answer",
	"actual_answer",
	"correctness",
	"relevance",
	"grounded",
	"hallucination_detected",
	"score",
	"passed",
	"sources",
	"failure_reason",
	"execution_error_type",
	"execution_error",
	"generation_warning_type",
	"generation_warning",
)


def _format_sources(sources: Any) -> str:
	if not sources:
		return ""
	if isinstance(sources, str):
		if "[object object]" in sources.casefold():
			return "Source metadata unavailable in legacy result"
		try:
			sources = json.loads(sources)
		except json.JSONDecodeError:
			return sources
	if not isinstance(sources, list):
		return ""
	labels = []
	for source in sources:
		if not isinstance(source, dict):
			continue
		label = str(source.get("source", "unknown"))
		if source.get("page"):
			label += f" (page {source['page']})"
		if source.get("row"):
			label += f" (row {source['row']})"
		labels.append(label)
	return "; ".join(dict.fromkeys(labels))


def evaluation_rows_for_display(
	evaluation: dict[str, Any], *, failed_only: bool = False
) -> list[dict[str, Any]]:
	"""Flatten evaluation rows so Streamlit never renders nested sources as objects."""
	rows = []
	for result in evaluation.get("results", []):
		if failed_only and result.get("passed"):
			continue
		rows.append({
			"case_id": result.get("case_id"),
			"category": result.get("category"),
			"question": result.get("question"),
			"expected_answer": result.get("expected_answer"),
			"actual_answer": result.get("actual_answer"),
			"score": result.get("score"),
			"passed": result.get("passed"),
			"failure_reason": result.get("failure_reason"),
			"execution_error_type": result.get("execution_error_type"),
			"execution_error": result.get("execution_error"),
			"generation_warning_type": result.get("generation_warning_type"),
			"generation_warning": result.get("generation_warning"),
			"sources": _format_sources(result.get("sources")),
		})
	return rows


def evaluation_results_to_csv(evaluation: dict[str, Any]) -> str:
	"""Serialize complete evaluation rows, including source objects as JSON."""
	output = io.StringIO(newline="")
	writer = csv.DictWriter(output, fieldnames=EVALUATION_CSV_FIELDS, extrasaction="ignore")
	writer.writeheader()
	for result in evaluation.get("results", []):
		sources = result.get("sources") or []
		if isinstance(sources, str):
			if "[object object]" in sources.casefold():
				sources = [{"warning": "Legacy export lost source metadata"}]
			else:
				try:
					sources = json.loads(sources)
				except json.JSONDecodeError:
					sources = [{"source": sources}]
		writer.writerow({
			**result,
			"sources": json.dumps(sources, ensure_ascii=False, default=str),
		})
	return output.getvalue()


def build_report(
	project_id: str,
	*,
	agent: dict[str, Any] | None = None,
	evaluation: dict[str, Any] | None = None,
	optimization: dict[str, Any] | None = None,
) -> dict[str, Any]:
	return {
		"project_id": project_id,
		"agent": agent or {},
		"evaluation": evaluation or {},
		"optimization": optimization or {},
		"summary": {
			"agent_name": (agent or {}).get("name", "Not generated"),
			"evaluation_score": (evaluation or {}).get("average_score"),
			"passed": (evaluation or {}).get("passed", 0),
			"failed": (evaluation or {}).get("failed", 0),
			"optimization_iterations": max(0, len((optimization or {}).get("history", [])) - 1),
		},
	}


def report_markdown(report: dict[str, Any]) -> str:
	summary = report.get("summary", {})
	failed = [
		row for row in report.get("evaluation", {}).get("results", [])
		if not row.get("passed")
	]
	lines = [
		f"# ForgeAI Project Report: {report.get('project_id', 'unknown')}",
		"",
		f"- Agent: {summary.get('agent_name', 'Not generated')}",
		f"- Average evaluation score: {summary.get('evaluation_score', 'Not evaluated')}",
		f"- Passed cases: {summary.get('passed', 0)}",
		f"- Failed cases: {summary.get('failed', 0)}",
		f"- Optimization iterations: {summary.get('optimization_iterations', 0)}",
		"",
		"## Failed Cases",
	]
	lines.extend(
		f"- {row.get('case_id')}: {row.get('failure_reason') or row.get('question')}"
		for row in failed
	)
	if not failed:
		lines.append("- No recorded failed cases.")
	lines.extend(["", "Scores use the transparent criteria stored in the evaluation results."])
	return "\n".join(lines) + "\n"


def save_report(report: dict[str, Any]) -> tuple[str, str]:
	directory = project_artifact_dir(str(report.get("project_id", "project")))
	json_path = save_json(directory / "report.json", report)
	markdown_path = directory / "report.md"
	markdown_path.write_text(report_markdown(report), encoding="utf-8")
	return str(json_path), str(markdown_path)
