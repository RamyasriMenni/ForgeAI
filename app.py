
"""Streamlit interface for the ForgeAI local agent factory."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from config.settings import ARTIFACTS_DIR, DATA_DIR, MODEL_NAME, OLLAMA_HOST
from modules.agent_generator import generate_agent_config
from modules.eval_generator import generate_evaluation_cases
from modules.groundability import analyze_groundability
from modules.intake import approve_requirement_spec, generate_requirement_spec
from modules.judge import rescore_saved_evaluation, run_evaluation
from modules.llm import ollama_status
from modules.optimizer import optimize_agent
from modules.report import (
	build_report,
	evaluation_results_to_csv,
	evaluation_rows_for_display,
	report_markdown,
	save_report,
)
from modules.storage import load_json, project_artifact_dir, project_slug, save_json
from retrieval.document_loader import load_document, load_document_bytes
from retrieval.vector_store import index_records
from runner.agent_runner import run_agent
from tools.registry import (
	BUILTIN_CAPABILITY_DESCRIPTIONS,
	TOOL_DESCRIPTIONS,
	TOOL_FUNCTIONS,
	resolve_tool_requests,
)

NAVIGATION = [
	"Dashboard",
	"Create Agent",
	"Agent Generator",
	"Evaluation Centre",
	"Optimizer",
	"Agent Playground",
	"Reports",
	"Settings",
]
AVAILABLE_TOOLS = list(TOOL_FUNCTIONS)


def _read_artifact(project_id: str, filename: str) -> Any:
	path = project_artifact_dir(project_id) / filename
	return load_json(path) if path.is_file() else None


def _project_documents(project_id: str) -> list[dict[str, Any]]:
	directory = DATA_DIR / project_slug(project_id)
	if not directory.is_dir():
		return []
	documents = []
	for path in sorted(directory.iterdir()):
		if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".csv"}:
			documents.extend(load_document(path))
	return documents


def _all_artifact_files(filename: str) -> list[Path]:
	return list(ARTIFACTS_DIR.glob(f"*/{filename}")) if ARTIFACTS_DIR.exists() else []


def _answer_function(project_id: str, model: str):
	def answer(agent: dict[str, Any], question: str) -> dict[str, Any]:
		return run_agent(agent, question, project_id=project_id, model=model)

	return answer


def _load_agent_names() -> list[str]:
	return [path.parent.name for path in _all_artifact_files("agent.json")]


def _dashboard(project_id: str, model: str) -> None:
	agents = _all_artifact_files("agent.json")
	evaluations = _all_artifact_files("evaluation_results.json")
	scores = []
	for path in evaluations:
		try:
			scores.append(float(load_json(path).get("average_score", 0)))
		except (OSError, ValueError, TypeError):
			continue
	status = ollama_status()

	st.title("ForgeAI")
	st.caption("The Agent That Builds Agents")
	metric_cols = st.columns(4)
	metric_cols[0].metric("Generated agents", len(agents))
	metric_cols[1].metric("Evaluation runs", len(evaluations))
	metric_cols[2].metric("Average score", f"{sum(scores) / len(scores):.0%}" if scores else "Not evaluated")
	metric_cols[3].metric("Ollama", "Connected" if status["available"] else "Offline")

	left, right = st.columns([1.3, 1])
	with left:
		st.subheader("Project workspace")
		st.write(f"Active project: **{project_id}**")
		st.write(f"Model: `{model}`")
		st.write("Start with a requirement and source documents, then review each generated artifact before use.")
		st.progress(0.0 if not _read_artifact(project_id, "agent.json") else 1.0)
		st.caption("Agent configuration exists" if _read_artifact(project_id, "agent.json") else "No agent generated for this project yet")
	with right:
		st.subheader("Recent activity")
		recent = sorted(
			(path for path in ARTIFACTS_DIR.glob("*/*.json") if path.is_file()),
			key=lambda path: path.stat().st_mtime,
			reverse=True,
		)[:6] if ARTIFACTS_DIR.exists() else []
		if recent:
			for path in recent:
				st.write(f"`{path.parent.name}` · {path.stem.replace('_', ' ')}")
		else:
			st.caption("No saved activity yet.")
	if not status["available"]:
		st.warning("Ollama is not reachable at the configured address. Start Ollama to use generation and chat.")


def _create_agent(project_id: str, model: str) -> None:
	st.title("Create Agent")
	st.caption("Describe the task, add source documents, and review what is and is not supported.")
	bundled_files = sorted(
		path for path in (DATA_DIR / project_slug(project_id)).glob("*")
		if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".csv"}
	)
	if bundled_files:
		st.caption("Synthetic demo data is clearly labelled. First-time indexing may download the embedding model if it is not cached.")
		if st.button("Index bundled synthetic data"):
			try:
				records = []
				for path in bundled_files:
					records.extend(load_document(path))
				chunk_count = index_records(project_id, records)
				st.success(f"Indexed {len(bundled_files)} source file(s) into {chunk_count} chunks.")
			except Exception as exc:
				st.error(f"Demo indexing failed: {exc}")
	uploaded_files = st.file_uploader(
		"Add project documents", type=["pdf", "txt", "csv"], accept_multiple_files=True
	)
	if st.button("Save and index uploaded documents", disabled=not uploaded_files):
		destination = DATA_DIR / project_slug(project_id)
		destination.mkdir(parents=True, exist_ok=True)
		total_chunks = 0
		try:
			for uploaded in uploaded_files or []:
				filename = Path(uploaded.name).name
				content = uploaded.getvalue()
				target = destination / filename
				target.write_bytes(content)
				records = load_document_bytes(filename, content)
				total_chunks += index_records(project_id, records)
			st.success(f"Saved and indexed {len(uploaded_files or [])} document(s) into {total_chunks} chunks.")
		except Exception as exc:
			st.error(f"Document processing failed: {exc}")

	st.divider()
	requirement = st.text_area(
		"What should the agent do?",
		value=st.session_state.get("requirement_text", ""),
		height=120,
		placeholder="Example: Answer employee questions using the HR handbook.",
	)
	spec = st.session_state.get("requirement_spec")
	clarification_values: dict[str, str] = {}
	if spec and spec.get("clarifying_questions"):
		st.subheader("Clarifications")
		clarification_fields = ["target_users", "inputs", "outputs", "constraints", "tools"]
		for index, question in enumerate(spec["clarifying_questions"]):
			field = clarification_fields[index]
			clarification_values[field] = st.text_input(question, key=f"clarification_{project_id}_{index}")
	if st.button("Draft requirement specification", type="primary", disabled=not requirement.strip()):
		try:
			st.session_state["requirement_text"] = requirement
			spec = generate_requirement_spec(
				requirement,
				project_id=project_id,
				clarifications={key: value for key, value in clarification_values.items() if value},
				model=model,
			)
			st.session_state["requirement_spec"] = spec
			st.rerun()
		except Exception as exc:
			st.error(f"Could not draft requirements: {exc}")

	spec = st.session_state.get("requirement_spec")
	if spec and spec.get("project_id") == project_id:
		st.subheader("Requirement draft")
		st.json(spec)
		col_a, col_b = st.columns(2)
		if col_a.button("Check document groundability"):
			try:
				report = analyze_groundability(spec, _project_documents(project_id))
				st.session_state["groundability_report"] = report
			except Exception as exc:
				st.error(f"Groundability check failed: {exc}")
		report = st.session_state.get("groundability_report")
		if report and report.get("project_id") == project_id:
			st.write("Groundability report")
			st.json(report)
		if col_b.button("Approve requirements", type="primary"):
			try:
				st.session_state["requirement_spec"] = approve_requirement_spec(spec)
				st.success("Requirements approved and saved.")
			except ValueError as exc:
				st.error(str(exc))


def _agent_generator(project_id: str) -> None:
	st.title("Agent Generator")
	spec = _read_artifact(project_id, "requirements.json")
	if not spec:
		st.info("Create and approve a requirement specification first.")
		return
	if not spec.get("approved"):
		st.warning("This requirement draft has not been approved.")
		return
	st.write(f"Generating for **{project_id}**")
	try:
		tool_mapping = resolve_tool_requests(spec.get("tools"))
	except ValueError as exc:
		st.error(f"The requirement tool list is invalid: {exc}")
		return

	if tool_mapping["capabilities"]:
		capability_labels = [
			BUILTIN_CAPABILITY_DESCRIPTIONS[capability]
			for capability in tool_mapping["capabilities"]
		]
		st.caption("Built-in capabilities retained: " + "; ".join(capability_labels))
	if tool_mapping["missing"]:
		st.caption("No external tools were requested. Built-in document retrieval, clarification, and verification remain available.")

	tool_overrides: dict[str, str] = {}
	for request in tool_mapping["unresolved"]:
		selection = st.selectbox(
			f"Resolve unrecognized tool request: {request}",
			["Choose a mapping...", *AVAILABLE_TOOLS, "Do not grant"],
			format_func=lambda value: (
				value if value in {"Choose a mapping...", "Do not grant"}
				else f"{value}: {TOOL_DESCRIPTIONS[value]}"
			),
			key=f"tool_mapping_{project_id}_{request}",
		)
		if selection != "Choose a mapping...":
			tool_overrides[request] = selection

	try:
		resolved_mapping = resolve_tool_requests(spec.get("tools"), overrides=tool_overrides)
	except ValueError as exc:
		st.error(f"Could not resolve requested tools: {exc}")
		return
	for request in resolved_mapping["unresolved"]:
		st.warning(f"Map or explicitly decline '{request}' before generating the agent.")
	valid_defaults = [
		tool_id for tool_id in resolved_mapping["tool_ids"]
		if tool_id in AVAILABLE_TOOLS
	]
	selected_tools = st.multiselect(
		"Tools this agent may use",
		options=AVAILABLE_TOOLS,
		default=valid_defaults,
		format_func=lambda tool_id: f"{tool_id}: {TOOL_DESCRIPTIONS[tool_id]}",
	)
	if st.button(
		"Generate agent configuration",
		type="primary",
		disabled=bool(resolved_mapping["unresolved"]),
	):
		try:
			st.session_state["agent_draft"] = generate_agent_config(
				spec,
				allowed_tools=selected_tools,
				tool_overrides=tool_overrides,
			)
		except Exception as exc:
			st.error(f"Agent generation failed: {exc}")
	saved_agent = _read_artifact(project_id, "agent.json")
	draft = st.session_state.get("agent_draft") or saved_agent
	if draft and draft.get("project_id") == project_id:
		edited = st.text_area("Review and edit configuration JSON", json.dumps(draft, indent=2), height=380)
		if st.button("Save and approve agent", type="primary"):
			try:
				config = json.loads(edited)
				if not isinstance(config, dict) or config.get("project_id") != project_id:
					raise ValueError("Agent JSON must be an object for the active project")
				config["approved"] = True
				save_json(project_artifact_dir(project_id) / "agent.json", config)
				st.session_state["agent_draft"] = config
				st.success("Agent saved and approved.")
			except (json.JSONDecodeError, ValueError) as exc:
				st.error(f"Configuration was not saved: {exc}")


def _evaluation_centre(project_id: str, model: str) -> None:
	st.title("Evaluation Centre")
	agent = _read_artifact(project_id, "agent.json")
	if not agent or not agent.get("approved"):
		st.info("Generate and approve an agent configuration first.")
		return
	docs = _project_documents(project_id)
	if st.button("Generate evaluation cases", disabled=not docs):
		try:
			cases = generate_evaluation_cases(project_id, docs)
			st.session_state["evaluation_cases"] = cases
		except Exception as exc:
			st.error(f"Evaluation-case generation failed: {exc}")
	cases = st.session_state.get("evaluation_cases")
	if not cases:
		saved = _read_artifact(project_id, "evaluation_cases.json")
		cases = saved.get("cases", []) if saved else []
	if cases:
		st.write(f"{len(cases)} cases available")
		st.dataframe([{"case": case["case_id"], "category": case["category"], "question": case["question"]} for case in cases], use_container_width=True)
		if st.button("Run evaluation", type="primary"):
			with st.spinner("Running local agent against the saved cases..."):
				report = run_evaluation(project_id, agent, cases, _answer_function(project_id, model))
			st.session_state["evaluation_report"] = report
	report = st.session_state.get("evaluation_report") or _read_artifact(project_id, "evaluation_results.json")
	if report and report.get("project_id") == project_id:
		report = rescore_saved_evaluation(report, cases)
		cols = st.columns(3)
		cols[0].metric("Average score", f"{report['average_score']:.0%}")
		cols[1].metric("Passed", report["passed"])
		cols[2].metric("Failed", report["failed"])
		st.caption("Scores use current evidence-based criteria. Legacy saved rows are rescored in memory; source artifacts are not changed.")
		st.download_button(
			"Download evaluation results as CSV",
			evaluation_results_to_csv(report),
			file_name=f"{project_id}_evaluation.csv",
			mime="text/csv",
		)
		st.dataframe(
			evaluation_rows_for_display(report, failed_only=True),
			use_container_width=True,
		)


def _optimizer_page(project_id: str, model: str) -> None:
	st.title("Optimizer")
	agent = _read_artifact(project_id, "agent.json")
	saved_cases = _read_artifact(project_id, "evaluation_cases.json")
	if not agent or not saved_cases:
		st.info("An approved agent and evaluation cases are required before optimization.")
		return
	iterations = st.number_input("Maximum additional iterations", min_value=0, max_value=5, value=2)
	if st.button("Analyze failures and optimize", type="primary"):
		with st.spinner("Evaluating and refining instructions..."):
			result = optimize_agent(
				project_id,
				agent,
				saved_cases.get("cases", []),
				_answer_function(project_id, model),
				max_iterations=int(iterations),
				model=model,
			)
		st.session_state["optimization_report"] = result
	result = st.session_state.get("optimization_report") or _read_artifact(project_id, "optimization_history.json")
	if result and result.get("project_id") == project_id:
		before, after = st.columns(2)
		before.metric("Before", f"{result['before']['average_score']:.0%}")
		after.metric("After", f"{result['after']['average_score']:.0%}")
		st.write(f"Recorded iterations: {max(0, len(result.get('history', [])) - 1)}")
		st.json(result.get("history", []))
		if st.button("Save optimized agent configuration"):
			save_json(project_artifact_dir(project_id) / "agent.json", result["agent"])
			st.success("Optimized configuration saved.")


def _playground(project_id: str, model: str) -> None:
	st.title("Agent Playground")
	agent_names = _load_agent_names()
	if not agent_names:
		st.info("No saved agents yet. Generate and approve one first.")
		return
	selected = st.selectbox("Select an agent", agent_names, index=agent_names.index(project_id) if project_id in agent_names else 0)
	agent = _read_artifact(selected, "agent.json")
	if not agent or not agent.get("approved"):
		st.warning("The selected agent configuration is not approved.")
		return
	state_key = f"chat_{selected}"
	history = st.session_state.setdefault(state_key, [])
	for item in history:
		with st.chat_message(item["role"]):
			st.markdown(item["content"])
	prompt = st.chat_input("Ask this agent a question")
	if prompt:
		response = run_agent(agent, prompt, project_id=selected, history=history, model=model)
		st.session_state[state_key] = response["history"]
		with st.chat_message("assistant"):
			st.markdown(response["answer"])
			if response.get("error"):
				st.error(
					f"{response.get('error_type', 'agent_error')}: {response['error']}"
				)
			if response.get("warning"):
				st.warning(response["warning"])


def _reports(project_id: str) -> None:
	st.title("Reports")
	agent = _read_artifact(project_id, "agent.json") or {}
	evaluation = _read_artifact(project_id, "evaluation_results.json") or {}
	evaluation_cases = _read_artifact(project_id, "evaluation_cases.json") or {}
	if evaluation:
		evaluation = rescore_saved_evaluation(evaluation, evaluation_cases.get("cases", []))
	optimization = _read_artifact(project_id, "optimization_history.json") or {}
	report = build_report(project_id, agent=agent, evaluation=evaluation, optimization=optimization)
	st.subheader("Project summary")
	st.json(report["summary"])
	if evaluation:
		st.subheader("Failed cases")
		st.dataframe(
			evaluation_rows_for_display(evaluation, failed_only=True),
			use_container_width=True,
		)
	if optimization:
		st.subheader("Optimization history")
		st.json(optimization.get("history", []))
	markdown = report_markdown(report)
	col_a, col_b = st.columns(2)
	col_a.download_button("Download JSON report", json.dumps(report, indent=2), file_name=f"{project_id}_report.json", mime="application/json")
	col_b.download_button("Download Markdown report", markdown, file_name=f"{project_id}_report.md", mime="text/markdown")
	if st.button("Save report to artifacts"):
		save_report(report)
		st.success("Report saved to the active project's artifacts folder.")


def _settings_page(model: str) -> str:
	st.title("Settings")
	status = ollama_status()
	st.write(f"Ollama endpoint: `{OLLAMA_HOST}`")
	st.write(f"Connection: **{'Available' if status['available'] else 'Unavailable'}**")
	if status.get("error"):
		st.warning(status["error"])
	options = status.get("models", []) or [MODEL_NAME]
	default_index = options.index(model) if model in options else 0
	selected_model = st.selectbox("Ollama model", options, index=default_index)
	st.session_state["selected_model"] = selected_model
	st.caption("The selected model applies to this Streamlit session. The project default remains in config/settings.py.")
	st.write(f"Python artifacts: `{ARTIFACTS_DIR}`")
	st.write(f"Project documents: `{DATA_DIR}`")
	return selected_model


def main() -> None:
	st.set_page_config(page_title="ForgeAI | Agent Factory", page_icon="F", layout="wide")
	st.markdown(
		"""<style>
		:root { color-scheme: dark; }
		.stApp { background: radial-gradient(ellipse at 82% 0%, #16313a 0%, #111a20 42%, #0c1116 100%); }
		[data-testid="stSidebar"] { background: #10191e; border-right: 1px solid #26363b; }
		h1, h2, h3 { color: #e8f1ed; }
		[data-testid="stMetric"] { background: #152329; border: 1px solid #2c4449; padding: 14px; border-radius: 6px; }
		.stButton > button { border-radius: 5px; }
		div[data-testid="stAlert"] { border-radius: 5px; }
		</style>""",
		unsafe_allow_html=True,
	)
	known_projects = {"new_agent", "demo_1_hr", "demo_2_procurement"}
	known_projects.update(path.name for path in DATA_DIR.iterdir() if path.is_dir())
	known_projects.update(path.name for path in ARTIFACTS_DIR.iterdir() if path.is_dir())
	projects = sorted(known_projects)
	with st.sidebar:
		st.markdown("## FORGEAI")
		st.caption("The Agent That Builds Agents")
		page = st.radio("Workspace", NAVIGATION, label_visibility="collapsed")
		project_id = st.selectbox("Project", projects, index=projects.index("demo_1_hr") if "demo_1_hr" in projects else 0)
		model = st.session_state.get("selected_model", MODEL_NAME)

	if page == "Dashboard":
		_dashboard(project_id, model)
	elif page == "Create Agent":
		_create_agent(project_id, model)
	elif page == "Agent Generator":
		_agent_generator(project_id)
	elif page == "Evaluation Centre":
		_evaluation_centre(project_id, model)
	elif page == "Optimizer":
		_optimizer_page(project_id, model)
	elif page == "Agent Playground":
		_playground(project_id, model)
	elif page == "Reports":
		_reports(project_id)
	elif page == "Settings":
		_settings_page(model)


if __name__ == "__main__":
	main()
