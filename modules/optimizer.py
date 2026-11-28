"""Bounded instruction refinement driven by recorded failed test cases."""

from typing import Any, Callable

from modules.llm import chat_text, load_prompt
from modules.storage import project_artifact_dir, save_json
from modules.judge import run_evaluation


def optimize_agent(
	project_id: str,
	agent: dict[str, Any],
	cases: list[dict[str, Any]],
	answer_fn: Callable[[dict[str, Any], str], dict[str, Any]],
	*,
	max_iterations: int = 2,
	client: Any = None,
	use_llm: bool = True,
	model: str | None = None,
) -> dict[str, Any]:
	if max_iterations < 0:
		raise ValueError("max_iterations cannot be negative")
	current = dict(agent)
	baseline = run_evaluation(project_id, current, cases, answer_fn, save=False)
	history = [{"iteration": 0, "evaluation": baseline, "agent": dict(current)}]

	for iteration in range(1, max_iterations + 1):
		failures = [item for item in history[-1]["evaluation"]["results"] if not item["passed"]]
		if not failures:
			break
		old_instructions = str(current.get("instructions", ""))
		improved = ""
		if use_llm:
			try:
				improved = chat_text(
					[
						{"role": "system", "content": load_prompt("optimizer_prompt.txt", "Revise instructions without weakening source-grounding or refusal rules.")},
						{"role": "user", "content": f"Instructions:\n{old_instructions}\nFailures:\n{failures[:5]}"},
					],
					model=model,
					client=client,
				)
			except Exception:
				improved = ""
		if not improved or improved == old_instructions:
			improved = old_instructions + (
				"\nFor each factual claim, verify it in retrieved source text. "
				"If no supporting excerpt is present, state that the information is unavailable. "
				"Do not infer missing details from the question."
			)
		current["instructions"] = improved
		evaluation = run_evaluation(project_id, current, cases, answer_fn, save=False)
		history.append({"iteration": iteration, "evaluation": evaluation, "agent": dict(current)})

	result = {
		"project_id": project_id,
		"max_iterations": max_iterations,
		"before": history[0]["evaluation"],
		"after": history[-1]["evaluation"],
		"agent": current,
		"history": history,
	}
	save_json(project_artifact_dir(project_id) / "optimization_history.json", result)
	return result
