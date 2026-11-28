import pytest

from modules.intake import approve_requirement_spec, generate_requirement_spec


def test_intake_keeps_unknown_fields_explicit_and_saves(tmp_path, monkeypatch):
	monkeypatch.setattr("modules.intake.project_artifact_dir", lambda _: tmp_path)
	spec = generate_requirement_spec(
		"Answer leave questions from a handbook",
		project_id="hr_demo",
		use_llm=False,
		clarifications={"target_users": "Employees"},
	)

	assert spec["purpose"] == "Answer leave questions from a handbook"
	assert spec["target_users"] == "Employees"
	assert spec["clarifying_questions"]
	assert (tmp_path / "requirements.json").is_file()


def test_intake_rejects_empty_requirement():
	with pytest.raises(ValueError):
		generate_requirement_spec("  ", use_llm=False)


def test_approval_requires_purpose():
	with pytest.raises(ValueError):
		approve_requirement_spec({})
