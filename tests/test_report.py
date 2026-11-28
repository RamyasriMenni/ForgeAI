import json
import csv
import io
from pathlib import Path

from modules.report import (
    build_report,
    evaluation_results_to_csv,
    evaluation_rows_for_display,
    report_markdown,
    save_report,
)


def test_report_saves_json_and_markdown(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.report.project_artifact_dir", lambda _project: tmp_path)
    evaluation = {
        "average_score": 0.75,
        "passed": 1,
        "failed": 1,
        "results": [{"case_id": "case-2", "passed": False, "failure_reason": "Not grounded"}],
    }
    report = build_report("demo", agent={"name": "Demo Agent"}, evaluation=evaluation)

    json_path, markdown_path = save_report(report)

    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["project_id"] == "demo"
    assert "case-2" in Path(markdown_path).read_text(encoding="utf-8")
    assert "Demo Agent" in report_markdown(report) or report["summary"]["agent_name"] == "Demo Agent"
    assert json_path.endswith("report.json")


def test_evaluation_csv_preserves_answer_score_and_json_sources():
    report = {
        "results": [{
            "case_id": "case-1",
            "category": "document_grounded",
            "question": "How many leave days?",
            "expected_answer": "15 days.",
            "actual_answer": "15 annual leave days.\n\nSources: handbook.txt",
            "score": 0.9,
            "failure_reason": None,
            "execution_error_type": None,
            "execution_error": None,
            "sources": [{"source": "handbook.txt", "page": 2, "text": "15 annual leave days."}],
        }],
    }

    csv_text = evaluation_results_to_csv(report)
    row = next(csv.DictReader(io.StringIO(csv_text)))

    assert row["actual_answer"].startswith("15 annual leave days")
    assert row["category"] == "document_grounded"
    assert row["expected_answer"] == "15 days."
    assert row["score"] == "0.9"
    assert json.loads(row["sources"]) == report["results"][0]["sources"]
    assert "[object Object]" not in csv_text


def test_evaluation_table_flattens_source_objects():
    rows = evaluation_rows_for_display({
        "results": [{
            "case_id": "case-1",
            "passed": False,
            "sources": [{"source": "handbook.txt", "page": 3, "text": "Evidence"}],
        }],
    }, failed_only=True)

    assert rows[0]["sources"] == "handbook.txt (page 3)"
    assert "[object Object]" not in rows[0]["sources"]