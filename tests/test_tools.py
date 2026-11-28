import pytest

from tools.calculator import calculate
from tools.csv_lookup import lookup_csv
from tools.registry import approved_tools, execute_tool


def test_calculator_supports_arithmetic_and_rejects_code():
    assert calculate("2 + 3 * 4") == 14
    with pytest.raises(ValueError):
        calculate("__import__('os').system('whoami')")


def test_registry_returns_only_approved_tools():
    assert set(approved_tools(["calculator"])) == {"calculator"}
    with pytest.raises(ValueError, match="Unknown executable tool ID"):
        approved_tools(["calculator", "unknown"])
    weather_result = execute_tool("weather", {"city": "Paris"}, project_id="demo")
    assert "WEATHER_API_KEY" in weather_result["error"]


def test_csv_lookup_stays_inside_project_data(tmp_path, monkeypatch):
    project_data = tmp_path / "demo"
    project_data.mkdir()
    (project_data / "vendors.csv").write_text("name,status\nNorthwind,Approved\n", encoding="utf-8")
    monkeypatch.setattr("tools.csv_lookup.DATA_DIR", tmp_path)

    matches = lookup_csv("demo", "vendors.csv", "northwind")

    assert matches == [{"row": 2, "name": "Northwind", "status": "Approved"}]
    with pytest.raises(ValueError):
        lookup_csv("demo", "..\\outside.csv", "x")