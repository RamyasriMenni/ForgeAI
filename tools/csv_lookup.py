"""Search CSV rows inside the active project's data directory."""

import csv
from pathlib import Path
from typing import Any

from config.settings import DATA_DIR
from modules.storage import project_slug


def lookup_csv(
	project_id: str, filename: str, query: str, *, limit: int = 5
) -> list[dict[str, Any]]:
	if not filename or not query.strip():
		raise ValueError("A CSV filename and search query are required")
	if limit < 1 or limit > 50:
		raise ValueError("limit must be between 1 and 50")
	project_dir = (DATA_DIR / project_slug(project_id)).resolve()
	csv_path = (project_dir / filename).resolve()
	if not csv_path.is_relative_to(project_dir):
		raise ValueError("CSV path must stay inside the active project's data directory")
	if csv_path.suffix.lower() != ".csv":
		raise ValueError("Only CSV files can be searched")
	if not csv_path.is_file():
		raise FileNotFoundError(f"CSV file not found: {csv_path.name}")

	needle = query.casefold()
	matches = []
	with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
		for row_number, row in enumerate(csv.DictReader(csv_file), start=2):
			if needle in " ".join(str(value) for value in row.values()).casefold():
				matches.append({"row": row_number, **row})
				if len(matches) >= limit:
					break
	return matches
