"""Small JSON and path helpers shared by workflow modules."""

import json
import re
from pathlib import Path
from typing import Any

from config.settings import ARTIFACTS_DIR


def project_slug(project_id: str) -> str:
    """Normalize a project identifier for use in local paths and collections."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", project_id).strip("_").lower()
    if not slug:
        raise ValueError("project_id must contain letters or numbers")
    return slug[:48]


def project_artifact_dir(project_id: str) -> Path:
    path = ARTIFACTS_DIR / project_slug(project_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: str | Path, value: Any) -> Path:
    """Write JSON to disk, creating its parent directory when needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return destination


def load_json(path: str | Path) -> Any:
    """Read a JSON file and let callers handle missing or invalid data."""
    return json.loads(Path(path).read_text(encoding="utf-8"))