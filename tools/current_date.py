"""Provide the local system date in ISO format."""

from datetime import date


def current_date() -> str:
	return date.today().isoformat()
