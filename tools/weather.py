"""Optional weather lookup via WeatherAPI.com; credentials are never logged."""

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from config.settings import WEATHER_API_KEY


def get_weather(city: str) -> dict[str, str]:
	if not isinstance(city, str) or not city.strip() or len(city) > 100:
		raise ValueError("Provide a city name of at most 100 characters")
	if not WEATHER_API_KEY:
		return {"error": "Weather is optional and WEATHER_API_KEY is not configured."}
	url = "https://api.weatherapi.com/v1/current.json?" + urlencode(
		{"key": WEATHER_API_KEY, "q": city.strip()}
	)
	try:
		with urlopen(url, timeout=8) as response:
			payload = json.loads(response.read().decode("utf-8"))
		return {
			"location": payload["location"]["name"],
			"temperature_c": str(payload["current"]["temp_c"]),
			"condition": payload["current"]["condition"]["text"],
		}
	except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as exc:
		return {"error": f"Weather lookup failed ({type(exc).__name__})."}
