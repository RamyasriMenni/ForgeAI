from types import SimpleNamespace

import pytest

from modules.llm import EmptyOllamaResponseError, chat_json, chat_text, message_content


class FakeClient:
	def __init__(self, content):
		self.content = content
		self.closed = False

	def chat(self, **_kwargs):
		return {"message": {"content": self.content}}

	def close(self):
		self.closed = True


def test_message_content_supports_mapping_and_sdk_object_shapes():
	assert message_content({"message": {"content": "  answer  "}}) == "answer"
	assert message_content(SimpleNamespace(message=SimpleNamespace(content="object answer"))) == "object answer"


def test_chat_text_preserves_injected_client_and_rejects_empty_response():
	client = FakeClient("Local answer")
	assert chat_text([{"role": "user", "content": "Hi"}], client=client) == "Local answer"
	assert not client.closed

	with pytest.raises(EmptyOllamaResponseError):
		chat_text([{"role": "user", "content": "Hi"}], client=FakeClient(" "))


def test_chat_json_extracts_valid_object():
	client = FakeClient('{"purpose": "Answer HR questions"}')
	assert chat_json([{"role": "user", "content": "Create a spec"}], client=client) == {
		"purpose": "Answer HR questions"
	}