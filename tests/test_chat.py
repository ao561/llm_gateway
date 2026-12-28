import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.chat import get_provider
from app.main import app
from app.providers.base import ProviderError
from app.providers.ollama import OllamaProvider

REQUEST = {"model": "llama3.2", "messages": [{"role": "user", "content": "hi"}]}


class FakeProvider:
    def __init__(self):
        self.payload = None
        self.error = None

    async def chat(self, payload):
        self.payload = payload
        if self.error:
            raise self.error
        return {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}


@pytest.fixture
def provider():
    fake = FakeProvider()
    app.dependency_overrides[get_provider] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture
def client(provider):
    return TestClient(app)


def test_success(client, provider):
    response = client.post("/chat", json=REQUEST)

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello"
    assert provider.payload == REQUEST


def test_extra_fields_are_forwarded(client, provider):
    request = {
        "model": "llama3.2",
        "messages": [{"role": "assistant", "content": None, "tool_calls": []}],
        "temperature": 0.2,
    }

    assert client.post("/chat", json=request).status_code == 200
    assert provider.payload == request


@pytest.mark.parametrize(
    "request_body",
    [
        {"messages": REQUEST["messages"]},
        {"model": "llama3.2"},
        {"model": "llama3.2", "messages": []},
        {"model": "llama3.2", "messages": [{"content": "no role"}]},
    ],
)
def test_invalid_request(client, provider, request_body):
    assert client.post("/chat", json=request_body).status_code == 422
    assert provider.payload is None


def test_streaming_is_rejected(client, provider):
    response = client.post("/chat", json={**REQUEST, "stream": True})

    assert response.status_code == 400
    assert provider.payload is None


def test_provider_error_is_returned(client, provider):
    provider.error = ProviderError(404, {"error": {"message": "model not found"}})

    response = client.post("/chat", json=REQUEST)

    assert response.status_code == 404
    assert response.json() == {"error": {"message": "model not found"}}


def call_ollama(handler):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await OllamaProvider(http, "http://ollama.test/").chat(REQUEST)

    return asyncio.run(run())


def test_ollama_url_and_response():
    def handler(request):
        assert str(request.url) == "http://ollama.test/v1/chat/completions"
        return httpx.Response(200, json={"id": "1"})

    assert call_ollama(handler) == {"id": "1"}


@pytest.mark.parametrize(
    "exception, status",
    [(httpx.ConnectError, 502), (httpx.ConnectTimeout, 502), (httpx.ReadTimeout, 504)],
)
def test_ollama_transport_errors(exception, status):
    def handler(request):
        raise exception("boom", request=request)

    with pytest.raises(ProviderError) as error:
        call_ollama(handler)
    assert error.value.status_code == status


@pytest.mark.parametrize(
    "response, status",
    [
        (httpx.Response(404, json={"error": {"message": "model not found"}}), 404),
        (httpx.Response(500, text="crashed"), 500),
        (httpx.Response(200, text="not json"), 502),
    ],
)
def test_ollama_bad_responses(response, status):
    with pytest.raises(ProviderError) as error:
        call_ollama(lambda request: response)
    assert error.value.status_code == status
