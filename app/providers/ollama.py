from typing import Any

import httpx

from app.providers.base import ProviderError


class OllamaProvider:
    def __init__(self, client: httpx.AsyncClient, base_url: str):
        self._client = client
        self._url = f"{base_url.rstrip('/')}/v1/chat/completions"

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(self._url, json=payload)
        except httpx.ConnectTimeout as exc:
            raise ProviderError.from_message(502, "Could not reach Ollama") from exc
        except httpx.TimeoutException as exc:
            raise ProviderError.from_message(504, "Ollama timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderError.from_message(502, "Could not reach Ollama") from exc

        try:
            body = response.json()
        except ValueError:
            body = None

        if response.is_error:
            if isinstance(body, dict):
                raise ProviderError(response.status_code, body)
            raise ProviderError.from_message(response.status_code, response.text)

        if not response.is_success or not isinstance(body, dict):
            raise ProviderError.from_message(502, "Invalid response from Ollama")
        return body
