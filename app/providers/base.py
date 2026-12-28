from typing import Any, Protocol


class ProviderError(Exception):
    """A failed provider call, with the HTTP status and body to return to the client."""

    def __init__(self, status_code: int, body: dict[str, Any]):
        super().__init__(status_code, body)
        self.status_code = status_code
        self.body = body

    @classmethod
    def from_message(cls, status_code: int, message: str) -> "ProviderError":
        return cls(status_code, {"error": {"message": message}})


class Provider(Protocol):
    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send a chat completion request. Raises ProviderError on failure."""
        ...
