from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import chat, health
from app.config import Settings
from app.providers.base import ProviderError
from app.providers.ollama import OllamaProvider


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        app.state.provider = OllamaProvider(client, settings.ollama_base_url)
        yield


async def handle_provider_error(request: Request, exc: ProviderError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.body)


app = FastAPI(title="LLM Gateway", lifespan=lifespan)
app.include_router(chat.router)
app.include_router(health.router)
app.add_exception_handler(ProviderError, handle_provider_error)
