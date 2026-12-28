from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from app.providers.base import Provider
from app.schemas import ChatRequest

router = APIRouter()


def get_provider(request: Request) -> Provider:
    return request.app.state.provider


@router.post("/chat")
async def chat(body: ChatRequest, provider: Provider = Depends(get_provider)) -> dict[str, Any]:
    if body.stream:
        raise HTTPException(status_code=400, detail="Streaming is not supported yet")
    return await provider.chat(body.model_dump(exclude_unset=True))
