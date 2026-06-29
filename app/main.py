from fastapi import FastAPI, APIRouter
from pydantic import BaseModel

from app.services.llm_fallback import ChatService
from app.routes.llm import router as llm_router

app = FastAPI()
router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    model_type: str


@router.post("/chatbot")
async def chatbot(chat: ChatRequest):

    service = ChatService(
        model_type=chat.model_type,
        user_prompt=chat.message
    )

    response = await service.get_response()

    return {
        "response": response.choices[0].message.content
    }

app.include_router(router)
app.include_router(llm_router)