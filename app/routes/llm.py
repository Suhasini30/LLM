from fastapi import APIRouter
from litellm import completion
from pydantic import BaseModel

router = APIRouter()

class ChatRequest(BaseModel):
    message:str
    
@router.post("/chat")
async def chat(chat:ChatRequest):
    response=completion(
        model="groq/llama-3.3-70b-versatile",
        messages=[
        {
            "role":"system",
            "content":"your a helpful assistant "
        },
        {
            "role":"user",
            "content":chat.message  
        },
        ],
        temperature=0.4,
        max_tokens=50
    )
    return response["choices"][0]["message"]["content"]


