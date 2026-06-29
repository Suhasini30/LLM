import asyncio
from litellm import acompletion
from litellm.exceptions import (
    RateLimitError,
    APIError,
    APIConnectionError,
    AuthenticationError,
)
from fastapi import HTTPException

from app.prompt.system_prompt import SYSTEM_PROMPT
from app.services.metrics_service import MetricsTracker


class ChatService:

    def __init__(self, model_type: str, user_prompt: str):

        self.user_prompt = user_prompt
        self.system_prompt = SYSTEM_PROMPT

        model_lower = model_type.lower().strip()

        if model_lower == "fast":
            self.model = "gemini/gemini-2.5-flash"
            self.fallback_model = "groq/llama-3.3-70b-versatile"

        elif model_lower in ("pro", "slow"):
            self.model = "groq/llama-3.3-70b-versatile"
            self.fallback_model = "gemini/gemini-2.5-flash"

        else:
            self.model = model_type

            if "gemini" in model_lower:
                self.fallback_model = "groq/llama-3.3-70b-versatile"
            else:
                self.fallback_model = "gemini/gemini-2.5-flash"

    async def get_response(self):

        models_to_try = [self.model, self.fallback_model]

        last_exception = None

        for current_model in models_to_try:

            print(f"Trying model: {current_model}")

            for attempt in range(1, 4):

                try:

                    response = await acompletion(
                        model=current_model,
                        messages=[
                            {
                                "role": "system",
                                "content": self.system_prompt,
                            },
                            {
                                "role": "user",
                                "content": self.user_prompt,
                            },
                        ],
                        temperature=0.7,
                        num_retries=0
                    )

                    MetricsTracker.log_metrics(
                        response=response,
                        model_name=current_model,
                    )

                    return response

                except RateLimitError as e:

                    last_exception = e

                    if attempt == 3:
                        print("Switching to fallback model...")
                        break

                    wait = 2 ** attempt
                    print(f"Retrying in {wait} seconds...")
                    await asyncio.sleep(wait)

                except (
                    AuthenticationError,
                    APIConnectionError,
                    APIError,
                    Exception,
                ) as e:

                    last_exception = e
                    print("Trying fallback model...")
                    break

        if isinstance(last_exception, RateLimitError):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded."
            )

        elif isinstance(last_exception, AuthenticationError):
            raise HTTPException(
                status_code=401,
                detail="Authentication failed."
            )

        elif isinstance(last_exception, APIConnectionError):
            raise HTTPException(
                status_code=503,
                detail="Connection failed."
            )

        raise HTTPException(
            status_code=500,
            detail=str(last_exception)
        )