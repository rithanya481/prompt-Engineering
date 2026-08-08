import os
from typing import Optional

from groq import Groq


_client: Optional[Groq] = None


def _get_client() -> Groq:
    """Create and return the Groq client."""
    global _client

    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Please add your API key to the .env file."
            )

        _client = Groq(api_key=api_key)

    return _client


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7
) -> str:
    """Send a request to Groq and return the AI response."""

    client = _get_client()

    model = os.environ.get(
        "MODEL",
        "llama-3.3-70b-versatile"
    )

    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            },
        ],
    )

    return response.choices[0].message.content.strip()