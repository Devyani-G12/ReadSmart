import os
from . import config

_client = None


class LLMError(Exception):
    pass


def available():
    return bool(os.getenv("OPENAI_API_KEY"))


def complete(system, user, temperature=0.0):
    global _client
    if not available():
        raise LLMError("OPENAI_API_KEY is not set")
    try:
        if _client is None:
            from openai import OpenAI
            _client = OpenAI()
        r = _client.chat.completions.create(
            model=config.OPENAI_MODEL,
            temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (r.choices[0].message.content or "").strip()
    except Exception as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e