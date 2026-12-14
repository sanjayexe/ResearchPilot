import time

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config.settings import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
)


class LLMTransientError(RuntimeError):
    """Raised when LLM providers fail with transient 429/503 errors after retries."""

    def __init__(self, status_code: int, user_message: str):
        super().__init__(user_message)
        self.status_code = status_code
        self.user_message = user_message


def _iter_exception_messages(error: BaseException) -> str:
    parts = []
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return " | ".join(parts).lower()


def classify_llm_error(error: BaseException) -> tuple[int | None, str]:
    """Identify HTTP 429 (rate limit/quota) or 503 (service unavailable) errors."""
    if isinstance(error, LLMTransientError):
        return error.status_code, error.user_message

    text = _iter_exception_messages(error)

    if (
        "429" in text
        or "resource_exhausted" in text
        or "resourceexhausted" in text
        or "rate limit" in text
        or "ratelimit" in text
        or "too many requests" in text
        or "quota" in text
    ):
        return (
            429,
            "Rate limit reached (HTTP 429). Please wait a few seconds and try again, "
            "or check your API quota.",
        )

    if (
        "503" in text
        or "service unavailable" in text
        or "serviceunavailable" in text
        or "unavailable" in text
        or "overloaded" in text
        or "high demand" in text
    ):
        return (
            503,
            "The AI model is temporarily overloaded or unavailable (HTTP 503). "
            "Please try again in a moment.",
        )

    return None, str(error)


llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.3,
    max_retries=3,
    timeout=30,
)

fallback_llm = None
if GROQ_API_KEY and GROQ_MODEL:
    try:
        from langchain_groq import ChatGroq

        fallback_llm = ChatGroq(
            model=GROQ_MODEL,
            api_key=GROQ_API_KEY,
            temperature=0.3,
            max_retries=2,
            timeout=30,
        )
    except Exception as error:
        print(f"[Models] Could not initialize Groq fallback: {error}")

resilient_llm = llm.with_fallbacks([fallback_llm]) if fallback_llm else llm


def invoke_with_resilience(chain, inputs: dict, max_attempts: int = 2):
    """Invoke an LCEL chain with backoff retries and clean 429/503 error classification."""
    last_error: Exception | None = None

    for attempt in range(max_attempts):
        try:
            return chain.invoke(inputs)
        except Exception as error:
            last_error = error
            status_code, user_message = classify_llm_error(error)
            if status_code in (429, 503):
                if attempt < max_attempts - 1:
                    delay = 1.5 * (2 ** attempt)
                    print(
                        f"[LLM] Transient {status_code} error "
                        f"(attempt {attempt + 1}/{max_attempts}). Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    continue
                raise LLMTransientError(status_code, user_message) from error
            raise

    assert last_error is not None
    raise last_error
