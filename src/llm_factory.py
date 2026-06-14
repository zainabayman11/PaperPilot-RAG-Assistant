"""Provider-agnostic LLM factory.

The whole RAG pipeline only ever calls `get_llm()`. Swapping Groq for OpenAI,
Gemini, or a local Ollama model is a one-line change in `.env` (LLM_PROVIDER=...),
with zero changes to the chain code. This is a small but strong design talking
point: the business logic does not depend on a specific vendor.
"""

from langchain_core.language_models.chat_models import BaseChatModel

from .config import settings


def get_llm(provider: str | None = None, temperature: float | None = None) -> BaseChatModel:
    """Return a LangChain chat model for the configured (or requested) provider.

    Args:
        provider:    Override the provider for this call (defaults to .env).
        temperature: Override generation temperature (defaults to .env).

    Raises:
        ValueError: if the provider is unknown or its API key is missing.
    """
    provider = (provider or settings.llm_provider).lower()
    temperature = settings.temperature if temperature is None else temperature

    if provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Get a free key at "
                "https://console.groq.com/keys and add it to your .env file."
            )
        return ChatGroq(
            model=settings.groq_model,
            temperature=temperature,
            api_key=settings.groq_api_key,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is missing in your .env file.")
        return ChatOpenAI(
            model=settings.openai_model,
            temperature=temperature,
            api_key=settings.openai_api_key,
        )

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is missing in your .env file.")
        return ChatGoogleGenerativeAI(
            model=settings.google_model,
            temperature=temperature,
            google_api_key=settings.google_api_key,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            temperature=temperature,
            base_url=settings.ollama_base_url,
        )

    raise ValueError(
        f"Unknown LLM provider: '{provider}'. "
        "Use one of: groq | openai | google | ollama."
    )
