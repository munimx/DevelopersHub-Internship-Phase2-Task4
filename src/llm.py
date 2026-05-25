from langchain_core.language_models.chat_models import BaseChatModel

from .utils import get_env


def get_llm() -> BaseChatModel:
    provider = (get_env("LLM_PROVIDER", "openai") or "openai").lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=get_env("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=float(get_env("LLM_TEMPERATURE", "0.2")),
            streaming=True,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=get_env("GOOGLE_MODEL", "gemini-1.5-flash"),
            temperature=float(get_env("LLM_TEMPERATURE", "0.2")),
            streaming=True,
        )

    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(
            model=get_env("MISTRAL_MODEL", "mistral-small-latest"),
            temperature=float(get_env("LLM_TEMPERATURE", "0.2")),
            streaming=True,
        )

    if provider in {"llama", "ollama"}:
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            model=get_env("OLLAMA_MODEL", "llama3.1"),
            temperature=float(get_env("LLM_TEMPERATURE", "0.2")),
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")
