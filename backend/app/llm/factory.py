from app.core.config import Settings
from app.llm.adapters import GeminiProvider, OllamaProvider, OpenAICompatibleProvider
from app.llm.base import ResilientProvider
from app.llm.errors import ProviderNotConfigured


def build_provider(s: Settings) -> ResilientProvider | None:
    """None means 'LLM disabled': every caller must already handle that (template / rule-based fallbacks)."""
    kind = s.llm_provider.lower()
    if kind in ("", "disabled", "none"):
        return None
    price = (s.llm_price_in_per_mtok, s.llm_price_out_per_mtok) if (
        s.llm_price_in_per_mtok is not None and s.llm_price_out_per_mtok is not None) else None
    if kind == "gemini":
        if not s.llm_api_key or not s.llm_model:
            raise ProviderNotConfigured("gemini needs MATCHLENS_LLM_MODEL and MATCHLENS_LLM_API_KEY")
        raw = GeminiProvider(s.llm_model, s.llm_api_key)
    elif kind == "openai_compatible":
        if not s.llm_model or not s.llm_base_url:
            raise ProviderNotConfigured("openai_compatible needs MATCHLENS_LLM_MODEL and MATCHLENS_LLM_BASE_URL")
        raw = OpenAICompatibleProvider(s.llm_model, s.llm_api_key, s.llm_base_url)
    elif kind == "ollama":
        if not s.llm_model:
            raise ProviderNotConfigured("ollama needs MATCHLENS_LLM_MODEL")
        raw = OllamaProvider(s.llm_model, s.llm_base_url or "http://localhost:11434")
    else:
        raise ProviderNotConfigured(f"unknown llm_provider {s.llm_provider!r}")
    return ResilientProvider(raw, max_attempts=s.llm_max_attempts, price_per_mtok=price)
